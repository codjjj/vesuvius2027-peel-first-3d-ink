"""Unit tests for Track 2 Reader Scaling (`w50` MGN FT, Paranke-Med-MGN 60M, grad-accum, canonical Koine soup)."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_nestor_af_lpai as trainer
from vesuvius3d.readers.koine_autofocus import AutoFocus3D
from vesuvius3d.readers.koine_planar import Local3DStem2DUNet, load_koine_planar
from vesuvius3d.readers.paranke_resunet3d import MaskedGroupNorm3d, ParankeResUNet3D


def test_pmed_mgn_60m_param_count_and_ckpt_grad() -> None:
    m = ParankeResUNet3D(
        widths=(40, 80, 160, 320, 448),
        counts=(1, 2, 2, 2, 3),
        decoder_counts=(2, 2, 1, 1),
        in_ch=2,
        use_checkpoint=True,
        norm_type="group",
    )
    n_params = sum(p.numel() for p in m.parameters())
    assert 55_000_000 <= n_params <= 68_000_000, f"Unexpected Paranke-Med param count: {n_params}"
    assert any(isinstance(mod, MaskedGroupNorm3d) for mod in m.modules())

    # Tiny spatial tensor to keep CPU test < 1s while exercising checkpointed MaskedGroupNorm3d backward!
    tiny = ParankeResUNet3D(
        widths=(8, 16, 32, 32, 32),
        counts=(1, 1, 1, 1, 1),
        decoder_counts=(1, 1, 1, 1),
        in_ch=2,
        use_checkpoint=True,
        norm_type="group",
    )
    x = torch.randn(2, 2, 16, 32, 32, requires_grad=True)
    ok = torch.zeros(2, 32, 32, dtype=torch.bool)
    ok[:, 4:28, 4:28] = True
    out = tiny(x, ok_mask=ok)
    assert out.shape == (2, 1, 32, 32)
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert tiny.stem.weight.grad is not None and float(tiny.stem.weight.grad.abs().sum()) > 0.0


def test_paranke_2ch_ft_split_conv_with_mgn_and_p_af_bypass() -> None:
    backbone = ParankeResUNet3D(
        widths=(8, 16, 32, 32, 32),
        counts=(1, 1, 1, 1, 1),
        decoder_counts=(1, 1, 1, 1),
        in_ch=2,
        norm_type="group",
    )
    split_conv, _ = trainer.wrap_backbone_split_dual_conv3d(backbone, ch1_scale=1.0, new_ch_idx=0)
    focus = AutoFocus3D(in_ch=1)
    model = trainer.NestorAutoFocusModel(
        focus=focus,
        backbone=backbone,
        arch="paranke_resunet3d",
        freeze_focus=True,
        read_depth_shift=0.5,
        p_af_bypass=0.5,
        bypass_af_all=False,
        use_masked_gn=True,
    )
    model.train()
    x21 = torch.randn(2, 2, 21, 32, 32)
    ct_valid = torch.zeros(2, 32, 32, dtype=torch.bool)
    ct_valid[:, 4:28, 4:28] = True
    out = model(x21, ok_mask=ct_valid)
    assert out["ink_logit_raw"].shape == (2, 1, 32, 32)
    assert out["focused_17"].shape == (2, 2, 17, 32, 32)
    out["ink_logit_raw"].square().mean().backward()
    assert split_conv.conv_ch0.weight.grad is not None and float(split_conv.conv_ch0.weight.grad.abs().sum()) > 0.0
    assert split_conv.conv_ch1.weight.grad is not None and float(split_conv.conv_ch1.weight.grad.abs().sum()) > 0.0


def test_parse_args_grad_accum_and_fail_fast() -> None:
    cfg = trainer.parse_args(
        [
            "--paranke-slim",
            "--paranke-widths",
            "40,80,160,320,448",
            "--paranke-counts",
            "1,2,2,2,3",
            "--paranke-decoder-counts",
            "2,2,1,1",
            "--paranke-masked-gn",
            "--train-dir",
            "/tmp/a.tar",
            "--val-dir",
            "/tmp/b.tar",
            "--out-dir",
            "/tmp/out",
            "--grad-accum",
            "2",
            "--fail-fast-step",
            "1500",
            "--fail-fast-min-auc",
            "0.55",
        ]
    )
    assert cfg.grad_accum == 2
    assert cfg.fail_fast_step == 1500
    assert abs(cfg.fail_fast_min_auc - 0.55) < 1e-9
    assert cfg.paranke_masked_gn is True
    assert cfg.paranke_widths == (40, 80, 160, 320, 448)


def test_koine_canonical_264key_wiseft_soup_no_all_modules_overwrite(tmp_path: Path) -> None:
    """Regression test: souping 508-key rectina_m4 with 264-key FT export MUST strip `.all_modules.` aliases."""
    m0 = Local3DStem2DUNet(input_depth=17, stem_channels=16, in_ch=1)
    m1 = Local3DStem2DUNet(input_depth=17, stem_channels=16, in_ch=1)
    with torch.no_grad():
        for p0, p1 in zip(m0.parameters(), m1.parameters()):
            p1.copy_(p0 + 0.25)

    sd0 = {k: v.detach().cpu().contiguous() for k, v in m0.state_dict().items()}
    sd1_clean = {
        k: v.detach().cpu().contiguous()
        for k, v in m1.state_dict().items()
        if ".all_modules." not in k and not k.endswith(".num_batches_tracked")
    }
    # Canonical soup: strictly interpolate canonical (non-all_modules) keys!
    alpha = 0.5
    soup_sd = {}
    for k, v1 in sd1_clean.items():
        v0 = sd0[k]
        if v0.is_floating_point():
            soup_sd[k] = ((1.0 - alpha) * v0.float() + alpha * v1.float()).to(v0.dtype)
        else:
            soup_sd[k] = v0.clone()

    p_soup = tmp_path / "rectina_canonical_w50.pt"
    torch.save({"state_dict": soup_sd}, str(p_soup))
    loaded, _ = load_koine_planar(p_soup, device="cpu", input_depth=17, in_ch=1, strict=True)
    for (n0, p0), (_, pl) in zip(m0.named_parameters(), loaded.named_parameters()):
        diff = float((pl - (p0 + 0.125)).abs().max().item())
        assert diff < 1e-5, f"Param {n0} failed canonical soup interpolation (max_diff={diff})!"


def test_w50_gate_roster_builder_all_arms() -> None:
    import json
    import pytest

    if not (REPO_ROOT / "scripts/eval_w50_reader_scaling_gate.py").is_file():
        pytest.skip("optional temporary Track-2 gate script absent")
    import eval_w50_reader_scaling_gate as w50_gate

    base_roster = json.loads((REPO_ROOT / "config/v12_champ_roster.json").read_text(encoding="utf-8"))
    all_arms = [
        "S0_F1_base",
        "S1_F1_mgn_cmp",
        "S2_C2_w35_mgn_cmp",
        "S3_w50a_pslim_d10",
        "S4_w50a_pslim_d05",
        "S5_w50a_soup50_d10",
        "S5b_w50a_c2_d10",
        "S6_w50c_rec_best",
        "S7_w50c_rec_w50",
        "S8_w50c_rec_w35",
        "S9_C2_w50a_w50c",
        "P1_pmed_s1_d10",
        "P2_pmed_s1_d05",
        "P1f_pmed_s1_fin_d10",
        "P3_pmed_s2_d10",
        "P3b_pmed_s2_d05",
        "P3f_pmed_s2_fin_d10",
        "P3fb_pmed_s2_fin_d05",
        "P4_pmed_s2_soup50_d10",
        "P4b_pmed_s2_soup50_d05",
        "P5_C2_pmed_best",
        "P6_m7w40_w50a_fin_d05",
        "P6b_m7w40_w50a_fin_d10",
        "P6_noaux",
        "P7_m7w40_pmed_best",
        "P7_m7w40_pmed_best_d05",
        "P7_m7w40_pmed_best_d10",
        "P7f_m7w40_pmed_fin_d05",
        "P7f_m7w40_pmed_fin_d10",
        "P7f_m7w40_pmed_fin_noaux_d05",
        "P7f_m7w40_pmed_fin_noaux_d10",
    ]
    for arm in all_arms:
        r = w50_gate.build_w50_roster_dict(
            base_roster,
            arm,
            m7_w35="/fake/m7_w40.safetensors",
            pslim_ckpt="/fake/w50a_best.safetensors",
            pslim_fin_ckpt="/fake/w50a_fin.safetensors",
            pslim_soup_ckpt="/fake/w50a_soup50.safetensors",
            pslim_finsoup_ckpt="/fake/w50a_finsoup50.safetensors",
            rectina_best_ckpt="/fake/w50c_best.safetensors",
            rectina_w50_ckpt="/fake/w50c_w50.safetensors",
            rectina_w35_ckpt="/fake/w50c_w35.safetensors",
            pmed_s1_ckpt="/fake/w50b_s1.safetensors",
            pmed_s1_fin_ckpt="/fake/w50b_s1_fin.safetensors",
            pmed_s2_ckpt="/fake/w50b_s2.safetensors",
            pmed_s2_fin_ckpt="/fake/w50b_s2_fin.safetensors",
            pmed_soup50_ckpt="/fake/w50b_soup50.safetensors",
            combo_pslim_ckpt="/fake/w50a_best.safetensors",
            combo_rectina_ckpt="/fake/w50c_w50.safetensors",
            combo_pmed_ckpt="/fake/w50b_s2.safetensors",
        )
        assert r["name"] == arm
        assert r["compile_models"] is True
        assert r["masked_group_norm"] is (arm != "S0_F1_base")
        if "noaux" in arm:
            assert r.get("use_aux_pass") is False
        wsum = sum(float(b["weight"]) for b in r["backbones"])
        assert abs(wsum - 1.0) < 1e-4, f"{arm}: weights sum={wsum}"
        assert len(r["backbones"]) == 5
        if arm in (
            "S2_C2_w35_mgn_cmp",
            "S5b_w50a_c2_d10",
            "S9_C2_w50a_w50c",
            "P5_C2_pmed_best",
            "P6_m7w40_w50a_fin_d05",
            "P6b_m7w40_w50a_fin_d10",
            "P6_noaux",
            "P7_m7w40_pmed_best",
            "P7_m7w40_pmed_best_d05",
            "P7_m7w40_pmed_best_d10",
            "P7f_m7w40_pmed_fin_d05",
            "P7f_m7w40_pmed_fin_d10",
            "P7f_m7w40_pmed_fin_noaux_d05",
            "P7f_m7w40_pmed_fin_noaux_d10",
        ):
            assert r["m7_ckpt"] == "/fake/m7_w40.safetensors"


def test_compute_u8_recall_curve_exact() -> None:
    import numpy as np
    import pytest

    if not (REPO_ROOT / "scripts/eval_w50_reader_scaling_gate.py").is_file():
        pytest.skip("optional temporary Track-2 gate script absent")
    import eval_w50_reader_scaling_gate as w50_gate

    y = np.array([True, True, True, True, False, False, False, False])
    s = np.array([0.05, 0.12, 0.20, 0.40, 0.01, 0.05, 0.10, 0.15], dtype=np.float32)
    rc = w50_gate.compute_u8_recall_curve(y, s)
    # 30/255 = 0.11765 -> 3/4 positives >= 0.11765, 1/4 negatives >= 0.11765
    assert abs(rc["recall_at_u8_thr"]["30"] - 0.75) < 1e-5
    assert abs(rc["bg_fpr_at_u8_thr"]["30"] - 0.25) < 1e-5
    assert "5" in rc["recall_at_u8_thr"] and "80" in rc["recall_at_u8_thr"]
    assert "recall_at_bg_fpr1pct" in rc


def test_w50_disclosure_audit_guard(tmp_path: Path) -> None:
    import csv
    import pytest

    p_aud = REPO_ROOT / "scripts/build_w50_soups_and_audit.py"
    if not p_aud.is_file():
        pytest.skip("optional temporary Track-2 audit helper absent")
    # Import only audit helper without requiring safetensors on Mac CPU
    src = p_aud.read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(
        "import csv\nfrom pathlib import Path\nfrom typing import Any\n"
        + src[src.index("FORBIDDEN_SCROLLS"):src.index("def sha256_file")]
        + src[src.index("def audit_disclosure_csv"):src.index("def main")],
        ns,
    )
    audit_fn = ns["audit_disclosure_csv"]

    good = tmp_path / "good.csv"
    with good.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scroll", "shard_id", "margin_below_reserved_level0"])
        w.writeheader()
        w.writerow({"scroll": "PHerc1447", "shard_id": "w33_1447_w060_001", "margin_below_reserved_level0": "1644"})
    rep_good = audit_fn(good, min_margin_z=256)
    assert rep_good["passed"] is True and rep_good["n_violations"] == 0

    bad = tmp_path / "bad.csv"
    with bad.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scroll", "shard_id", "margin_below_reserved_level0"])
        w.writeheader()
        w.writerow({"scroll": "PHerc1447", "shard_id": "w33_1447_w058_001", "margin_below_reserved_level0": "100"})
    rep_bad = audit_fn(bad, min_margin_z=256)
    assert rep_bad["passed"] is False and rep_bad["n_violations"] >= 2


def test_status_select_metric_fields_separates_1447_from_fallback() -> None:
    f_fb = trainer._status_select_metric_fields(
        0.9715,
        {"select_metric_source": "fallback_all_scrolls_no_1447"},
        {},
    )
    assert f_fb["best_unseen_1447_auc"] is None
    assert abs(float(f_fb["best_select_metric"]) - 0.9715) < 1e-9
    assert f_fb["select_metric_source"] == "fallback_all_scrolls_no_1447"

    f_1447 = trainer._status_select_metric_fields(
        0.8211,
        {"select_metric_source": "PHerc1447_shift_mean"},
        {},
    )
    assert abs(float(f_1447["best_unseen_1447_auc"]) - 0.8211) < 1e-9
    assert abs(float(f_1447["best_select_metric"]) - 0.8211) < 1e-9
    assert f_1447["select_metric_source"] == "PHerc1447_shift_mean"


