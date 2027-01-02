"""Unit tests for the Jan 10 Open-Release Packaging Kit:
  - scripts/download_weights.py
  - scripts/build_release_provenance.py
  - scripts/audit_submission_compliance.py
  - scripts/export_public_release_tree.py
  - config/v7_trained_weights_provenance.json
  - docs/release/{HF_DATASET_CARD_v4_master_legal.md,HF_MODEL_CARD_v9.md}
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import audit_submission_compliance as asc
import build_release_provenance as brp
import download_weights as dw
import export_public_release_tree as epr


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_download_weights_dry_run_file_download_and_fail_closed(tmp_path: Path) -> None:
    # 1. Real manifest --dry-run with --group v7_required & --group v8_required succeeds with zero network I/O
    rep_dry = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        dest_dir=tmp_path / "w_dry",
        group="v7_required",
        dry_run=True,
    )
    assert rep_dry["dry_run"] is True
    assert [f["key"] for f in rep_dry["files"]] == list(dw.WEIGHT_GROUPS["v7_required"])
    assert all(f["status"] == "would_download" for f in rep_dry["files"])

    rep_v8 = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        dest_dir=tmp_path / "w_dry_v8",
        group="v8_required",
        dry_run=True,
    )
    assert [f["key"] for f in rep_v8["files"]] == [
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m6",
    ]
    assert "hecate_9.6um" not in {f["key"] for f in rep_v8["files"]}
    assert "nestor_d" not in {f["key"] for f in rep_v8["files"]}

    # Exact 9-file v8_required WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v8_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v8_full",
        group="v8_required",
        dry_run=True,
    )
    v8_full_keys = [f["key"] for f in rep_v8_full["files"]]
    assert v8_full_keys == [
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m6",
        "autofocus3d_v2",
        "ka_v4_master",
        "v7_nestor_d_w30",
        "nestor_d1_w50",
        "v7_swin3d_w35",
    ]
    assert len(v8_full_keys) == 9
    for unused_k in ("nestor_d", "swin3d_v3p1_long", "nestor_d_v4_master"):
        assert unused_k not in v8_full_keys

    # Exact 9-file v9_required WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v9_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v9_full",
        group="v9_required",
        dry_run=True,
    )
    v9_full_keys = [f["key"] for f in rep_v9_full["files"]]
    assert v9_full_keys == [
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "nestor_d1_w50",
        "ka_v4_w35",
        "nestor_d_v2_w65",
        "nestor_a_v2",
        "swin3d_v3p1_long",
    ]
    assert len(v9_full_keys) == 9
    for f_rec in rep_v9_full["files"]:
        spec = dw.V9_REQUIRED_WEIGHT_SPECS[f_rec["key"]]
        assert f_rec["filename"] == spec["filename"]
        assert f_rec["sha256"] == spec["sha256"]

    # Exact 8-file v10_required WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v10_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v10_full",
        group="v10_required",
        dry_run=True,
    )
    v10_full_keys = [f["key"] for f in rep_v10_full["files"]]
    assert v10_full_keys == [
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "w18m_kd_dual_d1",
        "nestor_d1_w50",
        "ka_v4_w35",
        "w18i_raw200_swin",
    ]
    assert len(v10_full_keys) == 8
    for f_rec in rep_v10_full["files"]:
        spec = dw.V10_REQUIRED_WEIGHT_SPECS[f_rec["key"]]
        assert f_rec["filename"] == spec["filename"]
        assert f_rec["sha256"] == spec["sha256"]

    # Exact 9-file v11_required WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v11_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v11_full",
        group="v11_required",
        dry_run=True,
    )
    v11_full_keys = [f["key"] for f in rep_v11_full["files"]]
    assert v11_full_keys == [
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "w25b_d1_2ch_v10data_wiseft50_v10",
        "w25b_d1_1ch_v10data_wiseft50_d1w50",
        "ka_v4_w35",
        "w25b_swin_v10data_wiseft50_v10",
    ]
    assert len(v11_full_keys) == 9
    for f_rec in rep_v11_full["files"]:
        spec = dw.V11_REQUIRED_WEIGHT_SPECS[f_rec["key"]]
        assert f_rec["filename"] == spec["filename"]
        assert f_rec["sha256"] == spec["sha256"]

    # Exact 9-file v12_required WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v12_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v12_full",
        group="v12_required",
        dry_run=True,
    )
    v12_full_keys = [f["key"] for f in rep_v12_full["files"]]
    assert v12_full_keys == [
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "d1_2ch_r2_s50",
        "d1_1ch_w33h50_w38gbest50",
        "w36c_koine_1ch_mapped_s35",
        "swin_r2_s50",
    ]
    assert len(v12_full_keys) == 9
    for f_rec in rep_v12_full["files"]:
        spec = dw.V12_REQUIRED_WEIGHT_SPECS[f_rec["key"]]
        assert f_rec["filename"] == spec["filename"]
        assert f_rec["sha256"] == spec["sha256"]

    # Exact 9-file v13_required (new default group!) WITH --extra-manifest config/v7_trained_weights_provenance.json
    rep_v13_full = dw.download_weights(
        manifest_path=REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
        dest_dir=tmp_path / "w_dry_v13_full",
        dry_run=True,
    )
    v13_full_keys = [f["key"] for f in rep_v13_full["files"]]
    assert v13_full_keys == [
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
        "m7_v2b_w40",
        "autofocus3d_v2",
        "w51b_d1_2ch_s50",
        "w51b_d1_1ch_s50",
        "w36c_koine_1ch_mapped_s35",
        "w50a_pslim_fin",
    ]
    assert len(v13_full_keys) == 9
    for f_rec in rep_v13_full["files"]:
        spec = dw.V13_REQUIRED_WEIGHT_SPECS[f_rec["key"]]
        assert f_rec["filename"] == spec["filename"]
        assert f_rec["sha256"] == spec["sha256"]
    base_prov = json.loads((REPO_ROOT / "config" / "weights_provenance.json").read_text(encoding="utf-8"))
    assert len(base_prov["weights"]) == 20 and "hecate_9.6um" not in base_prov["weights"]

    # 2. Local file:// download + SHA-256 verification + cached skip + --extra-manifest merge
    src_dir = tmp_path / "mock_http"
    src_dir.mkdir()
    blob_a = b"mock-weight-payload-alpha-v7"
    blob_b = b"mock-weight-payload-beta-extra"
    fa = src_dir / "a.safetensors"
    fb = src_dir / "b.safetensors"
    fa.write_bytes(blob_a)
    fb.write_bytes(blob_b)
    sha_a, sha_b = _sha256_bytes(blob_a), _sha256_bytes(blob_b)

    base_m = tmp_path / "base.json"
    base_m.write_text(
        json.dumps(
            {
                "reserved_third_zero_overlap_verified": True,
                "weights": {
                    "surface_m7_nnunet_official": {
                        "filename": "a.safetensors",
                        "sha256": sha_a,
                        "upstream_url": fa.as_uri(),
                        "license": "Apache-2.0",
                        "grand_prize_reserved_overlap": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    extra_m = tmp_path / "extra.json"
    extra_m.write_text(
        json.dumps(
            {
                "reserved_third_zero_overlap_verified": True,
                "weights": {
                    "ka_v4_master": {
                        "filename": "b.safetensors",
                        "sha256": sha_b,
                        "upstream_url": fb.as_uri(),
                        "license": "CC-BY-NC-4.0",
                        "grand_prize_reserved_overlap": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    dest = tmp_path / "weights_out"
    rep1 = dw.download_weights(
        manifest_path=base_m,
        extra_manifests=[extra_m],
        dest_dir=dest,
        download_all=True,
    )
    assert rep1["count"] == 2
    assert {f["status"] for f in rep1["files"]} == {"downloaded_verified"}
    assert (dest / "a.safetensors").read_bytes() == blob_a
    assert (dest / "b.safetensors").read_bytes() == blob_b

    # Cached re-run + verify-only must pass without touching remote
    rep2 = dw.download_weights(
        manifest_path=base_m,
        extra_manifests=[extra_m],
        dest_dir=dest,
        download_all=True,
        verify_only=True,
    )
    assert {f["status"] for f in rep2["files"]} == {"verified_cached"}

    # 3. Corrupted payload must fail closed on SHA-256 mismatch and leave no corrupted file
    bad_m = tmp_path / "bad_sha.json"
    bad_m.write_text(
        json.dumps(
            {
                "reserved_third_zero_overlap_verified": True,
                "weights": {
                    "bad_w": {
                        "filename": "corrupt.safetensors",
                        "sha256": "0" * 64,
                        "upstream_url": fa.as_uri(),
                        "license": "MIT",
                        "grand_prize_reserved_overlap": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(dw.WeightVerificationError, match="SHA-256 mismatch"):
        dw.download_weights(manifest_path=bad_m, dest_dir=tmp_path / "bad_dest", download_all=True)
    assert not (tmp_path / "bad_dest" / "corrupt.safetensors").exists()

    # 4. Forbidden SHA-256 (url:null native.safetensors) must fail closed on manifest load
    forb_sha = next(iter(dw.FORBIDDEN_SHA256S.keys()))
    forb_m = tmp_path / "forb.json"
    forb_m.write_text(
        json.dumps(
            {
                "reserved_third_zero_overlap_verified": True,
                "weights": {
                    "sneaky_renamed": {
                        "filename": "clean_looking.safetensors",
                        "sha256": forb_sha,
                        "upstream_url": fa.as_uri(),
                        "license": "MIT",
                        "grand_prize_reserved_overlap": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(dw.WeightVerificationError, match="forbidden SHA-256"):
        dw.load_provenance_entries(forb_m)


def test_build_release_provenance_and_forbidden_guards(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    ckpt_p = runs_root / "ka_v4_master_4g" / "best_nestor.safetensors"
    ckpt_p.parent.mkdir(parents=True)
    payload = b"synthetic-ka-v4-weights-bytes"
    ckpt_p.write_bytes(payload)

    disc_p = tmp_path / "disclosure.json"
    disc_p.write_text(
        json.dumps(
            {
                "schema": "vesuvius3d.v4_master_legal.disclosure_summary.v1",
                "PASSED": True,
                "master_csv": "/" + "mnt/" + "volumes/fake/training_disclosure_v4_master.csv",
                "total_shards": 14749,
                "total_eligible_gp_lower23_shards": 830,
                "total_non_eligible_shards": 13919,
                "reserved_violations": 0,
                "held_out_and_lockbox_leaks": 0,
            }
        ),
        encoding="utf-8",
    )

    out_p = tmp_path / "v7_prov.json"
    parent_p = runs_root / "ka_v3p1_gentle_2g" / "best_nestor.safetensors"
    parent_p.parent.mkdir(parents=True)
    parent_payload = b"synthetic-ka-v3p1-parent-bytes"
    parent_p.write_bytes(parent_payload)
    man = brp.build_release_provenance(
        runs_root=runs_root,
        base_provenance_path=REPO_ROOT / "config" / "weights_provenance.json",
        disclosure_summary_path=disc_p,
        out_path=out_p,
        specs=[brp.DEFAULT_V7_CHECKPOINT_SPECS[0]],
        parent_specs=[brp.DEFAULT_INTERMEDIATE_PARENT_SPECS[0]],
    )
    assert man["reserved_third_zero_overlap_verified"] is True
    assert man["training_disclosure"]["total_shards"] == 14749
    # Must NOT leak hardcoded cluster paths into generated JSON
    raw_txt = out_p.read_text(encoding="utf-8")
    assert ("/" + "mnt/" + "volumes/") not in raw_txt and ("/" + "lpai/") not in raw_txt
    assert man["weights"]["ka_v4_master"]["sha256"] == _sha256_bytes(payload)
    assert man["intermediate_training_parents"]["ka_v3p1_gentle"]["sha256"] == _sha256_bytes(parent_payload)
    # Must pass audit_weights_provenance cleanly (both weights & intermediate_training_parents)!
    audit = asc.audit_weights_provenance(out_p)
    assert audit["weights_checked"] == 1 and audit["intermediate_parents_checked"] == 1 and audit["issues"] == []

    # Fail-closed when disclosure summary did not pass
    bad_disc = tmp_path / "bad_disc.json"
    bad_disc.write_text(json.dumps({"PASSED": False, "reserved_violations": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass compliance"):
        brp.build_release_provenance(
            runs_root=runs_root,
            base_provenance_path=REPO_ROOT / "config" / "weights_provenance.json",
            disclosure_summary_path=bad_disc,
            out_path=tmp_path / "never.json",
            specs=[brp.DEFAULT_V7_CHECKPOINT_SPECS[0]],
            parent_specs=[],
        )

    # Real committed config/v7_trained_weights_provenance.json & release cards check
    real_v7 = REPO_ROOT / "config" / "v7_trained_weights_provenance.json"
    assert real_v7.is_file()
    real_audit = asc.audit_weights_provenance(real_v7, strict_release=True, allow_pending_urls=False)
    assert real_audit["weights_checked"] == 24
    assert real_audit["intermediate_parents_checked"] == 31
    assert real_audit["kd_teachers_checked"] == 4
    assert real_audit["issues"] == []
    # Without --allow-pending-urls, --strict-release MUST still fail closed on PENDING_HF_RELEASE URLs!
    pending_copy = tmp_path / "pending_v7_prov.json"
    pending_obj = json.loads(real_v7.read_text(encoding="utf-8"))
    first_w_key = next(iter(pending_obj["weights"]))
    pending_obj["weights"][first_w_key]["upstream_url"] = "https://huggingface.co/PENDING_HF_RELEASE/repo/resolve/main/w.safetensors"
    pending_copy.write_text(json.dumps(pending_obj), encoding="utf-8")
    strict_fail = asc.audit_weights_provenance(pending_copy, strict_release=True, allow_pending_urls=False)
    assert len(strict_fail["issues"]) >= 1
    assert any("pending_hf_release" in msg.lower() for msg in strict_fail["issues"])
    txt = real_v7.read_text(encoding="utf-8")
    assert ("/" + "mnt/" + "volumes/") not in txt and ("/" + "lpai/") not in txt and ("/" + "Users/") not in txt
    real_v7_data = json.loads(txt)
    assert real_v7_data["m7_vctomo_597_disclosure"]["total_cubes"] == 597
    assert real_v7_data["m7_vctomo_597_disclosure"]["reserved_violations"] == 0
    assert real_v7_data["w18_disclosure"]["total_shards"] == 912
    assert real_v7_data["w18_disclosure"]["dreamskid_vctomo_subpix_shards"] == 639
    assert real_v7_data["w18_disclosure"]["dreamskid_vctomo_subpix_archive"] == "w18_dreamskid_vctomo_subpix_v2_prize3d.tar"
    assert real_v7_data["w18_disclosure"]["reserved_violations"] == 0
    assert real_v7_data["upstream_kalamos_s_a_gp_sheets_disclosure"]["total_sheets"] == 59
    assert real_v7_data["v13_peeled_disclosure"]["unified_rows"] == 30563
    assert real_v7_data["v13_peeled_disclosure"]["peeled_shards"] == 3472
    assert real_v7_data["v13_peeled_disclosure"]["reserved_violations"] == 0
    assert real_v7_data["hf_v13_model_release"]["revision"] == "bd61f58abd5872c4a01f1c07618f62a1c383bc45"
    assert real_v7_data["hf_v13_dataset_release"]["revision"] == "3ca156b079efdd490bcea9d2b83a52edc3406dc4"
    assert real_v7_data["upstream_kalamos_s_a_gp_sheets_disclosure"]["reserved_violations"] == 0
    assert real_v7_data["v12_stage2_disclosure"]["total_shards"] == 1755
    assert real_v7_data["v12_stage2_disclosure"]["unified_rows"] == 23619
    assert real_v7_data["v12_stage2_disclosure"]["reserved_violations"] == 0
    assert real_v7_data["v12_stage2_disclosure"]["pherc0358_training_rows_in_v12_runs"] == 0
    assert real_v7_data["v12_stage2_disclosure"]["pherc1447_w058_training_rows"] == 0
    assert real_v7_data["v12_stage2_disclosure"]["lockbox_training_rows"] == 0

    ds_card = REPO_ROOT / "docs" / "release" / "HF_DATASET_CARD_v4_master_legal.md"
    ds_card_v10 = REPO_ROOT / "docs" / "release" / "HF_DATASET_CARD_v10_master_legal.md"
    ds_card_v12 = REPO_ROOT / "docs" / "release" / "HF_DATASET_CARD_v12_stage2.md"
    ds_card_v13 = REPO_ROOT / "docs" / "release" / "HF_DATASET_CARD_v13_peeled.md"
    md_card = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v9.md"
    md_card_v10 = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v10.md"
    md_card_v11 = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v11.md"
    md_card_v12 = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v12.md"
    md_card_v13 = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v13.md"
    writeup = REPO_ROOT / "docs" / "release" / "SUBMISSION_WRITEUP_DRAFT.md"
    checklist = REPO_ROOT / "docs" / "submission_checklist_20270110.md"
    readme = REPO_ROOT / "README.md"
    data_lic = REPO_ROOT / "DATA_AND_WEIGHTS_LICENSE.md"
    pyproject = REPO_ROOT / "pyproject.toml"
    req_infer = REPO_ROOT / "requirements-infer.txt"
    assert (
        ds_card_v10.is_file()
        and ds_card_v12.is_file()
        and ds_card_v13.is_file()
        and md_card_v10.is_file()
        and md_card_v11.is_file()
        and md_card_v12.is_file()
        and md_card_v13.is_file()
        and checklist.is_file()
    )
    assert not (REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v7.md").exists()
    assert not (REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v8.md").exists()
    # Archival v9/v4 cards are stripped in exported public trees; check only when present in dev repo
    if ds_card.is_file():
        assert "14,749" in ds_card.read_text(encoding="utf-8")
    if md_card.is_file():
        md_txt = md_card.read_text(encoding="utf-8")
        assert "Peel-First `v9.0`" in md_txt and "0.8509" in md_txt and "--group v9_required" in md_txt
    md10_txt = md_card_v10.read_text(encoding="utf-8")
    md11_txt = md_card_v11.read_text(encoding="utf-8")
    md12_txt = md_card_v12.read_text(encoding="utf-8")
    md13_txt = md_card_v13.read_text(encoding="utf-8")
    ds10_txt = ds_card_v10.read_text(encoding="utf-8")
    ds12_txt = ds_card_v12.read_text(encoding="utf-8")
    ds13_txt = ds_card_v13.read_text(encoding="utf-8")
    wu_txt = writeup.read_text(encoding="utf-8")
    chk_txt = checklist.read_text(encoding="utf-8")
    rm_txt = readme.read_text(encoding="utf-8")
    dl_txt = data_lic.read_text(encoding="utf-8")
    pp_txt = pyproject.read_text(encoding="utf-8")
    ri_txt = req_infer.read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12"' in pp_txt and '"zarr>=3.0"' in pp_txt
    assert "zarr>=3.0" in ri_txt and "vc-delta3d>=0.1.0" in ri_txt
    assert "v4_master_legal" in dl_txt and "14,749" in dl_txt and "597" in dl_txt
    assert "ROSSAAT/herculaneum-traced-sheets@f6c3647" in dl_txt
    assert "ille255/vesuvius-swin3d-ink-9um" in dl_txt and "vincentl065/herculaneum-ink-labels@f27362f" in dl_txt
    assert "Dreamskid/herculabels" in dl_txt and "CC BY-NC 4.0" in dl_txt and "CC BY 4.0" not in dl_txt
    assert "paranke/vesuvius-studio-multiscroll-cpt-20261023@850062aad84a" in dl_txt
    assert "studio_multiscroll_cpt_ema" in dl_txt and "studio_softloss_ema" in dl_txt
    assert "upstream_kalamos_s_a_gp_sheets_59.csv" in dl_txt and "training_disclosure_v10_unified.csv" in dl_txt
    assert "## Per-Artifact License & Upstream Terms" in dl_txt
    assert "Upstream license terms continue to govern" in dl_txt
    # Locked v10_champ model card, dataset card, write-up, checklist & README checks (100% prize_3d==True clean w18w retrain)
    assert "Peel-First `v10.0`" in md10_txt and "0.81263" in md10_txt and "0.8609" in md10_txt and "0.8624" in md10_txt
    assert "0.8648" in md10_txt and "3.956 s/c" in md10_txt and "steep_fold p99=0.1490" in md10_txt and "checkpoint selection" in md10_txt
    assert "VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs" in md10_txt
    assert "--preset v10_champ" in md10_txt and "--group v10_required" in md10_txt and "p2_shares_log60" in md10_txt
    assert "--preferred-slab-offsets=-2,-1,0,1,2" in md10_txt
    assert "upstream_kalamos_s_a_gp_sheets_59.csv" in md10_txt and "studio_multiscroll_cpt_ema" in md10_txt
    assert "studio_softloss_ema" in md10_txt and "Dreamskid/herculabels" in md10_txt and "0.7748" in md10_txt and "0.9096" in md10_txt
    assert "66.85" in ds10_txt and "66,850,170,880" in ds10_txt and "21,773" in ds10_txt and "m7_multisheet_vctomo_v1.tar" in ds10_txt
    assert "9b29454b71781742ff144f9749705fd5da461f0d6029fc011838202aed612a29" in ds10_txt
    assert "9a9b9a437ecf042291405c51f13f81f9d0c12fa0533380a30b57bc3826e99107" in ds10_txt
    assert "3267d5f89fadbccda6bb20ceec8d721e5f92bc72479a814b890057494b36e04d" in ds10_txt
    assert "w18_dreamskid_vctomo_subpix_v2_prize3d.tar" in ds10_txt
    assert "upstream_kalamos_s_a_gp_sheets_59.csv" in ds10_txt and "Dreamskid/herculabels" in ds10_txt
    assert "--preferred-slab-offsets=-2,-1,0,1,2" in wu_txt and "u8_gamma=1.0" in wu_txt and "21,773" in wu_txt and "66.85 GB" in wu_txt
    assert "VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs" in wu_txt
    assert "chiral_nopf_b27_log60" in wu_txt and "p2_shares_log60" in wu_txt and "0.81263" in wu_txt and "0.8609" in wu_txt and "0.7748" in wu_txt and "0.9096" in wu_txt
    assert "--pf-rival-margin 0.65" in wu_txt and "--rival-beta 1.5" not in wu_txt and "46.7 mm" in wu_txt
    assert "0.8648" in wu_txt and "3.956 s/c" in wu_txt and "steep_fold p99=0.1490" in wu_txt and "checkpoint selection" in wu_txt
    assert "upstream_kalamos_s_a_gp_sheets_59.csv" in wu_txt and "studio_multiscroll_cpt_ema" in wu_txt and "studio_softloss_ema" in wu_txt
    assert "-64" in wu_txt and "3.12" in wu_txt and "zarr>=3.0" in wu_txt and "Dreamskid/herculabels" in wu_txt
    assert "upstream_kalamos_s_a_gp_sheets_59.csv" in chk_txt and "studio_multiscroll_cpt_ema" in chk_txt and "66.85 GB" in chk_txt
    assert "--preferred-slab-offsets=-2,-1,0,1,2" in chk_txt
    assert "dinovol_backbone.py" in rm_txt and "v11_champ" in rm_txt and "v10_champ" in rm_txt
    assert "HF_MODEL_CARD_v11.md" in rm_txt and "HF_MODEL_CARD_v10.md" in rm_txt
    assert "--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4" in rm_txt
    assert "Monthly Cash Engine" not in rm_txt
    assert "HF_DATASET_CARD_v10_master_legal.md" in rm_txt and "upstream_kalamos_s_a_gp_sheets_59.csv" in rm_txt
    assert "--group v11_required" in rm_txt and "--group v10_required" in rm_txt and "--weights-dir weights/" in rm_txt and "3.12" in rm_txt and "zarr>=3.0" in rm_txt
    assert "Peel-First `v11.0`" in md11_txt and "--preset v11_champ" in md11_txt and "--group v11_required" in md11_txt
    assert "0.9284" in md11_txt and "0.9619" in md11_txt and "0.81846" in md11_txt and "4.757 s/c" in md11_txt
    assert "--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4" in md11_txt and "1.0118" in md11_txt
    assert "paranke_thin15_w96" in md11_txt and "expanded9_model" in md11_txt and "rectina_m4" in md11_txt
    assert "Peel-First `v12.0`" in md12_txt and "--preset v12_champ" in md12_txt and "--group v12_required" in md12_txt
    assert "0.8010" in md12_txt and "0.8751" in md12_txt and "5.854 s/c" in md12_txt and "23,619" in md12_txt
    assert "0.8224" in md12_txt and "0.8141" in md12_txt and "0.8322" in md12_txt and "10.15%" in md12_txt
    assert "bab941bb548cad518b3509626f87c32e8bca7dd4" in md12_txt
    assert "0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c" in md12_txt
    for w_key, w_spec in dw.V12_REQUIRED_WEIGHT_SPECS.items():
        assert w_spec["sha256"] in md12_txt, f"HF_MODEL_CARD_v12.md missing exact SHA-256 for {w_key}"
    assert "23,619" in ds12_txt and "3.69 GB" in ds12_txt and "1,755" in ds12_txt
    assert "610" in ds12_txt and "849" in ds12_txt and "forrest_pherc1447_unwrap" in ds12_txt
    assert "v12_champ" in rm_txt and "--group v12_required" in rm_txt and "HF_MODEL_CARD_v12.md" in rm_txt
    assert "v12_champ" in wu_txt and "0.8010" in wu_txt and "0.8751" in wu_txt and "23,619" in wu_txt and "2,835" in wu_txt
    # Locked v13_champ model card, dataset card, README, writeup & checklist assertions
    assert "Peel-First `v13.0`" in md13_txt and "--preset v13_champ" in md13_txt and "--group v13_required" in md13_txt
    assert "0.8130" in md13_txt and "0.8241" in md13_txt and "0.5736" in md13_txt and "0.9689" in md13_txt
    assert "0.8808" in md13_txt and "4.660 s/c" in md13_txt and "5.663 s/c" in md13_txt and "42.6 µm" in md13_txt
    assert "0.1059" in md13_txt and "30,563" in md13_txt and "616,499" in md13_txt
    assert "--preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8" in md13_txt
    assert "bd61f58abd5872c4a01f1c07618f62a1c383bc45" in md13_txt
    assert "3ca156b079efdd490bcea9d2b83a52edc3406dc4" in md13_txt
    for w_key, w_spec in dw.V13_REQUIRED_WEIGHT_SPECS.items():
        assert w_spec["sha256"] in md13_txt, f"HF_MODEL_CARD_v13.md missing exact SHA-256 for {w_key}"
    assert "30,563" in ds13_txt and "3,472" in ds13_txt and "v13_peeled_ink_dual.tar" in ds13_txt
    assert "v13_champ" in rm_txt and "--group v13_required" in rm_txt and "HF_MODEL_CARD_v13.md" in rm_txt and "30,563" in rm_txt
    assert "v13_champ" in wu_txt and "0.8130" in wu_txt and "0.9689" in wu_txt and "30,563" in wu_txt
    assert "v13_champ" in chk_txt and "30,563" in chk_txt
    if md_card.is_file():
        assert "--preferred-slab-offsets -2,-1,0,1,2" not in md_card.read_text(encoding="utf-8")
    assert "soft_3fam" not in md10_txt
    for doc_txt in (md10_txt, md11_txt, md12_txt, md13_txt, ds10_txt, ds12_txt, ds13_txt, wu_txt, chk_txt, rm_txt):
        assert "--preferred-slab-offsets -2,-1,0,1,2" not in doc_txt
        assert "--preferred-slab-offsets -4,-3,-2,-1,0,1,2,3,4" not in doc_txt
        assert "--preferred-slab-offsets -8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8" not in doc_txt
        assert "1.40-1.46x" not in doc_txt and "1.40–1.46×" not in doc_txt
        assert "u8_gamma=0.45" not in doc_txt and "u8-gamma 0.45" not in doc_txt
        assert "hecate_9.6um" not in doc_txt and "scrollprize/hecate" not in doc_txt
        assert "chiral_cal" not in doc_txt
        assert "67,236,112,640" not in doc_txt and "67,236,106,240" not in doc_txt
        assert "w18_dreamskid_vctomo_subpix.tar" not in doc_txt
        assert "61744bb29ff6ae1e8cdd16f6cb9cc19f86578fddcfd3c57ddc1738020ff3f181" not in doc_txt
        assert "All 13 eligible Grand Prize scrolls, `PHerc1451`" not in doc_txt
        assert "All 13 eligible Grand Prize scrolls are strictly outside all upstream" not in doc_txt
        assert "[PENDING GATE-3 FINAL FREEZE]" not in doc_txt


def test_export_public_release_tree_strips_dev_and_private_files(tmp_path: Path) -> None:
    assert epr.is_excluded_relpath("AGENTS.md")
    assert epr.is_excluded_relpath("docs/compute_runbook.md")
    assert epr.is_excluded_relpath("docs/readability_census_v0.md")
    assert epr.is_excluded_relpath("docs/release/HF_MODEL_CARD_v9.md")
    assert epr.is_excluded_relpath("docs/release/HF_DATASET_CARD_v4_master_legal.md")
    assert epr.is_excluded_relpath("docs/sota_wave2_dissection.md")
    assert epr.is_excluded_relpath("docs/wave5_compliant_assets_census.md")
    assert epr.is_excluded_relpath("docs/reviews/copi_neon_assessment_v0.md")
    assert epr.is_excluded_relpath("docs/internal/monthly_progress_jan2027_plan.md")
    assert epr.is_excluded_relpath("docs/villa_ref/02_data_datasets.md")
    assert epr.is_excluded_relpath("docs/villa_ref/34_prizes.md")
    assert epr.is_excluded_relpath("configs/weights_manifest.json")
    assert epr.is_excluded_relpath("scripts/build_lpai_overlay.sh")
    assert epr.is_excluded_relpath("scripts/lpai_train_v5.py")
    assert epr.is_excluded_relpath("scripts/eval_lockbox_3scroll_lpai.py")
    assert epr.is_excluded_relpath("scripts/eval_external_wave2_lpai.py")
    assert epr.is_excluded_relpath("scripts/eval_stress_4scroll_lpai.py")
    assert epr.is_excluded_relpath("scripts/eval_w18_champ_integrator_lpai.py")
    assert epr.is_excluded_relpath("scripts/verify_infer_volume_512_lpai.py")
    assert epr.is_excluded_relpath("scripts/build_hf_shards_v1.py")
    assert epr.is_excluded_relpath("scripts/build_stress_nonreserved_suite.py")
    assert epr.is_excluded_relpath("scripts/analyze_v10_dev_error_anatomy.py")
    assert epr.is_excluded_relpath("scripts/diagnose_blackout_causes_lpai.py")
    assert epr.is_excluded_relpath("tests/test_diagnose_blackout_causes.py")
    assert not epr.is_excluded_relpath("tests/test_autofocus3d_v4.py")
    assert not epr.is_excluded_relpath("tests/test_paranke_resunet3d_dual.py")
    assert not epr.is_excluded_relpath("tests/test_v11_training_guards.py")
    tb_tok = "render_" + "tierb"
    cmac_tok = "c" + "mac"
    assert epr.is_excluded_relpath(f"scripts/fetch_v4_vctomo_0139_0814_{cmac_tok}.py")
    assert epr.is_excluded_relpath(f"scripts/stage_eval_crops_{cmac_tok}.py")
    assert epr.is_excluded_relpath("scripts/stage_lpai_pfs.py")
    assert epr.is_excluded_relpath("src/vesuvius3d/baselines/readers.py")
    assert epr.is_excluded_relpath(f"scripts/stage_private_panoramic_{cmac_tok}.py")
    assert epr.is_excluded_relpath("scripts/compare_private_papyrology_lpai.py")
    assert epr.is_excluded_relpath(f"scripts/{tb_tok}_6scroll_qa_lpai.py")
    assert epr.is_excluded_relpath(f"tests/test_{tb_tok}_6scroll_qa.py")
    assert epr.is_excluded_relpath("tests/test_blend_mode_parity.py")
    assert epr.is_excluded_relpath("tests/test_roster_builder.py")
    assert epr.is_excluded_relpath("scripts/diag_w16_wiseft_lineage_oracle_lpai.py")
    assert epr.is_excluded_relpath("scripts/eval_w17_integration_ablation_lpai.py")
    assert epr.is_excluded_relpath("scripts/bench_wave13_speed_lpai.py")
    assert epr.is_excluded_relpath(f"scripts/stage_ext_baselines_{cmac_tok}.sh")
    assert tb_tok in epr.FORBIDDEN_EXPORT_PATH_MARKERS
    assert epr.is_excluded_relpath("tests/test_colab_harvesters.py")
    assert epr.is_excluded_relpath("results/baseline_v0/0841_controls/metrics_pherc0841.json")
    assert epr.is_excluded_relpath("results/baseline_v0/0841_controls/metrics_pherc0846A.json")
    assert epr.is_excluded_relpath("results/baseline_v0/0841_controls/visuals/pherc0846A/slices_pherc0846A.png")
    assert epr.is_excluded_relpath("results/baseline_v0/0841_controls/visuals/pherc0841/foo_reader_v5_REF_ONLY_interp.png")
    assert not epr.is_excluded_relpath("scripts/infer_volume.py")
    assert not epr.is_excluded_relpath("scripts/download_weights.py")
    assert not epr.is_excluded_relpath("scripts/audit_submission_compliance.py")
    assert not epr.is_excluded_relpath("scripts/build_submission_disclosure.py")
    assert not epr.is_excluded_relpath("scripts/train_m7_vctomo_lpai.py")
    assert not epr.is_excluded_relpath("scripts/train_nestor_af_lpai.py")
    assert not epr.is_excluded_relpath("scripts/build_w18_dreamskid_vctomo_shards.py")
    assert not epr.is_excluded_relpath("config/weights_provenance.json")
    assert not epr.is_excluded_relpath("config/v10_champ_roster.json")
    assert not epr.is_excluded_relpath("config/v11_champ_roster.json")
    assert not epr.is_excluded_relpath("config/v12_champ_roster.json")
    assert not epr.is_excluded_relpath("config/v13_champ_roster.json")
    assert not epr.is_excluded_relpath("config/upstream_kalamos_s_a_gp_sheets_59.csv")
    assert not epr.is_excluded_relpath("docs/release/HF_MODEL_CARD_v10.md")
    assert not epr.is_excluded_relpath("docs/release/HF_MODEL_CARD_v11.md")
    assert not epr.is_excluded_relpath("docs/release/HF_MODEL_CARD_v12.md")
    assert not epr.is_excluded_relpath("docs/release/HF_MODEL_CARD_v13.md")
    assert not epr.is_excluded_relpath("docs/release/HF_DATASET_CARD_v10_master_legal.md")
    assert not epr.is_excluded_relpath("docs/release/HF_DATASET_CARD_v12_stage2.md")
    assert not epr.is_excluded_relpath("docs/release/HF_DATASET_CARD_v13_peeled.md")
    assert not epr.is_excluded_relpath("src/vesuvius3d/geometry/dinovol_backbone.py")

    export_dst = tmp_path / "public_release_tree"
    rep = epr.export_public_release_tree(
        repo_root=REPO_ROOT,
        dest_dir=export_dst,
        overwrite=True,
        run_compliance_audit=True,
        run_pytest=False,  # avoid recursive pytest invocation inside pytest!
    )
    assert rep["strict_release_audit_passed"] is True
    assert rep["script_import_smoke_passed"] is True
    assert rep["exported_tree_internal_path_hits"] == []
    assert rep["exported_py_files_checked"] >= 50
    assert rep["files_exported"] > 30
    if (REPO_ROOT / ".git").exists():
        assert rep["files_excluded"] >= 10
    assert (export_dst / "LICENSE").is_file()
    assert (export_dst / "scripts" / "infer_volume.py").is_file()
    assert (export_dst / "config" / "upstream_kalamos_s_a_gp_sheets_59.csv").is_file()
    assert (export_dst / "docs" / "release" / "HF_MODEL_CARD_v10.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_MODEL_CARD_v11.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_MODEL_CARD_v12.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_MODEL_CARD_v13.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_DATASET_CARD_v10_master_legal.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_DATASET_CARD_v12_stage2.md").is_file()
    assert (export_dst / "docs" / "release" / "HF_DATASET_CARD_v13_peeled.md").is_file()
    assert not (export_dst / "docs" / "release" / "HF_MODEL_CARD_v9.md").exists()
    assert not (export_dst / "docs" / "release" / "HF_DATASET_CARD_v4_master_legal.md").exists()
    assert (export_dst / "config" / "v10_champ_roster.json").is_file()
    assert (export_dst / "config" / "v11_champ_roster.json").is_file()
    assert (export_dst / "config" / "v12_champ_roster.json").is_file()
    assert (export_dst / "config" / "v13_champ_roster.json").is_file()
    assert not (export_dst / "AGENTS.md").exists()
    assert not (export_dst / "docs" / "compute_runbook.md").exists()
    assert not (export_dst / "docs" / "reviews").exists()
    assert not (export_dst / "docs" / "internal").exists()
    assert not (export_dst / "docs" / "villa_ref").exists()
    assert not (export_dst / "results").exists()
    assert not (export_dst / "configs" / "weights_manifest.json").exists()
    assert not (export_dst / "scripts" / "build_lpai_overlay.sh").exists()
    assert not (export_dst / "scripts" / "lpai_train_v5.py").exists()
    assert not (export_dst / "scripts" / "eval_lockbox_3scroll_lpai.py").exists()
    assert not (export_dst / "scripts" / "eval_external_wave2_lpai.py").exists()
    assert not (export_dst / "scripts" / "eval_stress_4scroll_lpai.py").exists()
    assert not (export_dst / "scripts" / "eval_w18_champ_integrator_lpai.py").exists()
    assert not (export_dst / "scripts" / "verify_infer_volume_512_lpai.py").exists()
    assert not (export_dst / "scripts" / "analyze_v10_dev_error_anatomy.py").exists()
    assert not (export_dst / "scripts" / "diagnose_blackout_causes_lpai.py").exists()
    assert not (export_dst / "tests" / "test_diagnose_blackout_causes.py").exists()
    assert (export_dst / "tests" / "test_autofocus3d_v4.py").is_file()
    assert (export_dst / "tests" / "test_paranke_resunet3d_dual.py").is_file()
    assert (export_dst / "tests" / "test_v11_training_guards.py").is_file()
    assert not (export_dst / "scripts" / "stage_lpai_pfs.py").exists()
    assert not (export_dst / "src" / "vesuvius3d" / "baselines" / "readers.py").exists()
    assert not (export_dst / "scripts" / f"stage_private_panoramic_{cmac_tok}.py").exists()
    assert not (export_dst / "scripts" / f"{tb_tok}_6scroll_qa_lpai.py").exists()
    assert not (export_dst / "tests" / f"test_{tb_tok}_6scroll_qa.py").exists()
    assert not (export_dst / "tests" / "test_blend_mode_parity.py").exists()
    assert not (export_dst / "tests" / "test_roster_builder.py").exists()
    assert not (export_dst / "scripts" / "diag_w16_wiseft_lineage_oracle_lpai.py").exists()
    assert not (export_dst / "scripts" / "eval_w17_integration_ablation_lpai.py").exists()
    assert not (export_dst / "scripts" / f"stage_ext_baselines_{cmac_tok}.sh").exists()
    assert not (export_dst / "tests" / "test_colab_harvesters.py").exists()
    # Clean baselines/__init__.py must import LiftCropPredictor without readers.py
    bl_init_txt = (export_dst / "src" / "vesuvius3d" / "baselines" / "__init__.py").read_text(encoding="utf-8")
    assert "readers" not in bl_init_txt and "LiftCropPredictor" in bl_init_txt

    # Live repo now pins immutable public HF commit URLs, so --release-ready MUST pass cleanly!
    rep_ready = epr.export_public_release_tree(
        repo_root=REPO_ROOT,
        dest_dir=tmp_path / "release_ready_ok",
        overwrite=True,
        run_compliance_audit=True,
        run_pytest=False,
        release_ready=True,
    )
    assert rep_ready["strict_release_audit_passed"] is True
    assert rep_ready["exported_tree_internal_path_hits"] == []


def test_audit_submission_compliance_portable_defaults(tmp_path: Path) -> None:
    import subprocess

    # 1. Shorthand `--strict-release` WITHOUT `--provenance` automatically audits BOTH
    # `config/weights_provenance.json` AND `config/v7_trained_weights_provenance.json`.
    # With all immutable HF URLs pinned (zero PENDING_HF_RELEASE), it MUST pass cleanly!
    proc_both_pass = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_both_pass.returncode == 0, f"stdout={proc_both_pass.stdout}\nstderr={proc_both_pass.stderr}"
    summary_both_pass = tmp_path / "outputs" / "compliance_audit" / "training_disclosure_summary.json"
    assert summary_both_pass.is_file()
    data_bp = json.loads(summary_both_pass.read_text(encoding="utf-8"))
    assert data_bp["PASSED"] is True
    assert len(data_bp["weights_provenance"]["manifests_audited"]) == 2
    assert data_bp["weights_provenance"]["weights_checked"] == 44
    assert data_bp["weights_provenance"]["intermediate_parents_checked"] == 31
    assert data_bp["weights_provenance"]["kd_teachers_checked"] == 4
    assert data_bp["release_repo"]["hard_issues"] == []

    # 2. Shorthand `--strict-release --allow-pending-urls` continues to audit BOTH manifests cleanly
    proc_both_allow = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--out-dir",
            str(tmp_path / "out_both_allow"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_both_allow.returncode == 0, f"stdout={proc_both_allow.stdout}\nstderr={proc_both_allow.stderr}"
    data_ba = json.loads((tmp_path / "out_both_allow" / "training_disclosure_summary.json").read_text(encoding="utf-8"))
    assert data_ba["PASSED"] is True
    assert len(data_ba["weights_provenance"]["manifests_audited"]) == 2
    assert data_ba["weights_provenance"]["weights_checked"] == 44
    assert data_ba["weights_provenance"]["intermediate_parents_checked"] == 31
    assert data_ba["weights_provenance"]["kd_teachers_checked"] == 4
    assert data_ba["release_repo"]["hard_issues"] == []

    # 3. Explicit `--provenance config/weights_provenance.json --strict-release` audits strictly that single manifest
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--provenance",
            str(REPO_ROOT / "config" / "weights_provenance.json"),
            "--out-dir",
            str(tmp_path / "out_base_only"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    summary_p = tmp_path / "out_base_only" / "training_disclosure_summary.json"
    assert summary_p.is_file()
    data = json.loads(summary_p.read_text(encoding="utf-8"))
    assert data["PASSED"] is True
    assert len(data["weights_provenance"]["manifests_audited"]) == 1
    assert data["weights_provenance"]["weights_checked"] == 20
    assert data["release_repo"]["hard_issues"] == []

    # 4. Live `config/v7_trained_weights_provenance.json` passes `--strict-release` cleanly,
    #    while a synthetic pending manifest MUST still fail closed by default and pass ONLY with `--allow-pending-urls`.
    v7_prov = REPO_ROOT / "config" / "v7_trained_weights_provenance.json"
    proc_live_v7 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--provenance",
            str(v7_prov),
            "--out-dir",
            str(tmp_path / "out_live_v7"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_live_v7.returncode == 0, f"stdout={proc_live_v7.stdout}\nstderr={proc_live_v7.stderr}"

    pending_v7 = tmp_path / "pending_v7_prov.json"
    pending_payload = json.loads(v7_prov.read_text(encoding="utf-8"))
    first_w_key = next(iter(pending_payload["weights"]))
    pending_payload["weights"][first_w_key]["upstream_url"] = "https://huggingface.co/PENDING_HF_RELEASE/repo/resolve/main/w.safetensors"
    pending_v7.write_text(json.dumps(pending_payload), encoding="utf-8")

    proc_fail = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--provenance",
            str(pending_v7),
            "--out-dir",
            str(tmp_path / "out_strict_fail"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1
    proc_allow = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--provenance",
            str(pending_v7),
            "--out-dir",
            str(tmp_path / "out_allow_pending"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_allow.returncode == 0, f"stdout={proc_allow.stdout}\nstderr={proc_allow.stderr}"

    # --require-disclosure MUST fail closed when zero disclosure CSVs or empty CSV are audited
    proc_req_empty = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--require-disclosure",
            "--out-dir",
            str(tmp_path / "out_req_empty"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_req_empty.returncode == 1
    req_empty_data = json.loads((tmp_path / "out_req_empty" / "training_disclosure_summary.json").read_text(encoding="utf-8"))
    assert req_empty_data["PASSED"] is False
    assert len(req_empty_data["disclosure_issues"]) == 1

    # Passing --pfs-shards-root to an empty directory MUST also fail closed (zero silent passes!)
    empty_shards = tmp_path / "empty_shards"
    empty_shards.mkdir()
    proc_empty_dir = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--pfs-shards-root",
            str(empty_shards),
            "--out-dir",
            str(tmp_path / "out_empty_dir"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty_dir.returncode == 1

    # Passing a header-only (0-row) CSV with --require-disclosure MUST fail closed!
    header_only = tmp_path / "header_only.csv"
    header_only.write_text("scroll,volume_id,z0,z1,y0,y1,x0,x1,margin_z,level,split\n", encoding="utf-8")
    proc_zero_rows = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--require-disclosure",
            "--disclosure-csv",
            str(header_only),
            "--out-dir",
            str(tmp_path / "out_zero_rows"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_zero_rows.returncode == 1

    # Passing a valid non-empty legal disclosure CSV with --require-disclosure PASSES!
    good_csv = tmp_path / "good_disclosure.csv"
    good_csv.write_text(
        "scroll,volume_id,z0,z1,y0,y1,x0,x1,margin_z,level,split,source_dataset\n"
        "PHerc0125,20261223220532,5000,5192,2000,2192,2000,2192,256,0,train,unit_test\n",
        encoding="utf-8",
    )
    proc_good_disc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--allow-pending-urls",
            "--require-disclosure",
            "--disclosure-csv",
            str(good_csv),
            "--out-dir",
            str(tmp_path / "out_good_disc"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_good_disc.returncode == 0, f"stdout={proc_good_disc.stdout}\nstderr={proc_good_disc.stderr}"
    good_disc_data = json.loads((tmp_path / "out_good_disc" / "training_disclosure_summary.json").read_text(encoding="utf-8"))
    assert good_disc_data["PASSED"] is True
    assert good_disc_data["training_regions"]["files_audited"] == 1
    assert good_disc_data["training_regions"]["total_verified_rows"] == 1
    assert good_disc_data["disclosure_issues"] == []

    # Verify CLI --preferred-slab-offsets=-2,-1,0,1,2 syntax parses cleanly in exported public tree
    import infer_volume as iv
    import numpy as np

    assert iv._parse_slab_offsets("-2,-1,0,1,2") == (-2, -1, 0, 1, 2)
    dummy_vol = tmp_path / "dummy_vol.npy"
    np.save(dummy_vol, np.zeros((32, 32, 32), dtype=np.uint8))
    dummy_ckpt = tmp_path / "stub_reader.safetensors"
    dummy_ckpt.write_bytes(b"stub")
    rc_dry = iv.main(
        [
            "--volume",
            str(dummy_vol),
            "--out",
            str(tmp_path / "out_dry.zarr"),
            "--voxel-um",
            "8.640",
            "--ckpt",
            str(dummy_ckpt),
            "--preferred-slab-offsets=-2,-1,0,1,2",
            "--dry-run",
        ]
    )
    assert rc_dry == 0


def test_audit_pending_url_markers_and_whole_tree_internal_path_scanner(tmp_path: Path) -> None:
    # 1. Synthetic PLACEHOLDER and TODO URLs fail closed under --strict-release
    for idx, bad_url in enumerate(
        (
            "https://huggingface.co/PENDING_HF_RELEASE/repo/resolve/main/w.pt",
            "https://huggingface.co/org/PLACEHOLDER_REPO/resolve/main/w.pt",
            "https://huggingface.co/org/TODO/resolve/main/w.pt",
        )
    ):
        prov = tmp_path / f"prov_{idx}.json"
        prov.write_text(
            json.dumps(
                {
                    "reserved_third_zero_overlap_verified": True,
                    "weights": {
                        "w0": {
                            "filename": "w.pt",
                            "sha256": "a" * 64,
                            "upstream_repo": "org/repo",
                            "upstream_url": bad_url,
                            "license": "MIT",
                            "grand_prize_reserved_overlap": False,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        res_strict = asc.audit_weights_provenance(prov, strict_release=True, allow_pending_urls=False)
        assert len(res_strict["issues"]) == 1
        res_allow = asc.audit_weights_provenance(prov, strict_release=True, allow_pending_urls=True)
        assert res_allow["issues"] == []

    # 2. Whole-exported-tree internal/personal path scanner passes on clean tree and fails closed on leaks (incl. tests/!)
    clean_tree = tmp_path / "clean_repo"
    (clean_tree / "scripts").mkdir(parents=True)
    (clean_tree / "docs").mkdir(parents=True)
    (clean_tree / "tests").mkdir(parents=True)
    (clean_tree / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (clean_tree / "scripts" / "ok.py").write_text('ROOT = "./vesuvius_data"\n', encoding="utf-8")
    (clean_tree / "docs" / "guide.md").write_text("Use `$VESUVIUS_PFS_ROOT`.\n", encoding="utf-8")
    (clean_tree / "tests" / "test_clean.py").write_text('def test_ok(): assert True\n', encoding="utf-8")
    # Only the audit/export scripts themselves (which define the regexes) are skipped
    p_mnt = "/" + "mnt/" + "volumes/"
    p_se = "se-" + "corpus-bd-ga/"
    p_user = "ding" + "jian"
    p_lpai = "/" + "lpai/"
    p_host = "lpai-" + "test-dj"
    p_cmac = "c" + "mac"
    p_mac = "/" + "Users/" + "mac/"
    p_tb = "render_" + "tierb"
    p_tb6 = "tier_b_" + "6scroll_reserved"
    (clean_tree / "scripts" / "audit_submission_compliance.py").write_text(f'P = "{p_lpai}{p_user}"\n', encoding="utf-8")

    clean_scan = asc.audit_exported_tree_internal_paths(clean_tree)
    assert clean_scan["files_scanned"] == 3 and clean_scan["hits"] == []
    clean_repo_rep = asc.audit_release_repo(clean_tree, strict_release=True, audit_exported_tree=True)
    assert clean_repo_rep["hard_issues"] == []

    # Inject banned internal/personal path markers across scripts/, docs/, AND tests/!
    (clean_tree / "scripts" / "leak1.py").write_text(f'P = "{p_mnt}{p_se}{p_user}/vesuvius"\n', encoding="utf-8")
    (clean_tree / "scripts" / "leak2.sh").write_text(f"ssh {p_host} ls {p_lpai}{p_user}\n", encoding="utf-8")
    (clean_tree / "docs" / "leak3.md").write_text(f"Run on {p_cmac} from {p_mac}work.\n", encoding="utf-8")
    (clean_tree / "tests" / "test_leak4.py").write_text(f'BAD = "{p_mnt}{p_user}"\n', encoding="utf-8")
    dirty_repo_rep = asc.audit_release_repo(clean_tree, strict_release=True, audit_exported_tree=True)
    assert any("tests/test_leak4.py" in h for h in dirty_repo_rep["exported_tree_internal_path_hits"])
    assert len(dirty_repo_rep["exported_tree_internal_path_hits"]) >= 8
    assert len(dirty_repo_rep["hard_issues"]) == len(dirty_repo_rep["exported_tree_internal_path_hits"])

    # Private Tier-B QA references must also fail closed in exported trees
    (clean_tree / "docs" / "leak_tierb.md").write_text(f"Run {p_tb} on {p_tb6}.\n", encoding="utf-8")
    dirty_tb = asc.audit_exported_tree_internal_paths(clean_tree)
    assert any("leak_tierb.md" in h for h in dirty_tb["hits"])


def test_vendored_dinovol_backbone_zero_overlay_and_checkpoint_loader() -> None:
    import torch
    from vesuvius3d.geometry.atlas_minih import AtlasMiniHModel, BACKBONE_CONFIG
    from vesuvius3d.geometry.dinovol_backbone import backbone_state, build_dinovol_backbone

    # Must NEVER depend on external `dinovol_2` package
    assert "dinovol_2" not in sys.modules

    bb = build_dinovol_backbone(BACKBONE_CONFIG)
    sd = bb.state_dict()
    assert len(sd) == 287

    # Both v1 legacy (`teacher`) and v2 (`format_version=2, method.state.teacher`) checkpoints parse cleanly
    sample3 = {f"backbone.{k}": v for k, v in list(sd.items())[:3]}
    v1_ckpt = {"teacher": sample3}
    v2_ckpt = {"format_version": 2, "method": {"name": "dino", "state": {"teacher": sample3}}}
    s1, b1 = backbone_state(v1_ckpt)
    s2, b2 = backbone_state(v2_ckpt)
    assert len(s1) == 3 and b1 == "teacher"
    assert len(s2) == 3 and b2 == "teacher"

    model = AtlasMiniHModel(backbone=bb).eval()
    x_u8 = torch.randint(0, 256, (1, 16, 16, 16), dtype=torch.uint8)
    with torch.inference_mode():
        band, nrm, feat = model(x_u8, return_features=True)
    assert band.shape == (1, 1, 16, 16, 16)
    assert nrm.shape == (1, 3, 16, 16, 16)
    assert feat.shape == (1, 32, 16, 16, 16)
    assert torch.isfinite(band).all() and torch.isfinite(nrm).all() and torch.isfinite(feat).all()


def test_exported_script_import_smoke_and_eval_helpers(tmp_path: Path) -> None:
    import argparse
    import numpy as np
    from vesuvius3d.eval.helpers import (
        _format_u8_export_suffix,
        _pf4_cfg_from_args,
        add_pf4_cli_args,
        calibrate_softplus_np,
        discover_weight,
    )

    # Deleted legacy library-scripts must stay deleted
    assert not (REPO_ROOT / "scripts" / "lpai_bakeoff_3d_v0.py").exists()
    assert not (REPO_ROOT / "scripts" / "fit_v33_calibration_lpai.py").exists()

    # Hoisted helpers work cleanly with zero cluster dependencies
    w_dummy = tmp_path / "weights" / "demo.safetensors"
    w_dummy.parent.mkdir(parents=True)
    w_dummy.write_bytes(b"ok")
    assert discover_weight(tmp_path / "weights", "*.safetensors") == w_dummy
    cal = calibrate_softplus_np(np.array([0.1, 0.5, 0.9], dtype=np.float32), floor=0.25, ceil=0.80)
    assert cal.shape == (3,) and cal[0] < cal[1] < cal[2]
    assert _format_u8_export_suffix(1.0, 0.0) == ""
    ap = argparse.ArgumentParser()
    add_pf4_cli_args(ap, default_photometry="chiral_pure_r40")
    cfg = _pf4_cfg_from_args(ap.parse_args([]))
    assert cfg["photometry_mode"] == "chiral_pure_r40" and cfg["m7_tta_views"] == 2

    # Fail-closed AST import smoke catches stripped sibling script & stripped src submodule imports
    fake_dest = tmp_path / "broken_export"
    (fake_dest / "src" / "vesuvius3d" / "baselines").mkdir(parents=True)
    (fake_dest / "src" / "vesuvius3d" / "__init__.py").write_text("", encoding="utf-8")
    (fake_dest / "src" / "vesuvius3d" / "baselines" / "__init__.py").write_text("", encoding="utf-8")
    (fake_dest / "scripts").mkdir(parents=True)
    (fake_dest / "scripts" / "good_cli.py").write_text("import vesuvius3d\n", encoding="utf-8")
    ok_res = epr.verify_exported_script_imports(fake_dest, excluded_relpaths=["scripts/compare_private_papyrology_lpai.py", "src/vesuvius3d/baselines/readers.py"])
    assert ok_res["passed"] is True and ok_res["issues"] == []

    tb_mod = "render_" + "tierb_6scroll_qa_lpai"
    (fake_dest / "scripts" / "bad_cli.py").write_text(
        "from lpai_bakeoff_3d_v0 import discover_weight\n"
        "from compare_private_papyrology_lpai import add_pf4_cli_args\n"
        f"from {tb_mod} import load_tierb_reserved_strip\n"
        "from vesuvius3d.baselines.readers import load_reader_v5\n",
        encoding="utf-8",
    )
    bad_res = epr.verify_exported_script_imports(fake_dest, excluded_relpaths=["scripts/compare_private_papyrology_lpai.py", f"scripts/{tb_mod}.py", "src/vesuvius3d/baselines/readers.py"])
    assert bad_res["passed"] is False and len(bad_res["issues"]) == 4


def test_forbidden_ckpt_markers_canonical_parity_across_all_6_modules() -> None:
    """Assert 100% canonical set-equality of forbidden markers & SHA-256s across all 6 modules."""
    import compile_v4_master_disclosure as cv4
    import infer_volume as iv
    from vesuvius3d.pipeline import roster_builder as rb

    canonical = rb.FORBIDDEN_CKPT_MARKERS
    canonical_set = set(canonical)
    assert len(canonical) == 21
    assert len(canonical_set) == 21

    # Direct single-source identity on infer_volume (imports from roster_builder)
    assert iv.FORBIDDEN_CKPT_MARKERS is canonical
    assert iv.FORBIDDEN_CKPT_SHA256S is rb.FORBIDDEN_CKPT_SHA256S

    # 100% exact set-equality across all 6 modules so drift can never recur
    all_marker_sets = {
        "vesuvius3d.pipeline.roster_builder.FORBIDDEN_CKPT_MARKERS": rb.FORBIDDEN_CKPT_MARKERS,
        "scripts.infer_volume.FORBIDDEN_CKPT_MARKERS": iv.FORBIDDEN_CKPT_MARKERS,
        "scripts.download_weights.FORBIDDEN_NAME_MARKERS": dw.FORBIDDEN_NAME_MARKERS,
        "scripts.audit_submission_compliance.FORBIDDEN_MARKERS": asc.FORBIDDEN_MARKERS,
        "scripts.build_release_provenance.FORBIDDEN_CKPT_MARKERS": brp.FORBIDDEN_CKPT_MARKERS,
        "scripts.compile_v4_master_disclosure.FORBIDDEN_MARKERS": cv4.FORBIDDEN_MARKERS,
    }
    for mod_name, markers in all_marker_sets.items():
        assert len(markers) == len(set(markers)), f"Duplicate entries in {mod_name}"
        assert set(markers) == canonical_set, (
            f"Drift detected in {mod_name}: "
            f"missing={sorted(canonical_set - set(markers))}, extra={sorted(set(markers) - canonical_set)}"
        )

    # SHA-256 blocklist parity across all 4 hash-checking modules
    canonical_shas = set(rb.FORBIDDEN_CKPT_SHA256S.keys())
    assert set(iv.FORBIDDEN_CKPT_SHA256S.keys()) == canonical_shas
    assert set(dw.FORBIDDEN_SHA256S.keys()) == canonical_shas
    assert set(brp.FORBIDDEN_CKPT_SHA256S.keys()) == canonical_shas

    # Functional fail-closed checks on newly unified banned markers in both roster_builder and infer_volume
    for bad_path in (
        "/weights/paranke/vesuvius-surface-model-v2/model.safetensors",
        "/weights/scrollprize/dinovol_v3_9.6um/checkpoint.pt",
        "/weights/vesuvius-hard-negatives/model.safetensors",
        "/weights/yupengtang/vesuvius-3d-ink/ckpt.pt",
    ):
        with pytest.raises(ValueError, match="Forbidden|Non-compliant|forbidden"):
            rb.assert_compliant_checkpoint_path(bad_path)
        with pytest.raises(ValueError, match="Forbidden|non-compliant|forbidden"):
            iv._assert_compliant_inference_args(256, 9.362, [bad_path])


def test_render_hf_card_markdown_rewrites_relative_links_and_preserves_frontmatter(tmp_path: Path) -> None:
    """Verify HF standalone README rendering rewrites all repo-relative links to absolute GitHub URLs."""
    gh_url = "https://github.com/codjjj/vesuvius2027-peel-first-3d-ink"
    hf_m = "codjjj/vesuvius2027-peel-first-v10"
    hf_d = "codjjj/vesuvius2027-v10-master-legal"

    model_src = REPO_ROOT / "docs" / "release" / "HF_MODEL_CARD_v10.md"
    dataset_src = REPO_ROOT / "docs" / "release" / "HF_DATASET_CARD_v10_master_legal.md"

    rendered_model = epr.render_hf_card_markdown(
        model_src,
        github_repo_url=gh_url,
        hf_model_repo=hf_m,
        hf_dataset_repo=hf_d,
    )
    rendered_dataset = epr.render_hf_card_markdown(
        dataset_src,
        github_repo_url=gh_url,
        hf_model_repo=hf_m,
        hf_dataset_repo=hf_d,
    )

    for label, txt in (("model", rendered_model), ("dataset", rendered_dataset)):
        # YAML frontmatter preserved verbatim at top
        assert txt.startswith("---\nlicense: cc-by-nc-4.0\n"), f"{label} frontmatter corrupted"
        # ZERO broken relative links remaining
        assert "](../../" not in txt, f"{label} still has ](../../"
        assert "](../" not in txt, f"{label} still has ](../"
        assert "](./" not in txt, f"{label} still has ](./"

    assert f"({gh_url}/blob/main/DATA_AND_WEIGHTS_LICENSE.md)" in rendered_model
    assert f"({gh_url}/blob/main/LICENSE)" in rendered_model
    assert f"({gh_url}/blob/main/config/v10_champ_roster.json)" in rendered_model
    assert f"({gh_url}/blob/main/scripts/infer_volume.py)" in rendered_model
    assert f"({gh_url}/blob/main/DATA_AND_WEIGHTS_LICENSE.md)" in rendered_dataset

    # Synthetic card testing `./...`, `../...`, `#anchor`, and external https links together
    synth_dir = tmp_path / "docs" / "release"
    synth_dir.mkdir(parents=True)
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (synth_dir / "SUBMISSION_WRITEUP_DRAFT.md").write_text("# Writeup\n", encoding="utf-8")
    synth_card = synth_dir / "CARD.md"
    synth_card.write_text(
        "---\nlicense: cc-by-nc-4.0\ntags:\n  - test\n---\n\n"
        "See [Lic](../../LICENSE#L1), [WU](./SUBMISSION_WRITEUP_DRAFT.md#sec), "
        "[Local](#section-1), and [Ext](https://scrollprize.org/prizes).\n",
        encoding="utf-8",
    )
    rendered_synth = epr.render_hf_card_markdown(
        synth_card,
        github_repo_url=gh_url,
        hf_model_repo=hf_m,
        hf_dataset_repo=hf_d,
        repo_root=tmp_path,
    )
    assert rendered_synth.startswith("---\nlicense: cc-by-nc-4.0\ntags:\n  - test\n---\n")
    assert f"[Lic]({gh_url}/blob/main/LICENSE#L1)" in rendered_synth
    assert f"[WU]({gh_url}/blob/main/docs/release/SUBMISSION_WRITEUP_DRAFT.md#sec)" in rendered_synth
    assert "[Local](#section-1)" in rendered_synth
    assert "[Ext](https://scrollprize.org/prizes)" in rendered_synth
    assert "](../../" not in rendered_synth and "](../" not in rendered_synth and "](./" not in rendered_synth

    # CLI --render-hf-cards-dir writes both HF_MODEL_README.md and HF_DATASET_README.md cleanly
    cards_out = tmp_path / "hf_cards"
    rc = epr.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--render-hf-cards-dir",
            str(cards_out),
            "--github-repo-url",
            gh_url,
            "--hf-model-repo",
            hf_m,
            "--hf-dataset-repo",
            hf_d,
        ]
    )
    assert rc == 0
    assert (cards_out / "HF_MODEL_README.md").read_text(encoding="utf-8") == rendered_model
    assert (cards_out / "HF_DATASET_README.md").read_text(encoding="utf-8") == rendered_dataset
    assert (cards_out / "HF_MODEL_README_v12.md").is_file()
    assert (cards_out / "HF_DATASET_README_v12.md").is_file()
    assert (cards_out / "HF_MODEL_README_v13.md").is_file()
    assert (cards_out / "HF_DATASET_README_v13.md").is_file()
    for card_name in ("HF_MODEL_README_v12.md", "HF_DATASET_README_v12.md", "HF_MODEL_README_v13.md", "HF_DATASET_README_v13.md"):
        card_txt = (cards_out / card_name).read_text(encoding="utf-8")
        assert card_txt.startswith("---\nlicense: cc-by-nc-4.0\n")
        assert "](../../" not in card_txt and "](../" not in card_txt and "](./" not in card_txt


def test_stage2_legal_gp_disclosure_mode_allows_lower23_1447_1451_and_blocks_reserved_and_lockbox(
    tmp_path: Path,
) -> None:
    import build_submission_disclosure as bsd
    from vesuvius3d.data.harvest_shards import ValidationLeakageError
    from vesuvius3d.reserved_guard import ReservedRegionViolationError

    raw_csv = tmp_path / "stage2_legal.csv"
    raw_csv.write_text(
        "scroll,volume_id,z0,z1,y0,y1,x0,x1,level,margin_z,source_tar,shard_id,split\n"
        "PHerc1447,20250521151220,10000,10512,1000,1512,1000,1512,0,256,w33_stage2_gp.tar,s1447_ok,train\n"
        "PHerc1451,20250806142530,8000,8512,1000,1512,1000,1512,0,256,w33_stage2_1451.tar,s1451_ok,train\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "unified_s2.csv"
    out_json = tmp_path / "unified_s2.json"

    # 1. Default v10/v11 mode MUST still block PHerc1447 / PHerc1451
    with pytest.raises(ValidationLeakageError):
        bsd.merge_submission_disclosures(
            ink_csvs=[raw_csv],
            out_csv=out_csv,
            out_summary_json=out_json,
        )

    # 2. Explicit Stage-2 legal GP lower-2/3 mode passes both merger and auditor cleanly
    rc_merge = bsd.main(
        [
            "--ink-csvs",
            str(raw_csv),
            "--out-csv",
            str(out_csv),
            "--out-summary-json",
            str(out_json),
            "--allow-legal-gp-stage2-scrolls",
        ]
    )
    assert rc_merge == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["PASSED"] is True
    assert summary["unified_rows"] == 2
    assert summary["blocked_scrolls"] == ["PHerc0306B", "PHerc0846A", "PHerc0846B"]

    rep_default = asc.audit_unified_disclosure_csv(out_csv)
    assert len(rep_default["held_out_leaks"]) == 2
    rep_stage2 = asc.audit_unified_disclosure_csv(out_csv, blocked_scrolls=asc._STRICT_STAGE2_BLOCKED_SCROLLS)
    assert rep_stage2["reserved_violations"] == 0
    assert rep_stage2["held_out_leaks"] == []
    assert rep_stage2["issues"] == []

    # 3. Stage-2 mode MUST STILL fail closed on reserved third (PHerc1447 z >= 16198)
    bad_res = tmp_path / "bad_reserved.csv"
    bad_res.write_text(
        "scroll,volume_id,z0,z1,y0,y1,x0,x1,level,margin_z,source_tar,shard_id,split\n"
        "PHerc1447,20250521151220,16000,16512,1000,1512,1000,1512,0,256,bad.tar,s_bad_res,train\n",
        encoding="utf-8",
    )
    with pytest.raises(ReservedRegionViolationError):
        bsd.merge_submission_disclosures(
            ink_csvs=[bad_res],
            out_csv=tmp_path / "u_res.csv",
            out_summary_json=tmp_path / "u_res.json",
            blocked_scrolls=bsd.STRICT_STAGE2_LOCKBOX_SCROLLS,
        )

    # 4. Stage-2 mode MUST STILL fail closed on all 3 Lockbox scrolls (PHerc0306B/0846A/0846B)
    for sc_bad, vid_bad in (
        ("PHerc0306B", "20250521133212"),
        ("PHerc0846A", "20250618135714"),
        ("PHerc0846B", "20250618135714"),
    ):
        bad_lb = tmp_path / f"bad_{sc_bad}.csv"
        bad_lb.write_text(
            "scroll,volume_id,z0,z1,y0,y1,x0,x1,level,margin_z,source_tar,shard_id,split\n"
            f"{sc_bad},{vid_bad},1000,1512,1000,1512,1000,1512,0,256,bad.tar,s_bad,train\n",
            encoding="utf-8",
        )
        with pytest.raises(ValidationLeakageError):
            bsd.merge_submission_disclosures(
                ink_csvs=[bad_lb],
                out_csv=tmp_path / f"u_{sc_bad}.csv",
                out_summary_json=tmp_path / f"u_{sc_bad}.json",
                blocked_scrolls=bsd.STRICT_STAGE2_LOCKBOX_SCROLLS,
            )

    # 5. Stage-2 mode MUST reject PHerc0358 / w33_1447_w058 / w33_1447_unw inside run_disclosure rows
    for tag_bad, bad_line in (
        ("0358_run", "PHerc0358,20250821151737,5000,5256,1000,1256,1000,1256,0,256,w33_stage2.tar,w33_0358_h87_001,train\n"),
        ("w058_run", "PHerc1447,20250521151220,10000,10256,1000,1256,1000,1256,0,256,w33_stage2.tar,w33_1447_w058_001,train\n"),
        ("unw_run", "PHerc1447,20250521151220,10000,10256,1000,1256,1000,1256,0,256,w33_stage2.tar,w33_1447_unw_001,train\n"),
    ):
        bad_run = tmp_path / f"bad_{tag_bad}.csv"
        bad_run.write_text(
            "scroll,volume_id,z0,z1,y0,y1,x0,x1,level,margin_z,source_tar,shard_id,split\n" + bad_line,
            encoding="utf-8",
        )
        with pytest.raises(ValidationLeakageError):
            bsd.merge_submission_disclosures(
                run_disclosure_csvs=[bad_run],
                out_csv=tmp_path / f"u_{tag_bad}.csv",
                out_summary_json=tmp_path / f"u_{tag_bad}.json",
                blocked_scrolls=bsd.STRICT_STAGE2_LOCKBOX_SCROLLS,
            )

    # 6. Multi-volume scroll summary MUST track per-volume margins cleanly (never mix max_padded_z1 & z_res across volumes!)
    mv_csv = tmp_path / "multi_vol_1218.csv"
    mv_csv.write_text(
        "scroll,volume_id,z0,z1,y0,y1,x0,x1,level,margin_z,source_tar,shard_id,split\n"
        "PHerc1218,20250521120456,14000,15186,1000,1256,1000,1256,0,256,t1.tar,s_2025,train\n"
        "PHerc1218,20261223210333,10000,11000,1000,1256,1000,1256,0,256,t2.tar,s_2026,train\n",
        encoding="utf-8",
    )
    mv_sum = bsd.merge_submission_disclosures(
        ink_csvs=[mv_csv],
        out_csv=tmp_path / "mv_u.csv",
        out_summary_json=tmp_path / "mv_s.json",
        blocked_scrolls=bsd.STRICT_STAGE2_LOCKBOX_SCROLLS,
    )
    m1218 = mv_sum["eligible_gp2027_tightest_margins"]["PHerc1218"]
    assert m1218["max_padded_z1_level0"] <= m1218["z_reserved_start_level0"]
    assert set(m1218["by_volume"].keys()) == {"20250521120456", "20261223210333"}
    for vent in m1218["by_volume"].values():
        assert vent["max_padded_z1_level0"] <= vent["z_reserved_start_level0"]
