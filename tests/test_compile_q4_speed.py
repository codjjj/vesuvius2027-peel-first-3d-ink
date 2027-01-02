"""Unit tests for Track 18N-CompileQ4: strict-static batch-bucketed `torch.compile` + `Q4_FFT` + `_SafeCompiledM7`."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vesuvius3d.geometry.surface_m7 import M7_BLOCKS, SurfaceM7Inference
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
    _M7ForwardLogitsModule,
    _SafeCompiledM7,
    _SafeCompiledModule,
    _torch_version_at_least,
)


class _MiniSlabConvReader(nn.Module):
    """Lightweight Conv3d-stem + Conv2d reader exercising real strict-static Dynamo tracing."""

    def __init__(self, in_ch: int = 1, depth: int = 17, scale: float = 0.5) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.depth = int(depth)
        self.stem = nn.Conv3d(self.in_ch, 4, kernel_size=3, padding=1, bias=True)
        self.head = nn.Conv2d(4, 1, kernel_size=3, padding=1, bias=True)
        with torch.no_grad():
            self.stem.weight.fill_(0.01 * scale)
            self.stem.bias.zero_()
            self.head.weight.fill_(0.05 * scale)
            self.head.bias.fill_(-0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        h2 = h.amax(dim=2)
        return self.head(h2)


class Local3DStem2DUNet(_MiniSlabConvReader):
    """Class-name sentinel matching real InstanceNorm-heavy Koine reader skipped by compile policy."""


class PaddedLocal3DStem2DUNet(_MiniSlabConvReader):
    """Class-name sentinel matching real 7-stage Nestor-A reader skipped by compile policy."""


class _DummyStubM7:
    tta_views = 2

    def predict_crop(self, ct_t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(ct_t, dtype=torch.float32)


class _DummyAtlas(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x, x


class _DummyFocus(nn.Module):
    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, _, h, w = x.shape
        return (
            torch.zeros((b, 1, h, w), device=x.device, dtype=x.dtype),
            torch.ones((b,), device=x.device, dtype=x.dtype),
            torch.zeros((b, 1, 1, 1), device=x.device, dtype=x.dtype),
        )


def _make_tilted_stack(angle_deg: float, *, h: int = 64, w: int = 64, d: int = 21) -> torch.Tensor:
    theta = math.radians(angle_deg)
    yy = torch.arange(h, dtype=torch.float32).view(h, 1) - 0.5 * (h - 1)
    xx = torch.arange(w, dtype=torch.float32).view(1, w) - 0.5 * (w - 1)
    n_r = -xx * math.sin(theta) + yy * math.cos(theta)
    n_v = xx * math.cos(theta) + yy * math.sin(theta)
    img = torch.cos(2.0 * math.pi * n_r / 10.0) + 0.85 * torch.cos(2.0 * math.pi * n_v / 12.0)
    return img[None, None, None].expand(1, 1, d, h, w).clone()


def _make_counting_backend(compiled_shapes: list[tuple[int, ...]]):
    def _backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        # Skip Conv3d parameter weights (depth=3) and record the 5D activation input (depth=17).
        act_5d = [
            tuple(int(s) for s in inp.shape)
            for inp in example_inputs
            if isinstance(inp, torch.Tensor) and inp.ndim == 5 and int(inp.shape[2]) == 17
        ]
        compiled_shapes.append(act_5d[0] if act_5d else ())
        return gm.forward

    return _backend


# --------------------------------------------------------------------------- 1. Static Batch-Bucketed Zero-Storm


def test_safe_compiled_module_static_batch_bucketing_zero_storm_and_parity() -> None:
    """Across `B in {1, 3, 7, 8, 9, 10, 15, 16, 20, 24, 32}` & 2 spatial sizes, compiles ONCE per spatial size!"""
    torch._dynamo.reset()
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch.manual_seed(42)
    eager = _MiniSlabConvReader(1, 17, scale=0.8).eval()
    compiled_shapes: list[tuple[int, ...]] = []
    compiled = torch.compile(eager, backend=_make_counting_backend(compiled_shapes), dynamic=False)
    wrapped = _SafeCompiledModule(
        eager,
        compiled,
        tag="backbone:test_bucket",
        static_batch_bucket=16,
        eager_max_batch=8,
    )

    # Exercise ALL batch regimes: eager bypass (<=8), padded bucket (9..15), exact bucket (16), chunked (>16), across 2 HW!
    test_shapes = [
        (1, 1, 17, 32, 32),
        (3, 1, 17, 32, 32),
        (7, 1, 17, 32, 32),
        (8, 1, 17, 32, 32),
        (9, 1, 17, 32, 32),
        (10, 1, 17, 32, 32),
        (15, 1, 17, 32, 32),
        (16, 1, 17, 32, 32),
        (20, 1, 17, 32, 32),   # 16 compiled + 4 eager
        (28, 1, 17, 32, 32),   # 16 compiled + 12 padded->16 compiled
        (32, 1, 17, 32, 32),   # 16 compiled + 16 compiled
        (1, 1, 17, 48, 48),
        (7, 1, 17, 48, 48),
        (12, 1, 17, 48, 48),   # 12 padded->16 compiled
        (16, 1, 17, 48, 48),
        (26, 1, 17, 48, 48),   # 16 compiled + 10 padded->16 compiled
    ]
    with torch.inference_mode():
        for sh in test_shapes:
            x = torch.randn(sh, dtype=torch.float32)
            y_ref = eager(x)
            y_got = wrapped(x)
            assert tuple(y_got.shape) == tuple(y_ref.shape)
            assert float((y_got - y_ref).abs().max()) <= 1.0e-5, f"Parity mismatch on {sh}"

    # EXACTLY 2 static compiles total: one for (16, 1, 17, 32, 32) and one for (16, 1, 17, 48, 48)!
    assert compiled_shapes == [(16, 1, 17, 32, 32), (16, 1, 17, 48, 48)], (
        f"Expected strictly 2 static bucketed compiles, got {compiled_shapes}"
    )
    assert wrapped.eager_bypass_calls == 7  # B=1,3,7,8 (32x32), tail 4 of 20 (32x32), B=1,7 (48x48)
    assert wrapped.compiled_chunk_calls == 13  # 9,10,15,16,20(1),28(2),32(2) @32 + 12,16,26(2) @48
    assert wrapped.fell_back_to_eager is False


# --------------------------------------------------------------------------- 2. PeelFirst + Q4_FFT + Selective Policy


def test_peelfirst_q4_compile_models_dynamic_batches_zero_storm_and_selective_policy() -> None:
    """`q4_weave_align=True` + `compile_models=True` compiles ONLY high-ROI modules once per HW across varying K."""
    torch._dynamo.reset()
    torch.manual_seed(7)

    compile_shapes_by_tag: dict[str, list[tuple[int, ...]]] = {}
    orig_compile = torch.compile

    def _counting_compile(mod: nn.Module, *, mode: str = "default", dynamic: bool | None = None) -> nn.Module:
        key = f"m{len(compile_shapes_by_tag)}"
        shapes_seen: list[tuple[int, ...]] = []
        compile_shapes_by_tag[key] = shapes_seen
        return orig_compile(mod, backend=_make_counting_backend(shapes_seen), dynamic=False)

    m_d1 = _MiniSlabConvReader(1, 17, scale=0.9).eval()
    m_ka_skip = Local3DStem2DUNet(1, 17, scale=0.6).eval()
    m_na_skip = PaddedLocal3DStem2DUNet(1, 17, scale=0.5).eval()
    m_swin = _MiniSlabConvReader(1, 17, scale=0.4).eval()
    m_vit = _MiniSlabConvReader(1, 17, scale=0.3).eval()

    def _make_pred(*, compile_on: bool) -> PeelFirstAutoFocus3DPredictor:
        return PeelFirstAutoFocus3DPredictor(
            m7=_DummyStubM7(),
            atlas_model=_DummyAtlas(),
            focus=_DummyFocus(),
            backbones=[
                BackboneEntry("d1_w50", "nestor", m_d1, weight=0.40),
                BackboneEntry("ka_v4", "koine", m_ka_skip, weight=0.20),
                BackboneEntry("na_v2", "nestor", m_na_skip, weight=0.15),
                BackboneEntry("swin3d", "swin3d", m_swin, weight=0.15),
                BackboneEntry("dinovol_vit", "vit", m_vit, weight=0.10),
            ],
            use_autofocus=False,
            use_witness_claims=False,
            rot_tta=2,
            recal_mode="softplus32_zero",
            photometry_mode="chiral_pure_r40",
            chiral_agree_mode="pure_kn",
            geom_prob_floor=0.02,
            q4_weave_align=True,
            q4_min_angle_deg=8.0,
            q4_interp_mode="bicubic",
            q4_conf_thr=0.15,
            q4_pad_px=8,
            compile_models=compile_on,
            device="cpu",
        )

    pred_eager = _make_pred(compile_on=False)
    pred_comp = _make_pred(compile_on=False)

    try:
        torch.compile = _counting_compile  # type: ignore[assignment]
        pred_comp.compile_models = True
        pred_comp.device = torch.device("cuda")
        # Use bucket=4, eager_max=2 so K in {2, 3, 5, 8} (B = 2*K in {2..16}) hits compiled bucket on both 64 & 80!
        pred_comp._maybe_compile_models(static_batch_bucket=4, eager_max_batch=2)
        pred_comp.device = torch.device("cpu")
    finally:
        torch.compile = orig_compile  # type: ignore[assignment]

    # Verify strict selective compile policy (m7 & atlas_model stay eager by default to avoid InstanceNorm3d/normal drift!)
    expected_compiled = ["backbone:d1_w50"]
    assert pred_comp._compiled_model_names == expected_compiled
    assert not isinstance(pred_comp.atlas_model, _SafeCompiledModule)
    assert not isinstance(pred_comp.focus, _SafeCompiledModule)
    by_name = {e.name: e.model for e in pred_comp.backbones}
    assert isinstance(by_name["d1_w50"], _SafeCompiledModule)
    assert not isinstance(by_name["ka_v4"], _SafeCompiledModule)
    assert not isinstance(by_name["na_v2"], _SafeCompiledModule)
    assert not isinstance(by_name["swin3d"], _SafeCompiledModule)
    assert not isinstance(by_name["dinovol_vit"], _SafeCompiledModule)

    # Verify Dynamo auto-dynamic is disabled and cache limit >= 32!
    assert torch._dynamo.config.automatic_dynamic_shapes is False
    assert int(torch._dynamo.config.cache_size_limit) >= 32

    # Score 4 batches with varying sheet counts mixing 3 deg (noop 64x64) AND 27 deg (rot 80x80)!
    s_noop = _make_tilted_stack(3.0, h=64, w=64, d=21)
    s_rot = _make_tilted_stack(27.0, h=64, w=64, d=21)
    for k_noop, k_rot in ((1, 1), (2, 3), (3, 5), (5, 7)):
        parts = [s_noop] * k_noop + [s_rot] * k_rot
        x_fwd = torch.cat(parts, dim=0)
        x_rev = x_fwd.flip(2) * 0.9
        sign = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(len(parts))], dtype=torch.float32)
        ok = torch.ones((len(parts), 64, 64), dtype=torch.bool)
        out_e = pred_eager._score_oriented_stacks(x_fwd, x_rev, sign, run_af=False, ok_oriented=ok)
        out_c = pred_comp._score_oriented_stacks(x_fwd, x_rev, sign, run_af=False, ok_oriented=ok)
        for k in ("p_all", "p_koine", "p_nestor"):
            diff = float((out_c[k] - out_e[k]).abs().max())
            assert diff <= 1.0e-3, f"Q4+compile parity mismatch on {k} for ({k_noop},{k_rot}): {diff}"

    # Compiled d1_w50 must have compiled AT MOST ONCE per spatial size (64x64 and 80x80) at static B=4!
    d1_key = f"m{len(compile_shapes_by_tag) - 1}"
    assert sorted(compile_shapes_by_tag[d1_key]) == [(4, 1, 17, 64, 64), (4, 1, 17, 80, 80)]
    assert pred_comp._compile_fallback_names == []


# --------------------------------------------------------------------------- 3. _SafeCompiledM7 Non-Mutating Proxy


def _make_tiny_m7(*, tta_views: int = 2) -> SurfaceM7Inference:
    """Build a minimal valid `SurfaceM7Inference` with 2-channel widths for fast CPU testing."""
    w: dict[str, torch.Tensor] = {}

    def _add_conv_norm(prefix: str, ic: int, oc: int, ks: int = 3) -> None:
        w[prefix + ".conv.weight"] = torch.full((oc, ic, ks, ks, ks), 0.01, dtype=torch.float32)
        w[prefix + ".conv.bias"] = torch.zeros(oc, dtype=torch.float32)
        w[prefix + ".norm.weight"] = torch.ones(oc, dtype=torch.float32)
        w[prefix + ".norm.bias"] = torch.zeros(oc, dtype=torch.float32)

    ch = 2
    _add_conv_norm("encoder.stem.convs.0", 1, ch, ks=3)
    for si, cnt in enumerate(M7_BLOCKS):
        for bj in range(cnt):
            base = f"encoder.stages.{si}.blocks.{bj}"
            _add_conv_norm(base + ".conv1", ch, ch, ks=3)
            _add_conv_norm(base + ".conv2", ch, ch, ks=3)
    for di in range(5):
        w[f"decoder.transpconvs.{di}.weight"] = torch.full((ch, ch, 2, 2, 2), 0.02, dtype=torch.float32)
        w[f"decoder.transpconvs.{di}.bias"] = torch.zeros(ch, dtype=torch.float32)
        _add_conv_norm(f"decoder.stages.{di}.convs.0", 2 * ch, ch, ks=3)
    w["decoder.seg_layers.4.weight"] = torch.full((2, ch, 1, 1, 1), 0.05, dtype=torch.float32)
    w["decoder.seg_layers.4.bias"] = torch.tensor([0.1, -0.1], dtype=torch.float32)
    return SurfaceM7Inference(w, device="cpu", dtype=torch.float32, slab=0, tta=(tta_views > 1), tta_views=tta_views)


def test_safe_compiled_m7_non_mutating_proxy_parity_and_fallback() -> None:
    """`_SafeCompiledM7` must match eager `SurfaceM7Inference`, never mutate shared eager M7, and fall back safely."""
    torch.manual_seed(11)
    eager_m7 = _make_tiny_m7(tta_views=2)
    orig_forward_logits = eager_m7.forward_logits
    ct = torch.randint(40, 180, (64, 64, 64), dtype=torch.uint8)

    shim = _M7ForwardLogitsModule(eager_m7)
    calls = 0

    class _PassThroughCompiled(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return shim(x)

    wrapped_mod = _SafeCompiledModule(shim, _PassThroughCompiled(), tag="m7", static_batch_bucket=None, eager_max_batch=0)
    proxy = _SafeCompiledM7(eager_m7, wrapped_mod)

    # Proxy delegates attributes cleanly without mutating eager_m7
    assert proxy.tta_views == 2
    assert eager_m7.forward_logits == orig_forward_logits

    y_ref = eager_m7.predict_crop(ct)
    y_got = proxy.predict_crop(ct)
    assert calls == 2  # tta_views=2 -> 2 forward_logits calls
    assert float((y_got - y_ref).abs().max()) <= 1.0e-6

    # Runtime failure inside compiled M7 must warn, record fallback, and fall back cleanly to eager!
    fb_tags: list[str] = []

    class _BoomCompiled(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("simulated M7 inductor error")

    bad_mod = _SafeCompiledModule(
        shim, _BoomCompiled(), tag="m7", on_fallback=fb_tags.append, static_batch_bucket=None, eager_max_batch=0
    )
    bad_proxy = _SafeCompiledM7(eager_m7, bad_mod)
    with pytest.warns(RuntimeWarning, match="falling back permanently to eager"):
        y_fb = bad_proxy.predict_crop(ct)
    assert bad_mod.fell_back_to_eager is True
    assert fb_tags == ["m7"]
    assert float((y_fb - y_ref).abs().max()) <= 1.0e-6


# --------------------------------------------------------------------------- 4. s5_bal_fast4_p2log60 2-ch + 1-ch Mix


class Swin3DStem2DUNet(_MiniSlabConvReader):
    """Class-name sentinel matching real Swin3D reader skipped by compile policy."""


def test_s5_bal_fast4_p2log60_dual_channel_compile_bucketing_and_parity() -> None:
    """Verify `s5_bal_fast4_p2log60` (2-ch dual_mad_raw200 Nestor + 1-ch Nestor + Koine + raw200 Swin3D + p2_shares_log60).

    Proves:
      1. Real `NestorResNet3DFPN(in_ch=2)` and `NestorResNet3DFPN(in_ch=1)` both trace with 0 Dynamo graph breaks.
      2. Selective compile compiles BOTH 2-ch and 1-ch Nestor under strict static `B=16` bucketing (`B<=8` eager bypass),
         while skipping `Local3DStem2DUNet`, `Swin3DStem2DUNet`, and `focus`.
      3. `dual_mad_raw200` (`torch.cat([x_mad, x_raw_ch1], dim=1)`) across `focal_scout` + `Q4_FFT` + `B=10` padding +
         `B=5` eager bypass triggers strictly `<= 2` static compiles per Nestor (`(16, C, 17, 64, 64)` & `(16, C, 17, 80, 80)`)
         and matches eager output (`_score_oriented_stacks` + `_fuse_sheet_photometry(..., mode="p2_shares_log60")`).
    """
    from vesuvius3d.pipeline.peel_first_3d import SheetChartPass
    from vesuvius3d.readers.nestor_crossarch import NestorResNet3DFPN as RealNestorResNet3DFPN

    torch._dynamo.reset()
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.cache_size_limit = 32
    torch.manual_seed(123)

    # 1. Real NestorResNet3DFPN(in_ch=2) and (in_ch=1) must trace cleanly with 0 graph breaks!
    for in_ch in (2, 1):
        real_mod = RealNestorResNet3DFPN(in_ch=in_ch, pad_xy=16).eval()
        exp = torch._dynamo.explain(real_mod)(torch.randn(1, in_ch, 17, 32, 32))
        assert exp.graph_count == 1 and exp.graph_break_count == 0, (
            f"Unexpected graph breaks in NestorResNet3DFPN(in_ch={in_ch}): {exp.break_reasons}"
        )

    # 2. Exact 4-backbone s5 mix using lightweight strict-static Dynamo-traced modules
    class NestorResNet3DFPN(_MiniSlabConvReader):
        """Lightweight class-name-matching NestorResNet3DFPN sentinel for fast CPU B=16 bucket tests."""

    torch._dynamo.reset()
    compile_shapes_by_tag: dict[str, list[tuple[int, ...]]] = {}
    orig_compile = torch.compile

    def _counting_compile(mod: nn.Module, *, mode: str = "default", dynamic: bool | None = None) -> nn.Module:
        key = f"m{len(compile_shapes_by_tag)}"
        shapes_seen: list[tuple[int, ...]] = []
        compile_shapes_by_tag[key] = shapes_seen
        return orig_compile(mod, backend=_make_counting_backend(shapes_seen), dynamic=False)

    m_dual = NestorResNet3DFPN(in_ch=2, depth=17, scale=1.1).eval()
    m_d1 = NestorResNet3DFPN(in_ch=1, depth=17, scale=0.85).eval()
    m_ka = Local3DStem2DUNet(in_ch=1, depth=17, scale=0.65).eval()
    m_swin = Swin3DStem2DUNet(in_ch=1, depth=17, scale=0.45).eval()

    def _make_s5_pred() -> PeelFirstAutoFocus3DPredictor:
        return PeelFirstAutoFocus3DPredictor(
            m7=_DummyStubM7(),
            atlas_model=_DummyAtlas(),
            focus=_DummyFocus(),
            backbones=[
                BackboneEntry(
                    "w18m_kd_dual_d1", "nestor", m_dual, weight=0.35, depth_offset=-1.0, input_norm="dual_mad_raw200"
                ),
                BackboneEntry("d1_w50", "nestor", m_d1, weight=0.30, depth_offset=-1.0, input_norm="fast_mad"),
                BackboneEntry("ka_v4_w35", "koine", m_ka, weight=0.20, depth_offset=0.0, input_norm="fast_mad"),
                BackboneEntry(
                    "w18i_raw200_swin", "swin3d", m_swin, weight=0.15, depth_offset=0.0, input_norm="raw_ct200"
                ),
            ],
            use_autofocus=True,
            af_polarity_rescue=False,
            use_witness_claims=False,
            rot_tta=2,
            focal_scout_offsets=(-2.5, 0.0, 2.5),
            focal_scout_mode="dual_kn_chiral",
            recal_mode="softplus32_zero",
            photometry_mode="p2_shares_log60",
            chiral_agree_mode="pure_kn",
            geom_prob_floor=0.02,
            q4_weave_align=True,
            q4_min_angle_deg=8.0,
            q4_interp_mode="bicubic",
            q4_conf_thr=0.15,
            q4_pad_px=8,
            compile_models=False,
            device="cpu",
        )

    pred_eager = _make_s5_pred()
    pred_comp = _make_s5_pred()

    try:
        torch.compile = _counting_compile  # type: ignore[assignment]
        pred_comp.compile_models = True
        pred_comp.device = torch.device("cuda")
        # Production bucket=16, eager_max=8!
        pred_comp._maybe_compile_models(static_batch_bucket=16, eager_max_batch=8)
        pred_comp.device = torch.device("cpu")
    finally:
        torch.compile = orig_compile  # type: ignore[assignment]

    # Selective compile policy: compiles BOTH 2-ch and 1-ch Nestor, keeps m7/atlas/Koine/Swin3D/focus eager!
    expected_compiled = ["backbone:w18m_kd_dual_d1", "backbone:d1_w50"]
    assert pred_comp._compiled_model_names == expected_compiled
    assert not isinstance(pred_comp.atlas_model, _SafeCompiledModule)
    assert not isinstance(pred_comp.focus, _SafeCompiledModule)
    by_name = {e.name: e.model for e in pred_comp.backbones}
    w_dual = by_name["w18m_kd_dual_d1"]
    w_d1 = by_name["d1_w50"]
    assert isinstance(w_dual, _SafeCompiledModule)
    assert isinstance(w_d1, _SafeCompiledModule)
    assert not isinstance(by_name["ka_v4_w35"], _SafeCompiledModule)
    assert not isinstance(by_name["w18i_raw200_swin"], _SafeCompiledModule)

    # 3. Direct B=5 eager bypass & B=10 -> 16 bucket padding parity on BOTH 2-ch and 1-ch Nestor
    with torch.inference_mode():
        for b_test, expect_bypass_inc, expect_comp_inc in ((5, 1, 0), (10, 0, 1)):
            eb_d0, cc_d0 = w_dual.eager_bypass_calls, w_dual.compiled_chunk_calls
            eb_10, cc_10 = w_d1.eager_bypass_calls, w_d1.compiled_chunk_calls
            x_mad = torch.randn(b_test, 1, 17, 64, 64)
            x_raw = torch.rand(b_test, 1, 17, 64, 64) * (200.0 / 255.0)
            x_2ch = torch.cat((x_mad, x_raw), dim=1).contiguous()
            assert float((w_dual(x_2ch) - m_dual(x_2ch)).abs().max()) <= 1.0e-5
            assert float((w_d1(x_mad) - m_d1(x_mad)).abs().max()) <= 1.0e-5
            assert w_dual.eager_bypass_calls == eb_d0 + expect_bypass_inc
            assert w_dual.compiled_chunk_calls == cc_d0 + expect_comp_inc
            assert w_d1.eager_bypass_calls == eb_10 + expect_bypass_inc
            assert w_d1.compiled_chunk_calls == cc_10 + expect_comp_inc

    # 4. End-to-end Q4_FFT + focal_scout(dual_kn_chiral) + dual_mad_raw200 + raw_ct200 + p2_shares_log60 parity
    #    Mixes K_noop=5 (B=10 -> padded to 16 @ 64x64), K_rot=5 (B=10 -> padded to 16 @ 80x80),
    #    and small K_noop=2, K_rot=3 (B=4 & B=6 -> eager bypass <= 8)!
    s_noop = _make_tilted_stack(3.0, h=64, w=64, d=21)
    s_rot = _make_tilted_stack(27.0, h=64, w=64, d=21)
    for k_noop, k_rot in ((5, 5), (2, 3)):
        parts = [s_noop] * k_noop + [s_rot] * k_rot
        k_tot = len(parts)
        x_fwd = torch.cat(parts, dim=0)
        x_rev = x_fwd.flip(2) * 0.9
        # Synthetic raw CT in [0, 255] with distinct channel-1 content so dual_mad_raw200 & raw_ct200 truly exercise ch1!
        raw_fwd = (x_fwd * 30.0 + 110.0).clamp(0.0, 255.0)
        raw_rev = (x_rev * 30.0 + 105.0).clamp(0.0, 255.0)
        sign = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(k_tot)], dtype=torch.float32)
        ok = torch.ones((k_tot, 64, 64), dtype=torch.bool)

        out_e = pred_eager._score_oriented_stacks(
            x_fwd, x_rev, sign, run_af=True, ok_oriented=ok, raw_fwd_21=raw_fwd, raw_rev_21=raw_rev
        )
        out_c = pred_comp._score_oriented_stacks(
            x_fwd, x_rev, sign, run_af=True, ok_oriented=ok, raw_fwd_21=raw_fwd, raw_rev_21=raw_rev
        )
        for k in ("p_all", "p_koine", "p_nestor"):
            diff = float((out_c[k] - out_e[k]).abs().max())
            assert diff <= 1.0e-3, f"s5 compile parity mismatch on {k} for ({k_noop},{k_rot}): {diff}"

        # Also verify p2_shares_log60 photometry fusion parity end-to-end!
        heights = torch.arange(k_tot, dtype=torch.float32).view(k_tot, 1, 1).expand(k_tot, 64, 64) * 12.0 + 20.0
        ch_stub = SheetChartPass(
            R=torch.eye(3, dtype=torch.float32),
            heights=heights,
            ok=ok,
            cos_w=torch.ones((k_tot, 64, 64), dtype=torch.float32),
            sign=sign,
            raw_25=torch.zeros((k_tot, 25, 64, 64), dtype=torch.float32),
            diag={},
        )
        ph_e = pred_eager._fuse_sheet_photometry(ch_stub, out_e, heights_use=heights, mode="p2_shares_log60")
        ph_c = pred_comp._fuse_sheet_photometry(ch_stub, out_c, heights_use=heights, mode="p2_shares_log60")
        assert float((ph_c - ph_e).abs().max()) <= 1.0e-3

    # Strictly 2 static compiled shapes each for 2-ch w18m_kd_dual_d1 and 1-ch d1_w50 — ZERO recompilation storm!
    n_keys = len(compile_shapes_by_tag)
    dual_shapes = sorted(compile_shapes_by_tag[f"m{n_keys - 2}"])
    d1_shapes = sorted(compile_shapes_by_tag[f"m{n_keys - 1}"])
    assert dual_shapes == [(16, 2, 17, 64, 64), (16, 2, 17, 80, 80)], f"Unexpected 2-ch shapes: {dual_shapes}"
    assert d1_shapes == [(16, 1, 17, 64, 64), (16, 1, 17, 80, 80)], f"Unexpected 1-ch shapes: {d1_shapes}"
    assert pred_comp._compile_fallback_names == []


def test_default_cuda_amp_dtype_and_slabbed_decode_idx3_idx4_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-Ampere GPUs (e.g. T4 sm_75) must select float16 (avoiding 13.5 GiB bf16 im2col OOM),
    Ampere+ GPUs stay bit-identical bfloat16, and slabbed decoder stages 3 & 4 must match slab=0."""
    from vesuvius3d.geometry.surface_m7 import default_cuda_amp_dtype

    assert default_cuda_amp_dtype("cpu") is torch.float32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # Even when PyTorch reports emulated bf16 (is_bf16_supported() -> True), T4 sm_75 MUST choose float16!
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (7, 5))
    assert default_cuda_amp_dtype("cuda") is torch.float16
    # Ampere+ (sm_80 / sm_89 / sm_90 / sm_120) stays bit-identical bfloat16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (8, 0))
    assert default_cuda_amp_dtype("cuda") is torch.bfloat16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (9, 0))
    assert default_cuda_amp_dtype("cuda") is torch.bfloat16

    # Slabbed decoder stages 3 (D/2=32) & 4 (D=64) with slab=8 must match unslabbed slab=0!
    torch.manual_seed(42)
    m7_full = _make_tiny_m7(tta_views=1)
    m7_slab = SurfaceM7Inference(m7_full.w, device="cpu", dtype=torch.float32, slab=8, tta=False, tta_views=1)
    x = torch.randn(1, 1, 64, 64, 64, dtype=torch.float32)
    y_full = m7_full.forward_logits(x)
    y_slab = m7_slab.forward_logits(x)
    max_diff = float((y_full - y_slab).abs().max())
    assert max_diff < 1e-5, f"Slabbed idx 3/4 decode mismatch vs slab=0: {max_diff}"

