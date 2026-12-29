"""Wave-17A PeelFirst integration tests.

These tests exercise the frame convention and the three small integration knobs that
are easy to regress while preserving legacy defaults.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from vesuvius3d.geometry.sheet_peel import SheetChartPass
from vesuvius3d.pipeline import peel_first_3d as pf3d
from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor


class _M7:
    def predict_crop(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - not called
        return torch.zeros_like(x, dtype=torch.float32)


class _DepthReader(nn.Module):
    """A deterministic reader whose logit depends on the centre of a 17-slice slab."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The centre layer is deliberately used so a focal depth offset changes the score.
        return ((x[:, :, 8].mean(dim=1) - 0.5) * 8.0).unsqueeze(1)


class _WitnessReader(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 1, x.shape[-2], x.shape[-1]), device=x.device)

    def forward_with_witness(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(x), self.forward(x)


class _PixelReader(nn.Module):
    """Reader that emits a sharp per-pixel response from the centre slice."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, :, 8] * 2.0 - 1.0).mul(20.0)


class _ConstantReader(nn.Module):
    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = float(logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (x.shape[0], 1, x.shape[-2], x.shape[-1]),
            self.logit,
            dtype=x.dtype,
            device=x.device,
        )


class _FocusStub(nn.Module):
    pass


# Γ is intentionally asymmetric. Its open side makes a horizontal mirror observable.
_GAMMA = torch.tensor(
    [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
    ],
    dtype=torch.float32,
)


def _predictor(*entries: BackboneEntry, **kwargs: object) -> PeelFirstAutoFocus3DPredictor:
    if not entries:
        entries = (BackboneEntry("k", "koine", _WitnessReader(), 1.0, label_smoothing=0.0),)
    return PeelFirstAutoFocus3DPredictor(
        m7=_M7(),
        atlas_model=None,
        backbones=list(entries),
        device="cpu",
        use_aux_pass=False,
        use_autofocus=False,
        **kwargs,
    )


def _chart(k: int = 1, h: int = 32, w: int = 32) -> SheetChartPass:
    return SheetChartPass(
        R=torch.eye(3),
        heights=torch.arange(k, dtype=torch.float32).view(k, 1, 1).expand(k, h, w) * 8.0,
        ok=torch.ones((k, h, w), dtype=torch.bool),
        cos_w=torch.ones((k, h, w), dtype=torch.float32),
        sign=torch.ones((k,), dtype=torch.float32),
        raw_25=torch.zeros((k, 25, h, w), dtype=torch.float32),
        diag={},
    )


def _stack_with_glyph(sign: float, *, reverse_face: bool = False, h: int = 32, w: int = 32) -> SheetChartPass:
    ch = _chart(k=1, h=h, w=w)
    ch.sign[:] = float(sign)
    pat = _GAMMA
    # Place the glyph at the centre tap. The two faces are represented by opposite
    # handed source charts, so the source glyph is mirrored for the negative frame.
    if sign < 0:
        pat = pat.flip(-1)
    if reverse_face:
        # A reversed-face glyph has the opposite source handedness.
        pat = pat.flip(-1)
    ch.raw_25[0, 12, 12 : 12 + pat.shape[0], 13 : 13 + pat.shape[1]] = pat
    return ch


def test_rev_flip_x_restores_asymmetric_gamma_for_both_sign_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """The oriented fwd/rev stacks follow the right-handed chart convention exactly."""
    # Isolate the handedness transform from the normalizer and boundary inpainting.
    monkeypatch.setattr(pf3d, "inpaint_invalid_slab_gpu", lambda x, ok, iters=6: x)
    monkeypatch.setattr(pf3d, "fast_mad", lambda x, ok, **kwargs: x)

    for sign in (1.0, -1.0):
        ch = _stack_with_glyph(sign)
        pred = _predictor(rev_flip_x=True)
        fwd, rev, ok = pred._prepare_oriented_stacks(ch, depth=21)
        # At sign +, fwd traverses +w and rev traverses -w. At sign -, the roles
        # swap after the physical-depth reversal. The negative frame is x-flipped.
        source = ch.raw_25[0, 12]
        expected_fwd = source if sign > 0 else source.flip(-1)
        expected_rev = source.flip(-1) if sign > 0 else source
        torch.testing.assert_close(fwd[0, 0, 10], expected_fwd)
        torch.testing.assert_close(rev[0, 0, 10], expected_rev)
        assert bool(ok[0].all())


def test_legacy_orientation_remains_bitwise_when_rev_flip_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pf3d, "inpaint_invalid_slab_gpu", lambda x, ok, iters=6: x)
    monkeypatch.setattr(pf3d, "fast_mad", lambda x, ok, **kwargs: x)
    ch = _stack_with_glyph(-1.0)
    pred = _predictor(rev_flip_x=False)
    fwd, rev, _ = pred._prepare_oriented_stacks(ch, depth=21)
    source = ch.raw_25[0, 12]
    # Legacy code mirrored both oriented stacks for a negative sheet. This is
    # the bit-exact baseline retained when the new flag is disabled.
    torch.testing.assert_close(fwd[0, 0, 10], source.flip(-1))
    torch.testing.assert_close(rev[0, 0, 10], source.flip(-1))


def test_rev_output_unflip_preserves_chart_pixels_for_all_rotations() -> None:
    """The final chart-frame unflip keeps a reversed-face glyph pixel aligned for 0/90/180/270 TTA."""
    pat = torch.zeros((32, 32), dtype=torch.float32)
    pat[12 : 12 + _GAMMA.shape[0], 13 : 13 + _GAMMA.shape[1]] = _GAMMA
    fwd = pat.view(1, 1, 1, 32, 32).expand(1, 1, 21, 32, 32).clone()
    rev = pat.flip(-1).view(1, 1, 1, 32, 32).expand(1, 1, 21, 32, 32).clone()
    pred = _predictor(
        BackboneEntry("k", "koine", _PixelReader(), 1.0, label_smoothing=0.0),
        rot_tta=4,
        rev_flip_x=True,
    )
    scores = pred._score_oriented_stacks(
        fwd,
        rev,
        torch.tensor([1.0]),
        run_af=False,
        rot_tta_override=4,
    )
    p_rev = scores["p_all"]
    assert p_rev is not None
    # The reversed stack starts mirrored, then the sign>=0 final unflip restores
    # exactly the chart-frame Γ mask for every rotation view.
    got = p_rev[1, 0].squeeze() > 0.99
    torch.testing.assert_close(got, pat.bool())


def test_af_polarity_rescue_swaps_faces_without_double_mirroring() -> None:
    """An inverted AF side prediction swaps fwd/rev and leaves the Γ in chart pixels."""
    pat = torch.zeros((32, 32), dtype=torch.float32)
    pat[12 : 12 + _GAMMA.shape[0], 13 : 13 + _GAMMA.shape[1]] = _GAMMA
    # Before rescue the recto face is in rev's mirrored frame. Swapping without a
    # second flip and applying the negative effective-sign unflip must recover pat.
    fwd = pat.view(1, 1, 1, 32, 32).expand(1, 1, 21, 32, 32).clone()
    rev = pat.flip(-1).view(1, 1, 1, 32, 32).expand(1, 1, 21, 32, 32).clone()
    pred = _predictor(
        BackboneEntry("k", "koine", _PixelReader(), 1.0, label_smoothing=0.0),
        focus=_FocusStub(),
        af_polarity_rescue=True,
        rev_flip_x=True,
    )

    def _af(_x: torch.Tensor, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        dz = torch.zeros((_x.shape[0], 1, 32, 32), dtype=torch.float32)
        # fwd says strongly verso, rev says strongly recto, forcing the rescue swap.
        return dz, torch.tensor([-3.0, 3.0])

    def _refocus(
        x: torch.Tensor,
        *,
        run_af: bool,
        dz_extra: torch.Tensor | None = None,
        precomputed_af: tuple[torch.Tensor, torch.Tensor] | None = None,
        **_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        assert precomputed_af is not None
        dz, pol = precomputed_af
        return x[:, :, 2:19], dz.squeeze(1), pol

    pred._predict_af_offset = _af  # type: ignore[method-assign]
    pred._refocus_21_to_17 = _refocus  # type: ignore[method-assign]
    scores = pred._score_oriented_stacks(fwd, rev, torch.tensor([1.0]), run_af=True, rot_tta_override=1)
    got = scores["p_all"]
    assert got is not None
    torch.testing.assert_close((got[0, 0] > 0.99).squeeze(), pat.bool())
    assert bool(scores["pol_flipped"] is not None)


def test_focal_scout_applies_per_backbone_depth_offset() -> None:
    # A depth ramp gives a deterministic, nonzero change in scout evidence after
    # shifting the slab for the second backbone.
    x = torch.zeros((1, 1, 21, 32, 32), dtype=torch.float32)
    z = torch.arange(21, dtype=torch.float32)
    x[:] = torch.exp(-0.5 * ((z - 8.5) / 2.0).square()).view(1, 1, 21, 1, 1)
    base_kw = dict(
        focal_scout_offsets=(-2.0, 0.0, 2.0),
        focal_scout_mode="primary",
        focal_scout_smooth_sigma=0.0,
        focal_scout_max_dz=3.0,
        scout_blank_skip_thr=0.0,
    )
    p0 = _predictor(BackboneEntry("k0", "koine", _DepthReader(), 1.0, label_smoothing=0.0), **base_kw)
    p1 = _predictor(
        BackboneEntry("k1", "koine", _DepthReader(), 1.0, label_smoothing=0.0, depth_offset=1.5),
        **base_kw,
    )
    dz0 = p0._compute_focal_scout_dz(x)
    dz1 = p1._compute_focal_scout_dz(x)
    assert dz0.shape == dz1.shape == (1, 1, 32, 32)
    assert torch.isfinite(dz0).all() and torch.isfinite(dz1).all()
    assert not torch.allclose(dz0, dz1), "depth_offset must alter focal scout evidence"


def _fuse_scores(*, witness: torch.Tensor, raw: torch.Tensor | None = None) -> tuple[SheetChartPass, dict[str, torch.Tensor]]:
    ch = _chart(k=1)
    p_all = torch.full((2, 1, 32, 32), 0.1)
    p_all[0, 0, 15, 16] = 0.80
    p_all[1, 0, 15, 16] = 0.10
    scores: dict[str, torch.Tensor] = {
        "p_all": p_all,
        "p_koine": p_all.clone(),
        "p_nestor": p_all.clone(),
        "p_wit": witness,
    }
    if raw is not None:
        scores["p_resunet"] = raw
    return ch, scores


def test_use_witness_claims_false_ignores_witness_backbone() -> None:
    high_wit = torch.full((2, 1, 32, 32), 0.5)
    high_wit[0, 0, 15, 16] = 0.99
    low_wit = torch.full((2, 1, 32, 32), 0.5)
    low_wit[0, 0, 15, 16] = 0.01
    ch, s_hi = _fuse_scores(witness=high_wit)
    _, s_lo = _fuse_scores(witness=low_wit)
    legacy = _predictor(use_witness_claims=True)
    no_wit = _predictor(use_witness_claims=False)
    out_hi_legacy = legacy._fuse_sheet_photometry(ch, s_hi, heights_use=ch.heights, mode="p1_shares")
    out_lo_legacy = legacy._fuse_sheet_photometry(ch, s_lo, heights_use=ch.heights, mode="p1_shares")
    out_hi = no_wit._fuse_sheet_photometry(ch, s_hi, heights_use=ch.heights, mode="p1_shares")
    out_lo = no_wit._fuse_sheet_photometry(ch, s_lo, heights_use=ch.heights, mode="p1_shares")
    assert not torch.allclose(out_hi_legacy, out_lo_legacy)
    torch.testing.assert_close(out_hi, out_lo)


def test_raw_rescue_is_chiral_and_keeps_pure_families_clean() -> None:
    witness = torch.full((2, 1, 32, 32), 0.5)
    raw = torch.full((2, 1, 32, 32), 0.05)
    raw[0, 0, 15, 16] = 0.95
    raw[1, 0, 15, 16] = 0.05
    ch, scores = _fuse_scores(witness=witness, raw=raw)
    scores["p_resunet"] = raw
    # Keep the three-family consensus deliberately faint so the gated raw expert
    # has room to rescue the pixel instead of being hidden by an already-bright base.
    for key in ("p_all", "p_koine", "p_nestor"):
        scores[key][:, 0, 15, 16] = torch.tensor([0.20, 0.10])
    raw_entry = BackboneEntry("raw", "resunet3d", _WitnessReader(), 1.0, label_smoothing=0.0)
    base = _predictor(raw_entry, photometry_mode="chiral_pure_r40")
    rescue = _predictor(
        raw_entry,
        photometry_mode="chiral_pure_r40",
        raw_rescue_alpha=0.55,
        raw_rescue_chiral_tau=1.5,
        raw_rescue_prob_thr=0.35,
    )
    out_base = base._fuse_sheet_photometry(ch, scores, heights_use=ch.heights, mode="chiral_pure_r40")
    out_rescue = rescue._fuse_sheet_photometry(ch, scores, heights_use=ch.heights, mode="chiral_pure_r40")
    y, x = 15, 16
    assert float(out_rescue[0, y, x]) > float(out_base[0, y, x]) + 1.0e-4

    # Reversed or blank raw evidence cannot open the rescue gate.
    raw_rev = raw.flip(0)
    _, scores_rev = _fuse_scores(witness=witness, raw=raw_rev)
    scores_rev["p_resunet"] = raw_rev
    for key in ("p_all", "p_koine", "p_nestor"):
        scores_rev[key][:, 0, 15, 16] = torch.tensor([0.20, 0.10])
    out_rev = rescue._fuse_sheet_photometry(ch, scores_rev, heights_use=ch.heights, mode="chiral_pure_r40")
    assert float(out_rev[0, y, x]) <= float(out_base[0, y, x]) + 1.0e-5

    raw_blank = torch.full_like(raw, 0.05)
    _, scores_blank = _fuse_scores(witness=witness, raw=raw_blank)
    scores_blank["p_resunet"] = raw_blank
    for key in ("p_all", "p_koine", "p_nestor"):
        scores_blank[key][:, 0, 15, 16] = torch.tensor([0.20, 0.10])
    out_blank = rescue._fuse_sheet_photometry(ch, scores_blank, heights_use=ch.heights, mode="chiral_pure_r40")
    assert float(out_blank[0, y, x]) <= float(out_base[0, y, x]) + 1.0e-5


def test_raw_rescue_excludes_resunet_from_main_consensus() -> None:
    main = BackboneEntry("k", "koine", _ConstantReader(0.0), 0.5, label_smoothing=0.0)
    raw = BackboneEntry(
        "raw",
        "resunet3d",
        _ConstantReader(8.0),
        0.5,
        label_smoothing=0.0,
        input_norm="raw_ct200",
    )
    pred = _predictor(main, raw, raw_rescue_alpha=0.55)
    x = torch.zeros((1, 1, 21, 8, 8), dtype=torch.float32)
    raw_x = torch.full_like(x, 100.0)
    scores = pred._score_oriented_stacks(
        x,
        x,
        torch.tensor([1.0]),
        run_af=False,
        raw_fwd_21=raw_x,
        raw_rev_21=raw_x,
    )
    p_all = scores["p_all"]
    p_raw = scores["p_resunet"]
    assert p_all is not None and p_raw is not None
    # With rescue enabled, the high raw-CT expert cannot lift the pure main
    # consensus. The raw expert remains available in its own score tensor.
    assert torch.allclose(p_all, torch.full_like(p_all, 0.5), atol=1.0e-5)
    assert float(p_raw.mean()) > 0.99


def test_wave17_signature_contains_new_integration_flags() -> None:
    pred = _predictor(
        rev_flip_x=True,
        use_witness_claims=False,
        raw_rescue_alpha=0.55,
        raw_rescue_chiral_tau=1.5,
        raw_rescue_prob_thr=0.35,
    )
    sig = pred.config_signature()
    assert sig["rev_flip_x"] is True
    assert sig["use_witness_claims"] is False
    assert math.isclose(sig["raw_rescue_alpha"], 0.55)
    assert math.isclose(sig["raw_rescue_chiral_tau"], 1.5)
    assert math.isclose(sig["raw_rescue_prob_thr"], 0.35)
