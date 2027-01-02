"""Canonical single-source-of-truth `PeelFirstAutoFocus3DPredictor` builder from roster JSON.

Ensures bit-identical predictor construction across:
  - `scripts/infer_volume.py`
  - `scripts/verify_infer_volume_512_lpai.py`
  - `scripts/eval_stress_4scroll_lpai.py`
  - `scripts/eval_lockbox_3scroll_lpai.py`
  - `scripts/infer_volume.py`

Strictly fail-closed against non-compliant / unredistributable checkpoint markers
(`native.safetensors`, `reader-v5`, `kalamos-l`, `wsm-v1`, `ink96-im1`, etc.).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
    parse_focal_scout_offsets,
)

# Canonical 21-marker forbidden checkpoint / dataset blocklist (single source of truth;
# synced across infer_volume, download_weights, audit_submission_compliance,
# build_release_provenance, and compile_v4_master_disclosure — locked by test_release_packaging.py).
FORBIDDEN_CKPT_MARKERS: tuple[str, ...] = (
    "reader-v5",
    "reader_v5",
    "kalamos_l",
    "kalamos-l",
    "winding_surface_model_v1",
    "wsm_v1",
    "wsm-v1",
    "yupengtang/vesuvius-3d-ink",
    "ink96-im1",
    "native.safetensors",
    "paranke/vesuvius-surface-model-v2",
    "vesuvius-surface-model-v2",
    "vesuvius_surface_model_v2",
    "dinovol_v3_9.6um",
    "dinovol-v3-9.6um",
    "dinovol_v3",
    "dinovol-v3",
    "dinovol_9.6um",
    "dinovol-9.6um",
    "vesuvius-hard-negatives",
    "vesuvius_hard_negatives",
)
FORBIDDEN_CKPT_SHA256S: dict[str, str] = {
    "44e453692ecd7be215fbc74db9e1064679ebe4441e7c27a16e4e575a63f91def": (
        "banned url:null RectoInk native.safetensors"
    ),
    "61744bb29ff6ae1e8cdd16f6cb9cc19f86578fddcfd3c57ddc1738020ff3f181": (
        "superseded pre-purge w18m_kd_dual_d1 trained on unrecorded chen_*_hand Dreamskid zones (replaced by clean w18w_kd_dual_d1_clean)"
    ),
}

DEFAULT_V8_CHAMP_BACKBONES: tuple[dict[str, Any], ...] = (
    {"name": "ka_v4", "path": "ka_v4.safetensors", "weight": 0.25},
    {"name": "rectina_m6", "path": "rectina_m6_ckpt_020000.pth", "weight": 0.25},
    {"name": "v7_nestor_d_w30", "path": "v7_nestor_d_w30.safetensors", "weight": 0.17},
    {"name": "nestor_d1_w50", "path": "nestor_d1_w50.safetensors", "weight": 0.17},
    {"name": "v7_swin3d_w35", "path": "v7_swin3d_w35.safetensors", "weight": 0.16},
)

ROSTER_CFG_KEYS: tuple[str, ...] = (
    "fusion",
    "recal_mode",
    "photometry_mode",
    "chiral_agree_mode",
    "rival_margin",
    "tone_curve_tau",
    "geom_prob_floor",
    "aux_amp",
    "adaptive_aux_amp",
    "dropout_aux_amp",
    "aux_peak_radius",
    "anchor_pool_k",
    "anchor_close_scale",
    "flat_vx",
    "zero_vx",
    "voronoi_margin_vx",
    "voronoi_ramp_vx",
    "voronoi_sep_lo_vx",
    "voronoi_sep_hi_vx",
    "read_depth_shift",
    "af_write_scale",
    "fixed_height_shift",
    "max_write_dz_perp",
    "max_write_delta_h",
    "max_af_dz",
    "af_dz_smooth_sigma",
    "rot_tta",
    "aux_fast",
    "m7_slab",
    "m7_tta_views",
    "m7_contrast_mode",
    "atlas_batch_size",
    "sheet_batch_size",
    "resunet3d_batch_size",
    "apply_pitch_phase",
    "crest_lock",
    "crest_lock_max_shift",
    "gate_meanshift",
    "extrap_clamp_vx",
    "height_smooth_passes",
    "adaptive_dual_frame",
    "af_polarity_rescue",
    "af_polarity_thresh",
    "auto_no_umbilicus_pol_rescue",
    "grazing_polarity_cos_thr",
    "rev_flip_x",
    "use_witness_claims",
    "raw_rescue_alpha",
    "raw_rescue_chiral_tau",
    "raw_rescue_prob_thr",
    "border_pad_mode",
    "peel_mode",
    "ct_cue_alpha",
    "focal_scout_offsets",
    "focal_scout_mode",
    "focal_scout_smooth_sigma",
    "focal_scout_snap_scale",
    "focal_scout_max_dz",
    "focal_scout_sheet_mode",
    "focal_scout_sheet_prior",
    "focal_scout_neighbor_clamp",
    "scout_prepass_skip_thr",
    "scout_blank_skip_thr",
    "aux_dropout_only",
    "aux_dropout_min_dist",
    "aux_dropout_min_px",
    "aux_dropout_core_only",
    "aux_dropout_min_frac",
    "bridge_interior_holes",
    "bridge_max_radius_px",
    "bridge_min_clearance_vx",
    "bridge_min_ct",
    "soft_crack_support",
    "bridge_crack_px",
    "q4_weave_align",
    "q4_min_angle_deg",
    "q4_interp_mode",
    "q4_conf_thr",
    "q4_pad_px",
    "q4_align_recto_90",
    "compile_models",
    "compile_eager_max_batch",
    "masked_group_norm",
    "mgn_min_ok_frac",
    "mgn_encoder_only",
    "z_interp_mode",
    "chiral_pol_rescue_cos_thr",
    "chiral_pol_high_cos_mode",
    "fix_flipped_pitch_phase",
    "use_rival_claims",
    "chart_width",
    "use_aux_pass",
    "use_autofocus",
    "use_depth_field_writeback",
    "direct3d_mode",
    "snap_heights_with_af",
    "aff18_mode",
    "primary_peak_radius",
    "aff18_peak_radius",
    "aff18_ridge_bias",
    "aff18_smooth_ridge",
    "sheet_dedup_dist_vx",
    "sheet_merge_dist_vx",
    "sheet_min_keep_px",
    "atlas_ridge_bias",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def assert_compliant_checkpoint_path(
    path: str | Path,
    *,
    role: str = "checkpoint",
    check_sha256: bool = True,
) -> Path:
    """Fail-closed compliance check banning `FORBIDDEN_CKPT_MARKERS` & blocked SHA-256 hashes."""
    p = Path(path)
    low = str(p).lower()
    for bad in FORBIDDEN_CKPT_MARKERS:
        if bad in low:
            raise ValueError(
                f"Forbidden/non-compliant weight marker {bad!r} detected in {role} path: {p}"
            )
    if check_sha256 and p.is_file():
        sha = _sha256_file(p)
        if sha in FORBIDDEN_CKPT_SHA256S:
            raise ValueError(
                f"Forbidden checkpoint SHA-256 detected for {role} ({p.name}): {sha} "
                f"({FORBIDDEN_CKPT_SHA256S[sha]})"
            )
    return p


def resolve_roster_path(
    raw: str | Path,
    *,
    pfs_root: Path,
    weights_dir: Path | None = None,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a checkpoint token against absolute, JSON-relative, `weights_dir`, or `pfs_root`."""
    p = Path(raw)
    if p.is_absolute() or p.is_file():
        return p
    if base_dir is not None and (base_dir / p).is_file():
        return base_dir / p
    if weights_dir is not None and (weights_dir / p).is_file():
        return weights_dir / p
    if (pfs_root / p).is_file():
        return pfs_root / p
    if (pfs_root / "weights" / p).is_file():
        return pfs_root / "weights" / p
    return (weights_dir / p) if weights_dir is not None else (pfs_root / p)


def _coerce_slab_or_batch(val: Any) -> int | str:
    if isinstance(val, str) and val.strip().lower() == "auto":
        return "auto"
    return int(val)


def _coerce_scout_offsets(val: Any) -> tuple[float, ...]:
    if val is None or val == "" or val == []:
        return ()
    if isinstance(val, str):
        return parse_focal_scout_offsets(val)
    return tuple(float(v) for v in val)


def read_roster_json_name(roster_json: str | Path) -> str:
    """Return canonical display name from a roster JSON (`"name"` field or file stem)."""
    p = Path(roster_json)
    rdata = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(rdata, Mapping) and rdata.get("name"):
        return str(rdata["name"])
    return p.stem


def load_autofocus3d_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Any:
    """Load ANY compliant `AutoFocus3D` checkpoint (`v2`/`v3` 1-ch stride-16 or `v4` 2-ch stride-4/8) with `strict=True`."""
    from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

    fck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
    if not isinstance(sd_f, Mapping):
        raise ValueError(f"Invalid AutoFocus3D checkpoint format at {path}")
    if isinstance(fck, Mapping) and fck.get("in_ch") is not None:
        in_ch = int(fck["in_ch"])
    elif "stem.0.weight" in sd_f:
        in_ch = int(sd_f["stem.0.weight"].shape[1])
    else:
        in_ch = 1
    spatial_stride = (
        int(fck["spatial_stride"])
        if (isinstance(fck, Mapping) and fck.get("spatial_stride") is not None)
        else 16
    )
    max_shift = float(fck.get("max_shift", 5.5)) if isinstance(fck, Mapping) else 5.5
    mdl = AutoFocus3D(in_ch=in_ch, d_out=17, max_shift=max_shift, spatial_stride=spatial_stride)
    mdl.load_state_dict(sd_f, strict=True)
    return mdl.to(device).eval()


def parse_roster_spec(
    *,
    roster_json: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    preset: str = "v8_champ",
    pfs_root: str | Path | None = None,
    weights_dir: str | Path | None = None,
    m7_ckpt: str | Path | None = None,
    atlas_ckpt: str | Path | None = None,
    aff18_ckpt: str | Path | None = None,
    dinovol_ckpt: str | Path | None = None,
    focus_ckpt: str | Path | None = None,
    write_focus_ckpt: str | Path | None = None,
    geom_prob_floor_override: float | None = None,
    chiral_agree_mode_override: str | None = None,
    aux_amp_override: float | None = None,
    cfg_overrides: Mapping[str, Any] | None = None,
    fast_aux: bool = True,
    strict_aux_weights: bool = True,
    name_override: str | None = None,
) -> dict[str, Any]:
    """Parse, normalize, resolve paths, and enforce compliance on a canonical PeelFirst roster spec."""
    pfs = Path(pfs_root) if pfs_root is not None else Path(".")
    wdir = Path(weights_dir) if weights_dir is not None else (pfs / "weights")
    base_dir: Path | None = None
    default_name = str(preset)

    cfg: dict[str, Any] = {
        "fusion": "geom",
        "recal_mode": "softplus32_zero",
        "photometry_mode": "chiral_pure_r40",
        "tone_curve_tau": 0.0,
        "chiral_agree_mode": "pure_kn",
        "rival_margin": 0.65,
        "focal_scout_offsets": (-2.5, 0.0, 2.5),
        "focal_scout_mode": "dual_kn_chiral",
        "focal_scout_smooth_sigma": 7.0,
        "focal_scout_snap_scale": 0.35,
        "focal_scout_max_dz": 3.0,
        "focal_scout_sheet_mode": "off",
        "focal_scout_sheet_prior": 12.0,
        "focal_scout_neighbor_clamp": 0.0,
        "read_depth_shift": 0.5,
        "af_write_scale": 1.0,
        "fixed_height_shift": 0.20,
        "max_write_dz_perp": 0.0,
        "max_write_delta_h": 0.0,
        "max_af_dz": 1.6,
        "af_dz_smooth_sigma": 4.0,
        "flat_vx": 0.50,
        "zero_vx": 2.20,
        "voronoi_margin_vx": 0.0,
        "voronoi_ramp_vx": 0.0,
        "voronoi_sep_lo_vx": 2.5,
        "voronoi_sep_hi_vx": 3.5,
        "aux_amp": 0.49,
        "adaptive_aux_amp": False,
        "dropout_aux_amp": None,
        "aux_peak_radius": 7,
        "anchor_pool_k": 9,
        "anchor_close_scale": 1.0,
        "apply_pitch_phase": False,
        "crest_lock": False,
        "crest_lock_max_shift": 2.5,
        "gate_meanshift": True,
        "extrap_clamp_vx": 0.0,
        "height_smooth_passes": 0,
        "adaptive_dual_frame": True,
        "af_polarity_rescue": True,
        "af_polarity_thresh": 2.0,
        "auto_no_umbilicus_pol_rescue": True,
        "grazing_polarity_cos_thr": 0.0,
        "rev_flip_x": False,
        "use_witness_claims": True,
        "raw_rescue_alpha": 0.0,
        "raw_rescue_chiral_tau": 1.5,
        "raw_rescue_prob_thr": 0.35,
        "border_pad_mode": "inpaint6",
        "peel_mode": "standard",
        "ct_cue_alpha": 0.0,
        "rot_tta": 2,
        "geom_prob_floor": 1.0e-4,
        "aux_fast": bool(fast_aux),
        "atlas_batch_size": "auto" if fast_aux else 4,
        "sheet_batch_size": 16,
        "resunet3d_batch_size": 8,
        "m7_slab": "auto" if fast_aux else 32,
        "m7_tta_views": 2,
        "m7_contrast_mode": "raw",
        "scout_prepass_skip_thr": 0.0,
        "scout_blank_skip_thr": 0.0,
        "aux_dropout_only": False,
        "aux_dropout_min_dist": 1.50,
        "aux_dropout_min_px": 64,
        "aux_dropout_core_only": False,
        "aux_dropout_min_frac": 0.0,
        "bridge_interior_holes": False,
        "bridge_max_radius_px": 10,
        "bridge_min_clearance_vx": 5.0,
        "bridge_min_ct": 35.0,
        "soft_crack_support": False,
        "bridge_crack_px": 0,
        "q4_weave_align": False,
        "q4_min_angle_deg": 8.0,
        "q4_interp_mode": "bicubic",
        "q4_conf_thr": 0.15,
        "q4_pad_px": 16,
        "q4_align_recto_90": False,
        "compile_models": False,
        "compile_eager_max_batch": 8,
        "masked_group_norm": False,
        "mgn_min_ok_frac": 0.0,
        "mgn_encoder_only": False,
        "z_interp_mode": "bilinear",
        "chiral_pol_rescue_cos_thr": 0.0,
        "chiral_pol_high_cos_mode": "off",
        "fix_flipped_pitch_phase": False,
        "use_rival_claims": True,
        "chart_width": 224,
        "use_aux_pass": True,
        "use_autofocus": True,
        "use_depth_field_writeback": False,
        "direct3d_mode": "off",
        "snap_heights_with_af": True,
        "aff18_mode": "off",
        "primary_peak_radius": None,
        "aff18_peak_radius": 2,
        "aff18_ridge_bias": 0.10,
        "aff18_smooth_ridge": False,
        "sheet_dedup_dist_vx": 2.6,
        "sheet_merge_dist_vx": 1.8,
        "sheet_min_keep_px": 1200,
        "atlas_ridge_bias": 0.22,
    }
    if preset == "v7_champ":
        cfg["recal_mode"] = "softplus32"
        cfg["photometry_mode"] = "chiral_pure"

    m7_raw: str | Path = m7_ckpt if m7_ckpt is not None else "surface_m7_nnunet_fold0_best.pth"
    atlas_raw: str | Path | None = atlas_ckpt if atlas_ckpt is not None else "atlas-mini-h-3DINKOK.safetensors"
    aff18_raw: str | Path | None = aff18_ckpt
    dinovol_raw: str | Path | None = (
        dinovol_ckpt if dinovol_ckpt is not None else "g256_compass_qknorm_checkpoint_step_781000.pt"
    )
    focus_raw: str | Path | None = focus_ckpt if focus_ckpt is not None else "autofocus3d_v2.pt"
    write_focus_raw: str | Path | None = write_focus_ckpt

    roster_specs: list[dict[str, Any]]
    roster_source: str | None = None
    if roster_json is not None:
        if isinstance(roster_json, (str, Path)):
            rj_path = Path(roster_json)
            roster_source = str(rj_path)
            base_dir = rj_path.parent
            default_name = rj_path.stem
            rdata: Any = json.loads(rj_path.read_text(encoding="utf-8"))
        else:
            rdata = roster_json

        if isinstance(rdata, list) or (isinstance(rdata, Sequence) and not isinstance(rdata, (str, bytes, Mapping))):
            roster_specs = [dict(sp) for sp in rdata]
        elif isinstance(rdata, Mapping):
            if rdata.get("name"):
                default_name = str(rdata["name"])
            roster_specs = [dict(sp) for sp in (rdata.get("backbones") or [])]
            if m7_ckpt is None and rdata.get("m7_ckpt"):
                m7_raw = str(rdata["m7_ckpt"])
            if atlas_ckpt is None and "atlas_ckpt" in rdata:
                atlas_raw = None if rdata["atlas_ckpt"] is None else str(rdata["atlas_ckpt"])
            if aff18_ckpt is None and "aff18_ckpt" in rdata:
                aff18_raw = None if rdata["aff18_ckpt"] is None else str(rdata["aff18_ckpt"])
            if dinovol_ckpt is None and "dinovol_ckpt" in rdata:
                dinovol_raw = None if rdata["dinovol_ckpt"] is None else str(rdata["dinovol_ckpt"])
            if focus_ckpt is None and "focus_ckpt" in rdata:
                focus_raw = None if rdata["focus_ckpt"] is None else str(rdata["focus_ckpt"])
            if write_focus_ckpt is None and "write_focus_ckpt" in rdata:
                write_focus_raw = None if rdata["write_focus_ckpt"] is None else str(rdata["write_focus_ckpt"])
            for k in ROSTER_CFG_KEYS:
                if k in rdata:
                    cfg[k] = rdata[k]
        else:
            raise TypeError(f"Unsupported roster_json payload type: {type(rdata).__name__}")
    else:
        roster_specs = [dict(sp) for sp in DEFAULT_V8_CHAMP_BACKBONES]

    if not roster_specs:
        raise ValueError("Roster specification must contain at least one backbone entry.")

    if geom_prob_floor_override is not None:
        cfg["geom_prob_floor"] = float(geom_prob_floor_override)
    if chiral_agree_mode_override is not None:
        cfg["chiral_agree_mode"] = str(chiral_agree_mode_override)
    if aux_amp_override is not None:
        cfg["aux_amp"] = float(aux_amp_override)

    cfg["focal_scout_offsets"] = _coerce_scout_offsets(cfg["focal_scout_offsets"])
    cfg["m7_slab"] = _coerce_slab_or_batch(cfg["m7_slab"])
    cfg["atlas_batch_size"] = _coerce_slab_or_batch(cfg["atlas_batch_size"])
    cfg["m7_tta_views"] = int(cfg["m7_tta_views"])
    cfg["m7_contrast_mode"] = str(cfg["m7_contrast_mode"])
    from vesuvius3d.geometry.surface_m7 import M7_CONTRAST_MODES

    if cfg["m7_contrast_mode"] not in M7_CONTRAST_MODES:
        raise ValueError(
            f"m7_contrast_mode must be one of {M7_CONTRAST_MODES}, got {cfg['m7_contrast_mode']!r}"
        )
    if cfg["m7_contrast_mode"] != "raw" and cfg["m7_tta_views"] != 4:
        raise ValueError(
            f"m7_contrast_mode={cfg['m7_contrast_mode']!r} requires m7_tta_views=4, got {cfg['m7_tta_views']!r}"
        )
    cfg["sheet_batch_size"] = int(cfg["sheet_batch_size"])
    cfg["resunet3d_batch_size"] = int(cfg["resunet3d_batch_size"])
    cfg["rival_margin"] = float(cfg["rival_margin"])
    cfg["af_polarity_thresh"] = float(cfg["af_polarity_thresh"])
    cfg["crest_lock"] = bool(cfg["crest_lock"])
    cfg["crest_lock_max_shift"] = float(cfg["crest_lock_max_shift"])
    if not math.isfinite(cfg["crest_lock_max_shift"]) or cfg["crest_lock_max_shift"] < 0.0:
        raise ValueError(
            f"crest_lock_max_shift must be finite and >= 0.0 (got {cfg['crest_lock_max_shift']!r})"
        )
    cfg["rot_tta"] = int(cfg["rot_tta"])
    cfg["max_write_dz_perp"] = float(cfg["max_write_dz_perp"])
    cfg["max_write_delta_h"] = float(cfg["max_write_delta_h"])
    cfg["grazing_polarity_cos_thr"] = float(cfg["grazing_polarity_cos_thr"])
    cfg["voronoi_margin_vx"] = float(cfg["voronoi_margin_vx"])
    cfg["voronoi_ramp_vx"] = float(cfg["voronoi_ramp_vx"])
    cfg["voronoi_sep_lo_vx"] = float(cfg["voronoi_sep_lo_vx"])
    cfg["voronoi_sep_hi_vx"] = float(cfg["voronoi_sep_hi_vx"])
    cfg["adaptive_aux_amp"] = bool(cfg["adaptive_aux_amp"])
    cfg["dropout_aux_amp"] = None if cfg["dropout_aux_amp"] is None else float(cfg["dropout_aux_amp"])
    cfg["aux_peak_radius"] = int(cfg["aux_peak_radius"])
    cfg["anchor_pool_k"] = int(cfg["anchor_pool_k"])
    cfg["anchor_close_scale"] = float(cfg["anchor_close_scale"])
    cfg["auto_no_umbilicus_pol_rescue"] = bool(cfg["auto_no_umbilicus_pol_rescue"])
    cfg["aff18_mode"] = str(cfg["aff18_mode"])
    if cfg["aff18_mode"] not in ("off", "union_dedup", "anchor_dedup"):
        raise ValueError(
            f"aff18_mode must be one of ('off', 'union_dedup', 'anchor_dedup'), got {cfg['aff18_mode']!r}"
        )
    cfg["primary_peak_radius"] = None if cfg["primary_peak_radius"] is None else int(cfg["primary_peak_radius"])
    cfg["aff18_peak_radius"] = int(cfg["aff18_peak_radius"])
    cfg["aff18_ridge_bias"] = float(cfg["aff18_ridge_bias"])
    cfg["aff18_smooth_ridge"] = bool(cfg["aff18_smooth_ridge"])
    cfg["sheet_dedup_dist_vx"] = float(cfg["sheet_dedup_dist_vx"])
    cfg["sheet_merge_dist_vx"] = float(cfg["sheet_merge_dist_vx"])
    cfg["sheet_min_keep_px"] = int(cfg["sheet_min_keep_px"])
    cfg["atlas_ridge_bias"] = float(cfg["atlas_ridge_bias"])
    _hsp = cfg["height_smooth_passes"]
    if isinstance(_hsp, bool) or not isinstance(_hsp, int) or _hsp < 0 or _hsp > 4:
        raise ValueError(f"height_smooth_passes must be an int in [0, 4] (got {_hsp!r})")
    cfg["height_smooth_passes"] = _hsp
    if cfg["dropout_aux_amp"] is not None and (
        not math.isfinite(cfg["dropout_aux_amp"]) or cfg["dropout_aux_amp"] < 0.0 or cfg["dropout_aux_amp"] > 1.0
    ):
        raise ValueError(f"dropout_aux_amp must be finite in [0.0, 1.0] (got {cfg['dropout_aux_amp']!r})")
    if cfg["aux_peak_radius"] < 4 or cfg["aux_peak_radius"] > 32:
        raise ValueError(f"aux_peak_radius must be in [4, 32] (got {cfg['aux_peak_radius']!r})")
    if cfg["anchor_pool_k"] < 1 or (cfg["anchor_pool_k"] % 2) == 0:
        raise ValueError(f"anchor_pool_k must be a positive odd int (got {cfg['anchor_pool_k']!r})")
    if (
        not math.isfinite(cfg["anchor_close_scale"])
        or cfg["anchor_close_scale"] < 0.0
        or cfg["anchor_close_scale"] > 1.0
    ):
        raise ValueError(f"anchor_close_scale must be finite in [0.0, 1.0] (got {cfg['anchor_close_scale']!r})")
    if not math.isfinite(cfg["voronoi_margin_vx"]) or cfg["voronoi_margin_vx"] < 0.0:
        raise ValueError(f"voronoi_margin_vx must be finite and >= 0.0 (got {cfg['voronoi_margin_vx']!r})")
    if not math.isfinite(cfg["voronoi_ramp_vx"]) or cfg["voronoi_ramp_vx"] < 0.0:
        raise ValueError(f"voronoi_ramp_vx must be finite and >= 0.0 (got {cfg['voronoi_ramp_vx']!r})")
    if not math.isfinite(cfg["voronoi_sep_lo_vx"]) or cfg["voronoi_sep_lo_vx"] <= 0.0:
        raise ValueError(f"voronoi_sep_lo_vx must be finite and > 0.0 (got {cfg['voronoi_sep_lo_vx']!r})")
    if not math.isfinite(cfg["voronoi_sep_hi_vx"]) or cfg["voronoi_sep_hi_vx"] < cfg["voronoi_sep_lo_vx"]:
        raise ValueError(
            f"voronoi_sep_hi_vx must be finite and >= voronoi_sep_lo_vx (got {cfg['voronoi_sep_hi_vx']!r})"
        )
    if (cfg["voronoi_margin_vx"] > 0.0 or cfg["voronoi_ramp_vx"] > 0.0) and (
        cfg["voronoi_margin_vx"] >= 0.5 * cfg["voronoi_sep_lo_vx"]
    ):
        raise ValueError(
            f"voronoi_margin_vx ({cfg['voronoi_margin_vx']}) must be < 0.5 * voronoi_sep_lo_vx "
            f"({0.5 * cfg['voronoi_sep_lo_vx']:.3f})"
        )
    if not math.isfinite(cfg["max_write_dz_perp"]) or cfg["max_write_dz_perp"] < 0.0:
        raise ValueError(f"max_write_dz_perp must be finite and >= 0.0 (got {cfg['max_write_dz_perp']!r})")
    if not math.isfinite(cfg["max_write_delta_h"]) or cfg["max_write_delta_h"] < 0.0:
        raise ValueError(f"max_write_delta_h must be finite and >= 0.0 (got {cfg['max_write_delta_h']!r})")
    if (
        not math.isfinite(cfg["grazing_polarity_cos_thr"])
        or cfg["grazing_polarity_cos_thr"] < 0.0
        or cfg["grazing_polarity_cos_thr"] > 1.0
    ):
        raise ValueError(
            f"grazing_polarity_cos_thr must be finite in [0.0, 1.0] (got {cfg['grazing_polarity_cos_thr']!r})"
        )
    if not math.isfinite(cfg["rival_margin"]) or cfg["rival_margin"] < 0.0:
        raise ValueError(f"rival_margin must be finite and >= 0.0 (got {cfg['rival_margin']!r})")
    if not math.isfinite(cfg["af_polarity_thresh"]) or cfg["af_polarity_thresh"] < 0.0:
        raise ValueError(f"af_polarity_thresh must be finite and >= 0.0 (got {cfg['af_polarity_thresh']!r})")
    if cfg["resunet3d_batch_size"] < 1:
        raise ValueError(
            f"resunet3d_batch_size must be >= 1 (got {cfg['resunet3d_batch_size']!r})"
        )

    m7_path = assert_compliant_checkpoint_path(
        resolve_roster_path(m7_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir),
        role="m7_ckpt",
    )
    atlas_path = (
        assert_compliant_checkpoint_path(
            resolve_roster_path(atlas_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir),
            role="atlas_ckpt",
        )
        if atlas_raw
        else None
    )
    aff18_path = (
        assert_compliant_checkpoint_path(
            resolve_roster_path(aff18_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir),
            role="aff18_ckpt",
        )
        if aff18_raw
        else None
    )
    if cfg["aff18_mode"] != "off" and aff18_path is None:
        raise ValueError(
            f"Roster specifies aff18_mode={cfg['aff18_mode']!r} but aff18_ckpt is null/omitted "
            "(set aff18_ckpt or set aff18_mode='off')"
        )
    dinovol_path = (
        assert_compliant_checkpoint_path(
            resolve_roster_path(dinovol_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir),
            role="dinovol_ckpt",
        )
        if dinovol_raw
        else None
    )
    focus_path: Path | None = None
    if focus_raw:
        fp = resolve_roster_path(focus_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir)
        if not strict_aux_weights and not fp.is_file() and str(focus_raw) == "autofocus3d_v2.pt":
            alt = pfs / "runs" / "koine_af_s1_v2_full" / "latest.pt"
            if alt.is_file():
                fp = alt
        focus_path = assert_compliant_checkpoint_path(fp, role="focus_ckpt")

    write_focus_path: Path | None = None
    if write_focus_raw:
        wfp = resolve_roster_path(write_focus_raw, pfs_root=pfs, weights_dir=wdir, base_dir=base_dir)
        write_focus_path = assert_compliant_checkpoint_path(wfp, role="write_focus_ckpt")

    resolved_backbones: list[dict[str, Any]] = []
    for idx, sp in enumerate(roster_specs):
        if "path" not in sp or not sp["path"]:
            raise ValueError(f"Backbone spec #{idx} is missing required 'path'")
        wt = float(sp.get("weight", 0.0))
        if not math.isfinite(wt) or wt <= 0.0:
            raise ValueError(f"Backbone spec #{idx} ({sp['path']}) must have finite weight > 0, got {wt!r}")
        ck_p = assert_compliant_checkpoint_path(
            resolve_roster_path(str(sp["path"]), pfs_root=pfs, weights_dir=wdir, base_dir=base_dir),
            role=f"backbone[{idx}]",
        )
        item = dict(sp)
        item["resolved_path"] = ck_p
        item["weight"] = wt
        if item.get("depth_offset") is not None:
            item["depth_offset"] = float(item["depth_offset"])
        if item.get("input_norm") is not None:
            in_norm_s = str(item["input_norm"])
            if in_norm_s not in ("fast_mad", "raw_ct200", "dual_mad_raw200"):
                raise ValueError(
                    f"Backbone spec #{idx} input_norm must be 'fast_mad', 'raw_ct200', or 'dual_mad_raw200' "
                    f"(got {in_norm_s!r})"
                )
            item["input_norm"] = in_norm_s
        if item.get("rot_tta_override") is not None:
            rto = int(item["rot_tta_override"])
            if rto not in (1, 2, 4):
                raise ValueError(f"Backbone spec #{idx} rot_tta_override must be 1, 2, or 4 (got {rto!r})")
            item["rot_tta_override"] = rto
        resolved_backbones.append(item)

    return {
        "name": str(name_override) if name_override else default_name,
        "preset": str(preset),
        "roster_json": roster_source,
        "m7_ckpt": m7_path,
        "atlas_ckpt": atlas_path,
        "aff18_ckpt": aff18_path,
        "dinovol_ckpt": dinovol_path,
        "focus_ckpt": focus_path,
        "write_focus_ckpt": write_focus_path,
        "predictor_cfg": cfg,
        "backbones": resolved_backbones,
    }


def build_peelfirst_from_roster_json(
    *,
    roster_json: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    preset: str = "v8_champ",
    pfs_root: str | Path | None = None,
    weights_dir: str | Path | None = None,
    m7_ckpt: str | Path | None = None,
    atlas_ckpt: str | Path | None = None,
    aff18_ckpt: str | Path | None = None,
    dinovol_ckpt: str | Path | None = None,
    focus_ckpt: str | Path | None = None,
    write_focus_ckpt: str | Path | None = None,
    voxel_um: float = 9.0,
    device: str | torch.device = "cuda",
    geom_prob_floor_override: float | None = None,
    chiral_agree_mode_override: str | None = None,
    aux_amp_override: float | None = None,
    cfg_overrides: Mapping[str, Any] | None = None,
    fast_aux: bool = True,
    strict_aux_weights: bool = True,
    name_override: str | None = None,
    # Optional loader overrides for fast CPU unit tests without real checkpoints
    m7_loader: Callable[..., Any] | None = None,
    atlas_loader: Callable[..., Any] | None = None,
    aff18_loader: Callable[..., Any] | None = None,
    focus_loader: Callable[..., Any] | None = None,
    backbone_loader: Callable[..., tuple[torch.nn.Module, dict[str, Any]]] | None = None,
) -> tuple[PeelFirstAutoFocus3DPredictor, dict[str, Any]]:
    """Build a canonical, compliance-checked `PeelFirstAutoFocus3DPredictor` from a roster JSON spec."""
    parsed = parse_roster_spec(
        roster_json=roster_json,
        preset=preset,
        pfs_root=pfs_root,
        weights_dir=weights_dir,
        m7_ckpt=m7_ckpt,
        atlas_ckpt=atlas_ckpt,
        aff18_ckpt=aff18_ckpt,
        dinovol_ckpt=dinovol_ckpt,
        focus_ckpt=focus_ckpt,
        write_focus_ckpt=write_focus_ckpt,
        geom_prob_floor_override=geom_prob_floor_override,
        chiral_agree_mode_override=chiral_agree_mode_override,
        aux_amp_override=aux_amp_override,
        fast_aux=fast_aux,
        strict_aux_weights=strict_aux_weights,
        name_override=name_override,
    )
    cfg = dict(parsed["predictor_cfg"])
    if cfg_overrides:
        for k_ov, v_ov in cfg_overrides.items():
            if v_ov is not None:
                cfg[k_ov] = v_ov
        from vesuvius3d.geometry.surface_m7 import M7_CONTRAST_MODES

        cfg["m7_tta_views"] = int(cfg["m7_tta_views"])
        cfg["m7_contrast_mode"] = str(cfg["m7_contrast_mode"])
        if cfg["m7_contrast_mode"] not in M7_CONTRAST_MODES:
            raise ValueError(
                f"m7_contrast_mode must be one of {M7_CONTRAST_MODES}, got {cfg['m7_contrast_mode']!r}"
            )
        if cfg["m7_contrast_mode"] != "raw" and cfg["m7_tta_views"] != 4:
            raise ValueError(
                f"m7_contrast_mode={cfg['m7_contrast_mode']!r} requires m7_tta_views=4, got {cfg['m7_tta_views']!r}"
            )
    dev_str = str(device)
    dev = torch.device(dev_str if (dev_str != "cuda" or torch.cuda.is_available()) else "cpu")

    m7_path: Path = parsed["m7_ckpt"]
    if m7_loader is not None:
        import inspect

        sig_m7 = inspect.signature(m7_loader)
        has_cm = "contrast_mode" in sig_m7.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_m7.parameters.values()
        )
        if has_cm:
            m7 = m7_loader(
                m7_path,
                device=dev,
                slab=cfg["m7_slab"],
                tta_views=cfg["m7_tta_views"],
                contrast_mode=cfg["m7_contrast_mode"],
            )
            if cfg["m7_contrast_mode"] != "raw" and str(getattr(m7, "contrast_mode", "raw")) != cfg["m7_contrast_mode"]:
                raise ValueError(
                    f"Custom m7_loader ignored contrast_mode={cfg['m7_contrast_mode']!r} "
                    f"(returned contrast_mode={getattr(m7, 'contrast_mode', 'raw')!r})"
                )
        elif cfg["m7_contrast_mode"] != "raw":
            raise TypeError(
                f"Custom m7_loader does not accept contrast_mode={cfg['m7_contrast_mode']!r}"
            )
        else:
            m7 = m7_loader(m7_path, device=dev, slab=cfg["m7_slab"], tta_views=cfg["m7_tta_views"])
    else:
        if not m7_path.is_file():
            raise FileNotFoundError(f"Roster specifies m7_ckpt={m7_path} which does not exist on disk")
        from vesuvius3d.geometry.surface_m7 import SurfaceM7Inference, default_cuda_amp_dtype

        m7 = SurfaceM7Inference.from_checkpoint(
            m7_path,
            device=dev,
            dtype=default_cuda_amp_dtype(dev),
            slab=cfg["m7_slab"],
            slab_encoder=True,
            tta=True,
            tta_views=cfg["m7_tta_views"],
            contrast_mode=cfg["m7_contrast_mode"],
        )

    atlas_path: Path | None = parsed["atlas_ckpt"]
    dinovol_path: Path | None = parsed["dinovol_ckpt"]
    atlas_mdl: Any = None
    if atlas_path is not None:
        if atlas_loader is not None:
            bb_arg = dinovol_path if dinovol_path is not None else None
            atlas_mdl = atlas_loader(atlas_path, backbone_path=bb_arg, device=dev)
        elif atlas_path.is_file():
            if dinovol_path is not None and not dinovol_path.is_file():
                if strict_aux_weights:
                    raise FileNotFoundError(
                        f"Roster specifies dinovol_ckpt={dinovol_path} which does not exist on disk "
                        "(pass strict_aux_weights=False or set dinovol_ckpt=null to disable)"
                    )
                bb_arg = None
            else:
                bb_arg = dinovol_path
            from vesuvius3d.geometry.atlas_minih import AtlasMiniHModel

            atlas_mdl = AtlasMiniHModel.from_pretrained(
                weights_path=atlas_path,
                backbone_path=bb_arg,
                device=dev,
            )
            atlas_mdl.eval()
        elif strict_aux_weights:
            raise FileNotFoundError(
                f"Roster specifies atlas_ckpt={atlas_path} which does not exist on disk "
                "(pass strict_aux_weights=False or set atlas_ckpt=null to disable AtlasMiniH)"
            )
    elif dinovol_path is not None and backbone_loader is None and strict_aux_weights and not dinovol_path.is_file():
        raise FileNotFoundError(
            f"Roster specifies dinovol_ckpt={dinovol_path} which does not exist on disk "
            "(pass strict_aux_weights=False or set dinovol_ckpt=null to disable)"
        )

    focus_path: Path | None = parsed["focus_ckpt"]
    aff18_path: Path | None = parsed["aff18_ckpt"]
    aff18_mdl: Any = None
    if aff18_path is not None and str(cfg["aff18_mode"]) != "off":
        if aff18_loader is not None:
            aff18_mdl = aff18_loader(aff18_path, device=dev)
        elif aff18_path.is_file():
            from vesuvius3d.geometry.clean_aff18_open import load_clean_aff18_open

            aff18_mdl = load_clean_aff18_open(aff18_path, device=dev, strict=True)
        elif strict_aux_weights:
            raise FileNotFoundError(
                f"Roster specifies aff18_ckpt={aff18_path} which does not exist on disk "
                "(pass strict_aux_weights=False or set aff18_ckpt=null to disable Clean-Aff18-Open)"
            )
    focus_mdl: Any = None
    if focus_path is not None:
        if focus_loader is not None:
            focus_mdl = focus_loader(focus_path, device=dev)
        elif focus_path.is_file():
            focus_mdl = load_autofocus3d_checkpoint(focus_path, device=dev)
        elif strict_aux_weights:
            raise FileNotFoundError(
                f"Roster specifies focus_ckpt={focus_path} which does not exist on disk "
                "(pass strict_aux_weights=False or set focus_ckpt=null to disable AutoFocus3D)"
            )

    write_focus_path: Path | None = parsed["write_focus_ckpt"]
    write_focus_mdl: Any = None
    if write_focus_path is not None:
        if focus_loader is not None:
            write_focus_mdl = focus_loader(write_focus_path, device=dev)
        elif write_focus_path.is_file():
            write_focus_mdl = load_autofocus3d_checkpoint(write_focus_path, device=dev)
        elif strict_aux_weights:
            raise FileNotFoundError(
                f"Roster specifies write_focus_ckpt={write_focus_path} which does not exist on disk "
                "(pass strict_aux_weights=False or set write_focus_ckpt=null to disable decoupled write_focus)"
            )

    if backbone_loader is None:
        from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone

        def _default_bk_loader(ck_p: Path, *, device: torch.device, dinovol_backbone_path: Path | None) -> tuple[torch.nn.Module, dict[str, Any]]:
            return load_any_compliant_backbone(
                str(ck_p),
                device=device,
                dinovol_backbone_path=dinovol_backbone_path,
                strict=True,
            )

        bk_loader_fn = _default_bk_loader
    else:
        bk_loader_fn = backbone_loader

    bb_dinovol = dinovol_path if (dinovol_path is not None and (backbone_loader is not None or dinovol_path.is_file())) else None
    entries: list[BackboneEntry] = []
    resolved_roster_meta: list[dict[str, Any]] = []
    for sp in parsed["backbones"]:
        ck_p: Path = sp["resolved_path"]
        mdl, meta = bk_loader_fn(ck_p, device=dev, dinovol_backbone_path=bb_dinovol)
        arch = str(meta.get("arch", "")).lower()
        fam = sp.get("family")
        if fam is None:
            if arch.startswith("paranke_"):
                fam = "resunet3d"
            elif arch.startswith("swin3d"):
                fam = "swin3d"
            elif arch.startswith("nestor_"):
                fam = "nestor"
            elif arch.startswith("convnext"):
                fam = "convnext"
            elif arch.startswith("dinovol"):
                fam = "vit"
            else:
                fam = "koine"
        if "label_smoothing" in meta and meta["label_smoothing"] is not None:
            default_ls = float(meta["label_smoothing"])
        else:
            default_ls = 0.0 if fam in ("resunet3d", "vit") else (
                2.0 * float(meta["target_lo"]) if (fam == "convnext" and "target_lo" in meta) else (0.04 if fam == "convnext" else 0.5)
            )
        default_norm = str(meta.get("input_norm", "raw_ct200" if fam == "resunet3d" else "fast_mad"))
        default_wit = (fam == "koine") and bool(meta.get("use_witness", hasattr(mdl, "forward_with_witness")))
        ls_val = default_ls if sp.get("label_smoothing") is None else float(sp["label_smoothing"])
        wit_val = default_wit if sp.get("use_witness") is None else bool(sp["use_witness"])
        norm_val = default_norm if sp.get("input_norm") is None else str(sp["input_norm"])
        doff_val = 0.0 if sp.get("depth_offset") is None else float(sp["depth_offset"])
        nm_val = ck_p.stem if not sp.get("name") else str(sp["name"])
        entry = BackboneEntry(
            name=nm_val,
            family=fam,  # type: ignore[arg-type]
            model=mdl,
            weight=float(sp["weight"]),
            label_smoothing=ls_val,
            use_witness=wit_val,
            input_norm=norm_val,  # type: ignore[arg-type]
            depth_offset=doff_val,
            rot_tta_override=(None if sp.get("rot_tta_override") is None else int(sp["rot_tta_override"])),
        )
        entries.append(entry)
        resolved_roster_meta.append({
            "name": entry.name,
            "path": str(ck_p),
            "family": entry.family,
            "weight": entry.weight,
            "label_smoothing": entry.label_smoothing,
            "use_witness": entry.use_witness,
            "input_norm": entry.input_norm,
            "depth_offset": entry.depth_offset,
            "rot_tta_override": entry.rot_tta_override,
        })

    predictor = PeelFirstAutoFocus3DPredictor(
        m7=m7,
        atlas_model=atlas_mdl,
        aff18_model=aff18_mdl,
        aff18_mode=str(cfg["aff18_mode"]),  # type: ignore[arg-type]
        primary_peak_radius=cfg["primary_peak_radius"],
        aff18_peak_radius=int(cfg["aff18_peak_radius"]),
        aff18_ridge_bias=float(cfg["aff18_ridge_bias"]),
        aff18_smooth_ridge=bool(cfg["aff18_smooth_ridge"]),
        sheet_dedup_dist_vx=float(cfg["sheet_dedup_dist_vx"]),
        sheet_merge_dist_vx=float(cfg["sheet_merge_dist_vx"]),
        sheet_min_keep_px=int(cfg["sheet_min_keep_px"]),
        atlas_ridge_bias=float(cfg["atlas_ridge_bias"]),
        backbones=entries,
        focus=focus_mdl,
        write_focus=write_focus_mdl,
        name=parsed["name"],
        voxel_um=float(voxel_um),
        use_aux_pass=bool(cfg["use_aux_pass"]),
        use_autofocus=bool(cfg["use_autofocus"]),
        use_depth_field_writeback=bool(cfg["use_depth_field_writeback"]),
        direct3d_mode=str(cfg["direct3d_mode"]),
        snap_heights_with_af=bool(cfg["snap_heights_with_af"]),
        fusion=cfg["fusion"],
        geom_prob_floor=float(cfg["geom_prob_floor"]),
        recal_mode=cfg["recal_mode"],
        photometry_mode=cfg["photometry_mode"],
        chiral_agree_mode=cfg["chiral_agree_mode"],
        rival_margin=float(cfg["rival_margin"]),
        tone_curve_tau=float(cfg["tone_curve_tau"]),
        focal_scout_offsets=tuple(float(v) for v in cfg["focal_scout_offsets"]),
        focal_scout_mode=cfg["focal_scout_mode"],
        focal_scout_smooth_sigma=float(cfg["focal_scout_smooth_sigma"]),
        focal_scout_snap_scale=float(cfg["focal_scout_snap_scale"]),
        focal_scout_max_dz=float(cfg["focal_scout_max_dz"]),
        focal_scout_sheet_mode=str(cfg["focal_scout_sheet_mode"]),  # type: ignore[arg-type]
        focal_scout_sheet_prior=float(cfg["focal_scout_sheet_prior"]),
        focal_scout_neighbor_clamp=float(cfg["focal_scout_neighbor_clamp"]),
        scout_prepass_skip_thr=float(cfg["scout_prepass_skip_thr"]),
        scout_blank_skip_thr=float(cfg["scout_blank_skip_thr"]),
        aux_dropout_only=bool(cfg["aux_dropout_only"]),
        aux_dropout_min_dist=float(cfg["aux_dropout_min_dist"]),
        aux_dropout_min_px=int(cfg["aux_dropout_min_px"]),
        aux_dropout_core_only=bool(cfg["aux_dropout_core_only"]),
        aux_dropout_min_frac=float(cfg["aux_dropout_min_frac"]),
        bridge_interior_holes=bool(cfg["bridge_interior_holes"]),
        bridge_max_radius_px=int(cfg["bridge_max_radius_px"]),
        bridge_min_clearance_vx=float(cfg["bridge_min_clearance_vx"]),
        bridge_min_ct=float(cfg["bridge_min_ct"]),
        soft_crack_support=bool(cfg["soft_crack_support"]),
        bridge_crack_px=int(cfg["bridge_crack_px"]),
        q4_weave_align=bool(cfg["q4_weave_align"]),
        q4_min_angle_deg=float(cfg["q4_min_angle_deg"]),
        q4_interp_mode=str(cfg["q4_interp_mode"]),
        q4_conf_thr=float(cfg["q4_conf_thr"]),
        q4_pad_px=int(cfg["q4_pad_px"]),
        q4_align_recto_90=bool(cfg["q4_align_recto_90"]),
        compile_models=bool(cfg["compile_models"]),
        compile_eager_max_batch=int(cfg["compile_eager_max_batch"]),
        masked_group_norm=bool(cfg["masked_group_norm"]),
        mgn_min_ok_frac=float(cfg["mgn_min_ok_frac"]),
        mgn_encoder_only=bool(cfg["mgn_encoder_only"]),
        z_interp_mode=str(cfg["z_interp_mode"]),  # type: ignore[arg-type]
        chiral_pol_rescue_cos_thr=float(cfg["chiral_pol_rescue_cos_thr"]),
        chiral_pol_high_cos_mode=str(cfg["chiral_pol_high_cos_mode"]),  # type: ignore[arg-type]
        fix_flipped_pitch_phase=bool(cfg["fix_flipped_pitch_phase"]),
        use_rival_claims=bool(cfg["use_rival_claims"]),
        chart_width=int(cfg["chart_width"]),
        read_depth_shift=float(cfg["read_depth_shift"]),
        af_write_scale=float(cfg["af_write_scale"]),
        fixed_height_shift=float(cfg["fixed_height_shift"]),
        max_write_dz_perp=float(cfg["max_write_dz_perp"]),
        max_write_delta_h=float(cfg["max_write_delta_h"]),
        max_af_dz=float(cfg["max_af_dz"]),
        af_dz_smooth_sigma=float(cfg["af_dz_smooth_sigma"]),
        flat_vx=float(cfg["flat_vx"]),
        zero_vx=float(cfg["zero_vx"]),
        voronoi_margin_vx=float(cfg["voronoi_margin_vx"]),
        voronoi_ramp_vx=float(cfg["voronoi_ramp_vx"]),
        voronoi_sep_lo_vx=float(cfg["voronoi_sep_lo_vx"]),
        voronoi_sep_hi_vx=float(cfg["voronoi_sep_hi_vx"]),
        aux_amp=float(cfg["aux_amp"]),
        adaptive_aux_amp=bool(cfg["adaptive_aux_amp"]),
        dropout_aux_amp=(None if cfg["dropout_aux_amp"] is None else float(cfg["dropout_aux_amp"])),
        aux_peak_radius=int(cfg["aux_peak_radius"]),
        anchor_pool_k=int(cfg["anchor_pool_k"]),
        anchor_close_scale=float(cfg["anchor_close_scale"]),
        apply_pitch_phase=bool(cfg["apply_pitch_phase"]),
        crest_lock=bool(cfg["crest_lock"]),
        crest_lock_max_shift=float(cfg["crest_lock_max_shift"]),
        gate_meanshift=bool(cfg["gate_meanshift"]),
        extrap_clamp_vx=float(cfg["extrap_clamp_vx"]),
        height_smooth_passes=cfg["height_smooth_passes"],
        adaptive_dual_frame=bool(cfg["adaptive_dual_frame"]),
        af_polarity_rescue=bool(cfg["af_polarity_rescue"]),
        af_polarity_thresh=float(cfg["af_polarity_thresh"]),
        auto_no_umbilicus_pol_rescue=bool(cfg["auto_no_umbilicus_pol_rescue"]),
        grazing_polarity_cos_thr=float(cfg["grazing_polarity_cos_thr"]),
        rev_flip_x=bool(cfg["rev_flip_x"]),
        use_witness_claims=bool(cfg["use_witness_claims"]),
        raw_rescue_alpha=float(cfg["raw_rescue_alpha"]),
        raw_rescue_chiral_tau=float(cfg["raw_rescue_chiral_tau"]),
        raw_rescue_prob_thr=float(cfg["raw_rescue_prob_thr"]),
        border_pad_mode=str(cfg["border_pad_mode"]),  # type: ignore[arg-type]
        peel_mode=str(cfg["peel_mode"]),  # type: ignore[arg-type]
        ct_cue_alpha=float(cfg["ct_cue_alpha"]),
        rot_tta=int(cfg["rot_tta"]),
        aux_fast=bool(cfg["aux_fast"]),
        atlas_batch_size=cfg["atlas_batch_size"],
        sheet_batch_size=int(cfg["sheet_batch_size"]),
        resunet3d_batch_size=int(cfg["resunet3d_batch_size"]),
        device=dev,
    )
    meta_out = {
        "name": parsed["name"],
        "preset": parsed["preset"],
        "roster_json": parsed["roster_json"],
        "m7_ckpt": str(m7_path),
        "atlas_ckpt": str(atlas_path) if atlas_path is not None else None,
        "aff18_ckpt": str(aff18_path) if aff18_path is not None else None,
        "dinovol_ckpt": str(dinovol_path) if dinovol_path is not None else None,
        "focus_ckpt": str(focus_path) if focus_path is not None else None,
        "write_focus_ckpt": str(write_focus_path) if write_focus_path is not None else None,
        "predictor_cfg": {
            **cfg,
            "focal_scout_offsets": list(cfg["focal_scout_offsets"]),
        },
        "backbones": resolved_roster_meta,
    }
    return predictor, meta_out


build_peel_first_from_roster = build_peelfirst_from_roster_json


__all__ = [
    "DEFAULT_V8_CHAMP_BACKBONES",
    "FORBIDDEN_CKPT_MARKERS",
    "FORBIDDEN_CKPT_SHA256S",
    "ROSTER_CFG_KEYS",
    "assert_compliant_checkpoint_path",
    "build_peel_first_from_roster",
    "build_peelfirst_from_roster_json",
    "load_autofocus3d_checkpoint",
    "parse_roster_spec",
    "read_roster_json_name",
    "resolve_roster_path",
]
