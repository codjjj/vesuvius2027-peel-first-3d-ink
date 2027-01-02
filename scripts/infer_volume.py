#!/usr/bin/env python3
"""Organizer-ready CLI for exact single-pass whole-volume or z-ROI 3D ink inference.

Supports our leading 100%-GPU `PeelFirstAutoFocus3DPredictor` (`--predictor peel_first`,
default; Official Apache-2.0 `scrollprize/surface_m7_nnunet` + `AtlasMiniH` + `AutoFocus3D`
+ cross-architecture `Koine x Nestor` consensus, ~3.8-5.0 s/crop, zero mesh dependency!)
as well as `FactorizedLift3DPredictor` (`--predictor factorized`).

Example (Winning Peel-First v11.0 Champion on reserved top-third of PHerc1447 20261223 vctomo;
`--preset v11_champ --weights-dir weights/` auto-wires all 9 compliant weights + `core_gaussian` blend +
`±4` preferred slab + linear `uint8` export! Pass `--preset v10_champ` for the frozen 8-file v10.0 baseline.):
  python scripts/infer_volume.py \
      --preset v11_champ --weights-dir weights/ --compile-models \
      --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
      --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
      --provenance-json config/weights_provenance.json \
      --provenance-json config/v7_trained_weights_provenance.json \
      --out outputs/PHerc1447_reserved.zarr

  # Multi-GPU Z-row sharding with bit-identical boundary merge and crash-safe resume:
  python scripts/infer_volume.py --preset v11_champ --weights-dir weights/ --compile-models \
      --volume vol.zarr --voxel-um 9.362 --z-range 12000:14000 \
      --worker 0 --workers 4 --resume --out outputs/vol_ink.zarr
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vesuvius3d.pipeline.roster_builder import (
    FORBIDDEN_CKPT_MARKERS,
    FORBIDDEN_CKPT_SHA256S,
    build_peelfirst_from_roster_json,
    load_autofocus3d_checkpoint,
    parse_roster_spec,
)


def _assert_compliant_inference_args(
    crop: int,
    voxel_um: float,
    weight_paths: list[str],
    *,
    manifest: dict[str, dict[str, Any]] | None = None,
    provenance_json: str | Path | Sequence[str | Path] | None = None,
) -> None:
    """Fail-closed enforcement of Vesuvius 2027 3D Ink Prize crop-size & weight provenance rules."""
    if int(crop) <= 0 or not math.isfinite(float(voxel_um)) or float(voxel_um) <= 0.0:
        raise ValueError(
            f"Invalid crop/voxel_um arguments (must be finite and > 0): crop={crop}, voxel_um={voxel_um}"
        )
    phys_um = float(crop) * float(voxel_um)
    if phys_um > 2500.0 + 1e-6:
        raise ValueError(
            f"3D Ink Prize hard crop constraint violated: crop={crop} * voxel_um={voxel_um:.4f} = "
            f"{phys_um:.1f} um > 2500.0 um (2.5 mm max per side)."
        )
    for wp in weight_paths:
        low = str(wp).lower()
        for bad in FORBIDDEN_CKPT_MARKERS:
            if bad in low:
                raise ValueError(
                    f"Forbidden/non-compliant weight marker {bad!r} detected in checkpoint path: {wp}"
                )
    if provenance_json is not None and weight_paths and not manifest:
        raise ValueError(
            "Provenance verification requested (--provenance-json) with non-empty weight paths, "
            "but computed weight manifest is empty."
        )
    if manifest:
        for fname, info in manifest.items():
            sha = str(info.get("sha256", "")).lower()
            if sha in FORBIDDEN_CKPT_SHA256S:
                raise ValueError(
                    f"Forbidden checkpoint SHA-256 detected for {fname}: {sha} ({FORBIDDEN_CKPT_SHA256S[sha]})"
                )
        if provenance_json is not None:
            prov_paths = (
                [Path(provenance_json)]
                if isinstance(provenance_json, (str, Path))
                else [Path(p) for p in provenance_json if p]
            )
            if prov_paths:
                allowed_shas: set[str] = set()
                for pp in prov_paths:
                    pdata = json.loads(pp.read_text(encoding="utf-8"))
                    allowed_shas.update(
                        str(v.get("sha256", "")).lower()
                        for v in (pdata.get("weights") or {}).values()
                        if isinstance(v, dict) and v.get("grand_prize_reserved_overlap") is False
                    )
                for fname, info in manifest.items():
                    sha = str(info.get("sha256", "")).lower()
                    if sha not in allowed_shas:
                        prov_desc = ", ".join(str(p) for p in prov_paths)
                        raise ValueError(
                            f"Checkpoint {fname} (sha256={sha}) is not registered in provenance allowlist [{prov_desc}]"
                        )


def _parse_slab_offsets(spec: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not vals:
        raise ValueError("--preferred-slab-offsets must contain at least one integer offset")
    return vals


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    """Read one small Zarr metadata JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    attrs = raw.get("attributes")
    return attrs if isinstance(attrs, dict) else raw


def _read_zarr_root_attrs(source: str | Path | np.ndarray) -> dict[str, Any] | None:
    """Read root OME-Zarr attrs without loading volume data."""
    if isinstance(source, np.ndarray):
        return None
    s = str(source)
    p = Path(s)
    if p.is_dir():
        for candidate in (p / ".zattrs", p / "zarr.json", p / "0" / ".zattrs", p / "0" / "zarr.json"):
            attrs = _read_json_mapping(candidate)
            if attrs is not None:
                return attrs
        return None
    if not (s.startswith(("s3://", "http://", "https://")) or ".zarr" in s):
        return None
    try:
        import fsspec  # type: ignore
        if not s.startswith(("s3://", "http://", "https://")):
            return None
        mapper = fsspec.get_mapper(s.rstrip("/"), anon=True)
        for name in (".zattrs", "zarr.json", "0/.zattrs", "0/zarr.json"):
            try:
                raw = mapper[name]
            except (KeyError, FileNotFoundError, OSError):
                continue
            try:
                parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict):
                attrs = parsed.get("attributes")
                return attrs if isinstance(attrs, dict) else parsed
    except (ImportError, OSError, ValueError):
        pass
    return None


def _numeric_triplet(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, dict):
        if all(k in value for k in ("z", "y", "x")):
            value = [value[k] for k in ("z", "y", "x")]
        elif all(k in value for k in ("d", "h", "w")):
            value = [value[k] for k in ("d", "h", "w")]
        else:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        out = tuple(float(value[i]) for i in range(3))
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) and v > 0.0 for v in out) else None


def _unit_scale_to_um(unit: str) -> float | None:
    u = unit.strip().lower()
    if u in {"micrometer", "micrometre", "micrometers", "micrometres", "um", "µm", "μm"}:
        return 1.0
    if u in {"millimeter", "millimetre", "millimeters", "millimetres", "mm"}:
        return 1000.0
    if u in {"nanometer", "nanometre", "nanometers", "nanometres", "nm"}:
        return 1.0e-3
    if u in {"meter", "metre", "meters", "metres", "m"}:
        return 1.0e6
    return None


def _extract_zarr_voxel_um(attrs: dict[str, Any] | None) -> tuple[float, float, float] | None:
    """Extract physical Z/Y/X spacing (um) from OME-Zarr v0.4 (`multiscales`) and v0.5 (`ome.multiscales`).

    Unitless axes (e.g. legacy `-masked.zarr` / raw v3 stores with scale `[1, 1, 1]` and no `unit`)
    are explicitly ignored so valid physical `--voxel-um` values are never falsely rejected.
    """
    if not attrs:
        return None
    ome_block = attrs.get("ome")
    ms_sources = []
    if isinstance(ome_block, dict) and "multiscales" in ome_block:
        ms_sources.append(ome_block.get("multiscales"))
    if "multiscales" in attrs:
        ms_sources.append(attrs.get("multiscales"))
    for multiscales in ms_sources:
        if isinstance(multiscales, dict):
            multiscales = [multiscales]
        if not isinstance(multiscales, list):
            continue
        for ms in multiscales:
            if not isinstance(ms, dict):
                continue
            axes = ms.get("axes")
            if not isinstance(axes, list):
                continue
            space_axes = [
                a for a in axes if isinstance(a, dict) and str(a.get("type", "space")).lower() == "space"
            ]
            if len(space_axes) < 3:
                continue
            scales_to_um = [_unit_scale_to_um(str(a.get("unit", ""))) for a in space_axes[:3]]
            if any(s is None for s in scales_to_um):
                continue
            datasets = ms.get("datasets")
            if not isinstance(datasets, list):
                continue
            for ds in datasets:
                if not isinstance(ds, dict):
                    continue
                transforms = ds.get("coordinateTransformations")
                if not isinstance(transforms, list):
                    continue
                for transform in transforms:
                    if not isinstance(transform, dict) or str(transform.get("type", "")).lower() != "scale":
                        continue
                    spacing = _numeric_triplet(transform.get("scale"))
                    if spacing is None:
                        continue
                    return tuple(float(spacing[i]) * float(scales_to_um[i]) for i in range(3))  # type: ignore[arg-type]
    for key in ("voxel_um", "voxel_size_um", "voxel_size", "spacing"):
        if key not in attrs:
            continue
        spacing = _numeric_triplet(attrs.get(key))
        if spacing is None:
            continue
        units = str(attrs.get("unit", attrs.get("units", ""))).lower()
        if "um" in key:
            return spacing
        mult = _unit_scale_to_um(units)
        if mult is not None:
            return tuple(v * mult for v in spacing)
    return None


def _validate_input_voxel_um(
    source: str | Path | np.ndarray,
    voxel_um: float,
    *,
    allow_override: bool = False,
) -> tuple[float, float, float] | None:
    """Cross-check CLI spacing against OME-Zarr physical metadata."""
    attrs = _read_zarr_root_attrs(source)
    spacing = _extract_zarr_voxel_um(attrs)
    if spacing is None:
        print(
            f"[infer_volume] warning: no physical voxel-size metadata found for {source}; "
            "--voxel-um is trusted explicitly.",
            file=sys.stderr,
        )
        return None
    cli = float(voxel_um)
    rel = tuple(abs(v - cli) / max(abs(cli), 1.0e-12) for v in spacing)
    if any(r > 0.05 for r in rel):
        msg = (
            f"Input OME-Zarr voxel spacing {spacing} um disagrees with --voxel-um={cli:g} "
            f"by relative axis errors {tuple(round(r, 4) for r in rel)} (>5%). "
            "Refusing to run because the 2.5 mm crop and Reserved-Z mapping would be wrong."
        )
        if not allow_override:
            raise ValueError(msg + " Pass --allow-voxel-um-override only after auditing the source metadata.")
        print("[infer_volume] warning: " + msg + " Explicit override enabled.", file=sys.stderr)
    return spacing

from vesuvius3d.core.restorer import load_restorer
from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference, AtlasMiniHModel
from vesuvius3d.geometry.polarity import SignedFiberHead
from vesuvius3d.geometry.surface_m7 import SurfaceM7Inference
from vesuvius3d.pipeline.factorized_3d import FactorizedLift3DPredictor
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    CHIRAL_AGREE_MODES,
    FOCAL_SCOUT_MODES,
    PHOTOMETRY_MODES,
    PeelFirstAutoFocus3DPredictor,
    RECAL_MODES,
    Z_INTERP_MODES,
    parse_focal_scout_offsets,
)
from vesuvius3d.pipeline.rectofield_predictor import RectoField3DPredictor
from vesuvius3d.pipeline.single_pass_volume import (
    SinglePassVolumeRunner,
    UmbilicusTable,
    VolumeSource,
    _atomic_write_text,
    compute_weight_manifest,
    make_core_cosine_blend_window,
    make_core_gaussian_blend_window,
)
from vesuvius3d.readers.koine_autofocus import (
    KoineAutoFocusAdapter,
    KoineAutoFocusReader,
    SharedAutoFocusEnsembleAdapter,
)
from vesuvius3d.readers.koine_planar import KOINE_PRESET_SPECS, KoinePlanarAdapter, load_koine_planar
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D, LocalizedReaderV5, LocalizedReaderV5Adapter
from vesuvius3d.reserved_guard import (
    _volume_to_eligible_scroll_map,
    get_reserved_z_start,
    load_eligible_scrolls,
    normalize_scroll_id,
    normalize_volume_id,
)


def _infer_eligible_scroll_from_volume(volume: str | Path | None) -> str | None:
    """Infer canonical eligible scroll ID from a volume path/URL via registered volume ID or scroll token."""
    if not volume:
        return None
    s = str(volume)
    cfg = load_eligible_scrolls()
    vid = normalize_volume_id(s)
    if vid:
        owner = _volume_to_eligible_scroll_map(cfg).get(vid)
        if owner is not None:
            return owner
    low = s.lower()
    for sc in sorted(cfg.get("scrolls", {}).keys(), key=len, reverse=True):
        if sc.lower() in low:
            return sc
    return None


def _assert_scroll_volume_id_consistent(
    scroll: str | None,
    volume_id: str | None,
    volume: str | Path | None = None,
) -> None:
    """Fail-closed check that `--volume-id` / `--volume` does not belong to a DIFFERENT eligible scroll than `--scroll`."""
    if not scroll:
        return
    req_scroll = normalize_scroll_id(str(scroll), strict=False)
    cfg = load_eligible_scrolls()
    vmap = _volume_to_eligible_scroll_map(cfg)
    for label, candidate in (("--volume-id", volume_id), ("--volume", volume)):
        if not candidate:
            continue
        vid = normalize_volume_id(str(candidate))
        if vid and vid in vmap and vmap[vid] != req_scroll:
            raise ValueError(
                f"{label} {candidate!r} (canonical {vid}) is registered to eligible scroll {vmap[vid]!r} "
                f"in configs/eligible_scrolls.json, conflicting with --scroll {scroll!r} ({req_scroll!r})."
            )
        inferred = _infer_eligible_scroll_from_volume(candidate)
        if inferred is not None and inferred != req_scroll:
            raise ValueError(
                f"{label} {candidate!r} identifies eligible scroll {inferred!r}, "
                f"conflicting with --scroll {scroll!r} ({req_scroll!r})."
            )


def _resolve_umbilicus_path(
    scroll: str | None,
    explicit_path: str | Path | None,
    umbilicus_dir: str | Path | None = None,
    *,
    allow_no_umbilicus: bool = False,
) -> str | None:
    """Resolve the built-in Exception-1 umbilicus file for eligible scrolls."""
    if explicit_path:
        return str(explicit_path)
    if not scroll:
        return None
    canonical = normalize_scroll_id(str(scroll), strict=False)
    eligible = load_eligible_scrolls().get("scrolls", {})
    if canonical not in eligible:
        return None
    bases = (
        [Path(umbilicus_dir)]
        if umbilicus_dir
        else [ROOT / "config" / "umbilicus", ROOT / "configs" / "umbilicus"]
    )
    candidate: Path | None = None
    for base in bases:
        manifest_path = base / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid umbilicus manifest {manifest_path}: {exc}") from exc
            entry = (manifest.get("scrolls") or {}).get(canonical) if isinstance(manifest, dict) else None
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                raise ValueError(f"Umbilicus manifest {manifest_path} has no valid entry for {canonical}")
            base_resolved = base.resolve()
            candidate = (base / entry["file"]).resolve()
            try:
                candidate.relative_to(base_resolved)
            except ValueError as exc:
                raise ValueError(f"Umbilicus manifest entry escapes its directory: {entry['file']!r}") from exc
            if not candidate.is_file():
                raise FileNotFoundError(f"Umbilicus manifest points to missing file for {canonical}: {candidate}")
            expected_bytes = entry.get("bytes")
            if expected_bytes is not None and candidate.stat().st_size != int(expected_bytes):
                raise ValueError(f"Umbilicus byte-size mismatch for {canonical}: {candidate}")
            expected_sha = str(entry.get("sha256", "")).lower()
            if expected_sha:
                actual_sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Umbilicus SHA-256 mismatch for {canonical}: expected {expected_sha}, got {actual_sha}"
                    )
            break
        direct = base / f"{canonical}.json"
        if direct.is_file():
            candidate = direct
            break
    if candidate is not None and candidate.is_file():
        return str(candidate)
    base = bases[0]
    missing_path = base / f"{canonical}.json"
    msg = (
        f"No built-in umbilicus found for eligible scroll {canonical!r} at {missing_path}. "
        "Pass --umbilicus <file> or provide --umbilicus-dir."
    )
    if not allow_no_umbilicus:
        raise FileNotFoundError(msg + " Refusing to run because polarity can be reversed without it.")
    print("[infer_volume] warning: " + msg + " Explicit --allow-no-umbilicus enabled.", file=sys.stderr)
    return None


def _is_negative_numeric_csv(tok: str, *, integer_only: bool = True) -> bool:
    if not tok.startswith("-"):
        return False
    parts = [p.strip() for p in tok.split(",")]
    if not parts or any(not p for p in parts):
        return False
    for p in parts:
        try:
            if integer_only:
                int(p)
            elif not math.isfinite(float(p)):
                return False
        except ValueError:
            return False
    return True


def _normalize_negative_list_cli_argv(argv: Sequence[str]) -> list[str]:
    """Normalize space-separated negative CSV values (e.g. `--preferred-slab-offsets -2,-1,0,1,2`) to `--flag=val`.

    Prevents Python `argparse` from misinterpreting leading negative numeric CSV values as flags.
    """
    int_list_flags = {"--preferred-slab-offsets"}
    float_list_flags = {"--focal-scout-offsets", "--depth-offsets"}
    out: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = str(argv[i])
        if (tok in int_list_flags or tok in float_list_flags) and i + 1 < n:
            nxt = str(argv[i + 1])
            if _is_negative_numeric_csv(nxt, integer_only=(tok in int_list_flags)):
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def _parse_z_range(
    spec: str | None,
    *,
    z_roi: str | None,
    scroll: str | None,
    volume_id: str | None,
    vol_d: int,
) -> tuple[int, int] | None:
    if spec is not None and z_roi is not None:
        raise ValueError("Specify at most one of --z-range and --z-roi")
    if z_roi is not None:
        if z_roi == "reserved":
            if not scroll:
                raise ValueError("--z-roi reserved requires --scroll (e.g. PHerc1447)")
            reserved_start = get_reserved_z_start(scroll, volume_id=volume_id)
            if reserved_start is None:
                raise ValueError(
                    f"--z-roi reserved is only valid for the 13 eligible Grand Prize scrolls, got {scroll!r}"
                )
            z0 = int(reserved_start)
            if z0 >= int(vol_d):
                raise ValueError(
                    f"--z-roi reserved for {scroll} starts at z={z0}, which is >= volume depth {vol_d}"
                )
            return (z0, int(vol_d))
        if z_roi == "full":
            if int(vol_d) <= 0:
                raise ValueError(f"Volume depth must be > 0, got {vol_d}")
            return (0, int(vol_d))
        raise ValueError(f"Unsupported --z-roi value: {z_roi}")
    if spec is None:
        return None
    if ":" not in spec:
        raise ValueError(f"Invalid --z-range {spec!r}: expected 'Z0:Z1'")
    lo_s, hi_s = spec.split(":", 1)
    lo = int(lo_s) if lo_s.strip() else 0
    hi = int(hi_s) if hi_s.strip() else int(vol_d)
    if hi <= lo:
        raise ValueError(f"Invalid --z-range {spec!r}: require Z1 > Z0 (got [{lo}, {hi}))")
    lo_c, hi_c = max(0, lo), min(int(vol_d), hi)
    if hi_c <= lo_c:
        raise ValueError(f"--z-range {spec!r} does not overlap volume depth [0, {vol_d})")
    return (lo, hi)


def _infer_koine_preset(ckpt_path: str, default_preset: str) -> str:
    n = Path(ckpt_path).name.lower()
    if "kalamos" in n:
        return "kalamos-s"
    if "rectina" in n or "ckpt_020000" in n:
        return "rectina-m6"
    if "deconly" in n or "soup50" in n:
        return "scribble-pu-deconly"
    if "scribble" in n or "pu_bhand" in n or "pu-bhand" in n:
        return "scribble-pu-bhand"
    if "m4" in n:
        return "rectina-m4"
    if "reader-v4" in n or "reader_v4" in n:
        return "reader-v4"
    if "reader-v3" in n or "reader_v3" in n:
        return "reader-v3"
    if "argus" in n:
        return "argus-v3"
    return default_preset


def _parse_weights(weights_csv: str | None, n: int) -> list[float]:
    if not weights_csv:
        return [1.0 / max(1, n)] * n
    vals = [float(x.strip()) for x in weights_csv.split(",") if x.strip()]
    if len(vals) != n:
        raise ValueError(f"--weights count ({len(vals)}) must match --ckpt count ({n})")
    s = sum(vals)
    return [v / max(s, 1e-8) for v in vals]


def _parse_depth_offsets(depth_offsets_csv: str | None, n: int) -> list[float] | None:
    if depth_offsets_csv is None or not str(depth_offsets_csv).strip():
        return None
    vals = [float(x.strip()) for x in str(depth_offsets_csv).split(",") if x.strip()]
    if len(vals) != n:
        raise ValueError(f"--depth-offsets count ({len(vals)}) must match --ckpt count ({n})")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"--depth-offsets values must be finite, got {depth_offsets_csv!r}")
    return vals


def _resolve_knee_for_ckpt(ckpt_path: str, knees_map: dict[str, tuple[float, float]] | None) -> tuple[float, float] | None:
    if not knees_map:
        return None
    p = Path(ckpt_path)
    for key in (p.name, p.stem, p.parent.name):
        if key in knees_map:
            return knees_map[key]
    low = p.name.lower()
    for k, v in knees_map.items():
        if k.lower() in low:
            return v
    return None


def _load_knees_map(knees_json: str | None) -> dict[str, tuple[float, float]] | None:
    if not knees_json:
        return None
    raw = json.loads(Path(knees_json).read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float]] = {}
    if isinstance(raw, dict):
        if "readers" in raw and isinstance(raw["readers"], dict):
            for k, rv in raw["readers"].items():
                ck = (rv.get("calibration_knees") or {}).get("empirical_blank_p85_floor_ceil")
                if isinstance(ck, (list, tuple)) and len(ck) == 2:
                    out[k] = (float(ck[0]), float(ck[1]))
                    if isinstance(rv.get("path"), str):
                        out[Path(rv["path"]).name] = (float(ck[0]), float(ck[1]))
        src = raw.get("knees", raw.get("levels", raw))
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    out[k] = (float(v[0]), float(v[1]))
    return out or None


def resolve_compliant_crop_step(
    voxel_um: float,
    crop: int | None,
    step: int | None,
) -> tuple[int, int]:
    """Resolve compliant cubic `crop` (`crop * voxel_um <= 2500 um`) & `step` (`crop // 2` default).

    For `voxel_um <= 9.765 um`, auto-selects `256 / 128`. For coarser scans (`voxel_um > 9.765 um`,
    e.g. `10.0 um` -> `224 / 112`, `12.0 um` -> `192 / 96`), rounds `floor(2500 / voxel_um)` down to
    the largest compliant multiple of 32 instead of crashing at `crop == 256`.
    """
    v = float(voxel_um)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"voxel_um must be finite and > 0.0, got {voxel_um}")
    if crop is None or int(crop) <= 0:
        max_c = int(math.floor(2500.0 / v))
        c = min(256, (max_c // 32) * 32)
        if c < 128:
            raise ValueError(f"voxel_um={v:.4f} yields compliant crop={c} < 128 (exceeds 2.5 mm limit)")
    else:
        c = int(crop)
    s = (c // 2) if (step is None or int(step) <= 0) else int(step)
    return c, s


def resolve_peel_first_core_margin(crop: int) -> int:
    """Return seamless raised-cosine `core_margin` for `peel_first` (`16` for coarse `crop<=128`, else `32`)."""
    return 16 if int(crop) <= 128 else 32


BLEND_MODES: tuple[str, ...] = ("core_cosine", "gaussian", "core_gaussian")
GAUSSIAN_SIGMA_FRAC: float = 0.1875


def make_parity_gaussian_blend_window(
    crop: int = 256,
    sigma: float | None = None,
) -> np.ndarray:
    """Exact separable 3D Gaussian blend window matching `benchmark._make_gaussian_window_3d` bit-for-bit.

    Uses `sigma = 0.1875 * crop` (`48.0` at `crop=256`) and clamps the 3D product `>= 1e-3`, matching
    `diag_oracle_vs_peelfirst_gap_lpai.py` / `benchmark.py` across ALL `crop^3` voxels and matching
    `single_pass_volume.make_gaussian_blend_window` inside the `[core_margin : crop - core_margin]^3` core.
    """
    crop_i = int(crop)
    sig = (GAUSSIAN_SIGMA_FRAC * float(crop_i)) if sigma is None else float(sigma)
    if not math.isfinite(sig) or sig <= 0.0:
        raise ValueError(f"Gaussian blend sigma must be finite and > 0, got {sig!r}")
    coords = np.arange(crop_i, dtype=np.float32) - 0.5 * (crop_i - 1)
    g1 = np.exp(-0.5 * (coords / sig) ** 2).astype(np.float32)
    win = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]
    return np.maximum(win, np.float32(1.0e-3)).astype(np.float32)


def configure_runner_blend_mode(
    runner: SinglePassVolumeRunner,
    blend_mode: str,
) -> SinglePassVolumeRunner:
    """Configure `SinglePassVolumeRunner` to use exact `core_cosine` or `gaussian` overlap blending.

    Preserves `runner.core_margin` (needed for seamless global-lattice boundary coverage) while
    updating `blend_win`, isolating `.sp_cache` `run_key` across blend modes, and ensuring `.zattrs`
    and the returned summary record the exact active `blend_mode`.
    """
    mode = str(blend_mode)
    if mode not in BLEND_MODES:
        raise ValueError(f"Unsupported blend_mode={blend_mode!r}; expected one of {BLEND_MODES}")

    orig_mode = str(getattr(runner, "blend_mode", ""))
    if mode == "gaussian":
        runner.blend_win = make_parity_gaussian_blend_window(runner.crop, sigma=runner.blend_sigma)
    elif mode == "core_gaussian":
        if runner.crop - 2 * runner.core_margin > runner.step:
            runner.blend_win = make_core_gaussian_blend_window(
                runner.crop, margin=runner.core_margin, step=runner.step, sigma=runner.blend_sigma
            )
        else:
            runner.blend_win = make_parity_gaussian_blend_window(runner.crop, sigma=runner.blend_sigma)
    else:
        runner.blend_win = make_core_cosine_blend_window(runner.crop, margin=runner.core_margin, step=runner.step)
    runner.blend_mode = mode

    if mode != orig_mode:
        # Isolate resume cache directory so core_cosine and gaussian partial accumulators never mix!
        new_key = hashlib.sha256(f"{runner.run_key}:blend={mode}".encode("utf-8")).hexdigest()[:16]
        runner.run_key = new_key
        runner.sp_dir = runner.out_dir / ".sp_cache" / new_key
        runner.wdir = runner.sp_dir / f"w{runner.worker}"
        runner.mdir = runner.sp_dir / "merge"

    orig_run = runner.run

    def _wrapped_run(*run_args: Any, **run_kwargs: Any) -> dict[str, Any]:
        res = orig_run(*run_args, **run_kwargs)
        zattrs_p = runner.out_dir / ".zattrs"
        if zattrs_p.is_file():
            za = json.loads(zattrs_p.read_text(encoding="utf-8"))
            if za.get("blend_mode") != mode:
                za["blend_mode"] = mode
                _atomic_write_text(zattrs_p, json.dumps(za, indent=2, sort_keys=True))
        if isinstance(res, dict):
            res["blend_mode"] = mode
        return res

    runner.run = _wrapped_run  # type: ignore[method-assign]
    return runner


V8_CHAMP_WEIGHT_FILES: dict[str, Any] = {
    "m7_ckpt": "surface_m7_nnunet_fold0_best.pth",
    "dinovol_ckpt": "g256_compass_qknorm_checkpoint_step_781000.pt",
    "atlas_ckpt": "atlas-mini-h-3DINKOK.safetensors",
    "focus_ckpt": "autofocus3d_v2.pt",
    "ckpts": (
        "ka_v4.safetensors",
        "rectina_m6_ckpt_020000.pth",
        "v7_nestor_d_w30.safetensors",
        "nestor_d1_w50.safetensors",
        "v7_swin3d_w35.safetensors",
    ),
    "weights": "0.25,0.25,0.17,0.17,0.16",
}

V9_CHAMP_ROSTER_PATH: Path = ROOT / "config" / "v9_champ_roster.json"
V10_CHAMP_ROSTER_PATH: Path = ROOT / "config" / "v10_champ_roster.json"
V11_CHAMP_ROSTER_PATH: Path = ROOT / "config" / "v11_champ_roster.json"
V12_CHAMP_ROSTER_PATH: Path = ROOT / "config" / "v12_champ_roster.json"
V13_CHAMP_ROSTER_PATH: Path = ROOT / "config" / "v13_champ_roster.json"

# Canonical release-filename mapping for `config/v9_champ_roster.json` entries whose training
# run artifacts are exported under standardized public release names inside `--weights-dir`.
_V9_ROSTER_RELEASE_FILENAMES: dict[str, str] = {
    "d1_w50": "nestor_d1_w50.safetensors",
    "ka_v4_w35": "ka_v4_w35.safetensors",
    "nd_v2_w65": "nestor_d_v2_w65.safetensors",
    "na_v2": "nestor_a_v2.safetensors",
    "swin3d_v3p1_long": "swin3d_v3p1.safetensors",
}


def _parse_roster_slab_offsets_csv(raw_slab: Any, *, source: Path | str) -> str:
    """Validate and serialize a roster JSON's `preferred_slab_offsets` field fail-closed (no silent float truncation or empty fallback)."""
    if isinstance(raw_slab, (list, tuple)):
        if not raw_slab:
            raise ValueError(f"preferred_slab_offsets in {source} must be a non-empty list of ints (got [])")
        ints: list[int] = []
        for v in raw_slab:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(
                    f"preferred_slab_offsets in {source} must contain integers only (got {v!r} of type {type(v).__name__})"
                )
            ints.append(v)
        csv_s = ",".join(str(i) for i in ints)
        _parse_slab_offsets(csv_s)
        return csv_s
    if isinstance(raw_slab, str):
        s = raw_slab.strip()
        if not s:
            raise ValueError(f"preferred_slab_offsets in {source} must be a non-empty comma-separated int string")
        _parse_slab_offsets(s)
        return s
    raise ValueError(
        f"preferred_slab_offsets in {source} must be a non-empty list of ints or comma-separated int string (got {raw_slab!r})"
    )


def _champ_from_roster_spec(
    *,
    preset_name: str,
    roster_json: Path,
    default_blend_mode: str = "gaussian",
    default_preferred_slab_offsets: str = "-2,-1,0,1,2",
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(WEIGHT_FILES, INFER_PRESETS[preset_name])` from a canonical roster JSON."""
    parsed = parse_roster_spec(
        roster_json=roster_json,
        preset=preset_name,
        pfs_root=ROOT,
        weights_dir=weights_dir,
    )
    raw_spec = json.loads(roster_json.read_text(encoding="utf-8"))
    blend_mode = str(raw_spec.get("blend_mode") or default_blend_mode) if isinstance(raw_spec, dict) else default_blend_mode
    if blend_mode not in BLEND_MODES:
        raise ValueError(f"Unsupported blend_mode={blend_mode!r} in {roster_json}; expected one of {BLEND_MODES}")
    if isinstance(raw_spec, dict) and "preferred_slab_offsets" in raw_spec and raw_spec["preferred_slab_offsets"] is not None:
        pref_slab_csv = _parse_roster_slab_offsets_csv(raw_spec["preferred_slab_offsets"], source=roster_json)
    else:
        pref_slab_csv = default_preferred_slab_offsets
        _parse_slab_offsets(pref_slab_csv)
    cfg = parsed["predictor_cfg"]
    bks = list(parsed["backbones"])

    def _release_fname(path_obj: Path | None, *, fallback_name: str = "") -> str:
        if path_obj is None:
            return fallback_name
        bn = path_obj.name
        return "autofocus3d_v2.pt" if bn == "latest.pt" else bn

    backbone_specs = tuple(
        {
            "name": str(sp["name"]),
            "family": sp.get("family"),
            "filename": Path(sp["resolved_path"]).name,
            "weight": float(sp["weight"]),
            "depth_offset": float(sp.get("depth_offset", 0.0)),
            "label_smoothing": (None if sp.get("label_smoothing") is None else float(sp["label_smoothing"])),
            "use_witness": (None if sp.get("use_witness") is None else bool(sp["use_witness"])),
            "input_norm": (None if sp.get("input_norm") is None else str(sp["input_norm"])),
            "rot_tta_override": (None if sp.get("rot_tta_override") is None else int(sp["rot_tta_override"])),
        }
        for sp in bks
    )
    ckpts_tuple = tuple(sp["filename"] for sp in backbone_specs)
    names_tuple = tuple(sp["name"] for sp in backbone_specs)
    weights_csv = ",".join(f"{float(sp['weight']):g}" for sp in bks)
    depth_offsets_csv = ",".join(f"{float(sp.get('depth_offset', 0.0)):.1f}" for sp in bks)
    scout_offs = cfg.get("focal_scout_offsets") or ()
    scout_offs_csv = ",".join(f"{float(v):g}" for v in scout_offs)

    weight_files: dict[str, Any] = {
        "m7_ckpt": _release_fname(parsed["m7_ckpt"]),
        "dinovol_ckpt": _release_fname(parsed["dinovol_ckpt"]),
        "atlas_ckpt": _release_fname(parsed["atlas_ckpt"]),
        "focus_ckpt": (
            _release_fname(parsed["focus_ckpt"]) if parsed.get("focus_ckpt") is not None else None
        ),
        "write_focus_ckpt": (
            _release_fname(parsed["write_focus_ckpt"]) if parsed.get("write_focus_ckpt") else None
        ),
        "ckpts": ckpts_tuple,
        "names": names_tuple,
        "weights": weights_csv,
        "depth_offsets": depth_offsets_csv,
        "backbone_specs": backbone_specs,
    }
    preset_defaults: dict[str, Any] = {
        "predictor": "peel_first",
        "blend_mode": blend_mode,
        "preferred_slab_offsets": pref_slab_csv,
        "chart_width": int(cfg["chart_width"]),
        "m7_tta_views": int(cfg["m7_tta_views"]),
        "m7_contrast_mode": str(cfg["m7_contrast_mode"]),
        "pf_rival_margin": float(cfg["rival_margin"]),
        "no_af_height_snap": (not bool(cfg["snap_heights_with_af"])),
        "fusion": str(cfg["fusion"]),
        "geom_prob_floor": float(cfg["geom_prob_floor"]),
        "recal_mode": str(cfg["recal_mode"]),
        "photometry_mode": str(cfg["photometry_mode"]),
        "tone_curve_tau": float(cfg["tone_curve_tau"]),
        "u8_gamma": 1.0,
        "u8_tone_tau": 0.0,
        "chiral_agree_mode": str(cfg["chiral_agree_mode"]),
        "no_witness_claims": (not bool(cfg["use_witness_claims"])),
        "no_rival_claims": (not bool(cfg["use_rival_claims"])),
        "focal_scout_offsets": scout_offs_csv,
        "focal_scout_mode": str(cfg["focal_scout_mode"]),
        "focal_scout_smooth_sigma": float(cfg["focal_scout_smooth_sigma"]),
        "focal_scout_snap_scale": float(cfg["focal_scout_snap_scale"]),
        "pf_read_depth_shift": float(cfg["read_depth_shift"]),
        "af_write_scale": float(cfg["af_write_scale"]),
        "fixed_height_shift": float(cfg["fixed_height_shift"]),
        "max_af_dz": float(cfg["max_af_dz"]),
        "zero_vx": float(cfg["zero_vx"]),
        "aux_amp": float(cfg["aux_amp"]),
        "adaptive_aux_amp": bool(cfg["adaptive_aux_amp"]),
        "dropout_aux_amp": cfg["dropout_aux_amp"],
        "aux_peak_radius": int(cfg["aux_peak_radius"]),
        "anchor_pool_k": int(cfg["anchor_pool_k"]),
        "anchor_close_scale": float(cfg["anchor_close_scale"]),
        "no_pitch_phase": (not bool(cfg["apply_pitch_phase"])),
        "crest_lock": bool(cfg["crest_lock"]),
        "crest_lock_max_shift": float(cfg["crest_lock_max_shift"]),
        "gate_meanshift": bool(cfg["gate_meanshift"]),
        "height_smooth_passes": int(cfg["height_smooth_passes"]),
        "adaptive_dual_frame": bool(cfg["adaptive_dual_frame"]),
        "af_polarity_rescue": bool(cfg["af_polarity_rescue"]),
        "af_polarity_thresh": float(cfg["af_polarity_thresh"]),
        "no_auto_no_umbilicus_pol_rescue": (not bool(cfg["auto_no_umbilicus_pol_rescue"])),
        "grazing_polarity_cos_thr": float(cfg["grazing_polarity_cos_thr"]),
        "chiral_pol_rescue_cos_thr": float(cfg["chiral_pol_rescue_cos_thr"]),
        "fix_flipped_pitch_phase": bool(cfg["fix_flipped_pitch_phase"]),
        "z_interp_mode": str(cfg["z_interp_mode"]),
        "rot_tta": int(cfg["rot_tta"]),
        "m7_slab": str(cfg["m7_slab"]),
        "atlas_batch_size": str(cfg["atlas_batch_size"]),
        "aux_fast": bool(cfg["aux_fast"]),
        "q4_weave_align": bool(cfg["q4_weave_align"]),
        "q4_min_angle_deg": float(cfg["q4_min_angle_deg"]),
        "q4_interp_mode": str(cfg["q4_interp_mode"]),
        "q4_conf_thr": float(cfg["q4_conf_thr"]),
        "q4_pad_px": int(cfg["q4_pad_px"]),
        "q4_align_recto_90": bool(cfg["q4_align_recto_90"]),
        "scout_prepass_skip_thr": float(cfg["scout_prepass_skip_thr"]),
        "compile_models": bool(cfg["compile_models"]),
        "compile_eager_max_batch": int(cfg["compile_eager_max_batch"]),
        "masked_group_norm": bool(cfg["masked_group_norm"]),
        "mgn_min_ok_frac": float(cfg["mgn_min_ok_frac"]),
        "mgn_encoder_only": bool(cfg["mgn_encoder_only"]),
        "no_aux_pass": (not bool(cfg["use_aux_pass"])),
        "sheet_batch_size": int(cfg["sheet_batch_size"]),
        "resunet3d_batch_size": int(cfg["resunet3d_batch_size"]),
        "aux_dropout_only": bool(cfg["aux_dropout_only"]),
        "aux_dropout_min_px": int(cfg["aux_dropout_min_px"]),
        "aux_dropout_core_only": bool(cfg["aux_dropout_core_only"]),
        "aux_dropout_min_frac": float(cfg["aux_dropout_min_frac"]),
        "bridge_interior_holes": bool(cfg["bridge_interior_holes"]),
        "soft_crack_support": bool(cfg["soft_crack_support"]),
        "bridge_crack_px": int(cfg["bridge_crack_px"]),
        "extrap_clamp_vx": float(cfg["extrap_clamp_vx"]),
        "peel_mode": str(cfg["peel_mode"]),
        "max_write_dz_perp": float(cfg["max_write_dz_perp"]),
        "voronoi_margin_vx": float(cfg["voronoi_margin_vx"]),
        "voronoi_ramp_vx": float(cfg["voronoi_ramp_vx"]),
        "voronoi_sep_lo_vx": float(cfg["voronoi_sep_lo_vx"]),
        "voronoi_sep_hi_vx": float(cfg["voronoi_sep_hi_vx"]),
    }
    if isinstance(raw_spec, dict) and raw_spec.get("default_step") is not None:
        preset_defaults["step"] = int(raw_spec["default_step"])
    return weight_files, preset_defaults


def _v13_champ_from_roster_spec(
    *,
    roster_json: Path = V13_CHAMP_ROSTER_PATH,
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(V13_CHAMP_WEIGHT_FILES, INFER_PRESETS['v13_champ'])` from `config/v13_champ_roster.json` (fail-closed)."""
    if not roster_json.is_file():
        raise FileNotFoundError(
            f"Missing canonical v13_champ roster JSON: {roster_json}. "
            "Refusing to fall back to v12_champ weights."
        )
    return _champ_from_roster_spec(
        preset_name="v13_champ",
        roster_json=roster_json,
        default_blend_mode="core_gaussian",
        default_preferred_slab_offsets="-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8",
        weights_dir=weights_dir,
    )


def _v12_champ_from_roster_spec(
    *,
    roster_json: Path = V12_CHAMP_ROSTER_PATH,
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(V12_CHAMP_WEIGHT_FILES, INFER_PRESETS['v12_champ'])` from `config/v12_champ_roster.json` (fail-closed)."""
    if not roster_json.is_file():
        raise FileNotFoundError(
            f"Missing canonical v12_champ roster JSON: {roster_json}. "
            "Refusing to fall back to v11_champ weights."
        )
    return _champ_from_roster_spec(
        preset_name="v12_champ",
        roster_json=roster_json,
        default_blend_mode="core_gaussian",
        default_preferred_slab_offsets="-4,-3,-2,-1,0,1,2,3,4",
        weights_dir=weights_dir,
    )


def _v11_champ_from_roster_spec(
    *,
    roster_json: Path = V11_CHAMP_ROSTER_PATH,
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(V11_CHAMP_WEIGHT_FILES, INFER_PRESETS['v11_champ'])` from `config/v11_champ_roster.json` (fail-closed)."""
    if not roster_json.is_file():
        raise FileNotFoundError(
            f"Missing canonical v11_champ roster JSON: {roster_json}. "
            "Refusing to fall back to v10_champ weights."
        )
    return _champ_from_roster_spec(
        preset_name="v11_champ",
        roster_json=roster_json,
        default_blend_mode="core_gaussian",
        default_preferred_slab_offsets="-4,-3,-2,-1,0,1,2,3,4",
        weights_dir=weights_dir,
    )


def _v10_champ_from_roster_spec(
    *,
    roster_json: Path = V10_CHAMP_ROSTER_PATH,
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(V10_CHAMP_WEIGHT_FILES, INFER_PRESETS['v10_champ'])` from `config/v10_champ_roster.json`.

    Preserves the exact canonical 4-backbone roster (`w18m_kd_dual_d1`, `d1_w50`, `ka_v4_w35`,
    `w18i_raw200_swin`), per-backbone `label_smoothing` / `input_norm` / `rot_tta_override`,
    and defaults `--blend-mode` to `"gaussian"` unless explicitly overridden on the CLI.
    """
    if not roster_json.is_file():
        fallback_specs: tuple[dict[str, Any], ...] = (
            {
                "name": "w18m_kd_dual_d1",
                "family": "nestor",
                "filename": "w18m_kd_dual_d1.safetensors",
                "weight": 0.34,
                "depth_offset": -0.5,
                "label_smoothing": 0.55,
                "use_witness": False,
                "input_norm": "dual_mad_raw200",
                "rot_tta_override": None,
            },
            {
                "name": "d1_w50",
                "family": "nestor",
                "filename": "nestor_d1_w50.safetensors",
                "weight": 0.3,
                "depth_offset": -1.0,
                "label_smoothing": 0.5,
                "use_witness": False,
                "input_norm": "fast_mad",
                "rot_tta_override": None,
            },
            {
                "name": "ka_v4_w35",
                "family": "koine",
                "filename": "ka_v4_w35.safetensors",
                "weight": 0.18,
                "depth_offset": 0.0,
                "label_smoothing": 0.5,
                "use_witness": False,
                "input_norm": "fast_mad",
                "rot_tta_override": 1,
            },
            {
                "name": "w18i_raw200_swin",
                "family": "swin3d",
                "filename": "w18i_raw200_swin.safetensors",
                "weight": 0.18,
                "depth_offset": 0.5,
                "label_smoothing": 0.5,
                "use_witness": False,
                "input_norm": "raw_ct200",
                "rot_tta_override": 1,
            },
        )
        fallback_wf: dict[str, Any] = {
            "m7_ckpt": "m7_vctomo_wiseft_w50.safetensors",
            "dinovol_ckpt": "g256_compass_qknorm_checkpoint_step_781000.pt",
            "atlas_ckpt": "atlas-mini-h-3DINKOK.safetensors",
            "focus_ckpt": "autofocus3d_v2.pt",
            "ckpts": tuple(sp["filename"] for sp in fallback_specs),
            "names": tuple(sp["name"] for sp in fallback_specs),
            "weights": "0.34,0.3,0.18,0.18",
            "depth_offsets": "-0.5,-1.0,0.0,0.5",
            "backbone_specs": fallback_specs,
        }
        fallback_preset: dict[str, Any] = {
            "predictor": "peel_first",
            "blend_mode": "gaussian",
            "preferred_slab_offsets": "-2,-1,0,1,2",
            "fusion": "geom",
            "geom_prob_floor": 0.02,
            "recal_mode": "softplus32_zero",
            "photometry_mode": "p2_shares_log60",
            "tone_curve_tau": 0.0,
            "u8_gamma": 1.0,
            "u8_tone_tau": 0.0,
            "chiral_agree_mode": "pure_kn",
            "no_witness_claims": True,
            "focal_scout_offsets": "-2.5,0,2.5",
            "focal_scout_mode": "dual_kn_chiral",
            "focal_scout_smooth_sigma": 7.0,
            "focal_scout_snap_scale": 0.35,
            "pf_read_depth_shift": 0.5,
            "af_write_scale": 1.0,
            "fixed_height_shift": 0.0,
            "zero_vx": 2.2,
            "aux_amp": 0.49,
            "no_pitch_phase": True,
            "crest_lock": False,
            "gate_meanshift": True,
            "adaptive_dual_frame": True,
            "af_polarity_rescue": False,
            "rot_tta": 2,
            "m7_slab": "auto",
            "atlas_batch_size": "auto",
            "aux_fast": True,
            "q4_weave_align": True,
            "q4_min_angle_deg": 8.0,
            "q4_interp_mode": "bicubic",
            "q4_conf_thr": 0.15,
            "q4_pad_px": 16,
            "q4_align_recto_90": False,
            "scout_prepass_skip_thr": 0.0,
            "compile_models": False,
            "aux_dropout_only": True,
            "aux_dropout_core_only": True,
            "aux_dropout_min_frac": 0.2,
        }
        return fallback_wf, fallback_preset

    return _champ_from_roster_spec(
        preset_name="v10_champ",
        roster_json=roster_json,
        default_blend_mode="gaussian",
        default_preferred_slab_offsets="-2,-1,0,1,2",
        weights_dir=weights_dir,
    )


def _v9_champ_from_roster_spec(
    *,
    roster_json: Path = V9_CHAMP_ROSTER_PATH,
    weights_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive `(V9_CHAMP_WEIGHT_FILES, INFER_PRESETS['v9_champ'])` from `roster_builder.parse_roster_spec`.

    Preserves the exact canonical backbone order `[d1_w50, ka_v4_w35, nd_v2_w65, na_v2, swin3d_v3p1_long]`
    so `d1_w50` is ALWAYS index 0 and ALWAYS chosen as the `"nestor"` focal scout (never `na_v2`).
    """
    if not roster_json.is_file():
        fallback_wf: dict[str, Any] = {
            "m7_ckpt": "m7_vctomo_wiseft_w50.safetensors",
            "dinovol_ckpt": "g256_compass_qknorm_checkpoint_step_781000.pt",
            "atlas_ckpt": "atlas-mini-h-3DINKOK.safetensors",
            "focus_ckpt": "autofocus3d_v2.pt",
            "ckpts": (
                "nestor_d1_w50.safetensors",
                "ka_v4_w35.safetensors",
                "nestor_d_v2_w65.safetensors",
                "nestor_a_v2.safetensors",
                "swin3d_v3p1.safetensors",
            ),
            "names": ("d1_w50", "ka_v4_w35", "nd_v2_w65", "na_v2", "swin3d_v3p1_long"),
            "weights": "0.44,0.16,0.14,0.14,0.12",
            "depth_offsets": "-1.0,0.0,-1.0,0.0,0.0",
        }
        fallback_preset: dict[str, Any] = {
            "predictor": "peel_first",
            "fusion": "geom",
            "geom_prob_floor": 0.02,
            "recal_mode": "softplus32_zero",
            "photometry_mode": "chiral_pure_r40",
            "tone_curve_tau": 0.0,
            "u8_gamma": 1.0,
            "u8_tone_tau": 0.0,
            "chiral_agree_mode": "pure_kn",
            "no_witness_claims": True,
            "focal_scout_offsets": "-2.5,0,2.5",
            "focal_scout_mode": "dual_kn_chiral",
            "focal_scout_smooth_sigma": 7.0,
            "focal_scout_snap_scale": 0.35,
            "pf_read_depth_shift": 0.5,
            "fixed_height_shift": 0.20,
            "zero_vx": 2.20,
            "aux_amp": 0.49,
            "no_pitch_phase": True,
            "gate_meanshift": True,
            "adaptive_dual_frame": True,
            "af_polarity_rescue": True,
            "rot_tta": 2,
            "m7_slab": "auto",
            "atlas_batch_size": "auto",
            "aux_fast": True,
        }
        return fallback_wf, fallback_preset

    parsed = parse_roster_spec(
        roster_json=roster_json,
        preset="v9_champ",
        pfs_root=ROOT,
        weights_dir=weights_dir,
    )
    cfg = parsed["predictor_cfg"]
    bks = list(parsed["backbones"])

    def _release_fname(path_obj: Path | None, *, fallback_name: str = "") -> str:
        if path_obj is None:
            return fallback_name
        bn = path_obj.name
        return "autofocus3d_v2.pt" if bn == "latest.pt" else bn

    ckpts_tuple = tuple(
        _V9_ROSTER_RELEASE_FILENAMES.get(str(sp["name"]), Path(sp["resolved_path"]).name)
        for sp in bks
    )
    names_tuple = tuple(str(sp["name"]) for sp in bks)
    weights_csv = ",".join(f"{float(sp['weight']):g}" for sp in bks)
    depth_offsets_csv = ",".join(f"{float(sp.get('depth_offset', 0.0)):.1f}" for sp in bks)
    scout_offs = cfg.get("focal_scout_offsets") or ()
    scout_offs_csv = ",".join(f"{float(v):g}" for v in scout_offs)

    weight_files: dict[str, Any] = {
        "m7_ckpt": _release_fname(parsed["m7_ckpt"]),
        "dinovol_ckpt": _release_fname(parsed["dinovol_ckpt"]),
        "atlas_ckpt": _release_fname(parsed["atlas_ckpt"]),
        "focus_ckpt": _release_fname(parsed["focus_ckpt"], fallback_name="autofocus3d_v2.pt"),
        "ckpts": ckpts_tuple,
        "names": names_tuple,
        "weights": weights_csv,
        "depth_offsets": depth_offsets_csv,
    }
    preset_defaults: dict[str, Any] = {
        "predictor": "peel_first",
        "fusion": str(cfg["fusion"]),
        "geom_prob_floor": float(cfg["geom_prob_floor"]),
        "recal_mode": str(cfg["recal_mode"]),
        "photometry_mode": str(cfg["photometry_mode"]),
        "tone_curve_tau": float(cfg["tone_curve_tau"]),
        "u8_gamma": 1.0,
        "u8_tone_tau": 0.0,
        "chiral_agree_mode": str(cfg["chiral_agree_mode"]),
        "no_witness_claims": (not bool(cfg["use_witness_claims"])),
        "no_rival_claims": (not bool(cfg["use_rival_claims"])),
        "focal_scout_offsets": scout_offs_csv,
        "focal_scout_mode": str(cfg["focal_scout_mode"]),
        "focal_scout_smooth_sigma": float(cfg["focal_scout_smooth_sigma"]),
        "focal_scout_snap_scale": float(cfg["focal_scout_snap_scale"]),
        "pf_read_depth_shift": float(cfg["read_depth_shift"]),
        "fixed_height_shift": float(cfg["fixed_height_shift"]),
        "zero_vx": float(cfg["zero_vx"]),
        "aux_amp": float(cfg["aux_amp"]),
        "no_pitch_phase": (not bool(cfg["apply_pitch_phase"])),
        "gate_meanshift": bool(cfg["gate_meanshift"]),
        "adaptive_dual_frame": bool(cfg["adaptive_dual_frame"]),
        "af_polarity_rescue": bool(cfg["af_polarity_rescue"]),
        "rot_tta": int(cfg["rot_tta"]),
        "m7_slab": str(cfg["m7_slab"]),
        "atlas_batch_size": str(cfg["atlas_batch_size"]),
        "aux_fast": bool(cfg["aux_fast"]),
    }
    return weight_files, preset_defaults


V9_CHAMP_WEIGHT_FILES, _V9_CHAMP_PRESET_DEFAULTS = _v9_champ_from_roster_spec()
V10_CHAMP_WEIGHT_FILES, _V10_CHAMP_PRESET_DEFAULTS = _v10_champ_from_roster_spec()
V11_CHAMP_WEIGHT_FILES, _V11_CHAMP_PRESET_DEFAULTS = _v11_champ_from_roster_spec()
V12_CHAMP_WEIGHT_FILES, _V12_CHAMP_PRESET_DEFAULTS = _v12_champ_from_roster_spec()
V13_CHAMP_WEIGHT_FILES, _V13_CHAMP_PRESET_DEFAULTS = _v13_champ_from_roster_spec()

PRESET_WEIGHT_FILES: dict[str, dict[str, Any]] = {
    "v8_champ": V8_CHAMP_WEIGHT_FILES,
    "v9_champ": V9_CHAMP_WEIGHT_FILES,
    "v10_champ": V10_CHAMP_WEIGHT_FILES,
    "v11_champ": V11_CHAMP_WEIGHT_FILES,
    "v12_champ": V12_CHAMP_WEIGHT_FILES,
    "v13_champ": V13_CHAMP_WEIGHT_FILES,
}


def _resolve_preset_weights_dir(args: argparse.Namespace) -> list[str]:
    """Auto-wire unset champion weight flags when `--preset {v8..v13}_champ --weights-dir <DIR>` is provided.

    For `--preset v13_champ` / `v12_champ` / `v11_champ` / `v10_champ` / `v9_champ`, resolves directly through
    `roster_builder.parse_roster_spec` so canonical backbone ordering and per-backbone specs (`label_smoothing`,
    `input_norm`, `rot_tta_override`) match `config/v{13,12,11,10,9}_champ_roster.json` bit-for-bit.
    Explicit CLI flags always take precedence.
    Returns the list of auto-wired paths so missing files fail closed immediately instead of silently dropping out.
    """
    auto_wired: list[str] = []
    preset_name = str(args.preset)
    if args.weights_dir and preset_name == "v13_champ":
        spec, _ = _v13_champ_from_roster_spec(weights_dir=args.weights_dir)
    elif args.weights_dir and preset_name == "v12_champ":
        spec, _ = _v12_champ_from_roster_spec(weights_dir=args.weights_dir)
    elif args.weights_dir and preset_name == "v11_champ":
        spec, _ = _v11_champ_from_roster_spec(weights_dir=args.weights_dir)
    elif args.weights_dir and preset_name == "v10_champ":
        spec, _ = _v10_champ_from_roster_spec(weights_dir=args.weights_dir)
    elif args.weights_dir and preset_name == "v9_champ":
        spec, _ = _v9_champ_from_roster_spec(weights_dir=args.weights_dir)
    else:
        spec = PRESET_WEIGHT_FILES.get(preset_name)
    if args.weights_dir and spec is not None:
        wdir = Path(args.weights_dir)
        for attr in ("m7_ckpt", "dinovol_ckpt", "atlas_ckpt", "focus_ckpt", "write_focus_ckpt"):
            if getattr(args, attr, None) is None and spec.get(attr):
                p = str(wdir / spec[attr])
                setattr(args, attr, p)
                auto_wired.append(p)
        if not args.ckpt:
            ckpts = [str(wdir / fn) for fn in spec["ckpts"]]
            args.ckpt = ckpts
            auto_wired.extend(ckpts)
            if args.weights is None:
                args.weights = str(spec["weights"])
            if spec.get("depth_offsets") and getattr(args, "depth_offsets", None) is None:
                args.depth_offsets = str(spec["depth_offsets"])
            if spec.get("names") and not getattr(args, "_preset_backbone_names", None):
                args._preset_backbone_names = tuple(spec["names"])
            if spec.get("backbone_specs") and not getattr(args, "_preset_backbone_specs", None):
                args._preset_backbone_specs = tuple(spec["backbone_specs"])
    return auto_wired


INFER_PRESETS: dict[str, dict[str, Any]] = {
    "custom": {},
    "v7_champ": {
        "predictor": "peel_first",
        "fusion": "geom",
        "recal_mode": "softplus32",
        "photometry_mode": "chiral_pure",
        "tone_curve_tau": 0.0,
        "u8_gamma": 0.45,
        "u8_tone_tau": 0.0,
        "chiral_agree_mode": "pure_kn",
        "focal_scout_offsets": "-2.5,0,2.5",
        "focal_scout_mode": "dual_kn_chiral",
        "focal_scout_smooth_sigma": 7.0,
        "focal_scout_snap_scale": 0.35,
        "pf_read_depth_shift": 0.5,
        "fixed_height_shift": 0.20,
        "zero_vx": 2.20,
        "aux_amp": 0.49,
        "no_pitch_phase": True,
        "gate_meanshift": True,
        "adaptive_dual_frame": True,
        "af_polarity_rescue": True,
        "rot_tta": 2,
    },
    "v8_champ": {
        "predictor": "peel_first",
        "fusion": "geom",
        "recal_mode": "softplus32_zero",
        "photometry_mode": "chiral_pure_r40",
        "tone_curve_tau": 0.0,
        "u8_gamma": 1.0,
        "u8_tone_tau": 0.0,
        "chiral_agree_mode": "pure_kn",
        "focal_scout_offsets": "-2.5,0,2.5",
        "focal_scout_mode": "dual_kn_chiral",
        "focal_scout_smooth_sigma": 7.0,
        "focal_scout_snap_scale": 0.35,
        "pf_read_depth_shift": 0.5,
        "fixed_height_shift": 0.20,
        "zero_vx": 2.20,
        "aux_amp": 0.49,
        "no_pitch_phase": True,
        "gate_meanshift": True,
        "adaptive_dual_frame": True,
        "af_polarity_rescue": True,
        "rot_tta": 2,
        "m7_slab": "auto",
        "atlas_batch_size": "auto",
        "aux_fast": True,
    },
    "v9_champ": _V9_CHAMP_PRESET_DEFAULTS,
    "v10_champ": _V10_CHAMP_PRESET_DEFAULTS,
    "v11_champ": _V11_CHAMP_PRESET_DEFAULTS,
    "v12_champ": _V12_CHAMP_PRESET_DEFAULTS,
    "v13_champ": _V13_CHAMP_PRESET_DEFAULTS,
}


def _classify_backbone_from_meta(
    meta: dict[str, Any],
    ckpt_path: str | Path,
    mdl: torch.nn.Module,
    *,
    disable_witness: bool = False,
) -> tuple[str, float, bool]:
    """Classify `(family, label_smoothing, use_witness)` strictly from `load_any_compliant_backbone` `meta`.

    Zero filename-substring heuristics (`"nestor"`, `"deconly"`, `"scribble"` are NEVER inspected) so
    renamed public-release checkpoints behave identically; witness usage is determined strictly from
    `meta.get("use_witness")` / `hasattr(mdl, "forward_with_witness")` and explicit CLI fallback.
    """
    del ckpt_path  # strictly metadata-driven!
    arch = str(meta.get("arch", "")).lower()
    if arch.startswith("paranke_"):
        ls = float(meta["label_smoothing"]) if meta.get("label_smoothing") is not None else 0.0
        return "resunet3d", ls, False
    if arch.startswith("convnext"):
        if meta.get("label_smoothing") is not None:
            ls = float(meta["label_smoothing"])
        elif "target_lo" in meta:
            ls = 2.0 * float(meta["target_lo"])
        else:
            ls = 0.04
        return "convnext", ls, False
    if arch.startswith("swin3d"):
        return "swin3d", 0.5, False
    if arch.startswith("dinovol"):
        return "vit", 0.0, False
    if arch.startswith("nestor_"):
        return "nestor", 0.5, False
    if disable_witness:
        use_wit = False
    elif "use_witness" in meta:
        use_wit = bool(meta["use_witness"]) and hasattr(mdl, "forward_with_witness")
    else:
        use_wit = hasattr(mdl, "forward_with_witness")
    return "koine", 0.5, use_wit


def _load_readers(
    *,
    ckpts: list[str],
    arch: str,
    preset: str,
    focus_ckpt: str | None,
    weights_csv: str | None,
    read_depth_shift: float,
    max_read_dz: float | None,
    fusion: str,
    use_central_witness: bool,
    reflect_inpaint: bool,
    full_rev_ensemble: bool,
    knees_json: str | None,
    device: torch.device,
) -> tuple[list[Any], list[float]]:
    w_list = _parse_weights(weights_csv, len(ckpts))
    knees_map = _load_knees_map(knees_json)

    if arch == "koine_af_ensemble":
        if not focus_ckpt:
            raise ValueError("--reader-arch koine_af_ensemble requires --focus-ckpt <AutoFocus3D ckpt>")
        focus = load_autofocus3d_checkpoint(focus_ckpt, device=device)
        if int(getattr(focus, "in_ch", 1)) != 1:
            raise ValueError(
                f"--reader-arch koine_af_ensemble only feeds 1-channel fast_mad inputs, "
                f"but --focus-ckpt {focus_ckpt} requires in_ch={focus.in_ch}. "
                "Use --predictor peel_first for 2-channel AutoFocus3D checkpoints or supply a 1-ch focus checkpoint."
            )
        backbones: list[tuple[Any, ...]] = []
        for ck, wt in zip(ckpts, w_list):
            mdl, meta = load_any_compliant_backbone(ck, device=device, strict=True)
            fam, ls_meta, _ = _classify_backbone_from_meta(meta, ck, mdl)
            if fam == "koine":
                p_name = _infer_koine_preset(ck, preset)
                ls = float(KOINE_PRESET_SPECS[p_name].label_smoothing)
            else:
                ls = float(ls_meta)
            knee = _resolve_knee_for_ckpt(ck, knees_map)
            backbones.append((mdl, wt, ls, knee))
        adapter = SharedAutoFocusEnsembleAdapter(
            focus=focus,
            backbones=backbones,
            read_depth_shift=float(read_depth_shift),
            max_read_dz=max_read_dz,
            fusion=fusion,
            use_central_witness=bool(use_central_witness),
            reflect_inpaint=bool(reflect_inpaint),
            full_rev_ensemble=bool(full_rev_ensemble),
        )
        return [adapter], [1.0]

    readers: list[Any] = []
    for ck in ckpts:
        if arch == "koine":
            model, _ = load_koine_planar(ck, device=device, strict=True)
            spec = KOINE_PRESET_SPECS[_infer_koine_preset(ck, preset)]
            readers.append(KoinePlanarAdapter(model, spec=spec, recalibrate_prob=True))
        elif arch == "koine_af":
            raw = torch.load(ck, map_location="cpu", weights_only=False)
            ls = float(raw.get("backbone_label_smoothing", 0.5))
            model = KoineAutoFocusReader(backbone_label_smoothing=ls, recalibrate_output_logits=True)
            sd = raw.get("ema_state_dict") or raw.get("state_dict") or raw
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            readers.append(KoineAutoFocusAdapter(model, read_depth_shift=float(read_depth_shift)))
        elif arch == "localized_v5":
            raw = torch.load(ck, map_location="cpu", weights_only=False)
            in_ch = int(raw.get("in_ch", 1))
            widths = tuple(raw.get("widths", (16, 48, 96, 256, 384, 512)))
            d_out = int(raw.get("depth_out_slices", 11))
            fpn_ch = int(raw.get("fpn_3d_ch", 24))
            model = LocalizedReaderV5(in_ch=in_ch, widths=widths, depth_out_slices=d_out, fpn_3d_ch=fpn_ch)
            sd = raw.get("ema_state_dict") or raw.get("state_dict") or raw
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            readers.append(LocalizedReaderV5Adapter(model))
        else:
            raise ValueError(f"Unsupported --reader-arch: {arch}")
    return readers, w_list


def _assert_out_dir_safe_to_start(
    runner: SinglePassVolumeRunner,
    *,
    resume: bool,
    overwrite: bool,
) -> None:
    """Fail closed if prior output or checkpoint state exists without --resume or --overwrite.

    Preserves multi-worker parallel launch safety: when ``workers > 1``, sibling workers legitimately
    share ``out_dir/0`` and ``_state/<run_key>/merge``, so only this worker's own state directory
    (``runner.wdir``) triggers the guard (stale merge markers are checked separately inside
    ``SinglePassVolumeRunner.run``).
    """
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive; choose one.")
    if resume or overwrite:
        return
    out_dir = Path(runner.out_dir)
    if not out_dir.exists():
        return
    found: list[str] = []
    if int(getattr(runner, "workers", 1)) == 1:
        if (out_dir / "0").exists():
            found.append("0/")
        cache_root = out_dir / ".sp_cache"
        if cache_root.exists() and any(cache_root.iterdir()):
            found.append(".sp_cache/")
    if runner.wdir.exists() and any(runner.wdir.iterdir()):
        found.append(str(runner.wdir.relative_to(out_dir)))
    if found:
        joined = ", ".join(dict.fromkeys(found))
        raise FileExistsError(
            f"Refusing to overwrite existing output/progress in {out_dir} (found: {joined}). "
            "Pass --resume to continue from saved progress, --overwrite to wipe and restart, "
            "or choose a fresh --out directory."
        )


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _format_progress_line(info: dict[str, Any]) -> str:
    worker = int(info.get("worker", 0))
    workers = max(1, int(info.get("workers", 1)))
    crops = int(info.get("crops", 0))
    total = int(info.get("total_crops", 0))
    crops_new = int(info.get("crops_this_call", crops))
    skipped = int(info.get("crops_skipped_empty", 0))
    sec = float(info.get("sec", 0.0))
    row = info.get("row", "?")
    pct = (100.0 * crops / total) if total > 0 else 0.0
    rate_str = f"{sec / crops_new:.2f} s/crop" if crops_new > 0 else "n/a"
    if total > 0 and crops_new > 0 and crops <= total:
        eta_str = _format_eta((total - crops) * (sec / crops_new))
    else:
        eta_str = "n/a"
    return (
        f"[infer_volume] w{worker}/{workers} row={row} "
        f"crops={crops}/{total} ({pct:.1f}%) skipped_empty={skipped} "
        f"elapsed={_format_eta(sec)} rate={rate_str} eta={eta_str}"
    )


def _log_progress(info: dict[str, Any]) -> None:
    print(_format_progress_line(info), file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    raw_argv = _normalize_negative_list_cli_argv(list(argv) if argv is not None else list(sys.argv[1:]))
    pre_ap = argparse.ArgumentParser(add_help=False)
    pre_ap.add_argument("--preset", choices=list(INFER_PRESETS.keys()), default="custom")
    pre_args, _ = pre_ap.parse_known_args(raw_argv)

    ap = argparse.ArgumentParser(
        description="Vesuvius 2027 3D Ink Single-Pass Volume Inference CLI",
        allow_abbrev=False,
    )
    ap.add_argument("--preset", choices=list(INFER_PRESETS.keys()), default="custom", help="Optional champion preset (explicit flags override preset defaults)")
    ap.add_argument(
        "--weights-dir",
        default=None,
        help="Optional directory containing the champion weights; with --preset v10_champ / v9_champ / v8_champ or --roster-json, resolves weight files here",
    )
    ap.add_argument(
        "--roster-json",
        default=None,
        help="Optional canonical PeelFirst roster JSON (loaded via roster_builder.parse_roster_spec; supports Wave-18 Q4/dual/compile fields)",
    )
    ap.add_argument("--volume", required=True, help="Path or S3/HTTPS URL to input CT volume (.zarr/.vcd3d.zarr/.npy)")
    ap.add_argument("--out", required=True, help="Output OME-Zarr directory")
    ap.add_argument("--voxel-um", type=float, required=True, help="Physical voxel size in micrometers (e.g. 9.362 or 8.640)")
    ap.add_argument("--predictor", choices=["peel_first", "factorized", "rectofield"], default="peel_first")
    ap.add_argument("--ckpt", action="append", default=None, help="Reader checkpoint path (repeatable for ensemble; auto-wired by --preset v8_champ --weights-dir)")
    ap.add_argument("--no-witness-idx", type=int, action="append", default=[], help="0-based --ckpt indices whose central-7 witness head should be disabled")
    ap.add_argument("--weights", default=None, help="Optional comma-separated reader weights matching --ckpt")
    ap.add_argument(
        "--reader-arch",
        choices=["koine_af_ensemble", "koine_af", "koine", "localized_v5"],
        default="koine_af_ensemble",
    )
    ap.add_argument("--focus-ckpt", default=None, help="AutoFocus3D checkpoint (for koine_af_ensemble / peel_first)")
    ap.add_argument("--write-focus-ckpt", default=None, help="Optional separate write-height AutoFocus3D checkpoint (peel_first)")
    ap.add_argument("--m7-ckpt", default=None, help="Official Apache-2.0 Surface M7 checkpoint (surface_m7_nnunet_fold0_best.pth)")
    ap.add_argument("--m7-tta-views", type=int, default=2, choices=[2, 4], help="Surface M7 dihedral TTA views (2=legacy default, 4=4-way dihedral)")
    ap.add_argument(
        "--m7-contrast-mode",
        default="raw",
        choices=["raw", "mix_2r2q_w65_35", "mix_2r2q_soft16", "mix_2r2q_meanstd"],
        help="Surface M7 4-view contrast TTA mode ('raw'=default, 'mix_2r2q_*' requires --m7-tta-views 4)",
    )
    ap.add_argument("--m7-slab", default="32", help="Surface M7 z-slab width ('32'=legacy default, '0'=full 256^3 forward, 'auto'=0 when VRAM>=24GB)")
    ap.add_argument("--chart-width", type=int, default=224, choices=[192, 224, 256], help="Peel-First sheet chart width in pixels (224=default, 256=wider context)")
    ap.add_argument("--scout-prepass-skip-thr", type=float, default=0.0, help="Pre-pass skip all backbone forwards on sheets with pw_chiral_box3 scout peak < thr (0.0=off)")
    ap.add_argument("--aux-fast", dest="aux_fast", action="store_true", help="Fast aux scoring (rot_tta=1, no focal_scout on aux fallback pass; ~3x faster aux)")
    ap.add_argument("--no-aux-fast", dest="aux_fast", action="store_false", help="Disable fast aux scoring (overrides preset default)")
    ap.add_argument("--atlas-batch-size", default="4", help="AtlasMiniH tile batch size ('4', '8', or 'auto'=8 when VRAM>=24GB)")
    ap.add_argument("--nestor-depth-offset", type=float, default=0.0, help="Optional per-family reader depth offset (vx) for nestor backbones (e.g. -1.0)")
    ap.add_argument(
        "--depth-offsets",
        default=None,
        help="Optional comma-separated per-backbone depth offsets (vx) matching --ckpt (e.g. '--depth-offsets=-1.0,0.0,-1.0,0.0,0.0'; takes precedence over --nestor-depth-offset)",
    )
    ap.add_argument(
        "--geom-prob-floor",
        type=float,
        default=1.0e-4,
        help="Minimum per-backbone probability floor before log-geometric fusion in peel_first (default 1e-4; e.g. 0.02 prevents uint8 tie-collapse)",
    )
    ap.add_argument(
        "--no-witness-claims",
        dest="no_witness_claims",
        action="store_true",
        help="Disable central-7 witness claim floor in peel_first photometry (sets use_witness_claims=False; default True)",
    )
    ap.add_argument(
        "--witness-claims",
        dest="no_witness_claims",
        action="store_false",
        help="Enable central-7 witness claim floor in peel_first photometry (overrides preset default)",
    )
    ap.add_argument(
        "--no-rival-claims",
        dest="no_rival_claims",
        action="store_true",
        help="Disable inter-sheet rival-claim suppression in peel_first photometry (sets use_rival_claims=False; default True)",
    )
    ap.add_argument(
        "--rival-claims",
        dest="no_rival_claims",
        action="store_false",
        help="Enable inter-sheet rival-claim suppression in peel_first photometry (overrides preset default)",
    )
    ap.add_argument("--paranke-ls", type=float, default=None, help="Optional label-smoothing override for ParankeResUNet3D backbones (default 0.0)")
    ap.add_argument("--aux-dropout-only", action="store_true", help="Drop aux Atlas-ridge sheets shadowed by primary M7 sheets before scoring")
    ap.add_argument("--aux-dropout-min-px", type=int, default=64, help="Minimum uncovered pixels to keep an aux sheet when --aux-dropout-only is active (default 64)")
    ap.add_argument("--aux-dropout-core-only", action="store_true", help="Restrict aux-dropout coverage check strictly to [32:224]^3 crop core")
    ap.add_argument("--aux-dropout-min-frac", type=float, default=0.0, help="Min uncovered core fraction to keep an aux sheet (default 0.0)")
    ap.add_argument("--bridge-interior-holes", action="store_true", help="Enable 3-guard interior harmonic hole-bridging in sheet_peel")
    ap.add_argument("--q4-weave-align", action="store_true", help="Enable native Q4_FFT v2 continuous weave-axis canonicalization in peel_first")
    ap.add_argument("--q4-min-angle-deg", type=float, default=8.0, help="Q4_FFT zero-blur no-op threshold in degrees (default 8.0)")
    ap.add_argument("--q4-interp-mode", choices=["bilinear", "bicubic", "nearest"], default="bicubic", help="Q4_FFT resampling mode (default bicubic)")
    ap.add_argument("--q4-conf-thr", type=float, default=0.15, help="Q4_FFT coherence confidence threshold (default 0.15)")
    ap.add_argument("--q4-pad-px", type=int, default=16, help="Q4_FFT reflect padding in pixels (default 16)")
    ap.add_argument("--q4-align-recto-90", action="store_true", help="Disambiguate 90 deg recto vs verso fiber axis using Q2_FFT")
    ap.add_argument("--compile-models", action="store_true", help="Enable safe CUDA torch.compile(..., mode='default') with eager fallback")
    ap.add_argument("--compile-eager-max-batch", type=int, default=8, help="Batch-size threshold below which compiled backbones execute eagerly (default 8; 4 for dense scrolls)")
    ap.add_argument("--masked-group-norm", action="store_true", help="Enable pure-functional MaskedGroupNorm3d on valid peeled pixels for resunet3d backbones")
    ap.add_argument("--mgn-min-ok-frac", type=float, default=0.0, help="Min valid-pixel fraction [0,1] to activate MaskedGroupNorm3d per sheet (0.0=always)")
    ap.add_argument("--mgn-encoder-only", action="store_true", help="Apply MaskedGroupNorm3d strictly to encoder/down stages (keep standard GN in decoder/head)")
    ap.add_argument("--z-interp-mode", choices=list(Z_INTERP_MODES), default="bilinear", help="Axial depth resampling filter in peel_first ('bilinear' or 'catmull_rom')")
    ap.add_argument("--chiral-pol-rescue-cos-thr", type=float, default=0.0, help="Air-gap-immune grazing chiral polarity rescue cosine threshold (0.0=off; 0.45=grazing guard)")
    ap.add_argument("--fix-flipped-pitch-phase", action="store_true", help="Reverse pitch-phase sign for polarity-flipped sheets in _snap_heights")
    ap.add_argument("--af-polarity-thresh", type=float, default=2.0, help="AutoFocus3D symmetric logit threshold for polarity rescue (default 2.0)")
    ap.add_argument(
        "--photometry-mode",
        choices=list(PHOTOMETRY_MODES),
        default="chiral_pure",
    )
    ap.add_argument("--chiral-agree-mode", choices=list(CHIRAL_AGREE_MODES), default="legacy")
    ap.add_argument("--af-write-scale", type=float, default=1.0, help="Damping factor on AutoFocus3D physical writeback shift (0.0 = reader-only AF)")
    ap.add_argument("--pf-read-depth-shift", type=float, default=0.0, help="Decoupled read depth offset (vx) added in peel_first AutoFocus stack sampling")
    ap.add_argument("--no-pitch-phase", action="store_true", help="Disable heuristic 9.36um pitch_phase_offset shift (peel_first)")
    ap.add_argument("--soft-crack-support", action="store_true", help="Allow GPU inpainting to bridge narrow 1-3 px vertical cracks (peel_first)")
    ap.add_argument("--bridge-crack-px", type=int, default=0, help="Morphologically close hairline sheet cracks <= N px wide in sheet_peel (0=off, 5=test)")
    ap.add_argument("--extrap-clamp-vx", type=float, default=0.0, help="Clamp one-sided tangent extrapolation deviation in sheet_peel (0.0=legacy off; 3.5=anti-needle)")
    ap.add_argument("--height-smooth-passes", type=int, default=0, help="Normalized 5x5 Gaussian height smoothing passes on supported sheet heights (0=legacy off; 1-2=anti-corrugation)")
    ap.add_argument("--peel-mode", choices=["standard", "high_recall"], default="standard", help="Multi-sheet discovery preset in sheet_peel (standard or high_recall)")
    ap.add_argument("--max-write-dz-perp", type=float, default=0.0, help="Optional perpendicular AutoFocus writeback clamp in voxels (0.0=off)")
    ap.add_argument("--voronoi-margin-vx", type=float, default=0.0, help="Cross-family Voronoi mid-plane sheet competition guard margin in voxels (0.0=off)")
    ap.add_argument("--voronoi-ramp-vx", type=float, default=0.0, help="Cross-family Voronoi mid-plane soft-ramp width in voxels (0.0=off)")
    ap.add_argument("--voronoi-sep-lo-vx", type=float, default=2.5, help="Lower sheet-separation threshold (vx) for Voronoi duplicate immunity")
    ap.add_argument("--voronoi-sep-hi-vx", type=float, default=3.5, help="Upper sheet-separation threshold (vx) for full Voronoi guard engagement")
    ap.add_argument("--gate-meanshift", action="store_true", help="Use surgical mean-shift gating across cracks/voids in sheet_peel (peel_first)")
    ap.add_argument("--adaptive-aux-amp", action="store_true", help="Enable uncertainty-adaptive auxiliary sheet amplitude in projection (peel_first)")
    ap.add_argument("--dropout-aux-amp", type=float, default=None, help="Raise aux_amp ONLY where NO primary M7 sheet exists within +-4 vx (e.g. 0.90)")
    ap.add_argument("--aux-peak-radius", type=int, default=7, help="Aux Atlas-ridge sheet discovery peak separation radius in vx (default 7; 4 for tight wraps)")
    ap.add_argument("--anchor-pool-k", type=int, default=9, help="Odd 3D max-pool kernel size for M7 suppression of Atlas ridge in anchor_surface_field (default 9; 5 for crack rescue)")
    ap.add_argument("--anchor-close-scale", type=float, default=1.0, help="Scale [0,1] on M7 suppression in anchor_surface_field (default 1.0; 0.65 softens suppression)")
    ap.add_argument("--no-auto-no-umbilicus-pol-rescue", action="store_true", help="Disable automatic AutoFocus polarity rescue fallback when umbilicus is absent (peel_first)")
    ap.add_argument("--grazing-polarity-cos-thr", type=float, default=0.0, help="Trigger per-sheet AutoFocus polarity rescue when |dot(sheet_normal, inward)| < thr (0.0=off; 0.25=grazing guard)")
    ap.add_argument("--scout-blank-skip-thr", type=float, default=0.0, help="Skip rot_tta>1 views on clearly blank sheets with k0 peak < thr (0.0=off; 0.08=~40%% speedup)")
    ap.add_argument("--m7-blur-sigma", type=float, default=0.0, help="Optional 3D Gaussian low-pass sigma (vx) applied ONLY to M7 input (0.0 = off, leaves readers crisp)")
    ap.add_argument("--fixed-height-shift", type=float, default=0.0, help="Optional fixed physical height shift in voxels (peel_first)")
    ap.add_argument(
        "--tone-curve-tau",
        type=float,
        default=0.0,
        help="Monotonic per-crop tone curve p*(1+tau)/(p+tau) inside PeelFirst (0.0=legacy default; 0.15 for bright float32)",
    )
    ap.add_argument(
        "--u8-gamma",
        type=float,
        default=1.0,
        help="Post-blend monotonic gamma p**gamma strictly after float32 crop blending before uint8 export (1.0=legacy bit-exact; 0.40-0.55 prevents uint8 zero-tie collapse)",
    )
    ap.add_argument(
        "--u8-tone-tau",
        type=float,
        default=0.0,
        help="Post-blend monotonic tone curve p*(1+tau)/(p+tau) strictly after float32 crop blending before u8-gamma & uint8 export (0.0=off)",
    )
    ap.add_argument(
        "--provenance-json",
        action="append",
        default=None,
        help="Optional weights_provenance.json SHA-256 allowlist (repeatable; manifests are merged) for fail-closed runtime verification",
    )
    ap.add_argument(
        "--no-auto-provenance",
        action="store_true",
        default=False,
        help="Opt-out of automatic config/weights_provenance.json + config/v7_trained_weights_provenance.json SHA-256 verification under --preset v10_champ (synthetic tests only)",
    )
    ap.add_argument("--max-af-dz", type=float, default=1.6, help="AutoFocus3D clamp radius in voxels (peel_first)")
    ap.add_argument("--af-dz-smooth", type=float, default=4.0, help="AutoFocus3D lateral smoothing sigma in px (peel_first)")
    ap.add_argument("--aux-amp", type=float, default=0.85, help="Auxiliary AtlasMiniH sheet amplitude where M7 misses (peel_first)")
    ap.add_argument("--pf-rival-margin", type=float, default=0.65, help="Co-inked rival margin in peel_first ownership")
    ap.add_argument("--no-aux-pass", dest="no_aux_pass", action="store_true", help="Disable auxiliary AtlasMiniH ridge pass (peel_first)")
    ap.add_argument("--aux-pass", dest="no_aux_pass", action="store_false", help="Enable auxiliary AtlasMiniH ridge pass (overrides preset default)")
    ap.add_argument("--no-af-height-snap", action="store_true", help="Disable AutoFocus3D physical height snapping (peel_first)")
    ap.add_argument("--af-polarity-rescue", action="store_true", help="Enable AutoFocus3D inverted-fold polarity rescue (peel_first)")
    ap.add_argument("--crest-lock", action="store_true", help="Enable full-res +-2.5 vx M7 crest-locking onto papyrus dimples/wrinkles")
    ap.add_argument("--crest-lock-max-shift", type=float, default=2.5, help="Max crest-lock shift in voxels (default 2.5)")
    ap.add_argument(
        "--focal-scout-offsets",
        default="",
        help="Comma-separated depth offsets (vx) for zero-training focal scout (e.g. '--focal-scout-offsets=-2.5,0,2.5')",
    )
    ap.add_argument(
        "--focal-scout-mode",
        default="primary",
        choices=list(FOCAL_SCOUT_MODES),
        help="Focal-scout mode (primary, primary_chiral, dual_kn, dual_kn_chiral)",
    )
    ap.add_argument("--focal-scout-smooth-sigma", type=float, default=7.0, help="Focal-scout Gaussian diffusion sigma in px (default 7.0)")
    ap.add_argument("--focal-scout-temp", type=float, default=0.25, help="Focal-scout logit softmax temperature (default 0.25)")
    ap.add_argument("--focal-scout-snap-heights", action="store_true", help="Snap physical writeback heights using 1.0x focal-scout dz (backward-compat alias)")
    ap.add_argument(
        "--focal-scout-snap-scale",
        type=float,
        default=None,
        help="Optional partial damping scale on focal-scout physical height snap (e.g. 0.35; overrides --focal-scout-snap-heights when set)",
    )
    ap.add_argument("--focal-scout-max-dz", type=float, default=3.0, help="Focal-scout max shift clamp in voxels (default 3.0)")
    ap.add_argument("--koine-preset", default="kalamos-s", choices=sorted(KOINE_PRESET_SPECS.keys()))
    ap.add_argument("--atlas-ckpt", default=None, help="Optional AtlasMiniH-3DINKOK safetensors checkpoint")
    ap.add_argument("--dinovol-ckpt", default=None, help="Optional DINOVOL backbone checkpoint (for AtlasMiniH)")
    ap.add_argument("--signed-fiber-ckpt", default=None, help="Optional SignedFiberHead checkpoint")
    ap.add_argument("--restorer", default=None, help="Optional UNet3DRestorer checkpoint (rectofield only)")
    ap.add_argument(
        "--gate-mode",
        choices=["sheet_atlas_snap", "atlas_ridge", "focus_snap", "dz_zerocross", "atlas_band", "none"],
        default="sheet_atlas_snap",
        help="FactorizedLift3DPredictor single-sheet localization gate",
    )
    ap.add_argument("--flat-vx", type=float, default=None, help="Flat-top plateau half-width (vx; default 0.50 for peel_first, 1.0 for factorized)")
    ap.add_argument("--zero-vx", type=float, default=None, help="Outer zero cutoff half-width (vx; default 2.10 for peel_first, 2.8 for factorized)")
    ap.add_argument("--read-depth-shift", type=float, default=1.0, help="Depth shift toward recto (vx)")
    ap.add_argument("--max-read-dz", type=float, default=2.5, help="Clamp AutoFocus read reach in 3D (<=0 disables)")
    ap.add_argument("--fusion", choices=["geom", "hybrid", "logit", "arith"], default="geom", help="Cross-expert calibration fusion")
    ap.add_argument(
        "--recal-mode",
        choices=list(RECAL_MODES),
        default="piecewise",
        help="Label-smoothing recalibration mode in peel_first (piecewise=legacy, softplus32/softplus20_f23=smooth, raw_chiral_pw=raw-logit chiral agree)",
    )
    ap.add_argument("--rival-beta", type=float, default=1.5, help="Rival-sheet logit ownership beta (0 disables)")
    ap.add_argument("--rival-margin", type=float, default=1.0, help="Rival-sheet logit margin for co-inked sheets")
    ap.add_argument("--rev-veto-gamma", type=float, default=0.75, help="Reverse-face veto strength (>0 enables; 0 disables)")
    ap.add_argument("--rev-veto-mode", choices=["chiral", "mult", "unified_3way"], default="chiral", help="Reverse-face veto mode (chiral logit competition, unified_3way chiral+rival+shares, or legacy mult)")
    ap.add_argument("--no-sheet-shares", action="store_true", help="Disable per-sheet global chirality mass share in unified_3way mode")
    ap.add_argument("--reflect-inpaint", action="store_true", help="Enable fast GPU boundary inpainting across sheet cracks/air edges")
    ap.add_argument("--full-rev-ensemble", action="store_true", help="Run full ensemble on active reverse sheets instead of primary backbone only")
    ap.add_argument("--adaptive-dual-frame", action="store_true", help="Trigger orthogonal 2nd-frame foliation when normal-tensor fold anisotropy λ1/λ2 >= 0.22")
    ap.add_argument("--knees-json", default=None, help="Optional per-reader calibration knees JSON (e.g. calibration_v33.json)")
    ap.add_argument("--central-witness", action="store_true", help="Enable AutoFocus-centered central-7-slice single-sheet witness in rival ownership")
    ap.add_argument("--attractor-filter", action="store_true", help="Filter diverging air-gap saddles in focus_snap")
    ap.add_argument("--auto-polarity", choices=["off", "grazing", "smart", "always"], default="smart")
    ap.add_argument("--sheet-batch-size", type=int, default=16)
    ap.add_argument("--resunet3d-batch-size", type=int, default=8, help="Micro-batch size for 3D ResUNet backbones in peel_first (default 8)")
    ap.add_argument("--no-rot180", action="store_true")
    ap.add_argument(
        "--rot-tta",
        type=int,
        default=None,
        choices=[1, 2, 4],
        help="In-plane rotational TTA views (1, 2=rot180, 4={0,90,180,270}; overrides --no-rot180 when set)",
    )
    ap.add_argument("--writeback", choices=["autofocus_cosine", "tapered_voronoi", "dense"], default="autofocus_cosine")
    ap.add_argument("--scroll", default=None, help="Scroll ID (required for --z-roi reserved)")
    ap.add_argument("--volume-id", default=None, help="Optional volume ID override for --z-roi reserved")
    ap.add_argument("--z-range", default=None, help="Explicit Z slice range Z0:Z1")
    ap.add_argument("--z-roi", default=None, choices=["reserved", "full"], help="Named Z ROI selector")
    ap.add_argument("--umbilicus", default=None, help="Optional Exception-1 umbilicus file (.txt/.csv/.json)")
    ap.add_argument("--umbilicus-dir", default=None, help="Directory containing built-in <scroll>.json umbilicus files")
    ap.add_argument("--allow-no-umbilicus", action="store_true", help="Explicitly allow eligible-scroll inference without an umbilicus")
    ap.add_argument("--allow-voxel-um-override", action="store_true", help="Allow --voxel-um to override conflicting OME-Zarr physical metadata")
    ap.add_argument("--crop", type=int, default=None, help="Cubic crop size in voxels (default: auto <= floor(2500/voxel_um) rounded down to multiple of 32, capped at 256)")
    ap.add_argument("--step", type=int, default=None, help="Crop lattice stride in voxels (default: crop // 2)")
    ap.add_argument(
        "--blend-mode",
        choices=list(BLEND_MODES),
        default="core_cosine",
        help="3D crop overlap blending window ('core_cosine' default, 'gaussian', or seam-free 'core_gaussian')",
    )
    ap.add_argument(
        "--blend-sigma",
        type=float,
        default=None,
        help="Optional Gaussian blend sigma in voxels for 'gaussian' / 'core_gaussian' (default: 0.1875 * crop = 48.0 at crop=256)",
    )
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--acc-ram-gb", type=float, default=8.0)
    ap.add_argument("--resume", action="store_true", help="Resume from saved checkpoint state in --out")
    ap.add_argument("--overwrite", action="store_true", help="Explicitly overwrite existing output/progress in --out")
    ap.add_argument("--no-skip-empty-crops", action="store_true", help="Disable fast-skipping strictly all-zero CT crops in SinglePassVolumeRunner")
    ap.add_argument("--no-rev-penalty", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ap.add_argument(
        "--preferred-slab-offsets",
        default="-2,-1,0,1,2",
        help="Comma-separated preferred thin-slab normal offsets in voxels recorded in .zattrs",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved grid/ROI plan without running inference")
    if INFER_PRESETS.get(pre_args.preset):
        ap.set_defaults(**INFER_PRESETS[pre_args.preset])

    def _cli_has_flag(*flags: str) -> bool:
        for tok in raw_argv:
            for fl in flags:
                if tok == fl or tok.startswith(fl + "="):
                    return True
        return False

    cli_has_rot_tta = _cli_has_flag("--rot-tta")
    args = ap.parse_args(raw_argv)
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive; choose one.")
    _assert_scroll_volume_id_consistent(args.scroll, args.volume_id, args.volume)
    effective_scroll = args.scroll or _infer_eligible_scroll_from_volume(args.volume)
    args.umbilicus = _resolve_umbilicus_path(
        effective_scroll,
        args.umbilicus,
        args.umbilicus_dir,
        allow_no_umbilicus=bool(args.allow_no_umbilicus),
    )

    # Never let `--preset` clobber explicit `--roster-json` weights!
    auto_wired = [] if args.roster_json else _resolve_preset_weights_dir(args)
    roster_parsed: dict[str, Any] | None = None
    roster_cli_overrides: dict[str, Any] = {}
    write_focus_ckpt_eff: str | None = args.write_focus_ckpt
    aff18_ckpt_eff: str | None = None
    if args.roster_json:
        if args.ckpt:
            raise ValueError(
                "--ckpt cannot be combined with --roster-json (edit the roster JSON or omit --roster-json)."
            )
        roster_parsed = parse_roster_spec(
            roster_json=args.roster_json,
            pfs_root=Path(args.weights_dir).parent if args.weights_dir else ROOT,
            weights_dir=args.weights_dir,
            m7_ckpt=args.m7_ckpt,
            atlas_ckpt=args.atlas_ckpt,
            dinovol_ckpt=args.dinovol_ckpt,
            focus_ckpt=args.focus_ckpt,
            write_focus_ckpt=args.write_focus_ckpt,
        )
        rcfg = roster_parsed["predictor_cfg"]
        args.predictor = "peel_first"
        args.m7_ckpt = str(roster_parsed["m7_ckpt"])
        args.atlas_ckpt = str(roster_parsed["atlas_ckpt"]) if roster_parsed["atlas_ckpt"] else None
        args.dinovol_ckpt = str(roster_parsed["dinovol_ckpt"]) if roster_parsed["dinovol_ckpt"] else None
        args.focus_ckpt = str(roster_parsed["focus_ckpt"]) if roster_parsed["focus_ckpt"] else None
        write_focus_ckpt_eff = (
            str(roster_parsed["write_focus_ckpt"]) if roster_parsed.get("write_focus_ckpt") else None
        )
        aff18_ckpt_eff = (
            str(roster_parsed["aff18_ckpt"])
            if (roster_parsed.get("aff18_ckpt") and str(rcfg.get("aff18_mode", "off")) != "off")
            else None
        )
        if not args.ckpt:
            args.ckpt = [str(sp["resolved_path"]) for sp in roster_parsed["backbones"]]
            args.weights = ",".join(f"{float(sp['weight']):g}" for sp in roster_parsed["backbones"])
            args.depth_offsets = ",".join(f"{float(sp.get('depth_offset', 0.0)):g}" for sp in roster_parsed["backbones"])
            args._preset_backbone_names = tuple(str(sp["name"]) for sp in roster_parsed["backbones"])

        # Sync full `rcfg` onto `args` for exact `--dry-run` parity while respecting explicit CLI overrides!
        _sync_specs: tuple[tuple[str, str, tuple[str, ...], Any], ...] = (
            ("fusion", "fusion", ("--fusion",), str),
            ("geom_prob_floor", "geom_prob_floor", ("--geom-prob-floor",), float),
            ("recal_mode", "recal_mode", ("--recal-mode",), str),
            ("photometry_mode", "photometry_mode", ("--photometry-mode",), str),
            ("chiral_agree_mode", "chiral_agree_mode", ("--chiral-agree-mode",), str),
            ("tone_curve_tau", "tone_curve_tau", ("--tone-curve-tau",), float),
            ("pf_read_depth_shift", "read_depth_shift", ("--pf-read-depth-shift",), float),
            ("af_write_scale", "af_write_scale", ("--af-write-scale",), float),
            ("fixed_height_shift", "fixed_height_shift", ("--fixed-height-shift",), float),
            ("max_af_dz", "max_af_dz", ("--max-af-dz",), float),
            ("af_dz_smooth", "af_dz_smooth_sigma", ("--af-dz-smooth",), float),
            ("flat_vx", "flat_vx", ("--flat-vx",), float),
            ("zero_vx", "zero_vx", ("--zero-vx",), float),
            ("soft_crack_support", "soft_crack_support", ("--soft-crack-support",), bool),
            ("bridge_crack_px", "bridge_crack_px", ("--bridge-crack-px",), int),
            ("extrap_clamp_vx", "extrap_clamp_vx", ("--extrap-clamp-vx",), float),
            ("height_smooth_passes", "height_smooth_passes", ("--height-smooth-passes",), int),
            ("peel_mode", "peel_mode", ("--peel-mode",), str),
            ("max_write_dz_perp", "max_write_dz_perp", ("--max-write-dz-perp",), float),
            ("voronoi_margin_vx", "voronoi_margin_vx", ("--voronoi-margin-vx",), float),
            ("voronoi_ramp_vx", "voronoi_ramp_vx", ("--voronoi-ramp-vx",), float),
            ("voronoi_sep_lo_vx", "voronoi_sep_lo_vx", ("--voronoi-sep-lo-vx",), float),
            ("voronoi_sep_hi_vx", "voronoi_sep_hi_vx", ("--voronoi-sep-hi-vx",), float),
            ("aux_amp", "aux_amp", ("--aux-amp",), float),
            ("adaptive_aux_amp", "adaptive_aux_amp", ("--adaptive-aux-amp",), bool),
            ("dropout_aux_amp", "dropout_aux_amp", ("--dropout-aux-amp",), lambda v: None if v is None else float(v)),
            ("aux_peak_radius", "aux_peak_radius", ("--aux-peak-radius",), int),
            ("anchor_pool_k", "anchor_pool_k", ("--anchor-pool-k",), int),
            ("anchor_close_scale", "anchor_close_scale", ("--anchor-close-scale",), float),
            ("gate_meanshift", "gate_meanshift", ("--gate-meanshift",), bool),
            ("crest_lock", "crest_lock", ("--crest-lock",), bool),
            ("crest_lock_max_shift", "crest_lock_max_shift", ("--crest-lock-max-shift",), float),
            ("adaptive_dual_frame", "adaptive_dual_frame", ("--adaptive-dual-frame",), bool),
            ("af_polarity_rescue", "af_polarity_rescue", ("--af-polarity-rescue",), bool),
            ("af_polarity_thresh", "af_polarity_thresh", ("--af-polarity-thresh",), float),
            ("grazing_polarity_cos_thr", "grazing_polarity_cos_thr", ("--grazing-polarity-cos-thr",), float),
            ("chiral_pol_rescue_cos_thr", "chiral_pol_rescue_cos_thr", ("--chiral-pol-rescue-cos-thr",), float),
            ("fix_flipped_pitch_phase", "fix_flipped_pitch_phase", ("--fix-flipped-pitch-phase",), bool),
            ("z_interp_mode", "z_interp_mode", ("--z-interp-mode",), str),
            ("focal_scout_mode", "focal_scout_mode", ("--focal-scout-mode",), str),
            ("focal_scout_smooth_sigma", "focal_scout_smooth_sigma", ("--focal-scout-smooth-sigma",), float),
            ("focal_scout_snap_scale", "focal_scout_snap_scale", ("--focal-scout-snap-scale",), float),
            ("scout_prepass_skip_thr", "scout_prepass_skip_thr", ("--scout-prepass-skip-thr",), float),
            ("scout_blank_skip_thr", "scout_blank_skip_thr", ("--scout-blank-skip-thr",), float),
            ("aux_fast", "aux_fast", ("--aux-fast", "--no-aux-fast"), bool),
            ("aux_dropout_only", "aux_dropout_only", ("--aux-dropout-only",), bool),
            ("aux_dropout_min_px", "aux_dropout_min_px", ("--aux-dropout-min-px",), int),
            ("aux_dropout_core_only", "aux_dropout_core_only", ("--aux-dropout-core-only",), bool),
            ("aux_dropout_min_frac", "aux_dropout_min_frac", ("--aux-dropout-min-frac",), float),
            ("bridge_interior_holes", "bridge_interior_holes", ("--bridge-interior-holes",), bool),
            ("q4_weave_align", "q4_weave_align", ("--q4-weave-align",), bool),
            ("q4_min_angle_deg", "q4_min_angle_deg", ("--q4-min-angle-deg",), float),
            ("q4_interp_mode", "q4_interp_mode", ("--q4-interp-mode",), str),
            ("q4_conf_thr", "q4_conf_thr", ("--q4-conf-thr",), float),
            ("q4_pad_px", "q4_pad_px", ("--q4-pad-px",), int),
            ("q4_align_recto_90", "q4_align_recto_90", ("--q4-align-recto-90",), bool),
            ("compile_models", "compile_models", ("--compile-models",), bool),
            ("compile_eager_max_batch", "compile_eager_max_batch", ("--compile-eager-max-batch",), int),
            ("masked_group_norm", "masked_group_norm", ("--masked-group-norm",), bool),
            ("mgn_min_ok_frac", "mgn_min_ok_frac", ("--mgn-min-ok-frac",), float),
            ("mgn_encoder_only", "mgn_encoder_only", ("--mgn-encoder-only",), bool),
            ("chart_width", "chart_width", ("--chart-width",), int),
            ("pf_rival_margin", "rival_margin", ("--pf-rival-margin",), float),
            ("m7_slab", "m7_slab", ("--m7-slab",), str),
            ("m7_tta_views", "m7_tta_views", ("--m7-tta-views",), int),
            ("m7_contrast_mode", "m7_contrast_mode", ("--m7-contrast-mode",), str),
            ("atlas_batch_size", "atlas_batch_size", ("--atlas-batch-size",), str),
            ("sheet_batch_size", "sheet_batch_size", ("--sheet-batch-size",), int),
            ("resunet3d_batch_size", "resunet3d_batch_size", ("--resunet3d-batch-size",), int),
        )
        for arg_attr, cfg_key, cli_flags, caster in _sync_specs:
            if _cli_has_flag(*cli_flags):
                roster_cli_overrides[cfg_key] = getattr(args, arg_attr)
            else:
                setattr(args, arg_attr, caster(rcfg[cfg_key]))

        if _cli_has_flag("--no-witness-claims", "--witness-claims"):
            roster_cli_overrides["use_witness_claims"] = not bool(args.no_witness_claims)
        else:
            args.no_witness_claims = not bool(rcfg["use_witness_claims"])
        if _cli_has_flag("--no-rival-claims", "--rival-claims"):
            roster_cli_overrides["use_rival_claims"] = not bool(args.no_rival_claims)
        else:
            args.no_rival_claims = not bool(rcfg["use_rival_claims"])
        if _cli_has_flag("--no-pitch-phase"):
            roster_cli_overrides["apply_pitch_phase"] = not bool(args.no_pitch_phase)
        else:
            args.no_pitch_phase = not bool(rcfg["apply_pitch_phase"])
        if _cli_has_flag("--no-aux-pass", "--aux-pass"):
            roster_cli_overrides["use_aux_pass"] = not bool(args.no_aux_pass)
        else:
            args.no_aux_pass = not bool(rcfg["use_aux_pass"])
        if _cli_has_flag("--no-af-height-snap"):
            roster_cli_overrides["snap_heights_with_af"] = not bool(args.no_af_height_snap)
        else:
            args.no_af_height_snap = not bool(rcfg["snap_heights_with_af"])
        if _cli_has_flag("--no-auto-no-umbilicus-pol-rescue"):
            roster_cli_overrides["auto_no_umbilicus_pol_rescue"] = not bool(args.no_auto_no_umbilicus_pol_rescue)
        else:
            args.no_auto_no_umbilicus_pol_rescue = not bool(rcfg["auto_no_umbilicus_pol_rescue"])
        if _cli_has_flag("--focal-scout-offsets"):
            roster_cli_overrides["focal_scout_offsets"] = parse_focal_scout_offsets(args.focal_scout_offsets)
        else:
            args.focal_scout_offsets = ",".join(f"{float(v):g}" for v in (rcfg["focal_scout_offsets"] or ()))
        if cli_has_rot_tta:
            roster_cli_overrides["rot_tta"] = int(args.rot_tta)
        elif args.no_rot180:
            args.rot_tta = 1
            roster_cli_overrides["rot_tta"] = 1
        else:
            args.rot_tta = int(rcfg["rot_tta"])
        raw_rj = json.loads(Path(args.roster_json).read_text(encoding="utf-8"))
        if not _cli_has_flag("--blend-mode"):
            rj_blend = raw_rj.get("blend_mode") if isinstance(raw_rj, dict) else None
            if rj_blend is not None:
                rj_blend_s = str(rj_blend)
                if rj_blend_s not in BLEND_MODES:
                    raise ValueError(
                        f"Unsupported blend_mode={rj_blend_s!r} in roster JSON {args.roster_json}; expected one of {BLEND_MODES}"
                    )
                args.blend_mode = rj_blend_s
            else:
                args.blend_mode = "core_cosine"
        if not _cli_has_flag("--blend-sigma"):
            rj_sigma = raw_rj.get("blend_sigma") if isinstance(raw_rj, dict) else None
            if rj_sigma is not None:
                rj_sigma_f = float(rj_sigma)
                if not math.isfinite(rj_sigma_f) or rj_sigma_f <= 0.0:
                    raise ValueError(
                        f"Invalid blend_sigma={rj_sigma!r} in roster JSON {args.roster_json}; must be finite and > 0.0"
                    )
                args.blend_sigma = rj_sigma_f
        if not _cli_has_flag("--preferred-slab-offsets"):
            if isinstance(raw_rj, dict) and "preferred_slab_offsets" in raw_rj and raw_rj["preferred_slab_offsets"] is not None:
                args.preferred_slab_offsets = _parse_roster_slab_offsets_csv(
                    raw_rj["preferred_slab_offsets"], source=args.roster_json
                )
        if not _cli_has_flag("--step"):
            if isinstance(raw_rj, dict) and raw_rj.get("default_step") is not None:
                args.step = int(raw_rj["default_step"])
    if not args.ckpt:
        raise ValueError(
            "At least one --ckpt is required (or pass --preset v13_champ / v12_champ / v11_champ / v10_champ / v9_champ / v8_champ --weights-dir <DIR>)."
        )
    missing_auto = [p for p in auto_wired if not Path(p).is_file()]
    if missing_auto:
        raise FileNotFoundError(
            f"Missing champion weight file(s) under --weights-dir {args.weights_dir}: {missing_auto}"
        )

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    preferred_offsets = _parse_slab_offsets(args.preferred_slab_offsets)
    crop_eff, step_eff = resolve_compliant_crop_step(args.voxel_um, args.crop, args.step)
    peel_core_margin = resolve_peel_first_core_margin(crop_eff)
    if (
        not _cli_has_flag("--step")
        and args.predictor == "peel_first"
        and step_eff >= crop_eff - 2 * peel_core_margin
    ):
        step_eff = crop_eff // 2

    weight_paths = list(args.ckpt) + [
        p
        for p in (
            args.focus_ckpt,
            write_focus_ckpt_eff,
            args.m7_ckpt,
            args.atlas_ckpt,
            aff18_ckpt_eff,
            args.dinovol_ckpt,
            args.signed_fiber_ckpt,
            args.restorer,
        )
        if p
    ]
    missing_weights = [p for p in weight_paths if not Path(p).is_file()]
    if missing_weights:
        raise FileNotFoundError(f"Missing weight checkpoint file(s): {missing_weights}")
    manifest = compute_weight_manifest(weight_paths)
    provenance_jsons: list[str] | None = list(args.provenance_json) if args.provenance_json else None
    if provenance_jsons is None and args.preset in ("v10_champ", "v11_champ", "v12_champ", "v13_champ") and not args.no_auto_provenance:
        default_provs = [
            ROOT / "config" / "weights_provenance.json",
            ROOT / "config" / "v7_trained_weights_provenance.json",
        ]
        existing_provs = [str(p) for p in default_provs if p.is_file()]
        if existing_provs:
            provenance_jsons = existing_provs
    _assert_compliant_inference_args(
        crop_eff,
        args.voxel_um,
        weight_paths,
        manifest=manifest,
        provenance_json=provenance_jsons,
    )

    source_voxel_um = _validate_input_voxel_um(
        args.volume,
        args.voxel_um,
        allow_override=bool(args.allow_voxel_um_override),
    )
    vol = VolumeSource.open(args.volume)
    z_range = _parse_z_range(
        args.z_range,
        z_roi=args.z_roi,
        scroll=args.scroll,
        volume_id=args.volume_id or args.volume,
        vol_d=vol.shape[0],
    )

    flat_vx_eff = (0.50 if args.predictor == "peel_first" else 1.0) if args.flat_vx is None else float(args.flat_vx)
    zero_vx_eff = (2.10 if args.predictor == "peel_first" else 2.8) if args.zero_vx is None else float(args.zero_vx)
    focal_scout_offsets = parse_focal_scout_offsets(args.focal_scout_offsets)
    focal_scout_snap_scale_eff = (
        (float(args.focal_scout_snap_scale) if focal_scout_offsets else 0.0)
        if args.focal_scout_snap_scale is not None
        else (1.0 if (args.focal_scout_snap_heights and focal_scout_offsets) else 0.0)
    )
    if args.no_rot180 and not cli_has_rot_tta:
        rot_tta_eff = 1
    else:
        rot_tta_eff = int(args.rot_tta) if args.rot_tta is not None else (1 if args.no_rot180 else 2)
    if args.predictor != "peel_first" and rot_tta_eff == 4:
        raise ValueError("--rot-tta 4 is only supported for --predictor peel_first")
    if not math.isfinite(float(args.u8_gamma)) or float(args.u8_gamma) <= 0.0:
        raise ValueError(f"--u8-gamma must be finite and > 0.0 (got {args.u8_gamma})")
    if not math.isfinite(float(args.u8_tone_tau)) or float(args.u8_tone_tau) < 0.0:
        raise ValueError(f"--u8-tone-tau must be finite and >= 0.0 (got {args.u8_tone_tau})")
    if not math.isfinite(float(args.geom_prob_floor)) or float(args.geom_prob_floor) <= 0.0 or float(args.geom_prob_floor) >= 0.5:
        raise ValueError(f"--geom-prob-floor must be finite in (0.0, 0.5) (got {args.geom_prob_floor})")
    depth_offsets_list = _parse_depth_offsets(args.depth_offsets, len(args.ckpt))
    blend_mode_eff = (
        str(args.blend_mode)
        if (_cli_has_flag("--blend-mode") or args.predictor == "peel_first")
        else "gaussian"
    )
    if args.blend_sigma is not None:
        bs_cli = float(args.blend_sigma)
        if not math.isfinite(bs_cli) or bs_cli <= 0.0:
            raise ValueError(f"--blend-sigma must be finite and > 0.0 (got {args.blend_sigma!r})")
        blend_sigma_eff = round(bs_cli, 4)
    else:
        blend_sigma_eff = round(GAUSSIAN_SIGMA_FRAC * float(crop_eff), 4)

    if args.dropout_aux_amp is not None and (
        not math.isfinite(float(args.dropout_aux_amp))
        or float(args.dropout_aux_amp) < 0.0
        or float(args.dropout_aux_amp) > 1.0
    ):
        raise ValueError(f"--dropout-aux-amp must be finite in [0.0, 1.0] (got {args.dropout_aux_amp!r})")
    if int(args.aux_peak_radius) < 4 or int(args.aux_peak_radius) > 32:
        raise ValueError(f"--aux-peak-radius must be in [4, 32] (got {args.aux_peak_radius!r})")
    if int(args.anchor_pool_k) < 1 or (int(args.anchor_pool_k) % 2) == 0:
        raise ValueError(f"--anchor-pool-k must be a positive odd int (got {args.anchor_pool_k!r})")
    if not math.isfinite(float(args.max_af_dz)) or float(args.max_af_dz) < 0.0:
        raise ValueError(f"--max-af-dz must be finite and >= 0.0 (got {args.max_af_dz!r})")
    if int(args.aux_dropout_min_px) < 1:
        raise ValueError(f"--aux-dropout-min-px must be >= 1 (got {args.aux_dropout_min_px!r})")
    if (
        not math.isfinite(float(args.grazing_polarity_cos_thr))
        or float(args.grazing_polarity_cos_thr) < 0.0
        or float(args.grazing_polarity_cos_thr) > 1.0
    ):
        raise ValueError(
            f"--grazing-polarity-cos-thr must be finite in [0.0, 1.0] (got {args.grazing_polarity_cos_thr!r})"
        )
    if (
        not math.isfinite(float(args.chiral_pol_rescue_cos_thr))
        or float(args.chiral_pol_rescue_cos_thr) < 0.0
        or float(args.chiral_pol_rescue_cos_thr) > 1.01
    ):
        raise ValueError(
            f"--chiral-pol-rescue-cos-thr must be finite in [0.0, 1.01] (got {args.chiral_pol_rescue_cos_thr!r})"
        )
    if int(args.compile_eager_max_batch) < 0:
        raise ValueError(f"--compile-eager-max-batch must be >= 0 (got {args.compile_eager_max_batch!r})")
    if not math.isfinite(float(args.af_polarity_thresh)) or float(args.af_polarity_thresh) < 0.0:
        raise ValueError(f"--af-polarity-thresh must be finite and >= 0.0 (got {args.af_polarity_thresh!r})")
    if int(args.height_smooth_passes) < 0 or int(args.height_smooth_passes) > 4:
        raise ValueError(f"--height-smooth-passes must be an int in [0, 4] (got {args.height_smooth_passes!r})")
    if (
        not math.isfinite(float(args.anchor_close_scale))
        or float(args.anchor_close_scale) < 0.0
        or float(args.anchor_close_scale) > 1.0
    ):
        raise ValueError(f"--anchor-close-scale must be finite in [0.0, 1.0] (got {args.anchor_close_scale!r})")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "preset": args.preset,
                    "predictor": args.predictor,
                    "reader_arch": args.reader_arch,
                    "gate_mode": args.gate_mode,
                    "flat_vx": flat_vx_eff,
                    "zero_vx": zero_vx_eff,
                    "aux_amp": args.aux_amp,
                    "dropout_aux_amp": args.dropout_aux_amp,
                    "aux_peak_radius": int(args.aux_peak_radius),
                    "anchor_pool_k": int(args.anchor_pool_k),
                    "anchor_close_scale": float(args.anchor_close_scale),
                    "pf_read_depth_shift": args.pf_read_depth_shift,
                    "fixed_height_shift": args.fixed_height_shift,
                    "af_write_scale": (0.0 if args.no_af_height_snap else args.af_write_scale),
                    "apply_pitch_phase": (not args.no_pitch_phase),
                    "rot_tta": rot_tta_eff,
                    "fusion": args.fusion,
                    "geom_prob_floor": float(args.geom_prob_floor),
                    "use_witness_claims": (not args.no_witness_claims),
                    "use_rival_claims": (not args.no_rival_claims),
                    "depth_offsets": depth_offsets_list,
                    "recal_mode": args.recal_mode,
                    "photometry_mode": args.photometry_mode,
                    "chiral_agree_mode": args.chiral_agree_mode,
                    "tone_curve_tau": args.tone_curve_tau,
                    "u8_gamma": args.u8_gamma,
                    "u8_tone_tau": args.u8_tone_tau,
                    "m7_blur_sigma": args.m7_blur_sigma,
                    "m7_tta_views": int(args.m7_tta_views),
                    "m7_contrast_mode": str(args.m7_contrast_mode),
                    "m7_slab": str(args.m7_slab),
                    "chart_width": int(args.chart_width),
                    "scout_prepass_skip_thr": float(args.scout_prepass_skip_thr),
                    "aux_fast": bool(args.aux_fast),
                    "use_aux_pass": (not bool(args.no_aux_pass)),
                    "atlas_batch_size": str(args.atlas_batch_size),
                    "sheet_batch_size": int(args.sheet_batch_size),
                    "resunet3d_batch_size": int(args.resunet3d_batch_size),
                    "aux_dropout_only": bool(args.aux_dropout_only),
                    "aux_dropout_min_px": int(args.aux_dropout_min_px),
                    "aux_dropout_core_only": bool(args.aux_dropout_core_only),
                    "aux_dropout_min_frac": float(args.aux_dropout_min_frac),
                    "bridge_interior_holes": bool(args.bridge_interior_holes),
                    "q4_weave_align": bool(args.q4_weave_align),
                    "q4_min_angle_deg": float(args.q4_min_angle_deg),
                    "q4_interp_mode": str(args.q4_interp_mode),
                    "q4_conf_thr": float(args.q4_conf_thr),
                    "q4_pad_px": int(args.q4_pad_px),
                    "q4_align_recto_90": bool(args.q4_align_recto_90),
                    "crest_lock": bool(args.crest_lock),
                    "crest_lock_max_shift": float(args.crest_lock_max_shift),
                    "compile_models": bool(args.compile_models),
                    "compile_eager_max_batch": int(args.compile_eager_max_batch),
                    "masked_group_norm": bool(args.masked_group_norm),
                    "mgn_min_ok_frac": float(args.mgn_min_ok_frac),
                    "mgn_encoder_only": bool(args.mgn_encoder_only),
                    "z_interp_mode": str(args.z_interp_mode),
                    "focal_scout_offsets": list(focal_scout_offsets),
                    "focal_scout_mode": args.focal_scout_mode,
                    "focal_scout_smooth_sigma": args.focal_scout_smooth_sigma,
                    "focal_scout_temp": args.focal_scout_temp,
                    "focal_scout_snap_heights": bool(focal_scout_snap_scale_eff > 0.0),
                    "focal_scout_snap_scale": focal_scout_snap_scale_eff,
                    "focal_scout_max_dz": args.focal_scout_max_dz,
                    "pf_rival_margin": float(args.pf_rival_margin),
                    "scout_blank_skip_thr": args.scout_blank_skip_thr,
                    "soft_crack_support": bool(args.soft_crack_support),
                    "bridge_crack_px": args.bridge_crack_px,
                    "extrap_clamp_vx": float(args.extrap_clamp_vx),
                    "height_smooth_passes": int(args.height_smooth_passes),
                    "peel_mode": str(args.peel_mode),
                    "max_af_dz": float(args.max_af_dz),
                    "max_write_dz_perp": float(args.max_write_dz_perp),
                    "voronoi_margin_vx": float(args.voronoi_margin_vx),
                    "voronoi_ramp_vx": float(args.voronoi_ramp_vx),
                    "voronoi_sep_lo_vx": float(args.voronoi_sep_lo_vx),
                    "voronoi_sep_hi_vx": float(args.voronoi_sep_hi_vx),
                    "gate_meanshift": args.gate_meanshift,
                    "adaptive_aux_amp": args.adaptive_aux_amp,
                    "adaptive_dual_frame": args.adaptive_dual_frame,
                    "af_polarity_rescue": args.af_polarity_rescue,
                    "af_polarity_thresh": float(args.af_polarity_thresh),
                    "auto_no_umbilicus_pol_rescue": (not bool(args.no_auto_no_umbilicus_pol_rescue)),
                    "grazing_polarity_cos_thr": float(args.grazing_polarity_cos_thr),
                    "chiral_pol_rescue_cos_thr": float(args.chiral_pol_rescue_cos_thr),
                    "fix_flipped_pitch_phase": bool(args.fix_flipped_pitch_phase),
                    "skip_empty_crops": (not bool(args.no_skip_empty_crops)),
                    "auto_polarity": args.auto_polarity,
                    "volume_shape": list(vol.shape),
                    "source_voxel_um": (list(source_voxel_um) if source_voxel_um is not None else None),
                    "umbilicus": args.umbilicus,
                    "allow_no_umbilicus": bool(args.allow_no_umbilicus),
                    "allow_voxel_um_override": bool(args.allow_voxel_um_override),
                    "z_range": list(z_range) if z_range else [0, vol.shape[0]],
                    "crop": crop_eff,
                    "step": step_eff,
                    "core_margin": (peel_core_margin if args.predictor == "peel_first" else 0),
                    "blend_mode": blend_mode_eff,
                    "blend_sigma": blend_sigma_eff,
                    "preferred_slab_offsets": list(preferred_offsets),
                    "m7_ckpt": args.m7_ckpt,
                    "dinovol_ckpt": args.dinovol_ckpt,
                    "atlas_ckpt": args.atlas_ckpt,
                    "aff18_ckpt": aff18_ckpt_eff,
                    "focus_ckpt": args.focus_ckpt,
                    "write_focus_ckpt": write_focus_ckpt_eff,
                    "ckpt": list(args.ckpt),
                    "weights": args.weights,
                    "worker": args.worker,
                    "workers": args.workers,
                    "weights_sha256": manifest,
                },
                indent=2,
            )
        )
        return 0

    device = torch.device(args.device)
    umb = UmbilicusTable.load(args.umbilicus) if args.umbilicus else None

    if int(step_eff) <= 0:
        raise ValueError(f"--step must be a positive integer (got {step_eff})")
    if args.predictor == "peel_first":
        if crop_eff < 128 or crop_eff > 256 or (crop_eff % 32) != 0:
            raise ValueError(
                f"--predictor peel_first requires cubic crop in [128, 256] multiple of 32 (got crop={crop_eff})"
            )
        if step_eff >= crop_eff - 2 * peel_core_margin:
            raise ValueError(
                f"--predictor peel_first requires step < crop - 2*core_margin ({crop_eff - 2 * peel_core_margin}) "
                f"for seamless core_margin={peel_core_margin} blending (got crop={crop_eff}, step={step_eff})"
            )
        if not args.m7_ckpt:
            raise ValueError("--predictor peel_first requires --m7-ckpt <surface_m7_nnunet_fold0_best.pth>")
        if "native.safetensors" in Path(args.m7_ckpt).name.lower():
            raise ValueError("Forbidden url:null M7 weight (native.safetensors); use official surface_m7_nnunet_fold0_best.pth")
        if args.roster_json:
            predictor, _ = build_peelfirst_from_roster_json(
                roster_json=args.roster_json,
                pfs_root=Path(args.weights_dir).parent if args.weights_dir else ROOT,
                weights_dir=args.weights_dir,
                m7_ckpt=args.m7_ckpt,
                atlas_ckpt=(args.atlas_ckpt or ""),
                aff18_ckpt=(aff18_ckpt_eff or ""),
                dinovol_ckpt=(args.dinovol_ckpt or ""),
                focus_ckpt=(args.focus_ckpt or ""),
                write_focus_ckpt=(write_focus_ckpt_eff or ""),
                voxel_um=args.voxel_um,
                device=device,
                cfg_overrides=roster_cli_overrides or None,
            )
            predictor.core_margin = peel_core_margin
            predictor.preferred_slab_offsets = preferred_offsets
        else:
            m7 = SurfaceM7Inference.from_checkpoint(
                args.m7_ckpt,
                device=device,
                slab=args.m7_slab,
                slab_encoder=True,
                tta=True,
                tta_views=args.m7_tta_views,
                contrast_mode=args.m7_contrast_mode,
            )
            atlas_model = (
                AtlasMiniHModel.from_pretrained(
                    weights_path=args.atlas_ckpt,
                    backbone_path=args.dinovol_ckpt,
                    device=device,
                )
                if (args.atlas_ckpt and args.dinovol_ckpt)
                else None
            )
            focus_pf = load_autofocus3d_checkpoint(args.focus_ckpt, device=device) if args.focus_ckpt else None
            write_focus_pf = (
                load_autofocus3d_checkpoint(write_focus_ckpt_eff, device=device)
                if write_focus_ckpt_eff
                else None
            )
            w_list = _parse_weights(args.weights, len(args.ckpt))
            no_wit_set = set(int(i) for i in (args.no_witness_idx or ()))
            preset_names = getattr(args, "_preset_backbone_names", None)
            preset_specs = getattr(args, "_preset_backbone_specs", None)
            entries: list[BackboneEntry] = []
            for idx_ck, (ck, wt) in enumerate(zip(args.ckpt, w_list)):
                mdl, meta = load_any_compliant_backbone(
                    ck, device=device, dinovol_backbone_path=args.dinovol_ckpt, strict=True
                )
                fam, ls, use_wit = _classify_backbone_from_meta(
                    meta, ck, mdl, disable_witness=((idx_ck in no_wit_set) or bool(args.no_witness_claims))
                )
                in_norm = str(meta.get("input_norm", "fast_mad"))
                rot_tta_ovr: int | None = None
                if preset_specs is not None and len(preset_specs) == len(args.ckpt):
                    psp = preset_specs[idx_ck]
                    if psp.get("family") is not None:
                        fam = str(psp["family"])
                    if psp.get("label_smoothing") is not None:
                        ls = float(psp["label_smoothing"])
                    if psp.get("input_norm") is not None:
                        in_norm = str(psp["input_norm"])
                    if psp.get("rot_tta_override") is not None:
                        rot_tta_ovr = int(psp["rot_tta_override"])
                    if psp.get("use_witness") is not None and not ((idx_ck in no_wit_set) or bool(args.no_witness_claims)):
                        use_wit = bool(psp["use_witness"])
                if fam == "resunet3d" and args.paranke_ls is not None:
                    ls = float(args.paranke_ls)
                if depth_offsets_list is not None:
                    d_off = float(depth_offsets_list[idx_ck])
                else:
                    d_off = float(args.nestor_depth_offset) if fam == "nestor" else 0.0
                entry_name = (
                    str(preset_names[idx_ck])
                    if (preset_names is not None and len(preset_names) == len(args.ckpt))
                    else Path(ck).stem
                )
                entries.append(
                    BackboneEntry(
                        name=entry_name,
                        family=fam,  # type: ignore[arg-type]
                        model=mdl,
                        weight=wt,
                        label_smoothing=ls,
                        use_witness=use_wit,
                        input_norm=in_norm,  # type: ignore[arg-type]
                        depth_offset=d_off,
                        rot_tta_override=rot_tta_ovr,
                    )
                )
            pred_name = args.preset if args.preset in ("v10_champ", "v11_champ", "v12_champ", "v13_champ") else f"PeelFirstV4-{args.photometry_mode}"
            predictor = PeelFirstAutoFocus3DPredictor(
                m7=m7,
                atlas_model=atlas_model,
                backbones=entries,
                focus=focus_pf,
                write_focus=write_focus_pf,
                name=pred_name,
                voxel_um=args.voxel_um,
                use_aux_pass=(not args.no_aux_pass),
                use_autofocus=(focus_pf is not None or write_focus_pf is not None),
                snap_heights_with_af=(not args.no_af_height_snap),
                read_depth_shift=args.pf_read_depth_shift,
                af_write_scale=(0.0 if args.no_af_height_snap else args.af_write_scale),
                fixed_height_shift=args.fixed_height_shift,
                apply_pitch_phase=(not args.no_pitch_phase),
                soft_crack_support=args.soft_crack_support,
                bridge_crack_px=args.bridge_crack_px,
                extrap_clamp_vx=float(args.extrap_clamp_vx),
                height_smooth_passes=int(args.height_smooth_passes),
                peel_mode=str(args.peel_mode),
                max_write_dz_perp=float(args.max_write_dz_perp),
                voronoi_margin_vx=float(args.voronoi_margin_vx),
                voronoi_ramp_vx=float(args.voronoi_ramp_vx),
                voronoi_sep_lo_vx=float(args.voronoi_sep_lo_vx),
                voronoi_sep_hi_vx=float(args.voronoi_sep_hi_vx),
                gate_meanshift=args.gate_meanshift,
                adaptive_aux_amp=args.adaptive_aux_amp,
                dropout_aux_amp=args.dropout_aux_amp,
                aux_peak_radius=int(args.aux_peak_radius),
                anchor_pool_k=int(args.anchor_pool_k),
                anchor_close_scale=float(args.anchor_close_scale),
                m7_blur_sigma=args.m7_blur_sigma,
                tone_curve_tau=args.tone_curve_tau,
                max_af_dz=args.max_af_dz,
                af_dz_smooth_sigma=args.af_dz_smooth,
                af_polarity_rescue=args.af_polarity_rescue,
                af_polarity_thresh=float(args.af_polarity_thresh),
                auto_no_umbilicus_pol_rescue=(not args.no_auto_no_umbilicus_pol_rescue),
                grazing_polarity_cos_thr=float(args.grazing_polarity_cos_thr),
                chiral_pol_rescue_cos_thr=float(args.chiral_pol_rescue_cos_thr),
                fix_flipped_pitch_phase=bool(args.fix_flipped_pitch_phase),
                z_interp_mode=str(args.z_interp_mode),
                adaptive_dual_frame=args.adaptive_dual_frame,
                crest_lock=args.crest_lock,
                crest_lock_max_shift=args.crest_lock_max_shift,
                focal_scout_offsets=focal_scout_offsets,
                focal_scout_mode=args.focal_scout_mode,
                focal_scout_smooth_sigma=args.focal_scout_smooth_sigma,
                focal_scout_temp=args.focal_scout_temp,
                focal_scout_snap_heights=args.focal_scout_snap_heights,
                focal_scout_snap_scale=focal_scout_snap_scale_eff,
                focal_scout_max_dz=args.focal_scout_max_dz,
                scout_blank_skip_thr=args.scout_blank_skip_thr,
                scout_prepass_skip_thr=args.scout_prepass_skip_thr,
                aux_fast=args.aux_fast,
                atlas_batch_size=("auto" if str(args.atlas_batch_size).lower() == "auto" else int(args.atlas_batch_size)),
                aux_dropout_only=args.aux_dropout_only,
                aux_dropout_min_px=int(args.aux_dropout_min_px),
                aux_dropout_core_only=args.aux_dropout_core_only,
                aux_dropout_min_frac=args.aux_dropout_min_frac,
                bridge_interior_holes=args.bridge_interior_holes,
                q4_weave_align=args.q4_weave_align,
                q4_min_angle_deg=args.q4_min_angle_deg,
                q4_interp_mode=args.q4_interp_mode,
                q4_conf_thr=args.q4_conf_thr,
                q4_pad_px=args.q4_pad_px,
                q4_align_recto_90=args.q4_align_recto_90,
                compile_models=args.compile_models,
                compile_eager_max_batch=int(args.compile_eager_max_batch),
                masked_group_norm=bool(args.masked_group_norm),
                mgn_min_ok_frac=float(args.mgn_min_ok_frac),
                mgn_encoder_only=bool(args.mgn_encoder_only),
                chart_width=args.chart_width,
                rival_margin=args.pf_rival_margin,
                aux_amp=args.aux_amp,
                rot180=(rot_tta_eff >= 2),
                rot_tta=rot_tta_eff,
                fusion=args.fusion,
                geom_prob_floor=float(args.geom_prob_floor),
                recal_mode=args.recal_mode,
                photometry_mode=args.photometry_mode,
                chiral_agree_mode=args.chiral_agree_mode,
                use_witness_claims=(not args.no_witness_claims),
                use_rival_claims=(not args.no_rival_claims),
                flat_vx=flat_vx_eff,
                zero_vx=zero_vx_eff,
                sheet_batch_size=args.sheet_batch_size,
                resunet3d_batch_size=int(args.resunet3d_batch_size),
                device=device,
            )
            predictor.core_margin = peel_core_margin
            predictor.preferred_slab_offsets = preferred_offsets
    else:
        readers, r_weights = _load_readers(
            ckpts=args.ckpt,
            arch=args.reader_arch,
            preset=args.koine_preset,
            focus_ckpt=args.focus_ckpt,
            weights_csv=args.weights,
            read_depth_shift=args.read_depth_shift,
            max_read_dz=(args.max_read_dz if args.max_read_dz > 0 else None),
            fusion=args.fusion,
            use_central_witness=args.central_witness,
            reflect_inpaint=args.reflect_inpaint,
            full_rev_ensemble=args.full_rev_ensemble,
            knees_json=args.knees_json,
            device=device,
        )
        atlas_inf = None
        if args.atlas_ckpt and args.dinovol_ckpt:
            atlas_inf = AtlasMiniHInference.from_pretrained(
                weights_path=args.atlas_ckpt,
                backbone_path=args.dinovol_ckpt,
                device=device,
                tile_size=128,
                tile_stride=128,
                batch_size=9,
                add_center_tile=True,
            )
        sf_head = None
        if args.signed_fiber_ckpt:
            sck = torch.load(args.signed_fiber_ckpt, map_location="cpu", weights_only=False)
            sf_head = SignedFiberHead(feat_ch=int(sck.get("feat_ch", 32)))
            sf_head.load_state_dict(sck.get("ema_state_dict") or sck.get("state_dict") or sck, strict=True)
            sf_head.to(device).eval()

        if args.predictor == "factorized":
            # For koine_af_ensemble/koine_af, read_depth_shift is already applied inside AutoFocus adapter!
            pred_shift = 0.0 if args.reader_arch in ("koine_af_ensemble", "koine_af") else float(args.read_depth_shift)
            predictor = FactorizedLift3DPredictor(
                readers=readers,
                name=f"Factorized3D-{args.reader_arch}-{args.gate_mode}",
                reader_weights=r_weights,
                gate_mode=args.gate_mode,
                atlas_minih=atlas_inf,
                signed_fiber_head=sf_head,
                auto_polarity_mode=args.auto_polarity,
                rival_ownership_beta=args.rival_beta,
                rival_ownership_margin=args.rival_margin,
                attractor_filter=args.attractor_filter,
                rev_veto_gamma=(0.0 if args.no_rev_penalty else args.rev_veto_gamma),
                rev_veto_mode=args.rev_veto_mode,
                use_sheet_shares=(not args.no_sheet_shares),
                adaptive_dual_frame=args.adaptive_dual_frame,
                flat_vx=flat_vx_eff,
                zero_vx=zero_vx_eff,
                read_depth_shift=pred_shift,
                rot180=(rot_tta_eff >= 2),
                ensemble_fusion=args.fusion,
                sheet_batch_size=args.sheet_batch_size,
                device=device,
            )
            predictor.preferred_slab_offsets = preferred_offsets
        else:
            restorer = load_restorer(args.restorer, device=device)[0] if args.restorer else None
            predictor = RectoField3DPredictor(
                readers,
                name=f"RectoField3D-{args.reader_arch}",
                reader_weights=r_weights,
                atlas_minih=atlas_inf,
                signed_fiber_head=sf_head,
                restorer=restorer,
                writeback=args.writeback,
                use_rev_penalty=not args.no_rev_penalty,
                device=device,
            )

    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive; choose one.")
    runner = SinglePassVolumeRunner(
        vol,
        args.out,
        predictor,
        voxel_um=args.voxel_um,
        crop=crop_eff,
        step=step_eff,
        chunk=args.chunk,
        blend_sigma=args.blend_sigma,
        z_range=z_range,
        umbilicus=umb,
        worker=args.worker,
        workers=args.workers,
        acc_ram_gb=args.acc_ram_gb,
        weight_manifest=manifest,
        u8_gamma=args.u8_gamma,
        u8_tone_tau=args.u8_tone_tau,
        skip_empty_crops=(not bool(args.no_skip_empty_crops)),
    )
    configure_runner_blend_mode(runner, blend_mode_eff)
    _assert_out_dir_safe_to_start(runner, resume=bool(args.resume), overwrite=bool(args.overwrite))
    summary = runner.run(resume=args.resume, progress_cb=_log_progress)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
