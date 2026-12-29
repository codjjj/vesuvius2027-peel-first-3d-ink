#!/usr/bin/env python3
"""Opus E1 13-Scroll Readability & Failure-Mode Census across all 13 eligible GP scrolls.

Samples matched 512x512x256 slabs (evaluated strictly in prize-compliant 256^3 crops)
across both `2025*` original and `20261223*` `vctomo` volumes listed in
`configs/eligible_scrolls.json`, measuring per scroll:
  - `sheet_coherence`: mean structure-tensor anisotropy on papyrus voxels
  - `pct_multi_dir_gt_30deg`: % sub-blocks with weighted normal spread > 30 deg
  - `pct_grazing_umb_lt_030`: % tiles with grazing umbilicus |cos(n, r_umb)| < 0.30
  - `median_sheet_spacing_um`: axial autocorrelation / AtlasMiniH inter-sheet pitch (um)
  - `scan_holder_empty_z_end`: highest Z slice / fraction where non-zero papyrus drops < 5%
  - `peak_ink_p99`, `peak_ink_max`, `blank_frac_gt_035`, `blank_frac_gt_050` (when reader ckpt provided)

STRICT NON-PUBLICATION GUARD:
  - By default, inspects ONLY non-reserved lower-2/3 slabs.
  - When `--include-reserved-readonly` is passed (allowed by Prize rules for
    development inspection only — NEVER training!), any diagnostic renders MUST
    be written strictly OUTSIDE the git repository (default `/tmp/vesuvius_private_census/`).
    Attempting to point `--render-dir` inside the repository raises `PermissionError`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vesuvius3d.contracts import CropInput, SurfaceSlabReader
from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference
from vesuvius3d.geometry.polarity import estimate_umbilicus_from_crop
from vesuvius3d.pipeline.rectofield_predictor import (
    FastStructureTensorLifter,
    RectoField3DPredictor,
)
from vesuvius3d.pipeline.single_pass_volume import VolumeSource
from vesuvius3d.readers.koine_planar import KOINE_PRESET_SPECS, KoinePlanarAdapter, load_koine_planar
from vesuvius3d.readers.volumetric_v5 import LocalizedReaderV5, LocalizedReaderV5Adapter
from vesuvius3d.reserved_guard import DEFAULT_CONFIG_PATH, load_eligible_scrolls

DEFAULT_PRIVATE_RENDER_DIR = Path("/tmp/vesuvius_private_census")


def assert_render_dir_outside_repo(render_dir: str | Path, repo_root: Path = ROOT) -> Path:
    """Hard non-publication firewall: block writing reserved-region renders inside the git repo."""
    resolved_render = Path(render_dir).expanduser().resolve()
    resolved_repo = repo_root.resolve()
    try:
        resolved_render.relative_to(resolved_repo)
        inside = True
    except ValueError:
        inside = False
    if inside:
        raise PermissionError(
            f"NON-PUBLICATION GUARD: --render-dir `{resolved_render}` lies inside git repository "
            f"`{resolved_repo}`. Reserved-region renders MUST stay outside the repo "
            f"(e.g. `{DEFAULT_PRIVATE_RENDER_DIR}`)."
        )
    return resolved_render


def estimate_inter_sheet_spacing_um(
    ct_f32: torch.Tensor,
    dom_normal_zyx: torch.Tensor,
    voxel_um: float,
    *,
    min_lag_vx: int = 5,
    max_lag_vx: int = 28,
) -> float:
    """Estimate median inter-sheet spacing (um) via 1D axial autocorrelation along dominant normal."""
    d, h, w = ct_f32.shape
    n = dom_normal_zyx / dom_normal_zyx.norm().clamp_min(1e-6)
    dom_ax = int(n.abs().argmax().item())
    # Move dominant normal axis to axis 0 so axial rays run cleanly along rows
    vol = ct_f32.movedim(dom_ax, 0).detach().cpu().numpy()
    nz_mask = vol > 0
    if nz_mask.mean() < 0.05:
        return float("nan")
    # Subsample transverse grid for fast autocorrelation
    step_t = max(1, min(vol.shape[1], vol.shape[2]) // 16)
    rays = vol[:, ::step_t, ::step_t].reshape(vol.shape[0], -1)  # (L, R)
    valid_rays = (rays > 0).mean(axis=0) > 0.6
    if not valid_rays.any():
        return float("nan")
    rays = rays[:, valid_rays].astype(np.float64)
    rays = rays - rays.mean(axis=0, keepdims=True)
    denom = np.maximum((rays * rays).sum(axis=0), 1e-9)
    max_lag = min(max_lag_vx, vol.shape[0] // 2 - 1)
    if max_lag <= min_lag_vx:
        return float("nan")

    ac_scores = []
    lags = list(range(min_lag_vx, max_lag + 1))
    for lag in lags:
        num = (rays[:-lag] * rays[lag:]).sum(axis=0)
        ac_scores.append(float(np.median(num / denom)))
    best_lag_vx = float(lags[int(np.argmax(ac_scores))])
    # Cosine projection adjusts axis-aligned lag to true normal-perpendicular spacing
    cos_proj = max(0.35, float(n.abs()[dom_ax].item()))
    return best_lag_vx * cos_proj * float(voxel_um)


def analyze_crop_census(
    ct_u8: np.ndarray,
    voxel_um: float,
    *,
    outward_zyx: np.ndarray | None = None,
    predictor: RectoField3DPredictor | None = None,
    atlas_minih: AtlasMiniHInference | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Compute crop-local geometry, grazing-umbilicus, spacing, and optional ink readability stats."""
    nonzero_frac = float((ct_u8 > 0).mean())
    if nonzero_frac < 0.05:
        return {
            "nonzero_frac": nonzero_frac,
            "sheet_coherence": 0.0,
            "pct_multi_dir_gt_30deg": 0.0,
            "pct_grazing_umb_lt_030": 0.0,
            "median_sheet_spacing_um": float("nan"),
            "peak_ink_p99": 0.0,
            "peak_ink_max": 0.0,
            "blank_frac_gt_035": 0.0,
            "blank_frac_gt_050": 0.0,
        }

    ct_t = torch.from_numpy(ct_u8.astype(np.float32, copy=False)).to(device)
    normals, conf = FastStructureTensorLifter.compute_normals(ct_t)
    coherence = float(conf[conf > 0].mean().item()) if (conf > 0).any() else 0.0

    # Dominant normal
    t_mat = torch.einsum("azyx,bzyx,zyx->ab", normals, normals, conf)
    _, evecs = torch.linalg.eigh(t_mat.double().cpu())
    w_dom = evecs[:, 2].float().to(device)

    # Multi-direction normal spread across 2x2x2 sub-blocks
    d_n, h_n, w_n = conf.shape
    bd, bh, bw = max(1, d_n // 2), max(1, h_n // 2), max(1, w_n // 2)
    multi_dir_hits = 0
    sub_blocks = 0
    spread_rad_30 = math.radians(30.0)
    for iz in range(0, d_n, bd):
        for iy in range(0, h_n, bh):
            for ix in range(0, w_n, bw):
                sub_c = conf[iz : iz + bd, iy : iy + bh, ix : ix + bw]
                w_sum = float(sub_c.sum().item())
                if w_sum <= 1e-6:
                    continue
                sub_n = normals[:, iz : iz + bd, iy : iy + bh, ix : ix + bw]
                t_sub = torch.einsum("azyx,bzyx,zyx->ab", sub_n, sub_n, sub_c)
                _, ev_sub = torch.linalg.eigh(t_sub.double().cpu())
                w_sub = ev_sub[:, 2].float().to(device)
                ang = torch.acos(torch.einsum("azyx,a->zyx", sub_n, w_sub).abs().clamp(0.0, 1.0))
                mean_ang = float(((ang * sub_c).sum() / w_sum).item())
                sub_blocks += 1
                if mean_ang > spread_rad_30:
                    multi_dir_hits += 1
    pct_multi_dir = 100.0 * float(multi_dir_hits) / float(max(1, sub_blocks))

    # Grazing umbilicus fraction |cos(n, r_umb)| < 0.30
    if outward_zyx is not None:
        r_umb = torch.tensor(outward_zyx, device=device, dtype=torch.float32)
        r_umb = r_umb / r_umb.norm().clamp_min(1e-6)
        cos_umb = torch.einsum("azyx,a->zyx", normals, r_umb).abs()
    else:
        uy, ux = estimate_umbilicus_from_crop(ct_u8)
        yy = torch.linspace(0.0, float(ct_u8.shape[1] - 1), h_n, device=device) - float(uy)
        xx = torch.linspace(0.0, float(ct_u8.shape[2] - 1), w_n, device=device) - float(ux)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        rad = torch.stack([torch.zeros_like(gy), gy, gx], dim=0)
        rad = rad / rad.norm(dim=0, keepdim=True).clamp_min(1e-6)
        cos_umb = (normals * rad[:, None, :, :]).sum(dim=0).abs()

    valid_n = conf > 0.05
    pct_grazing = (
        100.0 * float((cos_umb[valid_n] < 0.30).float().mean().item()) if valid_n.any() else 0.0
    )

    if atlas_minih is not None:
        a_out = atlas_minih.predict_crop_256(ct_t, return_features=False)
        spacing_um = estimate_inter_sheet_spacing_um(a_out.band_prob, w_dom, voxel_um)
    else:
        spacing_um = estimate_inter_sheet_spacing_um(ct_t, w_dom, voxel_um)

    peak_p99 = 0.0
    peak_max = 0.0
    frac_035 = 0.0
    frac_050 = 0.0
    if predictor is not None:
        pred = predictor.predict_crop(CropInput(ct_u8=ct_u8, voxel_um=voxel_um, outward_zyx=outward_zyx))
        p_np = pred.prob_dhw.detach().cpu().numpy()
        v_np = (pred.valid_dhw.detach().cpu().numpy() > 0.0) & (ct_u8 > 0)
        if v_np.any():
            vals = p_np[v_np]
            peak_p99 = float(np.percentile(vals, 99))
            peak_max = float(vals.max())
            frac_035 = float((vals > 0.35).mean())
            frac_050 = float((vals > 0.50).mean())

    return {
        "nonzero_frac": nonzero_frac,
        "sheet_coherence": coherence,
        "pct_multi_dir_gt_30deg": pct_multi_dir,
        "pct_grazing_umb_lt_030": pct_grazing,
        "median_sheet_spacing_um": spacing_um,
        "peak_ink_p99": peak_p99,
        "peak_ink_max": peak_max,
        "blank_frac_gt_035": frac_035,
        "blank_frac_gt_050": frac_050,
    }


def build_census_plan(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    scrolls_filter: list[str] | None = None,
    recon: str = "both",
    include_reserved_readonly: bool = False,
    crop_size: int = 256,
) -> list[dict[str, Any]]:
    """Build deterministic 512x512x256 slab census plan across all 13 eligible scrolls."""
    cfg = load_eligible_scrolls(config_path)
    entries: list[dict[str, Any]] = []
    wanted = {s.upper() for s in scrolls_filter} if scrolls_filter else None

    for scroll_id, s_info in sorted(cfg["scrolls"].items()):
        if wanted is not None and scroll_id.upper() not in wanted:
            continue
        for vid, v_info in sorted(s_info["volumes"].items()):
            if not v_info.get("eligible_for_prize", False):
                continue
            role = v_info.get("role", "")
            is_vctomo = "vctomo" in role or vid.startswith("20261223")
            if recon == "original" and is_vctomo:
                continue
            if recon == "vctomo" and not is_vctomo:
                continue

            d, h, w = [int(x) for x in v_info["shape_zyx"]]
            z_res = int(v_info["physical_z_alignment"]["z_reserved_start"])
            cy = max(0, (h - 2 * crop_size) // 2)
            cx = max(0, (w - 2 * crop_size) // 2)

            # Lower-2/3 matched slab (strictly non-reserved!)
            z_low = max(0, min(z_res - crop_size - 64, int(0.45 * z_res)))
            slabs = [{"zone": "lower_two_thirds", "z0": z_low, "y0": cy, "x0": cx, "slab_zyx": [crop_size, 2 * crop_size, 2 * crop_size]}]
            if include_reserved_readonly and z_res + crop_size <= d:
                z_hi = min(d - crop_size, z_res + int(0.40 * (d - z_res)))
                slabs.append({"zone": "reserved_readonly", "z0": z_hi, "y0": cy, "x0": cx, "slab_zyx": [crop_size, 2 * crop_size, 2 * crop_size]})

            entries.append(
                {
                    "scroll": scroll_id,
                    "volume_id": vid,
                    "role": role,
                    "s3_url": v_info.get("s3_url") or v_info.get("s3_ome_zarr_vcd3d_v3_url"),
                    "voxel_size_um": float(v_info["voxel_size_um"]),
                    "shape_zyx": [d, h, w],
                    "z_reserved_start": z_res,
                    "slabs": slabs,
                }
            )
    return entries


def _probe_empty_z_end(vol: VolumeSource, z_start: int, y0: int, x0: int, size: int = 256, n_probes: int = 6) -> dict[str, Any]:
    d = vol.shape[0]
    if d <= z_start:
        return {"empty_z_start": d, "empty_z_frac": 1.0}
    zs = np.linspace(z_start, max(z_start, d - 1), n_probes, dtype=int)
    empty_at = d
    for z in zs:
        sl = vol.read_crop(int(z), y0, x0, min(size, d, vol.shape[1], vol.shape[2]))[0]
        if float((sl > 0).mean()) < 0.05:
            empty_at = int(z)
            break
    return {"empty_z_start": empty_at, "empty_z_frac": round(float(empty_at) / float(max(1, d)), 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E1 13-Scroll Readability & Failure-Mode Census")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--scrolls", default=None, help="Optional comma-separated subset of scroll IDs")
    ap.add_argument("--recon", choices=["original", "vctomo", "both"], default="both")
    ap.add_argument("--include-reserved-readonly", action="store_true", help="Also inspect reserved-1/3 read-only (renders forced outside repo!)")
    ap.add_argument("--render-dir", default=str(DEFAULT_PRIVATE_RENDER_DIR), help="Private output dir for any diagnostic renders (MUST be outside repo!)")
    ap.add_argument("--local-volume-map", default=None, help="Optional JSON mapping `scroll:volume_id` or `scroll` -> local volume path (.npy/.zarr)")
    ap.add_argument("--reader-ckpt", default=None, help="Optional reader checkpoint (argus-v3 / Rectina M6 / LocalizedReaderV5)")
    ap.add_argument("--reader-arch", choices=["koine", "localized_v5"], default="koine")
    ap.add_argument("--koine-preset", default="rectina-m6", choices=sorted(KOINE_PRESET_SPECS.keys()))
    ap.add_argument("--atlas-weights", default=None, help="Optional AtlasMiniH-3DINKOK safetensors path")
    ap.add_argument("--atlas-backbone", default=None, help="Optional DINOVOL backbone checkpoint path")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--out-json", default=None, help="Optional path to save aggregate JSON metrics")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="Print 13-scroll census plan without reading volume data")
    args = ap.parse_args(argv)

    # STRICT NON-PUBLICATION GUARD checked before ANY work!
    if args.include_reserved_readonly:
        assert_render_dir_outside_repo(args.render_dir)

    scrolls_filter = [s.strip() for s in args.scrolls.split(",") if s.strip()] if args.scrolls else None
    plan = build_census_plan(
        config_path=Path(args.config),
        scrolls_filter=scrolls_filter,
        recon=args.recon,
        include_reserved_readonly=args.include_reserved_readonly,
        crop_size=args.crop_size,
    )

    if args.dry_run:
        summary = {"n_volumes": len(plan), "n_scrolls": len({e["scroll"] for e in plan}), "plan": plan}
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    local_map: dict[str, str] = json.loads(Path(args.local_volume_map).read_text(encoding="utf-8")) if args.local_volume_map else {}
    device = torch.device(args.device)

    atlas_inf = (
        AtlasMiniHInference.from_pretrained(args.atlas_weights, backbone_path=args.atlas_backbone, device=device)
        if args.atlas_weights
        else None
    )
    predictor: RectoField3DPredictor | None = None
    if args.reader_ckpt:
        readers: list[SurfaceSlabReader] = []
        if args.reader_arch == "koine":
            m, _ = load_koine_planar(args.reader_ckpt, device=device, strict=True)
            readers.append(
                KoinePlanarAdapter(
                    m, spec=KOINE_PRESET_SPECS[args.koine_preset], recalibrate_prob=True
                )
            )
        else:
            raw = torch.load(args.reader_ckpt, map_location="cpu", weights_only=False)
            m_v5 = LocalizedReaderV5(
                in_ch=int(raw.get("in_ch", 1)),
                widths=tuple(raw.get("widths", (16, 48, 96, 256, 384, 512))),
            )
            m_v5.load_state_dict(raw.get("ema_state_dict") or raw.get("state_dict") or raw, strict=True)
            m_v5.to(device).eval()
            readers.append(LocalizedReaderV5Adapter(m_v5))
        predictor = RectoField3DPredictor(
            readers,
            geometry_mode="atlas_peel" if atlas_inf is not None else "fast_lift",
            atlas_minih=atlas_inf,
            device=device,
        )

    results: list[dict[str, Any]] = []
    for item in plan:
        key_full = f"{item['scroll']}:{item['volume_id']}"
        src_path = local_map.get(key_full) or local_map.get(item["scroll"]) or item["s3_url"]
        vol = VolumeSource.open(src_path)
        crop = min(args.crop_size, min(vol.shape))
        z_end_probe = _probe_empty_z_end(vol, int(0.5 * vol.shape[0]), 0, 0, size=crop)

        slab_metrics: list[dict[str, Any]] = []
        for sl in item["slabs"]:
            z0 = min(sl["z0"], max(0, vol.shape[0] - crop))
            y0 = min(sl["y0"], max(0, vol.shape[1] - crop))
            x0 = min(sl["x0"], max(0, vol.shape[2] - crop))
            # Subdivide 512x512x256 slab into up to 4 prize-compliant 256^3 crops
            sub_stats = []
            for dy in (0, crop):
                for dx in (0, crop):
                    if y0 + dy >= vol.shape[1] or x0 + dx >= vol.shape[2]:
                        continue
                    ct_c = vol.read_crop(z0, y0 + dy, x0 + dx, crop)
                    sub_stats.append(
                        analyze_crop_census(
                            ct_c,
                            item["voxel_size_um"],
                            predictor=predictor,
                            atlas_minih=atlas_inf,
                            device=device,
                        )
                    )
            agg: dict[str, Any] = {"zone": sl["zone"], "n_crops": len(sub_stats)}
            for k in sub_stats[0]:
                vals = [s[k] for s in sub_stats if math.isfinite(s[k])]
                agg[k] = round(float(np.mean(vals)), 4) if vals else None
            slab_metrics.append(agg)

        results.append(
            {
                "scroll": item["scroll"],
                "volume_id": item["volume_id"],
                "role": item["role"],
                "voxel_size_um": item["voxel_size_um"],
                "scan_holder_empty_z_end": z_end_probe,
                "slabs": slab_metrics,
            }
        )

    payload = {"n_volumes_evaluated": len(results), "results": results}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
