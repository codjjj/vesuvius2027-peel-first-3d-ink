"""Reusable offline loaders & 1-vx GT-mesh grid builders for multi-energy unseen dev suites.

Provides clean, zero-network offline loaders for:
  - `pherc1447_2025`: `PHerc1447` (`20250521151220`, `8.640 um / 116 keV nabu_2025`), paired directly
    against `pherc1447_2026` (`vctomo`) on identical physical papyrus (`w058 + w060`, 100% unseen).
  - `pherc1451`: `PHerc1451` (`20250521151225`, `8.640 um / 116 keV nabu_2025`, MIT labels from
    `GreenTomato5/herculaneum-strips`, 11 complete hand-drawn letters across windings `T044/T046/T053`),
    100% unseen by ALL ink models (0 GP2027, 0 lockbox, 0 ink-training overlap).
  - `pherc0841`: `PHerc0841` (`20250821151531`, `9.366 um / 113 keV nabu_2025`, PR #2877),
    100% unseen by `Koine` & `Swin3D` families (`nestor_*` & `paranke` disclosed in-distribution).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius3d.eval.datasets import (
    EvalSegment,
    _bilinear_sample_grid,
    assert_non_reserved,
    load_pherc0841_pr2877,
    load_pherc1447_windings,
    load_umbilicus,
)


def load_staged_pherc1451_segments(
    staged_dir: str | Path,
    eval_cache: str | Path,
    *,
    stride_px: int = 4,
) -> tuple[list[EvalSegment], list[dict[str, Any]], dict[str, Any]]:
    """Load pre-staged `PHerc1451` unseen MIT letter regions + exact 1-vx dense GT-mesh UV grids."""
    sdir = Path(staged_dir)
    manifest_p = sdir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Staged PHerc1451 manifest not found: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    cp = load_umbilicus("PHerc1451", Path(eval_cache))
    vol_url = str(manifest["volume_s3_url"])
    voxel_um = float(manifest.get("voxel_um", 8.640))

    segs: list[EvalSegment] = []
    grids: list[dict[str, Any]] = []

    for rmeta in manifest["regions"]:
        reg_name = str(rmeta["region_name"])
        npz_p = sdir / "regions" / f"{reg_name}.npz"
        d = np.load(npz_p, allow_pickle=False)
        g_xyz = d["g_xyz"].astype(np.float64)
        ink_img = d["ink_mask"].astype(bool)
        sup_img = d["sup_mask"].astype(bool)
        scale = float(d["scale"][0])
        H_img, W_img = ink_img.shape

        with np.errstate(invalid="ignore", divide="ignore"):
            n_grid = np.cross(np.gradient(g_xyz, axis=1), np.gradient(g_xyz, axis=0))
            n_grid = n_grid / np.linalg.norm(n_grid, axis=-1, keepdims=True)

        ys = np.arange(0, H_img, stride_px)
        xs = np.arange(0, W_img, stride_px)
        iy, ix = np.meshgrid(ys, xs, indexing="ij")
        m_sup = sup_img[iy, ix]
        fy = iy[m_sup] * scale
        fx = ix[m_sup] * scale
        P_xyz = _bilinear_sample_grid(g_xyz, fy, fx)
        N_xyz = _bilinear_sample_grid(n_grid, fy, fx)
        n_norm = np.linalg.norm(N_xyz, axis=-1, keepdims=True)
        ok = np.isfinite(P_xyz).all(-1) & np.isfinite(N_xyz).all(-1) & (n_norm[..., 0] > 0.5) & (P_xyz[..., 2] > 1.0)
        if int(ok.sum()) < 64:
            continue

        pts_zyx = P_xyz[ok][:, ::-1].astype(np.float32)
        nrm_zyx = (N_xyz[ok] / n_norm[ok])[:, ::-1].astype(np.float32)
        labels = ink_img[iy, ix][m_sup][ok].astype(bool)
        if int(labels.sum()) < 32 or int((~labels).sum()) < 32:
            continue

        # Enforce non-reserved guard (PHerc1451 is non-GP, still audit through guard cleanly)
        assert_non_reserved("PHerc1451", float(pts_zyx[:, 0].min()), float(pts_zyx[:, 0].max()), margin_z=0.0)

        # Orient normals strictly inward toward umbilicus (`verso -> recto`, `ASC`)
        uc_x = np.interp(pts_zyx[:, 0], cp[:, 0], cp[:, 1])
        uc_y = np.interp(pts_zyx[:, 0], cp[:, 0], cp[:, 2])
        dot_in = nrm_zyx[:, 1] * (uc_y - pts_zyx[:, 1]) + nrm_zyx[:, 2] * (uc_x - pts_zyx[:, 2])
        if float(np.median(dot_in)) < 0.0:
            nrm_zyx = -nrm_zyx

        pt_r = iy[m_sup][ok].astype(np.int64)
        pt_c = ix[m_sup][ok].astype(np.int64)

        segs.append(
            EvalSegment(
                name=reg_name,
                scroll="PHerc1451",
                volume_url=vol_url,
                voxel_um=voxel_um,
                points_zyx=pts_zyx,
                normals_zyx=nrm_zyx,
                labels=labels,
                umbilicus_cp=cp,
                vis_windows=[],
                oracle_2d_scores={},
            )
        )
        grids.append(
            {
                "seg_name": reg_name,
                "H_full": H_img,
                "W_full": W_img,
                "g_xyz": g_xyz,
                "n_grid_xyz": n_grid,
                "scale": scale,
                "pt_r": pt_r,
                "pt_c": pt_c,
                "cp": cp,
                "kind": "tifxyz",
            }
        )
    return segs, grids, manifest


def load_pherc1447_2025_with_grids(
    eval_cache: str | Path,
    pfs_root: str | Path,
    *,
    stride_px: int = 4,
) -> tuple[list[EvalSegment], list[dict[str, Any]]]:
    """Load already-staged `PHerc1447_2025` (`20250521151220`, `nabu_2025`) segments + 1-vx GT-mesh grids."""
    import tifffile
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    cache = Path(eval_cache)
    pfs = Path(pfs_root)
    hf_1447 = pfs / "hf_data" / "ink-8um-pherc1447-surfaces"
    local_dir = hf_1447 if hf_1447.exists() else (cache / "PHerc1447_hf")

    segs = load_pherc1447_windings(
        cache,
        windings=("w058", "w060"),
        volume_tag="20250521",
        stride_px=stride_px,
        use_harmos=False,
        local_hf_dir=local_dir,
    )
    cp = segs[0].umbilicus_cp
    grids: list[dict[str, Any]] = []
    for seg in segs:
        w = seg.name.split("_")[1]
        meta = json.loads((local_dir / f"{w}/tifxyz/meta.json").read_text())
        scale = float(meta["scale"][0])
        g = np.stack([tifffile.imread(local_dir / f"{w}/tifxyz/{c}.tif").astype(np.float64) for c in "xyz"], axis=-1)
        g[~((g[..., 2] > 0) & np.isfinite(g).all(axis=-1))] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            n_grid = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
            n_grid = n_grid / np.linalg.norm(n_grid, axis=-1, keepdims=True)
        ink_img = np.asarray(Image.open(local_dir / f"{w}/labels/inklabels.png").convert("L")) > 127
        sup_img = np.asarray(Image.open(local_dir / f"{w}/labels/mask.png").convert("L")) > 0
        H_img, W_img = ink_img.shape

        ys = np.arange(0, H_img, stride_px)
        xs = np.arange(0, W_img, stride_px)
        iy, ix = np.meshgrid(ys, xs, indexing="ij")
        m_sup = sup_img[iy, ix]
        fy = iy[m_sup] * scale
        fx = ix[m_sup] * scale
        P_xyz = _bilinear_sample_grid(g, fy, fx)
        N_xyz = _bilinear_sample_grid(n_grid, fy, fx)
        n_norm = np.linalg.norm(N_xyz, axis=-1, keepdims=True)
        ok = np.isfinite(P_xyz).all(-1) & np.isfinite(N_xyz).all(-1) & (n_norm[..., 0] > 0.5)
        pt_r = iy[m_sup][ok].astype(np.int64)
        pt_c = ix[m_sup][ok].astype(np.int64)
        assert len(pt_r) == len(seg.labels), f"PHerc1447_2025 alignment mismatch: {len(pt_r)} vs {len(seg.labels)}"
        grids.append(
            {
                "seg_name": seg.name,
                "H_full": H_img,
                "W_full": W_img,
                "g_xyz": g,
                "n_grid_xyz": n_grid,
                "scale": scale,
                "pt_r": pt_r,
                "pt_c": pt_c,
                "cp": cp,
                "kind": "tifxyz",
            }
        )
    return segs, grids


def load_pherc0841_with_grids(eval_cache: str | Path) -> tuple[list[EvalSegment], list[dict[str, Any]]]:
    """Load staged `PHerc0841` (`9.366 um / 113 keV`) segments + 1-vx GT-mesh grids."""
    from vesuvius3d.eval.datasets import PHERC0841_TILES, _load_0841_mesh

    cache = Path(eval_cache)
    segs = load_pherc0841_pr2877(cache, fetch_oracles=())
    T = 104
    grids: list[dict[str, Any]] = []
    for seg in segs:
        s_id = seg.name
        tiles = PHERC0841_TILES[s_id]
        a, sa = _load_0841_mesh(s_id, "2.403um", "20260319124803", cache)
        b, _ = _load_0841_mesh(s_id, "9.366um", "20250821151531", cache)
        L_ = np.load(cache / "PHerc0841" / s_id / "labels.npz")
        lab = {k: np.squeeze(L_[k]) for k in L_.files}
        Hc, Wc = lab["inklabels"].shape
        H, W = a.shape[:2]
        H9, W9 = b.shape[:2]
        iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(np.rint(iy / sa).astype(int), 0, Hc - 1)
        cx = np.clip(np.rint(ix / sa).astype(int), 0, Wc - 1)
        p9 = _bilinear_sample_grid(b, (iy + 0.5) * H9 / H - 0.5, (ix + 0.5) * W9 / W - 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.cross(np.gradient(p9, axis=1), np.gradient(p9, axis=0))
            n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        m = lab["supervision"][cy, cx] & lab["validation"][cy, cx] & np.isfinite(a).all(-1) & np.isfinite(p9).all(-1)
        tile_mask = np.zeros((H, W), dtype=bool)
        for ty, tx in tiles:
            tile_mask[ty : ty + T, tx : tx + T] = True
        m &= tile_mask & np.isfinite(n).all(-1)
        up = 5
        pt_r = (iy[m] * up).astype(np.int64)
        pt_c = (ix[m] * up).astype(np.int64)
        assert len(pt_r) == len(seg.labels), f"PHerc0841 alignment mismatch: {len(pt_r)} vs {len(seg.labels)}"
        grids.append(
            {
                "seg_name": s_id,
                "H_full": H * up,
                "W_full": W * up,
                "b_xyz": b,
                "H_a": H,
                "W_a": W,
                "H9": H9,
                "W9": W9,
                "up": up,
                "pt_r": pt_r,
                "pt_c": pt_c,
                "cp": seg.umbilicus_cp,
                "kind": "0841",
            }
        )
    return segs, grids


__all__ = [
    "load_pherc0841_with_grids",
    "load_pherc1447_2025_with_grids",
    "load_staged_pherc1451_segments",
]
