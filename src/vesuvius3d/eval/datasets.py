"""Multi-scroll strictly non-reserved ground-truth benchmark loaders.

Supports:
1. PHerc0841 (ScrollPrize/villa PR #2877 exact parity: 3 segments, 6 tiles, 60,213 pts, 9.366 um).
2. PHerc1447 (YoussefMoNader w058 & w060 human labels, z=11000..14500 strictly < 16198, 8.640 um;
   supports BOTH original 20250521151220 and new 20261223155235 vctomo-pag1000 volumes!).
3. GreenTomato5/herculaneum-strips unseen letter benchmarks (PHerc1451, PHerc0139, PHerc0814).

Enforces a hard programmatic Reserved-Z Firewall blocking the highest-z third of all 13
Vesuvius Challenge 2027 eligible scrolls.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None


def _import_zarr():
    import zarr
    return zarr


def _import_tifffile():
    import tifffile
    return tifffile

S3_ROOT = "s3://vesuvius-challenge-open-data"
HTTP_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
YUPENGTANG_RAW = "https://raw.githubusercontent.com/yupengtang/vesuvius-3d-ink/main"

# Hard Reserved-Z Start for all 13 Vesuvius Challenge 2027 Grand Prize / 3D Ink Prize scrolls
# Computed as ceil(2/3 * Z_orig) on original 8-9 um volume (matches scrolls.tsv & prizeEligibility.json).
RESERVED_Z_START: dict[str, int] = {
    "PHerc0125": math.ceil(2.0 / 3.0 * 20840),  # 13894 (scrolls.tsv floor=13893; use stricter min!)
    "PHerc0191": 12651,
    "PHerc0211": 12944,
    "PHerc0257": 12581,
    "PHerc0268": 9888,
    "PHerc0358": 9829,
    "PHerc0800": 16198,
    "PHerc0813": 11328,
    "PHerc0826": 11280,
    "PHerc1203": 12651,
    "PHerc1218": 15498,
    "PHerc1447": 16198,
    "PHerc1545": 13974,
}
# Tighten PHerc0125 to 13893 (floor) to guarantee zero boundary ambiguity
RESERVED_Z_START["PHerc0125"] = 13893


def assert_non_reserved(scroll: str, z0: float, z1: float, margin_z: float = 0.0) -> None:
    """Hard firewall: raise RuntimeError if [z0 - margin_z, z1 + margin_z] touches reserved third."""
    if scroll in RESERVED_Z_START:
        limit = RESERVED_Z_START[scroll]
        if z1 + margin_z > limit:
            raise RuntimeError(
                f"RESERVED REGION VIOLATION on {scroll}: z=[{z0}, {z1}] with margin_z={margin_z} "
                f"exceeds reserved_z_start={limit}!"
            )


@dataclass
class EvalSegment:
    """A labeled surface evaluation unit (segment, winding, or letter set)."""

    name: str
    scroll: str
    volume_url: str
    voxel_um: float
    points_zyx: np.ndarray          # (N, 3) float32 level-0 volume coordinates
    normals_zyx: np.ndarray         # (N, 3) float32 unit normals
    labels: np.ndarray              # (N,) bool (True = ink, False = confirmed no-ink)
    umbilicus_cp: np.ndarray        # (M, 3) float64 control points (z, x, y)
    # Optional 2D surface canvas metadata for crisp thin-slab visual rendering
    vis_windows: list[dict] = field(default_factory=list)
    oracle_2d_scores: dict[str, np.ndarray] = field(default_factory=dict)


def _download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
    return dst


def load_umbilicus(scroll: str, cache_dir: str | Path, local_path: str | Path | None = None) -> np.ndarray:
    """Return sorted umbilicus control points array of shape (M, 3) with columns (z, x, y)."""
    if local_path is not None and Path(local_path).exists():
        data = json.loads(Path(local_path).read_text())
    else:
        cache = Path(cache_dir) / "umbilicus" / f"umb_{scroll}.json"
        if not cache.exists():
            # Try main umbilicus/ folder first, then benchmark/ folder
            for sub in ("umbilicus", "benchmark"):
                url = f"{YUPENGTANG_RAW}/{sub}/umb_{scroll}.json"
                try:
                    _download(url, cache)
                    break
                except Exception:
                    continue
        if not cache.exists():
            raise FileNotFoundError(f"Could not locate umbilicus JSON for {scroll}")
        data = json.loads(cache.read_text())
    cp = np.array(sorted((float(c["z"]), float(c["x"]), float(c["y"])) for c in data["control_points"]), dtype=np.float64)
    return cp


def _bilinear_sample_grid(grid: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid.shape[:2]
    y = np.floor(fy).astype(int)
    x = np.floor(fx).astype(int)
    ins = (y >= 0) & (x >= 0) & (y + 1 < H) & (x + 1 < W)
    y = np.clip(y, 0, H - 2)
    x = np.clip(x, 0, W - 2)
    a = (fy - y)[..., None]
    b = (fx - x)[..., None]
    out = (
        grid[y, x] * (1 - a) * (1 - b)
        + grid[y + 1, x] * a * (1 - b)
        + grid[y, x + 1] * (1 - a) * b
        + grid[y + 1, x + 1] * a * b
    )
    out[~ins] = np.nan
    return out


# --------------------------------------------------------------------------- PHerc0841 PR #2877


PHERC0841_VOLUME = f"{S3_ROOT}/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0"
PHERC0841_TILES = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}
PHERC0841_EXPECTED_COUNTS = {
    "20260220213127-w00": 30905,
    "20260220214732-auto_grown_20260220144552896": 18750,
    "20260221022814-auto_grown_20260220174252405": 10558,
}


def _load_0841_mesh(seg: str, scan_tag: str, scan_id: str, cache: Path) -> tuple[np.ndarray, float]:
    tifffile = _import_tifffile()
    d = cache / "PHerc0841" / seg / scan_tag
    d.mkdir(parents=True, exist_ok=True)
    seg_prefix = seg.split("-")[0]
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        _download(f"{HTTP_ROOT}/PHerc0841/segments/{seg}/mesh/{seg_prefix}-on-{scan_id}-{scan_tag}.tifxyz/{fn}", d / fn)
    g = np.stack([tifffile.imread(d / f"{c}.tif").astype(np.float64) for c in "xyz"], axis=-1)
    g[~((g[..., 2] > 0) & np.isfinite(g).all(axis=-1))] = np.nan
    scale = float(json.loads((d / "meta.json").read_text())["scale"][0])
    return g, scale


def load_pherc0841_pr2877(
    cache_dir: str | Path,
    fetch_oracles: tuple[str, ...] = ("argus-v3", "reader-v3", "reader-v4"),
) -> list[EvalSegment]:
    """Load exact PR #2877 PHerc0841 9.366 um benchmark (60,213 points across 3 segments / 6 tiles)."""
    zarr = _import_zarr()
    tifffile = _import_tifffile()
    cache = Path(cache_dir)
    cp = load_umbilicus("PHerc0841", cache)
    T = 104
    lab_prefix = "ink-labels/2.403um-volume-20260319124803/20260918"

    segments: list[EvalSegment] = []
    for seg, tiles in PHERC0841_TILES.items():
        a, sa = _load_0841_mesh(seg, "2.403um", "20260319124803", cache)
        b, sb = _load_0841_mesh(seg, "9.366um", "20250821151531", cache)
        lab_npz = cache / "PHerc0841" / seg / "labels.npz"
        if not lab_npz.exists():
            lab_npz.parent.mkdir(parents=True, exist_ok=True)
            arrays = {}
            for k in ("inklabels", "supervision", "validation"):
                arr = zarr.open_array(
                    f"{S3_ROOT}/PHerc0841/segments/{seg}/{lab_prefix}/{k}.zarr/0",
                    mode="r",
                    storage_options={"anon": True},
                )
                arrays[k] = np.asarray(arr[:]) > 0
            np.savez_compressed(lab_npz, **arrays)
        L_ = np.load(lab_npz)
        lab = {k: np.squeeze(L_[k]) for k in L_.files}
        Hc, Wc = lab["inklabels"].shape
        H, W = a.shape[:2]
        H9, W9 = b.shape[:2]
        iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(np.rint(iy / sa).astype(int), 0, Hc - 1)
        cx = np.clip(np.rint(ix / sa).astype(int), 0, Wc - 1)

        P = _bilinear_sample_grid(b, (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
            n = n / np.linalg.norm(n, axis=-1, keepdims=True)

        m = lab["supervision"][cy, cx] & lab["validation"][cy, cx] & np.isfinite(a).all(-1) & np.isfinite(P).all(-1)
        tile_mask = np.zeros((H, W), dtype=bool)
        for ty, tx in tiles:
            tile_mask[ty : ty + T, tx : tx + T] = True
        m &= tile_mask & np.isfinite(n).all(-1)

        pts_zyx = P[m][:, ::-1].astype(np.float32)
        nrm_zyx = n[m][:, ::-1].astype(np.float32)
        y_ink = lab["inklabels"][cy, cx][m].astype(bool)

        want = PHERC0841_EXPECTED_COUNTS[seg]
        assert len(y_ink) == want, f"PR #2877 parity mismatch on {seg}: got {len(y_ink)}, expected {want}"

        # Load public 2D oracle maps (prefer already-cached local TIFFs; fall back to S3 XML listing)
        fy_m = (iy[m] + 0.5) / H
        fx_m = (ix[m] + 0.5) / W
        oracle_scores: dict[str, np.ndarray] = {}
        oracle_maps_full: dict[str, np.ndarray] = {}
        if fetch_oracles:
            missing_tags = [
                tag for tag in fetch_oracles if not (cache / "PHerc0841" / seg / f"oracle_{tag}.tif").exists()
            ]
            keys: list[str] = []
            if missing_tags:
                try:
                    xml_txt = urllib.request.urlopen(
                        f"{HTTP_ROOT}/?list-type=2&prefix=PHerc0841/segments/{seg}/ink-detection/&max-keys=500"
                    ).read().decode()
                    keys = re.findall(r"<Key>([^<]+)</Key>", xml_txt)
                except Exception:
                    keys = []
            for tag in fetch_oracles:
                local_tif = cache / "PHerc0841" / seg / f"oracle_{tag}.tif"
                if not local_tif.exists():
                    cand = [k for k in keys if tag in k and "9.366um" in k and k.endswith(".tif")]
                    if len(cand) == 1:
                        _download(f"{HTTP_ROOT}/{cand[0]}", local_tif)
                if local_tif.exists():
                    im = np.squeeze(tifffile.imread(local_tif)).astype(np.float32)
                    if im.max() > 1.5:
                        im = im / 255.0
                    oracle_maps_full[tag] = im
                    oracle_scores[tag] = map_coordinates(
                        im, np.stack([fy_m * im.shape[0] - 0.5, fx_m * im.shape[1] - 0.5]), order=1
                    ).astype(np.float32)

        # Build high-res visual windows (upsampled 4x from the 2.4um mesh grid -> ~416x416 px per 5mm tile!)
        vis_windows = []
        # Map each labeled tile to a clean dense 2D visualization grid on the 9.366 um mesh
        for idx_t, (ty, tx) in enumerate(tiles):
            # Take dense grid inside [ty:ty+T, tx:tx+T] at step 0.25 in 2.4um mesh coords (~1.25 vx @ 9.366um)
            # Or simpler: exact 416x416 pixel canvas matching ~1 voxel/pixel at 9.366 um!
            sub_h = T * 4
            sub_w = T * 4
            vy = np.linspace(ty, ty + T - 1, sub_h)
            vx = np.linspace(tx, tx + T - 1, sub_w)
            gy, gx = np.meshgrid(vy, vx, indexing="ij")
            P_vis = _bilinear_sample_grid(b, (gy + 0.5) * (H9 / H) - 0.5, (gx + 0.5) * (W9 / W) - 0.5)
            with np.errstate(invalid="ignore", divide="ignore"):
                n_vis = np.cross(np.gradient(P_vis, axis=1), np.gradient(P_vis, axis=0))
                n_vis = n_vis / np.linalg.norm(n_vis, axis=-1, keepdims=True)
            vcy = np.clip(np.rint(gy / sa).astype(int), 0, Hc - 1)
            vcx = np.clip(np.rint(gx / sa).astype(int), 0, Wc - 1)
            vis_ok = np.isfinite(P_vis).all(-1) & np.isfinite(n_vis).all(-1)
            vis_sup = (lab["supervision"][vcy, vcx] & lab["validation"][vcy, vcx] & vis_ok).astype(bool)
            vis_ink = (lab["inklabels"][vcy, vcx] & vis_sup).astype(bool)
            vis_oracles = {}
            vfy = (gy + 0.5) / H
            vfx = (gx + 0.5) / W
            for tag, im in oracle_maps_full.items():
                vis_oracles[tag] = map_coordinates(
                    im, np.stack([vfy * im.shape[0] - 0.5, vfx * im.shape[1] - 0.5]), order=1
                ).astype(np.float32)
            vis_windows.append({
                "window_id": f"{seg.split('-')[0]}_tile{idx_t}_{ty}_{tx}",
                "points_zyx": P_vis[..., ::-1].astype(np.float32),
                "normals_zyx": n_vis[..., ::-1].astype(np.float32),
                "valid_mask": vis_ok,
                "sup_mask": vis_sup,
                "ink_mask": vis_ink,
                "oracles_2d": vis_oracles,
            })

        segments.append(
            EvalSegment(
                name=seg,
                scroll="PHerc0841",
                volume_url=PHERC0841_VOLUME,
                voxel_um=9.366,
                points_zyx=pts_zyx,
                normals_zyx=nrm_zyx,
                labels=y_ink,
                umbilicus_cp=cp,
                vis_windows=vis_windows,
                oracle_2d_scores=oracle_scores,
            )
        )
    return segments


# --------------------------------------------------------------------------- PHerc1447 (w058 & w060)


PHERC1447_VOLUMES = {
    "20250521": f"{S3_ROOT}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0",
    "20250521_vcd3d": f"{S3_ROOT}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    "20261223": f"{S3_ROOT}/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
}

PHERC1447_S3_SEGS = {
    "w058": "20260928183143-w058",
    "w060": "20260928183144-w060",
}


def load_pherc1447_windings(
    cache_dir: str | Path,
    windings: tuple[str, ...] = ("w058", "w060"),
    volume_tag: str = "20250521",
    stride_px: int = 4,
    shift_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0),
    use_harmos: bool = True,
    max_vis_windows_per_winding: int = 2,
    local_hf_dir: str | Path | None = None,
) -> list[EvalSegment]:
    """Load strictly non-reserved PHerc1447 w058 & w060 human-labeled windings from HuggingFace or local PFS dir.

    Args:
        volume_tag: '20250521' (original), '20250521_vcd3d', or '20261223' (new vctomo-pag1000).
        stride_px: pixel stride on the native 1-vx render grid (2 matches yupengtang; 4 is 4x fewer points,
            nearly identical AUC and fast on full windings).
        shift_zyx: optional constant offset (dz, dy, dx) applied only when use_harmos=False.
        use_harmos: when volume_tag=='20261223', apply exact non-rigid HARMOS (2025->20261223)
            transform (~0.11 vx median accuracy; corrects the -41 to -30 slice helical-pitch shift!).
        local_hf_dir: optional pre-staged directory of YoussefMoNader/ink-8um-pherc1447-surfaces for offline LPAI eval.
    """
    tifffile = _import_tifffile()

    cache = Path(cache_dir)
    vol_url = PHERC1447_VOLUMES[volume_tag]
    harmos = None
    if volume_tag == "20261223" and use_harmos:
        from .harmos import load_harmos_transform
        harmos = load_harmos_transform("PHerc1447", cache)

    cp = load_umbilicus("PHerc1447", cache).copy()
    if harmos is not None:
        cp_zyx = np.stack([cp[:, 0], cp[:, 2], cp[:, 1]], axis=-1)
        cp_new_zyx = harmos.transform_zyx(cp_zyx)
        cp = np.stack([cp_new_zyx[:, 0], cp_new_zyx[:, 2], cp_new_zyx[:, 1]], axis=-1)
    elif any(abs(v) > 0 for v in shift_zyx):
        cp[:, 0] += shift_zyx[0]
        cp[:, 2] += shift_zyx[1]
        cp[:, 1] += shift_zyx[2]

    segments: list[EvalSegment] = []
    shift_arr = np.array(shift_zyx, dtype=np.float64)

    for w in windings:
        local_dir = Path(local_hf_dir) if local_hf_dir is not None else (cache / "PHerc1447_hf")
        files = {}
        for rel in (
            f"{w}/tifxyz/meta.json",
            f"{w}/tifxyz/x.tif",
            f"{w}/tifxyz/y.tif",
            f"{w}/tifxyz/z.tif",
            f"{w}/labels/inklabels.png",
            f"{w}/labels/mask.png",
        ):
            cand = local_dir / rel
            if cand.exists():
                files[rel] = str(cand)
            elif local_hf_dir is not None:
                raise FileNotFoundError(f"Offline local_hf_dir missing required file: {cand}")
            else:
                from huggingface_hub import hf_hub_download
                files[rel] = hf_hub_download(
                    repo_id="YoussefMoNader/ink-8um-pherc1447-surfaces",
                    repo_type="dataset",
                    filename=rel,
                    local_dir=str(local_dir),
                )
        # Optional 2D oracle v8in.png (never fail or call network when local_hf_dir is offline!)
        v8_rel = f"{w}/predictions/v8in.png"
        v8_cand = local_dir / v8_rel
        if v8_cand.exists():
            files[v8_rel] = str(v8_cand)
        elif local_hf_dir is None:
            try:
                from huggingface_hub import hf_hub_download
                files[v8_rel] = hf_hub_download(
                    repo_id="YoussefMoNader/ink-8um-pherc1447-surfaces",
                    repo_type="dataset",
                    filename=v8_rel,
                    local_dir=str(local_dir),
                )
            except Exception:
                pass

        meta = json.loads(Path(files[f"{w}/tifxyz/meta.json"]).read_text())
        scale = float(meta["scale"][0])  # 0.25 -> 1 mesh node = 4 render pixels
        g = np.stack([tifffile.imread(files[f"{w}/tifxyz/{c}.tif"]).astype(np.float64) for c in "xyz"], axis=-1)
        g[~((g[..., 2] > 0) & np.isfinite(g).all(axis=-1))] = np.nan

        if harmos is not None:
            # Apply exact HARMOS non-rigid transform to all valid mesh grid vertices BEFORE computing normals!
            g_ok = np.isfinite(g).all(axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                n_orig = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
                n_orig = n_orig / np.linalg.norm(n_orig, axis=-1, keepdims=True)
            g_new = np.full_like(g, np.nan)
            g_new[g_ok] = harmos.transform_xyz(g[g_ok], normal_xyz=n_orig[g_ok])
            g = g_new

        ink_img = np.asarray(Image.open(files[f"{w}/labels/inklabels.png"]).convert("L")) > 127
        sup_img = np.asarray(Image.open(files[f"{w}/labels/mask.png"]).convert("L")) > 0
        v8_oracle = (
            np.asarray(Image.open(files[f"{w}/predictions/v8in.png"]).convert("L")).astype(np.float32) / 255.0
            if f"{w}/predictions/v8in.png" in files
            else None
        )
        H_img, W_img = ink_img.shape

        # Compute normals on the coarse mesh grid first (smooth, noise-free), then bilinearly interpolate!
        with np.errstate(invalid="ignore", divide="ignore"):
            n_grid = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
            n_grid = n_grid / np.linalg.norm(n_grid, axis=-1, keepdims=True)

        # Sample supervised pixels at stride_px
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

        extra_shift = np.zeros(3, dtype=np.float64) if harmos is not None else shift_arr
        pts_zyx = (P_xyz[ok][:, ::-1] + extra_shift).astype(np.float32)
        nrm_zyx = (N_xyz[ok][:, ::-1] / n_norm[ok]).astype(np.float32)

        # Orient normals consistently outward/recto relative to umbilicus so positive offset = recto (toward umbilicus)
        uc_x = np.interp(pts_zyx[:, 0], cp[:, 0], cp[:, 1])
        uc_y = np.interp(pts_zyx[:, 0], cp[:, 0], cp[:, 2])
        to_umb_yx = np.stack([uc_y - pts_zyx[:, 1], uc_x - pts_zyx[:, 2]], axis=-1)
        dot = (nrm_zyx[:, 1:3] * to_umb_yx).sum(axis=-1)
        if np.median(dot) < 0:
            nrm_zyx = -nrm_zyx

        y_ink = ink_img[iy[m_sup], ix[m_sup]][ok].astype(bool)
        oracle_v8 = v8_oracle[iy[m_sup], ix[m_sup]][ok].astype(np.float32) if v8_oracle is not None else None

        # HARD RESERVED-Z FIREWALL CHECK (including full 256-voxel crop margin + extra 512 vx buffer for 20261223!)
        z_min, z_max = float(pts_zyx[:, 0].min()), float(pts_zyx[:, 0].max())
        margin_z = 512.0 if volume_tag == "20261223" else 270.0
        assert_non_reserved("PHerc1447", z_min, z_max, margin_z=margin_z)

        # Pick top ink-rich 512x512 visualization windows inside the supervised region
        vis_windows = []
        win_sz = 512
        candidates = []
        for r0 in range(0, H_img - win_sz + 1, 256):
            for c0 in range(0, W_img - win_sz + 1, 256):
                s_sub = sup_img[r0 : r0 + win_sz, c0 : c0 + win_sz]
                i_sub = ink_img[r0 : r0 + win_sz, c0 : c0 + win_sz] & s_sub
                sup_frac = float(s_sub.mean())
                ink_frac = float(i_sub.mean())
                if sup_frac > 0.70 and ink_frac > 0.04:
                    candidates.append((ink_frac * sup_frac, r0, c0))
        candidates.sort(reverse=True)
        picked = []
        for _, r0, c0 in candidates:
            if all(abs(r0 - pr) >= win_sz // 2 or abs(c0 - pc) >= win_sz // 2 for pr, pc in picked):
                picked.append((r0, c0))
                if len(picked) >= max_vis_windows_per_winding:
                    break
        for idx_w, (r0, c0) in enumerate(picked):
            vy, vx = np.meshgrid(np.arange(r0, r0 + win_sz), np.arange(c0, c0 + win_sz), indexing="ij")
            Pv = _bilinear_sample_grid(g, vy * scale, vx * scale)
            Nv = _bilinear_sample_grid(n_grid, vy * scale, vx * scale)
            nn = np.linalg.norm(Nv, axis=-1, keepdims=True)
            vok = np.isfinite(Pv).all(-1) & np.isfinite(Nv).all(-1) & (nn[..., 0] > 0.5)
            Pv_zyx = (Pv[..., ::-1] + extra_shift).astype(np.float32)
            Nv_zyx = np.where(vok[..., None], Nv[..., ::-1] / np.maximum(nn, 1e-6), 0.0).astype(np.float32)
            # Match orientation sign
            uc_xv = np.interp(Pv_zyx[vok, 0], cp[:, 0], cp[:, 1])
            uc_yv = np.interp(Pv_zyx[vok, 0], cp[:, 0], cp[:, 2])
            if np.median((Nv_zyx[vok, 1] * (uc_yv - Pv_zyx[vok, 1]) + Nv_zyx[vok, 2] * (uc_xv - Pv_zyx[vok, 2]))) < 0:
                Nv_zyx = -Nv_zyx
            vis_windows.append({
                "window_id": f"PHerc1447_{w}_{volume_tag}_win{idx_w}_r{r0}_c{c0}",
                "points_zyx": Pv_zyx,
                "normals_zyx": Nv_zyx,
                "valid_mask": vok,
                "sup_mask": (sup_img[r0 : r0 + win_sz, c0 : c0 + win_sz] & vok).astype(bool),
                "ink_mask": (ink_img[r0 : r0 + win_sz, c0 : c0 + win_sz] & sup_img[r0 : r0 + win_sz, c0 : c0 + win_sz] & vok).astype(bool),
                "oracles_2d": (
                    {"v8in_2d": v8_oracle[r0 : r0 + win_sz, c0 : c0 + win_sz].copy()}
                    if v8_oracle is not None
                    else {}
                ),
            })

        segments.append(
            EvalSegment(
                name=f"PHerc1447_{w}_{volume_tag}",
                scroll="PHerc1447",
                volume_url=vol_url,
                voxel_um=8.640,
                points_zyx=pts_zyx,
                normals_zyx=nrm_zyx,
                labels=y_ink,
                umbilicus_cp=cp,
                vis_windows=vis_windows,
                oracle_2d_scores={"v8in_2d": oracle_v8} if oracle_v8 is not None else {},
            )
        )
    return segments


# --------------------------------------------------------------------------- GreenTomato5 Unseen Letters


GT5_CONFIG = {
    "PHerc1451": {
        "zip": "PHerc1451/PHerc1451_full_height_tifxyz_labels.zip",
        "volume": f"{S3_ROOT}/PHerc1451/volumes/20250821151712-9.362um-1.2m-113keV-masked.zarr/0",
        "voxel_um": 9.362,
    },
    "PHerc0139": {
        "zip": "PHerc0139/PHerc0139_all_segments_tifxyz_labels.zip",
        "volume": f"{S3_ROOT}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        "voxel_um": 9.362,
    },
    "PHerc0814": {
        "zip": "PHerc0814/PHerc0814_batch1_main_tifxyz_labels.zip",
        "volume": f"{S3_ROOT}/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0",
        "voxel_um": 9.362,
    },
}


def load_greentomato5_letters(
    cache_dir: str | Path,
    scroll: str = "PHerc1451",
    max_letters: int = 30,
) -> list[EvalSegment]:
    """Load unseen complete-letter labels from GreenTomato5/herculaneum-strips (MIT labels)."""
    from huggingface_hub import hf_hub_download
    zarr = _import_zarr()
    tifffile = _import_tifffile()

    if scroll not in GT5_CONFIG:
        raise ValueError(f"Unsupported GreenTomato5 scroll: {scroll}")
    cfg = GT5_CONFIG[scroll]
    cache = Path(cache_dir)
    cp = load_umbilicus(scroll, cache)

    zpath = hf_hub_download(
        repo_id="GreenTomato5/herculaneum-strips",
        repo_type="dataset",
        filename=cfg["zip"],
        local_dir=str(cache / "gt5"),
    )
    ext_dir = cache / "gt5_extracted" / scroll
    if not ext_dir.exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ext_dir)
    sub = next(p for p in ext_dir.iterdir() if p.is_dir())
    q = sub.name

    def _open_tif(p: Path):
        return zarr.open(tifffile.imread(str(p), aszarr=True), mode="r")

    G = [_open_tif(sub / f"{c}.tif") for c in "zyx"]
    ink_arr = _open_tif(sub / f"{q}_complete_inklabels.tif")
    sup_arr = _open_tif(sub / f"{q}_complete_supervision.tif")
    boxes = [b for b in json.loads((sub / "boxes.json").read_text())["boxes"] if b.get("cls") == "char"]

    rng = np.random.default_rng(0)
    order = rng.permutation(len(boxes))
    all_pts, all_nrm, all_y = [], [], []
    vis_windows = []
    kept = 0

    for k in order:
        if kept >= max_letters:
            break
        b = boxes[int(k)]
        x0, y0, x1, y1 = b["strip_box"]
        n_nodes = [max(256, -(-(e - a + 64) // 64) * 64) // 4 for a, e in ((y0, y1), (x0, x1))]
        orig = [((a + e) // 2) // 4 - m // 2 for (a, e), m in zip(((y0, y1), (x0, x1)), n_nodes)]
        lo = [max(v, 0) for v in orig]
        hi = [min(v + m + 1, G[0].shape[i]) for i, (v, m) in enumerate(zip(orig, n_nodes))]
        P = np.full((n_nodes[0] + 1, n_nodes[1] + 1, 3), np.nan, np.float32)
        sl = tuple(slice(a - v, e - v) for a, e, v in zip(lo, hi, orig))
        P[sl] = np.stack([np.asarray(g[lo[0] : hi[0], lo[1] : hi[1]]) for g in G], axis=-1)
        P[(P <= 0).any(axis=-1)] = np.nan

        with np.errstate(invalid="ignore", divide="ignore"):
            n_grid = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
            n_grid = n_grid / np.linalg.norm(n_grid, axis=-1, keepdims=True)

        yy, xx = np.mgrid[y0:y1:2, x0:x1:2]
        s_mask = np.asarray(sup_arr[y0:y1, x0:x1])[::2, ::2] > 0
        l_mask = np.asarray(ink_arr[y0:y1, x0:x1])[::2, ::2] > 0
        fy = (yy[s_mask] - 4 * orig[0]) / 4.0
        fx = (xx[s_mask] - 4 * orig[1]) / 4.0
        pts = _bilinear_sample_grid(P, fy, fx)
        nrm = _bilinear_sample_grid(n_grid, fy, fx)
        nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
        ok = np.isfinite(pts).all(-1) & np.isfinite(nrm).all(-1) & (nn[..., 0] > 0.5)
        y_l = l_mask[s_mask][ok]
        if y_l.sum() < 150 or (~y_l).sum() < 150:
            continue
        pts_ok = pts[ok].astype(np.float32)
        nrm_ok = (nrm[ok] / nn[ok]).astype(np.float32)
        assert_non_reserved(scroll, float(pts_ok[:, 0].min()), float(pts_ok[:, 0].max()), margin_z=270.0)
        # Orient normal toward umbilicus
        uc_x = np.interp(pts_ok[:, 0], cp[:, 0], cp[:, 1])
        uc_y = np.interp(pts_ok[:, 0], cp[:, 0], cp[:, 2])
        if np.median(nrm_ok[:, 1] * (uc_y - pts_ok[:, 1]) + nrm_ok[:, 2] * (uc_x - pts_ok[:, 2])) < 0:
            nrm_ok = -nrm_ok

        all_pts.append(pts_ok)
        all_nrm.append(nrm_ok)
        all_y.append(y_l.astype(bool))
        kept += 1

        if len(vis_windows) < 2:
            # Build a 256x256 visual box centered on this letter
            cy_b, cx_b = (y0 + y1) // 2, (x0 + x1) // 2
            wy0, wx0 = max(0, cy_b - 128), max(0, cx_b - 128)
            vy, vx = np.meshgrid(np.arange(wy0, wy0 + 256), np.arange(wx0, wx0 + 256), indexing="ij")
            Pv = _bilinear_sample_grid(P, (vy - 4 * orig[0]) / 4.0, (vx - 4 * orig[1]) / 4.0)
            Nv = _bilinear_sample_grid(n_grid, (vy - 4 * orig[0]) / 4.0, (vx - 4 * orig[1]) / 4.0)
            nnv = np.linalg.norm(Nv, axis=-1, keepdims=True)
            vok = np.isfinite(Pv).all(-1) & np.isfinite(Nv).all(-1) & (nnv[..., 0] > 0.5)
            Nv = np.where(vok[..., None], Nv / np.maximum(nnv, 1e-6), 0.0).astype(np.float32)
            vis_windows.append({
                "window_id": f"{scroll}_letter_{b.get('id', kept)}_{b.get('name', 'char')}",
                "points_zyx": Pv.astype(np.float32),
                "normals_zyx": Nv,
                "valid_mask": vok,
                "sup_mask": (np.asarray(sup_arr[wy0 : wy0 + 256, wx0 : wx0 + 256]) > 0) & vok,
                "ink_mask": (np.asarray(ink_arr[wy0 : wy0 + 256, wx0 : wx0 + 256]) > 0) & vok,
                "oracles_2d": {},
            })

    if not all_pts:
        return []

    return [
        EvalSegment(
            name=f"{scroll}_gt5_{kept}letters",
            scroll=scroll,
            volume_url=cfg["volume"],
            voxel_um=cfg["voxel_um"],
            points_zyx=np.concatenate(all_pts, axis=0),
            normals_zyx=np.concatenate(all_nrm, axis=0),
            labels=np.concatenate(all_y, axis=0),
            umbilicus_cp=cp,
            vis_windows=vis_windows,
        )
    ]
