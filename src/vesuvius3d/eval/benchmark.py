"""End-to-end 256^3 crop evaluation engine for multi-scroll held-out benchmarks."""
from __future__ import annotations

import gc
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import EvalSegment, assert_non_reserved
from .metrics import OFFSETS, aggregate_scroll_metrics
from .predictor import CropPredictor


@dataclass
class SegmentEvalOutput:
    segment: EvalSegment
    preds_offsets: np.ndarray            # (len(OFFSETS), N) float32
    vis_preds_offsets: list[np.ndarray]  # per vis_window: (len(OFFSETS), H, W) float32
    vis_ct_offsets: list[np.ndarray]     # per vis_window: (len(OFFSETS), H, W) float32


def _make_gaussian_window_3d(crop_size: int, sigma_frac: float, device: torch.device) -> torch.Tensor:
    g = torch.exp(
        -0.5 * ((torch.arange(crop_size, device=device, dtype=torch.float32) - (crop_size - 1) / 2.0) / (crop_size * sigma_frac)) ** 2
    )
    return (g[:, None, None] * g[None, :, None] * g[None, None, :]).clamp_min(1e-3)


def _make_eval_blend_window_3d(
    crop_size: int,
    stride: int,
    sigma_frac: float,
    device: torch.device,
    *,
    blend_mode: str = "core_cosine",
    core_margin: int | None = None,
) -> torch.Tensor:
    """Build 3D crop blending window matching production `SinglePassVolumeRunner` (`core_cosine` default)."""
    if blend_mode == "gaussian":
        return _make_gaussian_window_3d(crop_size, sigma_frac, device)
    if blend_mode not in ("core_cosine", "core_gaussian"):
        raise ValueError(
            f"Unsupported blend_mode={blend_mode!r}; expected 'core_cosine', 'gaussian', or 'core_gaussian'"
        )
    from vesuvius3d.pipeline.single_pass_volume import (
        make_core_cosine_blend_window,
        make_core_gaussian_blend_window,
    )

    margin = (
        (32 if crop_size >= 256 else max(0, int(round(32 * crop_size / 256.0))))
        if core_margin is None
        else int(core_margin)
    )
    if crop_size - 2 * margin > stride:
        if blend_mode == "core_gaussian":
            win_np = make_core_gaussian_blend_window(
                crop=crop_size,
                margin=margin,
                step=stride,
                sigma=float(crop_size) * float(sigma_frac),
            )
        else:
            win_np = make_core_cosine_blend_window(crop=crop_size, margin=margin, step=stride)
        return torch.from_numpy(win_np).to(device=device, dtype=torch.float32)
    return _make_gaussian_window_3d(crop_size, sigma_frac, device)


def _crops_covering_points(pts_zyx: np.ndarray, stride: int = 128, crop_size: int = 256) -> list[tuple[int, int, int]]:
    """Fixed volume-aligned lattice (multiple of stride) covering all 3D points (matches PR #2877 / yupengtang).

    For any `0 < stride < crop_size`, a point at coordinate `p` lies inside crop `[k*stride, k*stride + crop_size)`
    iff `k` is in `[ceil((p + 1 - crop_size) / stride), floor(p / stride)]`, clamped to `k >= 0`.
    """
    stride_i = int(stride)
    crop_i = int(crop_size)
    if stride_i <= 0 or crop_i <= 0:
        raise ValueError(f"Invalid stride={stride}, crop_size={crop_size}")
    if len(pts_zyx) == 0:
        return []
    k_lo = np.maximum(0, np.floor((pts_zyx - float(crop_i)) / float(stride_i)).astype(int) + 1)
    k_hi = np.maximum(0, np.floor(pts_zyx / float(stride_i)).astype(int))
    pairs = np.unique(np.concatenate([k_lo, k_hi], axis=1), axis=0)
    starts: set[tuple[int, int, int]] = set()
    for row in pairs:
        lz, ly, lx, hz, hy, hx = (int(v) for v in row)
        for kz in range(lz, hz + 1):
            for ky in range(ly, hy + 1):
                for kx in range(lx, hx + 1):
                    starts.add((kz * stride_i, ky * stride_i, kx * stride_i))
    return sorted(starts)


def _sample_ct_for_window(vol, shape: tuple[int, int, int], win: dict, offsets: tuple[int, ...]) -> np.ndarray:
    """Sample raw CT at all normal offsets for a visual window (used for panels 1 & 5)."""
    P = win["points_zyx"]
    N = win["normals_zyx"]
    ok = win["valid_mask"]
    H, W = ok.shape
    out = np.zeros((len(offsets), H, W), dtype=np.float32)
    if not ok.any():
        return out

    offs = np.array(offsets, dtype=np.float32)
    pts_ok = P[ok]
    nrm_ok = N[ok]
    # Sample blockwise in 128x128 spatial tiles so we only read CT near the sheet
    sh_arr = np.array(shape, dtype=int)
    for r0 in range(0, H, 128):
        for c0 in range(0, W, 128):
            m = ok[r0 : r0 + 128, c0 : c0 + 128]
            if not m.any():
                continue
            p_sub = P[r0 : r0 + 128, c0 : c0 + 128][m]
            n_sub = N[r0 : r0 + 128, c0 : c0 + 128][m]
            q = p_sub[None] + offs[:, None, None] * n_sub[None]  # (K, M, 3)
            lo = np.maximum(np.floor(q.min(axis=(0, 1))).astype(int) - 1, 0)
            hi = np.minimum(np.ceil(q.max(axis=(0, 1))).astype(int) + 2, sh_arr)
            if (hi <= lo).any():
                continue
            ct = np.asarray(vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], dtype=np.float32)
            # Trilinear via torch grid_sample on CPU (fast and exact)
            ct_t = torch.from_numpy(ct)[None, None]
            sz = torch.tensor(hi - lo, dtype=torch.float32)
            rel = torch.from_numpy((q - lo.astype(np.float32)).astype(np.float32))
            grid = ((rel + 0.5) / (sz / 2.0) - 1.0).flip(-1)[None, None]
            sampled = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0].numpy()
            for ki in range(len(offsets)):
                patch = np.zeros(m.shape, dtype=np.float32)
                patch[m] = sampled[ki]
                out[ki, r0 : r0 + 128, c0 : c0 + 128] = patch
    return out


def evaluate_predictors(
    segments: list[EvalSegment],
    predictors: list[CropPredictor],
    *,
    crop_size: int = 256,
    stride: int = 128,
    sigma_frac: float = 0.1875,
    blend_mode: str = "core_cosine",
    core_margin: int | None = None,
    min_nonzero_frac: float = 0.05,
    io_workers: int = 16,
    device: str = "cuda",
    offsets: tuple[int, ...] = OFFSETS,
    collect_vis: bool = True,
    max_crops_per_volume: int | None = None,
    allowed_starts: set[tuple[int, int, int]] | None = None,
    local_crop_dir: str | Path | None = None,
    offline_only: bool = False,
    strict_coverage: bool = False,
) -> tuple[dict, dict[str, list[SegmentEvalOutput]]]:
    """Evaluate one or more CropPredictors on a list of EvalSegments sharing the same scroll/volume.

    Streams all required 256^3 crops ONCE into RAM, then runs each predictor over the exact same
    crops so comparisons are 100% controlled and avoid redundant S3 reads.
    If local_crop_dir is provided and contains pre-staged crops (crop_{z}_{y}_{x}.npz) and
    vis_ct_{seg_name}_{win_id}.npz, runs 100% offline with zero S3 access (ideal for LPAI pool!).
    """
    if not segments:
        raise ValueError("segments must be non-empty")

    vol_url = segments[0].volume_url
    scroll = segments[0].scroll
    voxel_um = segments[0].voxel_um
    for seg in segments:
        assert seg.volume_url == vol_url, f"All segments in one call must share volume_url ({seg.volume_url} != {vol_url})"

    dev = torch.device(device)
    crop_cache_path = Path(local_crop_dir) if local_crop_dir is not None else None

    # Determine covering crops on fixed 128-voxel lattice (including vis_windows if requested!)
    seg_crop_lists: list[list[tuple[int, int, int]]] = []
    for seg in segments:
        pts_all = [seg.points_zyx]
        if collect_vis:
            for w in seg.vis_windows:
                m = w["valid_mask"]
                if m.any():
                    pts_all.append(w["points_zyx"][m])
        pts_cat = np.concatenate(pts_all, axis=0)
        sts = _crops_covering_points(pts_cat, stride=stride, crop_size=crop_size)
        # Hard Reserved-Z Firewall check on EVERY single crop!
        for st in sts:
            assert_non_reserved(scroll, st[0], st[0] + crop_size, margin_z=0.0)
        seg_crop_lists.append(sts)

    all_starts = sorted(set(sum(seg_crop_lists, [])))
    if allowed_starts is not None:
        all_starts = [s for s in all_starts if s in allowed_starts]
        seg_crop_lists = [[s for s in sts if s in allowed_starts] for sts in seg_crop_lists]
    if max_crops_per_volume is not None and len(all_starts) > max_crops_per_volume:
        all_starts = all_starts[:max_crops_per_volume]
        allowed = set(all_starts)
        seg_crop_lists = [[s for s in sts if s in allowed] for sts in seg_crop_lists]

    # Check if all crops are already present in local_crop_dir (either crop_{z}_{y}_{x}.npz OR
    # deduplicated stride^3 blocks under blocks/b_{z}_{y}_{x}.npz — 6-8x less PFS storage & network I/O!)
    def _crop_file(st: tuple[int, int, int]) -> Path | None:
        if crop_cache_path is None:
            return None
        return crop_cache_path / f"crop_{st[0]}_{st[1]}_{st[2]}.npz"

    n_sub = crop_size // stride if (crop_size % stride == 0) else 0
    blocks_dir = (crop_cache_path / "blocks") if crop_cache_path is not None else None

    def _block_file(b: tuple[int, int, int]) -> Path | None:
        if blocks_dir is None:
            return None
        return blocks_dir / f"b_{b[0]}_{b[1]}_{b[2]}.npz"

    def _crop_subblocks(st: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        if n_sub <= 0:
            return []
        return [
            (st[0] + dz * stride, st[1] + dy * stride, st[2] + dx * stride)
            for dz in range(n_sub)
            for dy in range(n_sub)
            for dx in range(n_sub)
        ]

    def _has_local_crop(st: tuple[int, int, int]) -> bool:
        cf = _crop_file(st)
        if cf is not None and cf.exists():
            return True
        if blocks_dir is not None and blocks_dir.is_dir() and n_sub > 0:
            return all(_block_file(b).exists() for b in _crop_subblocks(st))
        return False

    if offline_only:
        if crop_cache_path is None:
            raise ValueError("offline_only=True requires local_crop_dir")
        present = [st for st in all_starts if _has_local_crop(st)]
        if not present:
            raise FileNotFoundError(
                f"offline_only=True found 0 of {len(all_starts)} required crops/blocks under {crop_cache_path}"
            )
        if len(present) < len(all_starts):
            print(
                f"[eval] {scroll} offline_only: found {len(present)}/{len(all_starts)} staged crops under {crop_cache_path}",
                flush=True,
            )
            allowed = set(present)
            all_starts = present
            seg_crop_lists = [[s for s in sts if s in allowed] for sts in seg_crop_lists]
        all_local = True
    else:
        all_local = crop_cache_path is not None and all(_has_local_crop(st) for st in all_starts)
    vol = None
    sh = None
    if not all_local:
        import zarr
        try:
            import vc_delta3d  # noqa: F401
        except ImportError:
            pass
        vol = zarr.open_array(vol_url, mode="r", storage_options={"anon": True})
        sh = tuple(int(x) for x in vol.shape)

    # Pre-load any needed deduplicated stride^3 blocks ONCE (avoids 8x redundant npz decompression!)
    block_cache: dict[tuple[int, int, int], np.ndarray] = {}
    if blocks_dir is not None and blocks_dir.is_dir() and n_sub > 0:
        needed_blocks: set[tuple[int, int, int]] = set()
        for st in all_starts:
            cf = _crop_file(st)
            if cf is not None and cf.exists():
                continue
            subs = _crop_subblocks(st)
            if all(_block_file(b).exists() for b in subs):
                needed_blocks.update(subs)
        if needed_blocks:
            def _load_blk(b: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
                d = np.load(_block_file(b))
                key = "block" if "block" in d else d.files[0]
                return b, d[key].astype(np.uint8)
            with ThreadPoolExecutor(max_workers=io_workers) as ex:
                for b, arr in ex.map(_load_blk, sorted(needed_blocks)):
                    block_cache[b] = arr

    # Parallel crop fetch (from local PFS cache/blocks if staged, else direct S3 OME-Zarr!)
    def _read_crop(st: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        cf = _crop_file(st)
        if cf is not None and cf.exists():
            return st, np.load(cf)["crop"].astype(np.uint8)
        if block_cache and n_sub > 0:
            subs = _crop_subblocks(st)
            if all(b in block_cache for b in subs):
                c = np.zeros((crop_size, crop_size, crop_size), dtype=np.uint8)
                idx_b = 0
                for dz in range(n_sub):
                    for dy in range(n_sub):
                        for dx in range(n_sub):
                            c[
                                dz * stride : (dz + 1) * stride,
                                dy * stride : (dy + 1) * stride,
                                dx * stride : (dx + 1) * stride,
                            ] = block_cache[subs[idx_b]]
                            idx_b += 1
                return st, c
        assert vol is not None and sh is not None
        sl = [slice(max(st[i], 0), min(st[i] + crop_size, sh[i])) for i in range(3)]
        c = np.zeros((crop_size, crop_size, crop_size), dtype=np.uint8)
        if all(s.stop > s.start for s in sl):
            dst = tuple(slice(s.start - st[i], s.stop - st[i]) for i, s in enumerate(sl))
            for wait in (0.5, 2.0, 5.0, 0.0):
                try:
                    c[dst] = np.asarray(vol[tuple(sl)], dtype=np.uint8)
                    break
                except Exception:
                    if not wait:
                        raise
                    time.sleep(wait)
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cf, crop=c)
        return st, c

    t_io0 = time.perf_counter()
    crops: dict[tuple[int, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        for st, c in ex.map(_read_crop, all_starts):
            crops[st] = c
    t_io = time.perf_counter() - t_io0
    src_mode = "local-cache" if all_local else "s3-stream"
    print(
        f"[eval] {scroll} ({vol_url.split('/')[-2]}, {src_mode}): loaded {len(crops)} crops ({crop_size}^3) "
        f"in {t_io:.1f}s ({len(crops) * (crop_size**3) / (1024**2) / max(t_io, 1e-6):.1f} MB/s raw)",
        flush=True,
    )

    # Pre-sample raw CT for visual windows once (either from cached npz, crops in RAM, or S3 vol!)
    def _sample_ct_from_crops(win: dict) -> np.ndarray:
        P = win["points_zyx"]
        N = win["normals_zyx"]
        ok = win["valid_mask"]
        H, W = ok.shape
        out = np.zeros((len(offsets), H, W), dtype=np.float32)
        if not ok.any():
            return out
        offs_a = np.array(offsets, dtype=np.float32)
        pts_ok = torch.as_tensor(P[ok], dtype=torch.float32)
        nrm_ok = torch.as_tensor(N[ok], dtype=torch.float32)
        off_cpu = torch.as_tensor(offs_a, dtype=torch.float32)
        acc = torch.zeros((len(offsets), len(pts_ok)), dtype=torch.float32)
        cnt = torch.zeros_like(acc)
        for st, c_arr in crops.items():
            s0_c = torch.tensor(st, dtype=torch.float32)
            idx = ((pts_ok >= s0_c - 14.0) & (pts_ok <= s0_c + crop_size + 13.0)).all(dim=1).nonzero(as_tuple=False)[:, 0]
            if idx.numel() == 0:
                continue
            rel = pts_ok[idx][None] + off_cpu[:, None, None] * nrm_ok[idx][None] - s0_c
            ins = ((rel >= 0.0) & (rel <= crop_size - 1.0)).all(dim=-1)
            if not ins.any():
                continue
            q = ((rel + 0.5) / (crop_size / 2.0) - 1.0).flip(-1)[None, None]
            ct_t = torch.from_numpy(c_arr.astype(np.float32))[None, None]
            sm = F.grid_sample(ct_t, q, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
            acc[:, idx] += sm * ins.float()
            cnt[:, idx] += ins.float()
        vals = (acc / cnt.clamp_min(1.0)).numpy()
        for ki in range(len(offsets)):
            patch = np.zeros((H, W), dtype=np.float32)
            patch[ok] = vals[ki]
            out[ki] = patch
        return out

    vis_ct_by_seg: list[list[np.ndarray]] = []
    if collect_vis:
        for seg in segments:
            seg_vis = []
            for w in seg.vis_windows:
                if vol is not None and sh is not None:
                    seg_vis.append(_sample_ct_for_window(vol, sh, w, offsets))
                else:
                    seg_vis.append(_sample_ct_from_crops(w))
            vis_ct_by_seg.append(seg_vis)
    else:
        vis_ct_by_seg = [[] for _ in segments]

    # Precompute blending window & offset tensor on device (`core_cosine` matches production SinglePass bit-for-bit!)
    win3d = _make_eval_blend_window_3d(
        crop_size, stride, sigma_frac, dev, blend_mode=blend_mode, core_margin=core_margin
    )
    one3d = torch.ones((crop_size, crop_size, crop_size), dtype=torch.float32, device=dev)
    off_t = torch.tensor(offsets, dtype=torch.float32, device=dev)
    n_off = len(offsets)
    max_off = float(max(abs(o) for o in offsets))

    # Build per-segment GPU point tensors once
    seg_tensors = []
    for seg in segments:
        T_pts = torch.as_tensor(seg.points_zyx, dtype=torch.float32, device=dev)
        N_pts = torch.as_tensor(seg.normals_zyx, dtype=torch.float32, device=dev)
        vis_gpu = []
        if collect_vis:
            for w in seg.vis_windows:
                m = w["valid_mask"]
                vis_gpu.append((
                    m,
                    torch.as_tensor(w["points_zyx"][m], dtype=torch.float32, device=dev),
                    torch.as_tensor(w["normals_zyx"][m], dtype=torch.float32, device=dev),
                ))
        seg_tensors.append((T_pts, N_pts, vis_gpu))

    results: dict = {
        "scroll": scroll,
        "volume_url": vol_url,
        "voxel_um": voxel_um,
        "crop_size": crop_size,
        "stride": stride,
        "blend_mode": blend_mode,
        "sigma_frac": sigma_frac,
        "offsets": list(offsets),
        "n_crops_total": len(crops),
        "io_seconds": round(t_io, 2),
        "models": {},
    }
    eval_outputs: dict[str, list[SegmentEvalOutput]] = {}

    # Also score any pre-loaded 2D oracles for reference
    oracle_tags = sorted({tag for seg in segments for tag in seg.oracle_2d_scores.keys()})
    if oracle_tags:
        results["oracles_2d"] = {}
        for tag in oracle_tags:
            if all(tag in seg.oracle_2d_scores for seg in segments):
                o_preds = [
                    np.repeat(seg.oracle_2d_scores[tag][None, :], n_off, axis=0) for seg in segments
                ]
                m_o = aggregate_scroll_metrics(
                    [seg.name for seg in segments], o_preds, [seg.labels for seg in segments], voxel_um, offsets
                )
                results["oracles_2d"][tag] = {
                    "mean_of_segments": {
                        k: m_o["mean_of_segments"].get(k)
                        for k in ("auc_surface", "ap_surface", "fpr80_surface", "points")
                    },
                    "pooled": {
                        k: m_o["pooled"].get(k)
                        for k in ("auc_surface", "ap_surface", "fpr80_surface", "points")
                    },
                    "per_segment_auc": {k: v.get("auc_surface") for k, v in m_o["segments"].items()},
                }

    # Evaluate each predictor sequentially (sharing cached crops; supports single- or multi-head dict outputs!)
    for pred_obj in predictors:
        head_names: list[str] = list(getattr(pred_obj, "output_names", [pred_obj.name]))
        raw_cm = (
            int(core_margin)
            if core_margin is not None
            else int(
                getattr(pred_obj, "core_margin", 0)
                or getattr(getattr(pred_obj, "predictor", None), "core_margin", 0)
                or 0
            )
        )
        pred_cm = raw_cm if (raw_cm > 0 and 2 * raw_cm < crop_size) else 0
        pred_obj.reset_stats()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        # Per-head, per-segment GPU accumulators (track pure blend-window `cov_w` alongside `ws` for exact in-crop coverage!)
        head_seg_accs: dict[str, list] = {}
        for hname in head_names:
            seg_accs = []
            for idx_s, (T_pts, N_pts, vis_gpu) in enumerate(seg_tensors):
                acc = torch.zeros((n_off, len(T_pts)), dtype=torch.float32, device=dev)
                ws = torch.zeros_like(acc)
                cov_w = torch.zeros_like(acc)
                vis_accs = [
                    (
                        torch.zeros((n_off, len(vp)), dtype=torch.float32, device=dev),
                        torch.zeros((n_off, len(vp)), dtype=torch.float32, device=dev),
                    )
                    for _, vp, _ in vis_gpu
                ]
                seg_accs.append((acc, ws, cov_w, vis_accs))
            head_seg_accs[hname] = seg_accs

        # Map crop start -> list of segment indices using that crop
        crop_to_segs: dict[tuple[int, int, int], list[int]] = {}
        for idx_s, sts in enumerate(seg_crop_lists):
            for st in sts:
                crop_to_segs.setdefault(st, []).append(idx_s)

        cp = segments[0].umbilicus_cp
        total_gpu_sec = 0.0
        n_run = 0
        t_wall0 = time.perf_counter()

        with torch.inference_mode():
            for st in all_starts:
                c = crops[st]
                if (c > 0).mean() < min_nonzero_frac:
                    continue
                zc = st[0] + crop_size / 2.0
                d = np.array([
                    0.0,
                    st[1] + crop_size / 2.0 - float(np.interp(zc, cp[:, 0], cp[:, 2])),
                    st[2] + crop_size / 2.0 - float(np.interp(zc, cp[:, 0], cp[:, 1])),
                ], dtype=np.float32)
                d_norm = float(np.linalg.norm(d))
                outward = d / max(d_norm, 1e-6)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                raw_out = pred_obj.predict_crop(c, outward)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                total_gpu_sec += time.perf_counter() - t0
                n_run += 1

                out_dict = raw_out if isinstance(raw_out, dict) else {head_names[0]: raw_out}
                s0 = torch.tensor(st, dtype=torch.float32, device=dev)

                for hname, (pred3d, valid3d) in out_dict.items():
                    if not isinstance(pred3d, torch.Tensor):
                        pred3d = torch.as_tensor(pred3d, dtype=torch.float32, device=dev)
                    else:
                        pred3d = pred3d.to(dev, dtype=torch.float32)
                    if valid3d is None:
                        val3d = one3d
                    elif not isinstance(valid3d, torch.Tensor):
                        val3d = torch.as_tensor(valid3d, dtype=torch.float32, device=dev)
                    else:
                        val3d = valid3d.to(dev, dtype=torch.float32)

                    vol_stack = torch.stack([pred3d, win3d, val3d], dim=0)[None]  # (1, 3, D, H, W)

                    def _accum(
                        T_p: torch.Tensor,
                        N_p: torch.Tensor,
                        acc_t: torch.Tensor,
                        ws_t: torch.Tensor,
                        cov_t: torch.Tensor | None = None,
                    ) -> None:
                        idx = ((T_p >= s0 - max_off - 1.0) & (T_p <= s0 + crop_size + max_off)).all(dim=1).nonzero(as_tuple=False)[:, 0]
                        if idx.numel() == 0:
                            return
                        for chunk in idx.split(200_000):
                            rel = T_p[chunk][None] + off_t[:, None, None] * N_p[chunk][None] - s0
                            ins = ((rel >= 0.0) & (rel <= crop_size - 1.0)).all(dim=-1)
                            q = ((rel + 0.5) / (crop_size / 2.0) - 1.0).flip(-1)[None, None]
                            sm = F.grid_sample(vol_stack, q, mode="bilinear", align_corners=False)[0, :, 0]
                            w = sm[1] * ins
                            acc_t[:, chunk] += sm[0] * w
                            ws_t[:, chunk] += sm[2] * w
                            if cov_t is not None:
                                if pred_cm > 0:
                                    ins_cov = (
                                        (rel >= float(pred_cm)) & (rel <= float(crop_size - 1 - pred_cm))
                                    ).all(dim=-1)
                                    cov_t[:, chunk] += sm[1] * ins_cov
                                else:
                                    cov_t[:, chunk] += w

                    seg_accs_h = head_seg_accs[hname]
                    for idx_s in crop_to_segs[st]:
                        T_pts, N_pts, vis_gpu = seg_tensors[idx_s]
                        acc_t, ws_t, cov_t, vis_accs = seg_accs_h[idx_s]
                        _accum(T_pts, N_pts, acc_t, ws_t, cov_t)
                        for (_, vp, vn), (vacc, vws) in zip(vis_gpu, vis_accs):
                            _accum(vp, vn, vacc, vws)

                if n_run % 50 == 0 or n_run == len(all_starts):
                    print(
                        f"  [{pred_obj.name}] {n_run}/{len(all_starts)} crops "
                        f"({total_gpu_sec / max(n_run, 1):.3f} s/crop, elapsed {time.perf_counter() - t_wall0:.1f}s)",
                        flush=True,
                    )

        # Finalize predictions & metrics for every head produced by this predictor
        peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0
        for hname in head_names:
            seg_accs_h = head_seg_accs[hname]
            preds_list: list[np.ndarray] = []
            seg_outs: list[SegmentEvalOutput] = []
            seg_in_crop_stats: dict[str, dict[str, int | float]] = {}
            for idx_s, seg in enumerate(segments):
                acc_t, ws_t, cov_t, vis_accs = seg_accs_h[idx_s]
                f = acc_t / ws_t.clamp_min(1e-9)
                f[ws_t <= 1e-6] = float("nan")
                f_np = f.cpu().numpy()
                preds_list.append(f_np)

                # Exact in-crop coverage: fraction of points strictly inside evaluated crops' nonzero blend support
                # that received finite predictions across all offsets (separates subsetting from NaN-dropping bugs!)
                in_crop_m = (cov_t > 1e-6).all(dim=0)
                pred_ok_m = (ws_t > 1e-6).all(dim=0)
                n_tot_seg = int(len(seg.labels))
                n_in_crops = int(in_crop_m.sum().item())
                n_valid_in_crops = int((in_crop_m & pred_ok_m).sum().item())
                in_crop_cov = (n_valid_in_crops / n_in_crops) if n_in_crops > 0 else 1.0
                subset_frac = (n_in_crops / n_tot_seg) if n_tot_seg > 0 else 0.0
                seg_in_crop_stats[seg.name] = {
                    "n_in_crops": n_in_crops,
                    "n_valid_in_crops": n_valid_in_crops,
                    "in_crop_coverage": round(float(in_crop_cov), 5),
                    "winding_subset_frac": round(float(subset_frac), 5),
                }

                vis_preds_np = []
                if collect_vis:
                    for w_idx, (w, (vacc, vws)) in enumerate(zip(seg.vis_windows, vis_accs)):
                        vf = vacc / vws.clamp_min(1e-9)
                        vf[vws <= 1e-6] = float("nan")
                        m = w["valid_mask"]
                        grid_out = np.full((n_off, *m.shape), np.nan, dtype=np.float32)
                        grid_out[:, m] = vf.cpu().numpy()
                        vis_preds_np.append(grid_out)

                seg_outs.append(
                    SegmentEvalOutput(
                        segment=seg,
                        preds_offsets=f_np,
                        vis_preds_offsets=vis_preds_np,
                        vis_ct_offsets=vis_ct_by_seg[idx_s],
                    )
                )

            metrics = aggregate_scroll_metrics(
                [seg.name for seg in segments],
                preds_list,
                [seg.labels for seg in segments],
                voxel_um=voxel_um,
                offsets=offsets,
            )
            in_crop_cov_vals: list[float] = []
            subset_frac_vals: list[float] = []
            for s_name, s_m in metrics.get("segments", {}).items():
                if isinstance(s_m, dict) and s_name in seg_in_crop_stats:
                    st_ic = seg_in_crop_stats[s_name]
                    s_m.update(st_ic)
                    if st_ic["n_in_crops"] > 0:
                        in_crop_cov_vals.append(float(st_ic["in_crop_coverage"]))
                        subset_frac_vals.append(float(st_ic["winding_subset_frac"]))

            cov_vals = [
                float(s_m.get("coverage", 1.0))
                for s_m in metrics.get("segments", {}).values()
                if isinstance(s_m, dict) and s_m.get("valid", False)
            ]
            min_cov = min(cov_vals) if cov_vals else 1.0
            min_in_crop_cov = min(in_crop_cov_vals) if in_crop_cov_vals else 1.0
            min_subset_frac = min(subset_frac_vals) if subset_frac_vals else 1.0
            metrics["min_segment_coverage"] = round(min_cov, 5)
            metrics["min_in_crop_coverage"] = round(min_in_crop_cov, 5)
            metrics["min_winding_subset_frac"] = round(min_subset_frac, 5)
            if min_in_crop_cov < 0.95:
                msg = (
                    f"[WARNING] {scroll} | {hname}: LOW COVERAGE min_in_crop_coverage={min_in_crop_cov:.4f} < 0.95 "
                    f"(winding_subset_frac={min_subset_frac:.4f}, full_winding_cov={min_cov:.4f})! "
                    f"(Likely sparse valid_3d dropping clean off-sheet gaps as NaN!)"
                )
                print(msg, flush=True)
                if strict_coverage:
                    raise RuntimeError(msg)
            metrics["throughput"] = {
                "crops_evaluated": n_run,
                "gpu_seconds": round(total_gpu_sec, 2),
                "s_per_crop": round(total_gpu_sec / max(n_run, 1), 3),
                "wall_seconds": round(time.perf_counter() - t_wall0, 2),
                "peak_vram_mb": peak_vram_mb,
            }
            results["models"][hname] = metrics
            eval_outputs[hname] = seg_outs

            ms = metrics["mean_of_segments"]
            pl = metrics["pooled"]
            sh_m = ms.get("shifted_mesh", {}).get("point_auc", {})
            sh_str = (
                f" | shift(-4/-2/0/+2/+4)={sh_m.get('-4', float('nan')):.3f}/"
                f"{sh_m.get('-2', float('nan')):.3f}/{sh_m.get('0', float('nan')):.3f}/"
                f"{sh_m.get('+2', float('nan')):.3f}/{sh_m.get('+4', float('nan')):.3f}"
                if sh_m
                else ""
            )
            def _fmt(val: Any, fmt: str = ".4f") -> str:
                return format(val, fmt) if val is not None else "n/a"

            print(
                f"[RESULT] {scroll} | {hname:32s} | "
                f"mean_seg AUC(surf/slab/max)={_fmt(ms.get('auc_surface'))}/{_fmt(ms.get('auc_slab'))}/{_fmt(ms.get('auc_band_max'))} | "
                f"pooled AUC(surf/slab)={_fmt(pl.get('auc_surface'))}/{_fmt(pl.get('auc_slab'))} AP={_fmt(pl.get('ap_slab'))} "
                f"FPR@80={_fmt(pl.get('fpr80_slab'))} loc={_fmt(pl.get('loc'), '.2f')} FWHM={pl.get('fwhm', {}).get('fwhm_um')}um"
                f"{sh_str} ({metrics['throughput']['s_per_crop']:.3f} s/crop)",
                flush=True,
            )

        pred_obj.close()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return results, eval_outputs
