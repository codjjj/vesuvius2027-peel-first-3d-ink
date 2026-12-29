"""Comprehensive 3D ink evaluation metrics: AUC, AP, FPR@80%recall, loc ratio, depth FWHM."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def exact_average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Average Precision identical to sklearn.metrics.average_precision_score."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idx = np.append(distinct, len(s_sorted) - 1)
    tps = np.cumsum(y_sorted, dtype=np.float64)[thr_idx]
    prec = tps / (thr_idx + 1.0)
    rec = tps / float(n_pos)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))

# 19 normal offsets covering PR #2877 (-4..+4), shifted-mesh thin slabs around d=0,±2,±4 (needs ±5,±6!),
# and full depth-localization / cross-sheet bleed profile (-12..+12).
OFFSETS: tuple[int, ...] = (
    -12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12
)
IDX_ZERO = OFFSETS.index(0)
IDX_SLAB_2 = [i for i, o in enumerate(OFFSETS) if -2 <= o <= 2]
IDX_BAND_4 = [i for i, o in enumerate(OFFSETS) if -4 <= o <= 4]
IDX_NEAR_2 = [i for i, o in enumerate(OFFSETS) if abs(o) <= 2]
IDX_FAR_8 = [i for i, o in enumerate(OFFSETS) if abs(o) >= 8]
SHIFTED_MESH_DS: tuple[int, ...] = (-4, -2, 0, 2, 4)


def tie_aware_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney / ROC AUC matching ScrollPrize/villa PR #2877."""
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]).astype(np.float64))
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fpr_at_recall(scores: np.ndarray, labels: np.ndarray, target_recall: float = 0.80) -> float:
    """Share of blank papyrus (labels==False) called ink at the threshold achieving target_recall."""
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = float(np.quantile(pos, 1.0 - target_recall))
    return float((neg >= thr).mean())


def compute_depth_fwhm(
    offsets: np.ndarray,
    contrast_profile: np.ndarray,
    voxel_um: float,
) -> dict:
    """Compute depth FWHM (in voxels and um) from the contrast profile (ink - bg) vs normal offset.

    Finds the half-maximum crossing points on both sides of the peak via linear interpolation.
    If the profile does not fall below 50% of peak within the sampled range [-12, +12],
    linearly extrapolates from the boundary slope and sets censored=True while also
    reporting the lower bound.
    """
    offs = np.asarray(offsets, dtype=np.float64)
    vals = np.asarray(contrast_profile, dtype=np.float64)
    peak_i = int(np.argmax(vals))
    peak_val = float(vals[peak_i])
    peak_off = float(offs[peak_i])
    if peak_val <= 1e-6:
        return {
            "peak_offset_vx": peak_off,
            "peak_contrast": round(peak_val, 4),
            "left_half_vx": float("nan"),
            "right_half_vx": float("nan"),
            "fwhm_vx": float("nan"),
            "fwhm_um": float("nan"),
            "censored": True,
        }
    half = 0.5 * peak_val

    # Search left of peak
    left_x = None
    for i in range(peak_i, 0, -1):
        if vals[i] >= half >= vals[i - 1]:
            denom = vals[i] - vals[i - 1]
            t = (vals[i] - half) / denom if abs(denom) > 1e-12 else 0.5
            left_x = offs[i] - t * (offs[i] - offs[i - 1])
            break
    censored_left = left_x is None
    if censored_left:
        left_x = float(offs[0])

    # Search right of peak
    right_x = None
    for i in range(peak_i, len(vals) - 1):
        if vals[i] >= half >= vals[i + 1]:
            denom = vals[i] - vals[i + 1]
            t = (vals[i] - half) / denom if abs(denom) > 1e-12 else 0.5
            right_x = offs[i] + t * (offs[i + 1] - offs[i])
            break
    censored_right = right_x is None
    if censored_right:
        right_x = float(offs[-1])

    fwhm_vx = float(right_x - left_x)
    return {
        "peak_offset_vx": round(peak_off, 2),
        "peak_contrast": round(peak_val, 4),
        "left_half_vx": round(float(left_x), 2),
        "right_half_vx": round(float(right_x), 2),
        "fwhm_vx": round(fwhm_vx, 2),
        "fwhm_um": round(fwhm_vx * voxel_um, 1),
        "censored": bool(censored_left or censored_right),
    }


def compute_segment_metrics(
    preds_offsets: np.ndarray,
    labels: np.ndarray,
    voxel_um: float,
    offsets: tuple[int, ...] = OFFSETS,
) -> dict:
    """Compute full metrics for a single segment.

    Args:
        preds_offsets: float array of shape (len(offsets), N) with NaN for uncovered points.
        labels: bool array of shape (N,).
        voxel_um: isotropic voxel pitch in micrometers.
    """
    ok = np.isfinite(preds_offsets).all(axis=0)
    g = preds_offsets[:, ok].astype(np.float64)
    y = np.asarray(labels, dtype=bool)[ok]

    if len(y) == 0 or y.sum() == 0 or (~y).sum() == 0:
        return {"points": int(ok.sum()), "valid": False}

    idx0 = offsets.index(0)
    idx_slab = [i for i, o in enumerate(offsets) if -2 <= o <= 2]
    idx_band4 = [i for i, o in enumerate(offsets) if -4 <= o <= 4]
    idx_near = [i for i, o in enumerate(offsets) if abs(o) <= 2]
    idx_far = [i for i, o in enumerate(offsets) if abs(o) >= 8]

    s_surf = g[idx0]
    s_slab = g[idx_slab].mean(axis=0)
    s_band_max = g[idx_band4].max(axis=0)

    prof_ink = g[:, y].mean(axis=1)
    prof_bg = g[:, ~y].mean(axis=1)
    prof_contrast = prof_ink - prof_bg

    loc_ratio = float(prof_ink[idx_near].mean() / max(float(prof_ink[idx_far].mean()), 1e-6))
    contrast_loc = float(
        prof_contrast[idx_near].mean() / max(float(prof_contrast[idx_far].mean()), 1e-6)
    )
    fwhm = compute_depth_fwhm(np.array(offsets), prof_contrast, voxel_um)
    peak_c = max(float(prof_contrast.max()), 1e-6)
    bleed_far8 = round(float(prof_contrast[idx_far].mean() / peak_c), 4)

    # Shifted-mesh robustness scorecard (d = 0, ±2, ±4 vx):
    # Evaluates BOTH single-point AUC at offset d AND 5-voxel thin-slab mean(d-2..d+2) AUC!
    off_to_idx = {int(o): i for i, o in enumerate(offsets)}
    shifted_point: dict[str, float] = {}
    shifted_slab: dict[str, float] = {}
    for d in SHIFTED_MESH_DS:
        key = f"{d:+d}" if d != 0 else "0"
        if d in off_to_idx:
            sd = g[off_to_idx[d]]
            shifted_point[key] = round(tie_aware_auc(sd[y], sd[~y]), 4)
        slab_idxs = [off_to_idx[d + k] for k in (-2, -1, 0, 1, 2) if (d + k) in off_to_idx]
        if slab_idxs:
            sd_slab = g[slab_idxs].mean(axis=0)
            shifted_slab[key] = round(tie_aware_auc(sd_slab[y], sd_slab[~y]), 4)

    def _mean_pair(dct: dict[str, float], a: str, b: str) -> float:
        vals = [dct[k] for k in (a, b) if k in dct and np.isfinite(dct[k])]
        return round(float(np.mean(vals)), 4) if vals else float("nan")

    auc_pt_pm2 = _mean_pair(shifted_point, "-2", "+2")
    auc_pt_pm4 = _mean_pair(shifted_point, "-4", "+4")
    auc_slab_pm2 = _mean_pair(shifted_slab, "-2", "+2")
    auc_slab_pm4 = _mean_pair(shifted_slab, "-4", "+4")
    auc_pt_0 = shifted_point.get("0", float("nan"))
    auc_slab_0 = shifted_slab.get("0", float("nan"))

    # Human-readability / stroke-completeness diagnostics on the thin +-2 vx slab (fixed [0, 1] scale!)
    ink_slab = s_slab[y]
    bg_slab = s_slab[~y]
    ink_p25 = float(np.percentile(ink_slab, 25.0))
    ink_p50 = float(np.percentile(ink_slab, 50.0))
    ink_p95 = float(np.percentile(ink_slab, 95.0))
    ink_blackout = float((ink_slab < 0.01).mean())
    ink_gt_010 = float((ink_slab >= 0.10).mean())
    ink_gt_020 = float((ink_slab >= 0.20).mean())
    bg_p95 = float(np.percentile(bg_slab, 95.0))
    bg_gt_010 = float((bg_slab >= 0.10).mean())
    bg_gt_020 = float((bg_slab >= 0.20).mean())

    return {
        "valid": True,
        "points": int(len(y)),
        "points_total": int(len(labels)),
        "coverage": round(float(len(y) / max(len(labels), 1)), 4),
        "ink_frac": round(float(y.mean()), 4),
        "auc_surface": round(tie_aware_auc(s_surf[y], s_surf[~y]), 4),
        "auc_slab": round(tie_aware_auc(s_slab[y], s_slab[~y]), 4),
        "auc_band_max": round(tie_aware_auc(s_band_max[y], s_band_max[~y]), 4),
        "ap_surface": round(exact_average_precision(y, s_surf), 4),
        "ap_slab": round(exact_average_precision(y, s_slab), 4),
        "fpr80_surface": round(fpr_at_recall(s_surf, y, 0.80), 4),
        "fpr80_slab": round(fpr_at_recall(s_slab, y, 0.80), 4),
        "ink_p25": round(ink_p25, 4),
        "ink_p50": round(ink_p50, 4),
        "ink_p95": round(ink_p95, 4),
        "ink_p25_over_p95": round(float(ink_p25 / max(ink_p95, 1e-6)), 4),
        "ink_lt_0.01_blackout": round(ink_blackout, 4),
        "ink_gt_0.10": round(ink_gt_010, 4),
        "ink_gt_0.20": round(ink_gt_020, 4),
        "bg_p95": round(bg_p95, 4),
        "bg_gt_0.10": round(bg_gt_010, 4),
        "bg_gt_0.20": round(bg_gt_020, 4),
        "loc": round(loc_ratio, 3),
        "contrast_loc": round(contrast_loc, 3),
        "bleed_far8_rel": bleed_far8,
        "fwhm": fwhm,
        "shifted_mesh": {
            "point_auc": shifted_point,
            "slab_auc": shifted_slab,
            "point_mean_pm2": auc_pt_pm2,
            "point_mean_pm4": auc_pt_pm4,
            "slab_mean_pm2": auc_slab_pm2,
            "slab_mean_pm4": auc_slab_pm4,
            "point_drop_pm2": round(auc_pt_0 - auc_pt_pm2, 4) if np.isfinite(auc_pt_pm2) else float("nan"),
            "point_drop_pm4": round(auc_pt_0 - auc_pt_pm4, 4) if np.isfinite(auc_pt_pm4) else float("nan"),
            "slab_drop_pm2": round(auc_slab_0 - auc_slab_pm2, 4) if np.isfinite(auc_slab_pm2) else float("nan"),
            "slab_drop_pm4": round(auc_slab_0 - auc_slab_pm4, 4) if np.isfinite(auc_slab_pm4) else float("nan"),
        },
        "offsets": list(offsets),
        "per_offset_auc": [round(tie_aware_auc(g[i][y], g[i][~y]), 4) for i in range(len(offsets))],
        "profile_ink": [round(float(v), 4) for v in prof_ink],
        "profile_bg": [round(float(v), 4) for v in prof_bg],
        "profile_contrast": [round(float(v), 4) for v in prof_contrast],
    }


def aggregate_scroll_metrics(
    seg_names: list[str],
    preds_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    voxel_um: float,
    offsets: tuple[int, ...] = OFFSETS,
) -> dict:
    """Compute per-segment, mean-of-segments (PR #2877 style), and pooled metrics."""
    per_seg = {}
    for nm, pr, lb in zip(seg_names, preds_list, labels_list):
        per_seg[nm] = compute_segment_metrics(pr, lb, voxel_um, offsets)

    valid_segs = [m for m in per_seg.values() if m.get("valid")]
    mean_keys = (
        "auc_surface", "auc_slab", "auc_band_max",
        "ap_surface", "ap_slab", "fpr80_surface", "fpr80_slab",
        "ink_p25", "ink_p50", "ink_p95", "ink_lt_0.01_blackout", "ink_gt_0.10", "ink_gt_0.20",
        "bg_p95", "bg_gt_0.10", "bg_gt_0.20",
        "loc", "contrast_loc", "bleed_far8_rel",
    )
    mean_of_segments = {
        k: round(float(np.mean([m[k] for m in valid_segs])), 4) for k in mean_keys
    } if valid_segs else {}
    if valid_segs:
        mean_of_segments["worst_seg_auc_slab"] = round(float(min(m["auc_slab"] for m in valid_segs)), 4)
        mean_of_segments["worst_seg_ap_slab"] = round(float(min(m["ap_slab"] for m in valid_segs)), 4)
        mean_of_segments["worst_seg_blackout"] = round(float(max(m["ink_lt_0.01_blackout"] for m in valid_segs)), 4)
    if valid_segs:
        fwhm_vals = [m["fwhm"]["fwhm_um"] for m in valid_segs if np.isfinite(m["fwhm"]["fwhm_um"])]
        mean_of_segments["fwhm_um"] = round(float(np.mean(fwhm_vals)), 1) if fwhm_vals else float("nan")
        mean_of_segments["points"] = int(sum(m["points"] for m in valid_segs))
        for sk in ("point_mean_pm2", "point_mean_pm4", "slab_mean_pm2", "slab_mean_pm4"):
            vals = [m["shifted_mesh"][sk] for m in valid_segs if np.isfinite(m["shifted_mesh"][sk])]
            mean_of_segments[f"shifted_{sk}"] = round(float(np.mean(vals)), 4) if vals else float("nan")

    # Pooled across all segments
    pooled_preds = np.concatenate(preds_list, axis=1)
    pooled_labels = np.concatenate(labels_list, axis=0)
    pooled = compute_segment_metrics(pooled_preds, pooled_labels, voxel_um, offsets)

    return {
        "mean_of_segments": mean_of_segments,
        "pooled": pooled,
        "segments": per_seg,
    }
