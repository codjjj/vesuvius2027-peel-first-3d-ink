"""Thin-slab recto visual verification & cross-sheet localization visualization harness.

Renders:
1. Five-panel single-model inspection PNG:
   (1) Raw CT recto (offset 0)
   (2) Ground-truth ink label (+ supervision mask)
   (3) 2D oracle on GT mesh
   (4) 3D mesh-free pred @ recto (offset 0) AND @ thin slab (mean -2..+2)
   (5) Cross-sheet normal-offset slice (offset -12..+12 vs lateral axis) showing CT sheets + ink overlay
       to visually inspect single-sheet localization vs cross-sheet bleed!
2. Multi-model side-by-side comparison grid PNG on identical labeled regions.
3. Depth localization profile curves (ink - bg contrast vs normal offset in um, with FWHM annotated).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import IDX_SLAB_2, IDX_ZERO, OFFSETS


def _get_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _stretch(img: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 99.5) -> np.ndarray:
    x = np.nan_to_num(img.astype(np.float32), nan=0.0)
    nz = x[x > 0]
    if nz.size < 64:
        return np.clip(x, 0.0, 1.0)
    lo, hi = np.percentile(nz, [lo_pct, hi_pct])
    if hi <= lo + 1e-6:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _pick_best_cross_sheet_row(ink_mask: np.ndarray, valid_mask: np.ndarray) -> int:
    """Pick the horizontal row in the visual window with richest ink coverage for the cross-sheet slice."""
    counts = (ink_mask & valid_mask).sum(axis=1)
    if counts.max() > 0:
        return int(np.argmax(counts))
    return ink_mask.shape[0] // 2


def render_five_panel(
    out_path: str | Path,
    *,
    title: str,
    ct_offsets: np.ndarray,       # (K, H, W) raw CT along normal offsets
    pred_offsets: np.ndarray,     # (K, H, W) 3D ink prediction along normal offsets
    ink_mask: np.ndarray,         # (H, W) bool
    sup_mask: np.ndarray,         # (H, W) bool
    valid_mask: np.ndarray,       # (H, W) bool
    oracle_2d: np.ndarray | None = None,
    oracle_label: str = "2D Oracle on GT Mesh",
    voxel_um: float = 9.0,
    offsets: tuple[int, ...] = OFFSETS,
    metrics_summary: str = "",
) -> Path:
    """Render the mandatory 5-panel verification figure (+ thin slab + cross-sheet bleed slice)."""
    plt = _get_plt()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    idx0 = offsets.index(0)
    idx_slab = [i for i, o in enumerate(offsets) if -2 <= o <= 2]

    ct_recto = ct_offsets[idx0]
    pred_recto = np.nan_to_num(pred_offsets[idx0], nan=0.0)
    pred_slab = np.nan_to_num(np.nanmean(pred_offsets[idx_slab], axis=0), nan=0.0)

    # GT visualization: white=ink, mid-gray=confirmed no-ink, black=unsupervised
    gt_vis = np.zeros(ink_mask.shape, dtype=np.float32)
    gt_vis[sup_mask] = 0.28
    gt_vis[ink_mask & sup_mask] = 1.0

    row_y = _pick_best_cross_sheet_row(ink_mask, valid_mask)
    ct_xz = ct_offsets[:, row_y, :]                          # (K, W)
    pred_xz = np.nan_to_num(pred_offsets[:, row_y, :], nan=0.0)
    ink_row = (ink_mask & sup_mask)[row_y, :]

    fig = plt.figure(figsize=(18, 9.5), dpi=140)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.5, 0.95], hspace=0.25, wspace=0.08)

    # Top row: 5 surface panels
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(_stretch(ct_recto, 1, 99), cmap="gray")
    ax1.axhline(row_y, color="cyan", lw=0.8, ls="--", alpha=0.8)
    ax1.set_title("(1) Raw CT Recto (off=0)")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(gt_vis, cmap="gray", vmin=0, vmax=1)
    ax2.axhline(row_y, color="cyan", lw=0.8, ls="--", alpha=0.8)
    ax2.set_title("(2) GT Ink Label\n(white=ink, gray=blank)")

    ax3 = fig.add_subplot(gs[0, 2])
    if oracle_2d is not None:
        ax3.imshow(_stretch(oracle_2d), cmap="inferno", vmin=0, vmax=1)
        ax3.set_title(f"(3) {oracle_label}")
    else:
        ax3.text(0.5, 0.5, "No 2D Oracle", ha="center", va="center", color="white")
        ax3.set_facecolor("black")
        ax3.set_title("(3) 2D Oracle (N/A)")

    ax4a = fig.add_subplot(gs[0, 3])
    ax4a.imshow(_stretch(pred_recto), cmap="inferno", vmin=0, vmax=1)
    ax4a.set_title("(4a) 3D Mesh-Free @ Recto (off=0)")

    ax4b = fig.add_subplot(gs[0, 4])
    ax4b.imshow(_stretch(pred_slab), cmap="inferno", vmin=0, vmax=1)
    ax4b.axhline(row_y, color="cyan", lw=0.8, ls="--", alpha=0.8)
    ax4b.set_title("(4b) 3D Mesh-Free @ Slab (-2..+2)")

    for ax in (ax1, ax2, ax3, ax4a, ax4b):
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom row: (5) Cross-sheet normal-offset slice (left: CT + GT tick marks; right: CT + 3D ink heatmap overlay)
    offs_um = [o * voxel_um for o in offsets]
    extent = [0, ct_xz.shape[1], offs_um[-1], offs_um[0]]

    ax5a = fig.add_subplot(gs[1, 0:2])
    ax5a.imshow(_stretch(ct_xz, 1, 99), cmap="gray", aspect="auto", extent=extent)
    ax5a.axhline(0.0, color="lime", lw=0.8, ls="--", alpha=0.8, label="GT surface (0 um)")
    # Mark GT ink x-positions along the zero line
    ink_xs = np.where(ink_row)[0]
    if len(ink_xs) > 0:
        ax5a.scatter(ink_xs, np.zeros_like(ink_xs), c="yellow", s=2, alpha=0.85, label="GT ink")
    ax5a.set_ylabel("Normal offset (um)")
    ax5a.set_xlabel(f"Lateral position x along dashed row y={row_y} (px)")
    ax5a.set_title("(5a) Cross-Sheet CT Slice (Normal Offset vs Lateral)")
    ax5a.legend(loc="upper right", fontsize=8)

    ax5b = fig.add_subplot(gs[1, 2:5])
    ax5b.imshow(_stretch(ct_xz, 1, 99), cmap="gray", aspect="auto", extent=extent)
    pred_xz_norm = np.clip(pred_xz / max(float(np.percentile(pred_xz, 99.5)), 0.25), 0.0, 1.0)
    ax5b.imshow(pred_xz_norm, cmap="inferno", aspect="auto", extent=extent, alpha=0.65 * (pred_xz_norm > 0.15))
    ax5b.axhline(0.0, color="cyan", lw=0.9, ls="--", alpha=0.85)
    ax5b.axhline(-2 * voxel_um, color="white", lw=0.5, ls=":", alpha=0.6)
    ax5b.axhline(+2 * voxel_um, color="white", lw=0.5, ls=":", alpha=0.6)
    ax5b.set_ylabel("Normal offset (um)")
    ax5b.set_xlabel(f"Lateral position x along row y={row_y} (px) — cyan=GT sheet, dotted=±2 vx slab")
    ax5b.set_title("(5b) Cross-Sheet 3D Ink Overlay (Single-Sheet Localization vs Cross-Sheet Bleed)")

    suptitle = title if not metrics_summary else f"{title}\n{metrics_summary}"
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_comparison_grid(
    out_path: str | Path,
    *,
    title: str,
    ct_recto: np.ndarray,
    ink_mask: np.ndarray,
    sup_mask: np.ndarray,
    oracle_2d: np.ndarray | None,
    oracle_name: str,
    model_panels: list[tuple[str, np.ndarray, np.ndarray, str]],
    voxel_um: float = 9.0,
    offsets: tuple[int, ...] = OFFSETS,
) -> Path:
    """Render side-by-side comparison across multiple baseline models on the exact same labeled tile.

    model_panels: list of (model_name, pred_slab_2d, pred_xz_2d, metric_subtitle).
    """
    plt = _get_plt()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_models = len(model_panels)
    ncols = 2 + (1 if oracle_2d is not None else 0) + n_models
    fig, axes = plt.subplots(
        3, ncols, figsize=(3.4 * ncols, 9.6), dpi=140, gridspec_kw={"height_ratios": [1.35, 1.35, 0.85]}
    )

    gt_vis = np.zeros(ink_mask.shape, dtype=np.float32)
    gt_vis[sup_mask] = 0.28
    gt_vis[ink_mask & sup_mask] = 1.0

    col = 0
    axes[0, col].imshow(_stretch(ct_recto, 1, 99), cmap="gray")
    axes[0, col].set_title("Raw CT Recto")
    axes[1, col].axis("off")
    axes[2, col].axis("off")
    col += 1

    axes[0, col].imshow(gt_vis, cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title("GT Ink Label")
    axes[1, col].axis("off")
    axes[2, col].axis("off")
    col += 1

    if oracle_2d is not None:
        axes[0, col].imshow(np.clip(np.nan_to_num(oracle_2d, nan=0.0), 0.0, 1.0), cmap="inferno", vmin=0, vmax=1)
        axes[0, col].set_title(f"2D Oracle [0,1]\n({oracle_name})")
        axes[1, col].imshow(_stretch(oracle_2d), cmap="inferno", vmin=0, vmax=1)
        axes[1, col].set_title(f"2D Oracle (stretch)\n({oracle_name})", fontsize=9)
        axes[2, col].axis("off")
        col += 1

    offs_um = [o * voxel_um for o in offsets]
    for m_name, slab2d, xz2d, subtitle in model_panels:
        raw_slab = np.clip(np.nan_to_num(slab2d, nan=0.0), 0.0, 1.0)
        axes[0, col].imshow(raw_slab, cmap="inferno", vmin=0, vmax=1)
        axes[0, col].set_title(f"{m_name} [FIXED 0-1]\n{subtitle}", fontsize=8.5)
        axes[1, col].imshow(_stretch(slab2d), cmap="inferno", vmin=0, vmax=1)
        axes[1, col].set_title(f"{m_name} (p99.5 stretch)", fontsize=8.5)
        extent = [0, xz2d.shape[1], offs_um[-1], offs_um[0]]
        axes[2, col].imshow(_stretch(xz2d, 5, 99.5), cmap="inferno", aspect="auto", extent=extent)
        axes[2, col].axhline(0.0, color="cyan", lw=0.8, ls="--")
        axes[2, col].set_xlabel("x (px)", fontsize=8)
        if col == ncols - n_models:
            axes[2, col].set_ylabel("Normal off (um)", fontsize=8)
        else:
            axes[2, col].set_yticks([])
        col += 1

    for row_i in (0, 1):
        for ax in axes[row_i]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_depth_profiles(
    out_path: str | Path,
    *,
    title: str,
    model_metrics: dict[str, dict],
    voxel_um: float,
) -> Path:
    """Plot contrast (ink - bg) and normalized depth profiles vs normal offset in um for all models."""
    plt = _get_plt()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)
    for tag, m in model_metrics.items():
        pl = m.get("pooled", {})
        if not pl.get("valid"):
            continue
        offs = np.array(pl["offsets"], dtype=np.float64) * voxel_um
        c = np.array(pl["profile_contrast"], dtype=np.float64)
        fwhm_um = pl["fwhm"]["fwhm_um"]
        loc = pl["loc"]
        label = f"{tag} (FWHM={fwhm_um:.0f}um, loc={loc:.2f})"
        ax1.plot(offs, c, marker="o", ms=3.5, lw=1.8, label=label)
        c_norm = c / max(float(c.max()), 1e-6)
        ax2.plot(offs, c_norm, marker="o", ms=3.5, lw=1.8, label=tag)

    ax1.axvline(0.0, color="gray", ls="--", lw=0.8)
    ax1.set_title("Depth Contrast Profile: Mean(Ink) - Mean(Blank Papyrus)")
    ax1.set_xlabel("Normal offset from GT sheet (um, + = recto)")
    ax1.set_ylabel("Probability contrast (ink - bg)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.axvline(0.0, color="gray", ls="--", lw=0.8)
    ax2.axhline(0.5, color="red", ls=":", lw=1.0, label="50% peak (FWHM)")
    ax2.set_title("Normalized Depth Profile (Single-Sheet Sharpness)")
    ax2.set_xlabel("Normal offset from GT sheet (um, + = recto)")
    ax2.set_ylabel("Contrast / Peak Contrast")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
