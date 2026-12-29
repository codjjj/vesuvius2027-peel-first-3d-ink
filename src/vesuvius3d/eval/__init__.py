"""Multi-scroll held-out evaluation and visual verification harness."""
from .predictor import CropPredictor
from .metrics import OFFSETS, compute_segment_metrics, aggregate_scroll_metrics
from .datasets import (
    EvalSegment,
    RESERVED_Z_START,
    assert_non_reserved,
    load_pherc0841_pr2877,
    load_pherc1447_windings,
    load_greentomato5_letters,
    load_umbilicus,
)
from .benchmark import evaluate_predictors

try:
    from .visualize import render_five_panel, render_comparison_grid, render_depth_profiles
except ImportError:
    def _missing_matplotlib(*_args, **_kwargs):
        raise ImportError(
            "matplotlib is required for visual rendering helpers (`vesuvius3d.eval.visualize`); "
            "install matplotlib to render diagnostic contact sheets."
        )

    render_five_panel = _missing_matplotlib
    render_comparison_grid = _missing_matplotlib
    render_depth_profiles = _missing_matplotlib

__all__ = [
    "CropPredictor",
    "OFFSETS",
    "compute_segment_metrics",
    "aggregate_scroll_metrics",
    "EvalSegment",
    "RESERVED_Z_START",
    "assert_non_reserved",
    "load_pherc0841_pr2877",
    "load_pherc1447_windings",
    "load_greentomato5_letters",
    "load_umbilicus",
    "evaluate_predictors",
    "render_five_panel",
    "render_comparison_grid",
    "render_depth_profiles",
]
