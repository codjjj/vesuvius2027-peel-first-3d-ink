"""The shipped scroll axes: right bytes, right frame, and nowhere near the edge of the volume inside the judged third."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from vesuvius3d.pipeline.single_pass_volume import UmbilicusTable

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "config/umbilicus"
MANIFEST = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))["scrolls"]
SCROLLS = json.loads((ROOT / "configs/eligible_scrolls.json").read_text(encoding="utf-8"))["scrolls"]


def edge_margin(table: UmbilicusTable, scroll: dict) -> float:
    """Smallest distance of the axis from the volume border over the judged third, as a share of the width."""
    _, height, width = scroll["volumes"][scroll["original_volume_id"]]["shape_zyx"]
    yx = np.array([table.at_z(z) for z in np.linspace(scroll["z_reserved_start"], scroll["z_orig"] - 1, 400)])
    return float(min(yx.min(), (height - yx[:, 0]).min(), (width - yx[:, 1]).min()) / width)


def test_every_eligible_scroll_has_one_file():
    assert set(MANIFEST) == set(SCROLLS)


@pytest.mark.parametrize("name", sorted(SCROLLS))
def test_file(name):
    entry, scroll = MANIFEST[name], SCROLLS[name]
    path = BUNDLE / entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    assert entry["volume_id"] == scroll["original_volume_id"]
    table = UmbilicusTable.load(path)
    for p in json.loads(path.read_text(encoding="utf-8"))["control_points"][::7]:
        assert table.at_z(p["z"]) == pytest.approx((p["y"], p["x"]))
    lo, hi = entry["z_annotated"]
    assert lo < scroll["z_reserved_start"]
    assert hi > scroll["z_reserved_start"] + 0.7 * (scroll["z_orig"] - scroll["z_reserved_start"])
    assert edge_margin(table, scroll) > 0.15


def test_edge_check_catches_an_axis_in_the_corner():
    s = SCROLLS["PHerc0268"]
    bad = UmbilicusTable(np.array([[9400, 6500, 6700], [13400, 9600, 5600], [13800, 0, 12100], [14832, 6100, 11300]], float))
    assert edge_margin(bad, s) < 0.15
