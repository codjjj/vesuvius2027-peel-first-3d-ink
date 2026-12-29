"""Programmatic Reserved-Z Firewall & Training Region Disclosure Logger.

Enforces the Vesuvius Challenge 2027 3D Ink Detection Prize non-overlap rule:
for all 13 eligible Grand Prize scrolls, the highest-z third of the original
8-9 um volume ([floor(2 * Z_orig / 3), Z_orig)) — and the physically
corresponding region in every alternate reconstruction or scan at any
resolution — is strictly forbidden for training, fine-tuning, self-supervised
pretraining, distillation, pseudo-labeling, or manual label creation.

Fail-closed invariants:
1. Canonicalizes scroll names ("pherc0125", "PHerc. 0125", "0125", "PHerc 125")
   and volume identifiers (raw 14-digit ID, long_id, full s3:// or https:// URL)
   so formatting variations can never bypass the guard.
2. On original 2025* volumes, enforces z_padded_end_l0 <= floor(2 * Z_orig / 3).
3. On verified 20261223* (vc_tomography / vctomo-pag1000) and 20261202*
   reconstructions, uses exact physical Z mapping from AndreasHad04/vctomo-align
   (HARMOS) / official S3 affine minus a conservative 64-voxel safety buffer.
4. On unregistered alternate/higher-resolution volumes (e.g., PHerc1203 2.403 um,
   PHerc1447 8.139 um) or ANY unrecognized volume ID of an eligible scroll,
   fails CLOSED by raising ReservedRegionViolationError.
5. On downsampled pyramid levels (level > 0, factor 2**level), expands [z0, z1)
   and margin_z into level-0 voxel coordinates before comparison so even a
   single overlapping sub-voxel at a coarser level is rejected.
"""

from __future__ import annotations

import csv
import datetime as _dt
import fcntl
import json
import math
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "eligible_scrolls.json"

_VOL_ID_RE = re.compile(r"(202[0-9]{11})")
_ZARR_LEVEL_RE = re.compile(r"\.zarr/(\d+)(?:/|$)", re.IGNORECASE)
_PHERC_NUM_RE = re.compile(r"^(?:pherc\.?\s*)?0*(\d{1,4})([a-z]*)$", re.IGNORECASE)

_EXPECTED_ELIGIBLE_SCROLLS = frozenset(
    {
        "PHerc0125",
        "PHerc0191",
        "PHerc0211",
        "PHerc0257",
        "PHerc0268",
        "PHerc0358",
        "PHerc0800",
        "PHerc0813",
        "PHerc0826",
        "PHerc1203",
        "PHerc1218",
        "PHerc1447",
        "PHerc1545",
    }
)

# Explicit allowlist of known non-eligible Vesuvius Challenge scrolls & fragments.
# Any scroll name not matching one of the 13 eligible scrolls OR this allowlist
# FAILS CLOSED (ReservedRegionViolationError) so suffixed/typod eligible names
# like "PHerc1447-w060" or "PHerc. No. 125" can NEVER silently bypass the guard.
NON_ELIGIBLE_ALLOWLIST = frozenset(
    {
        "PHerc0009B",
        "PHerc0115",
        "PHerc0139",
        "PHerc0172",
        "PHerc0175A",
        "PHerc0175B",
        "PHerc0306B",
        "PHerc0332",
        "PHerc0343",
        "PHerc0343P",
        "PHerc0483A",
        "PHerc0483B",
        "PHerc0490A",
        "PHerc0490B",
        "PHerc0500P2",
        "PHerc0525",
        "PHerc0608p",
        "PHerc0802",
        "PHerc0803",
        "PHerc0804",
        "PHerc0814",
        "PHerc0841",
        "PHerc0842",
        "PHerc0846A",
        "PHerc0846B",
        "PHerc1212",
        "PHerc1299",
        "PHerc1451",
        "PHerc1455",
        "PHerc1482p",
        "PHerc1542",
        "PHerc1585p",
        "PHerc1592p",
        "PHerc1667",
        "PHerc1667Cr1Fr3",
        "PHerc1756p",
        "PHerc51Cr4Fr8",
        "PHercParis3",
        "PHercParis4",
        "PHercMAN5",
        "PHercMANB",
        "Scroll1",
        "Scroll2",
        "Scroll3",
        "Scroll4",
        "Scroll5",
        "Frag1",
        "Frag2",
        "Frag3",
        "Frag4",
        "Frag5",
        "Frag6",
    }
)

LOG_COLUMNS: Tuple[str, ...] = (
    "timestamp_utc",
    "scroll",
    "volume_id",
    "volume_s3_url",
    "level",
    "z0",
    "z1",
    "y0",
    "y1",
    "x0",
    "x1",
    "margin_z",
    "z0_level0",
    "z1_level0",
    "padded_z0_level0",
    "padded_z1_level0",
    "is_eligible_scroll",
    "z_reserved_start_level0",
    "margin_below_reserved_level0",
    "source_dataset",
    "split",
    "tag",
)


class ReservedRegionViolationError(ValueError):
    """Raised when a training crop overlaps a reserved evaluation region or an
    unverified reconstruction of an eligible scroll."""


@lru_cache(maxsize=8)
def _load_config_cached(resolved_path: str) -> Dict[str, Any]:
    path = Path(resolved_path)
    if not path.is_file():
        raise FileNotFoundError(f"Eligible scrolls config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "scrolls" not in data or not isinstance(data["scrolls"], dict):
        raise ValueError(f"Malformed eligible scrolls config at {path}: missing 'scrolls' dict")
    found_scrolls = frozenset(data["scrolls"].keys())
    if found_scrolls != _EXPECTED_ELIGIBLE_SCROLLS:
        missing = sorted(_EXPECTED_ELIGIBLE_SCROLLS - found_scrolls)
        extra = sorted(found_scrolls - _EXPECTED_ELIGIBLE_SCROLLS)
        raise ValueError(
            f"Malformed eligible scrolls config at {path}: expected exact 13 eligible scrolls; "
            f"missing={missing}, extra={extra}"
        )
    return data


def load_eligible_scrolls(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the authoritative eligible scrolls specification JSON."""
    p = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    return _load_config_cached(str(p.resolve()))


def _scroll_lookup_map(cfg: Dict[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for canonical in list(cfg["scrolls"].keys()) + sorted(NON_ELIGIBLE_ALLOWLIST):
        compact_c = re.sub(r"[\s._-]+", "", canonical).lower()
        mapping[canonical.lower()] = canonical
        mapping[compact_c] = canonical
        m = _PHERC_NUM_RE.match(canonical)
        if m:
            num, suf = m.group(1), m.group(2).lower()
            padded = num.zfill(4)
            for alias in (
                f"pherc{padded}{suf}",
                f"pherc{num}{suf}",
                f"{padded}{suf}",
                f"{num}{suf}",
            ):
                mapping[alias] = canonical
    return mapping


def _volume_to_eligible_scroll_map(cfg: Dict[str, Any]) -> Dict[str, str]:
    vmap: Dict[str, str] = {}
    for sc, entry in cfg["scrolls"].items():
        for vid in entry.get("volumes", {}):
            vmap[vid] = sc
    return vmap


def _parse_url_level(volume_id: Optional[str]) -> Optional[int]:
    if not volume_id or not isinstance(volume_id, str):
        return None
    m = _ZARR_LEVEL_RE.search(volume_id.strip())
    return int(m.group(1)) if m else None


def normalize_scroll_id(
    scroll: str,
    config_path: Optional[Union[str, Path]] = None,
    *,
    strict: bool = False,
) -> str:
    """Canonicalize scroll name so aliases ('pherc0125', 'PHerc. 125', '0125', '0841')
    map to canonical eligible or allowlisted non-eligible scroll IDs.

    When `strict=True`, raises ReservedRegionViolationError on any unrecognized
    scroll string (fail-closed against suffixed names like 'PHerc1447-w060').
    """
    if not isinstance(scroll, str) or not scroll.strip():
        raise ValueError(f"scroll must be a non-empty string, got {scroll!r}")
    raw = scroll.strip()
    cfg = load_eligible_scrolls(config_path)
    lookup = _scroll_lookup_map(cfg)

    compact = re.sub(r"[\s._-]+", "", raw).lower()
    if compact in lookup:
        return lookup[compact]

    m = _PHERC_NUM_RE.match(raw)
    if m:
        key = f"pherc{m.group(1).zfill(4)}{m.group(2).lower()}"
        if key in lookup:
            return lookup[key]

    if strict:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Unrecognized scroll identifier {scroll!r}. "
            f"Must be one of the 13 canonical eligible scrolls or in NON_ELIGIBLE_ALLOWLIST "
            f"(suffixed strings like 'PHerc1447-w060' or 'PHerc. No. 125' are rejected)."
        )
    return raw


def normalize_volume_id(volume_id: Optional[str]) -> Optional[str]:
    """Extract the canonical 14-digit timestamp volume ID from a raw ID, long_id,
    or S3/HTTPS Zarr URL. Fails closed if multiple distinct 14-digit IDs appear."""
    if volume_id is None:
        return None
    if not isinstance(volume_id, str) or not volume_id.strip():
        raise ValueError(f"volume_id must be a non-empty string or None, got {volume_id!r}")
    raw = volume_id.strip()
    if re.fullmatch(r"202[0-9]{11}", raw):
        return raw
    matches = _VOL_ID_RE.findall(raw)
    if matches:
        distinct = sorted(set(matches))
        if len(distinct) > 1:
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Ambiguous volume_id={volume_id!r} contains multiple distinct "
                f"14-digit volume IDs {distinct}."
            )
        return distinct[0]
    return raw


def is_eligible_scroll(scroll: str, config_path: Optional[Union[str, Path]] = None) -> bool:
    """Return True if scroll is one of the 13 eligible 2027 Grand Prize / 3D Ink scrolls."""
    cfg = load_eligible_scrolls(config_path)
    return normalize_scroll_id(scroll, config_path) in cfg["scrolls"]


def _resolve_volume_spec(
    scroll_canonical: str,
    volume_id: Optional[str],
    cfg: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """Resolve the volume record for an eligible scroll; fails closed on None or unknown IDs."""
    sc_entry = cfg["scrolls"][scroll_canonical]
    vols = sc_entry["volumes"]
    if volume_id is None or (isinstance(volume_id, str) and not volume_id.strip()):
        known = ", ".join(sorted(vols.keys()))
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: volume_id is required for eligible scroll {scroll_canonical} "
            f"(cannot silently default to original volume because alternate 20261223* reconstructions "
            f"have shifted reserved cutoffs). Known tracked volumes: [{known}]."
        )

    vid = normalize_volume_id(volume_id)
    if vid in vols:
        return vid, vols[vid]

    # Also match by exact long_id or s3/https URL prefix just in case
    raw_stripped = volume_id.strip().rstrip("/")
    for cand_id, cand in vols.items():
        candidates = (
            cand.get("long_id"),
            cand.get("s3_url"),
            cand.get("https_url"),
            cand.get("s3_ome_zarr_v2_url"),
            cand.get("s3_ome_zarr_vcd3d_v3_url"),
        )
        for c in candidates:
            if c and raw_stripped.startswith(c.rstrip("/")):
                return cand_id, cand

    known = ", ".join(sorted(vols.keys()))
    raise ReservedRegionViolationError(
        f"FAIL-CLOSED: Unknown volume_id={volume_id!r} (parsed={vid!r}) for eligible scroll "
        f"{scroll_canonical}. Known tracked volumes: [{known}]. Register exact physical Z "
        f"alignment in configs/eligible_scrolls.json before training on any new reconstruction."
    )


def get_reserved_z_start(
    scroll: str,
    volume_id: Optional[str] = None,
    *,
    level: int = 0,
    extra_buffer_z: int = 0,
    config_path: Optional[Union[str, Path]] = None,
) -> Optional[int]:
    """Return the first reserved Z index (in coordinates of `level`) for an eligible scroll,
    or None if `scroll` is not one of the 13 eligible scrolls.

    For `level > 0`, returns `max(0, (z_reserved_l0 - extra_buffer_z) // (2 ** level))`
    so any downsampled voxel whose level-0 footprint touches a reserved slice is >= cutoff.
    Raises ReservedRegionViolationError if `volume_id` is unrecognized for an eligible scroll.
    """
    if not isinstance(level, int) or isinstance(level, bool) or level < 0:
        raise ValueError(f"level must be a non-negative integer, got {level!r}")
    if not isinstance(extra_buffer_z, int) or isinstance(extra_buffer_z, bool) or extra_buffer_z < 0:
        raise ValueError(f"extra_buffer_z must be a non-negative integer, got {extra_buffer_z!r}")

    cfg = load_eligible_scrolls(config_path)
    sc = normalize_scroll_id(scroll, config_path, strict=True)
    if sc not in cfg["scrolls"]:
        vid_chk = normalize_volume_id(volume_id)
        vmap = _volume_to_eligible_scroll_map(cfg)
        if vid_chk in vmap:
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: volume_id={volume_id!r} (parsed={vid_chk}) belongs to eligible scroll "
                f"{vmap[vid_chk]}, which mismatches provided scroll={scroll!r} (canonical={sc})."
            )
        return None

    url_lvl = _parse_url_level(volume_id)
    if url_lvl is not None and url_lvl != level:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Zarr URL {volume_id!r} specifies pyramid level {url_lvl}, "
            f"which mismatches level={level}."
        )

    _, vol = _resolve_volume_spec(sc, volume_id, cfg)
    phys = vol["physical_z_alignment"]
    if phys.get("block_entire_volume", False):
        return 0
    z_res_l0 = max(0, int(phys["z_reserved_start"]) - extra_buffer_z)
    scale = 1 << level
    return z_res_l0 // scale


def _validate_interval(name: str, lo: Optional[int], hi: Optional[int]) -> None:
    if lo is None and hi is None:
        return
    if lo is None or hi is None:
        raise ValueError(f"Both {name}0 and {name}1 must be provided together (got {lo!r}, {hi!r})")
    if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
        raise ValueError(f"{name}0 and {name}1 must be integers (got {lo!r}, {hi!r})")
    if lo < 0:
        raise ValueError(f"{name}0 must be >= 0 (got {lo})")
    if hi <= lo:
        raise ValueError(f"{name}1 must be strictly greater than {name}0 (got [{lo}, {hi}))")


def assert_crop_allowed(
    scroll: str,
    volume_id: Optional[str],
    z0: int,
    z1: int,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    margin_z: int = 0,
    *,
    level: int = 0,
    extra_buffer_z: int = 0,
    config_path: Optional[Union[str, Path]] = None,
    logger: Optional["TrainingRegionLogger"] = None,
    source_dataset: str = "",
    split: str = "train",
    tag: str = "",
) -> Dict[str, Any]:
    """Assert that a 3D training crop [z0, z1) (half-open, at pyramid `level`) with
    padding `margin_z` (in voxels at `level`) has ZERO overlap with the reserved
    evaluation region.

    Raises:
        ValueError: on invalid coordinate bounds, negative margin_z, or negative level.
        ReservedRegionViolationError: if ANY voxel in [z0 - margin_z, z1 + margin_z)
            at `level` overlaps the scroll's reserved physical region, or if `volume_id`
            is an unregistered / unknown volume of an eligible scroll.

    Returns:
        Structured audit dictionary with canonical IDs and level-0 coordinates.
    """
    _validate_interval("z", z0, z1)
    _validate_interval("y", y0, y1)
    _validate_interval("x", x0, x1)
    if isinstance(margin_z, bool) or not isinstance(margin_z, int) or margin_z < 0:
        raise ValueError(f"margin_z must be a non-negative integer, got {margin_z!r}")
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError(f"level must be a non-negative integer, got {level!r}")
    if isinstance(extra_buffer_z, bool) or not isinstance(extra_buffer_z, int) or extra_buffer_z < 0:
        raise ValueError(f"extra_buffer_z must be a non-negative integer, got {extra_buffer_z!r}")

    cfg = load_eligible_scrolls(config_path)
    sc = normalize_scroll_id(scroll, config_path, strict=True)
    eligible = sc in cfg["scrolls"]

    url_lvl = _parse_url_level(volume_id)
    if url_lvl is not None and url_lvl != level:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Zarr URL {volume_id!r} specifies pyramid level {url_lvl}, "
            f"which mismatches level={level}."
        )

    scale = 1 << level
    z0_l0 = z0 * scale
    z1_l0 = z1 * scale
    margin_l0 = margin_z * scale
    padded_z0_l0 = max(0, z0_l0 - margin_l0)
    padded_z1_l0 = z1_l0 + margin_l0

    vid_canonical = normalize_volume_id(volume_id)
    vmap = _volume_to_eligible_scroll_map(cfg)
    if vid_canonical in vmap and vmap[vid_canonical] != sc:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: volume_id={volume_id!r} (parsed={vid_canonical}) belongs to eligible "
            f"scroll {vmap[vid_canonical]}, which mismatches scroll={scroll!r} (canonical={sc})."
        )
    vol_s3_url = ""
    z_reserved_l0: Optional[int] = None
    margin_below: Optional[int] = None

    if eligible:
        vid_canonical, vol = _resolve_volume_spec(sc, volume_id, cfg)
        vol_s3_url = vol.get("s3_url") or ""
        phys = vol["physical_z_alignment"]

        if phys.get("block_entire_volume", False):
            raise ReservedRegionViolationError(
                f"RESERVED REGION BLOCK (unregistered scan): scroll={sc}, volume_id={vid_canonical} "
                f"({vol.get('long_id')}) has no landmark-verified physical Z registration to original "
                f"volume {cfg['scrolls'][sc]['original_volume_id']}. Entire volume is fail-closed "
                f"for training. Reason: {phys.get('note', 'unregistered')}"
            )

        z_reserved_l0 = max(0, int(phys["z_reserved_start"]) - extra_buffer_z)
        margin_below = z_reserved_l0 - padded_z1_l0

        # Half-open interval [padded_z0_l0, padded_z1_l0) overlaps [z_reserved_l0, +inf)
        # iff padded_z1_l0 > z_reserved_l0.
        if padded_z1_l0 > z_reserved_l0:
            raise ReservedRegionViolationError(
                f"RESERVED REGION VIOLATION: scroll={sc}, volume_id={vid_canonical} "
                f"(role={vol.get('role')}, level={level}, scale={scale}x) "
                f"crop z=[{z0}, {z1}) margin_z={margin_z} -> level-0 padded z=[{padded_z0_l0}, {padded_z1_l0}) "
                f"overlaps reserved region z >= {z_reserved_l0} "
                f"(overlap={padded_z1_l0 - z_reserved_l0} level-0 voxels; "
                f"orig_reserved_start={cfg['scrolls'][sc]['z_reserved_start']})."
            )

    record: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scroll": sc,
        "volume_id": vid_canonical or "",
        "volume_s3_url": vol_s3_url,
        "level": level,
        "z0": z0,
        "z1": z1,
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "margin_z": margin_z,
        "z0_level0": z0_l0,
        "z1_level0": z1_l0,
        "padded_z0_level0": padded_z0_l0,
        "padded_z1_level0": padded_z1_l0,
        "is_eligible_scroll": eligible,
        "z_reserved_start_level0": z_reserved_l0,
        "margin_below_reserved_level0": margin_below,
        "source_dataset": source_dataset,
        "split": split,
        "tag": tag,
    }

    if logger is not None:
        logger._write_record(record)

    return record


def is_crop_allowed(
    scroll: str,
    volume_id: Optional[str],
    z0: int,
    z1: int,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    margin_z: int = 0,
    *,
    level: int = 0,
    extra_buffer_z: int = 0,
    config_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Boolean convenience wrapper around assert_crop_allowed (returns False on violation)."""
    try:
        assert_crop_allowed(
            scroll=scroll,
            volume_id=volume_id,
            z0=z0,
            z1=z1,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            margin_z=margin_z,
            level=level,
            extra_buffer_z=extra_buffer_z,
            config_path=config_path,
        )
        return True
    except ReservedRegionViolationError:
        return False


class TrainingRegionLogger:
    """Append-only, thread-safe logger recording every training crop/region to CSV
    and/or JSONL for mandatory Vesuvius 3D Ink Detection Prize disclosure.

    By default (`enforce_guard=True`), every `log_region(...)` call first invokes
    `assert_crop_allowed(...)` and refuses to write any disallowed region.
    """

    def __init__(
        self,
        csv_path: Optional[Union[str, Path]] = None,
        jsonl_path: Optional[Union[str, Path]] = None,
        *,
        config_path: Optional[Union[str, Path]] = None,
        enforce_guard: bool = True,
        default_extra_buffer_z: int = 0,
    ) -> None:
        if csv_path is None and jsonl_path is None:
            raise ValueError("Provide at least one of csv_path or jsonl_path")
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.enforce_guard = enforce_guard
        self.default_extra_buffer_z = default_extra_buffer_z
        self._lock = threading.Lock()
        self._count = 0

        if self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("a+", newline="", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.seek(0, os.SEEK_END)
                    if f.tell() == 0:
                        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
                        writer.writeheader()
                        f.flush()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self.jsonl_path.open("a", encoding="utf-8").close()

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return self._count

    def _write_record(self, record: Dict[str, Any]) -> None:
        with self._lock:
            if self.csv_path is not None:
                with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    try:
                        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
                        row = {k: ("" if record.get(k) is None else record.get(k)) for k in LOG_COLUMNS}
                        writer.writerow(row)
                        f.flush()
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            if self.jsonl_path is not None:
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    try:
                        f.write(json.dumps(record, sort_keys=False) + "\n")
                        f.flush()
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            self._count += 1

    def log_region(
        self,
        scroll: str,
        volume_id: Optional[str],
        z0: int,
        z1: int,
        y0: Optional[int] = None,
        y1: Optional[int] = None,
        x0: Optional[int] = None,
        x1: Optional[int] = None,
        margin_z: int = 0,
        *,
        level: int = 0,
        extra_buffer_z: Optional[int] = None,
        source_dataset: str = "",
        split: str = "train",
        tag: str = "",
    ) -> Dict[str, Any]:
        """Validate (when enforce_guard=True) and persist a training region entry."""
        buf = self.default_extra_buffer_z if extra_buffer_z is None else extra_buffer_z
        if self.enforce_guard:
            return assert_crop_allowed(
                scroll=scroll,
                volume_id=volume_id,
                z0=z0,
                z1=z1,
                y0=y0,
                y1=y1,
                x0=x0,
                x1=x1,
                margin_z=margin_z,
                level=level,
                extra_buffer_z=buf,
                config_path=self.config_path,
                logger=self,
                source_dataset=source_dataset,
                split=split,
                tag=tag,
            )
        # Even when enforce_guard is False (e.g., logging eval-only diagnostics), validate intervals
        _validate_interval("z", z0, z1)
        _validate_interval("y", y0, y1)
        _validate_interval("x", x0, x1)
        scale = 1 << level
        sc = normalize_scroll_id(scroll, self.config_path)
        record = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scroll": sc,
            "volume_id": normalize_volume_id(volume_id) or "",
            "volume_s3_url": "",
            "level": level,
            "z0": z0,
            "z1": z1,
            "y0": y0,
            "y1": y1,
            "x0": x0,
            "x1": x1,
            "margin_z": margin_z,
            "z0_level0": z0 * scale,
            "z1_level0": z1 * scale,
            "padded_z0_level0": max(0, (z0 - margin_z) * scale),
            "padded_z1_level0": (z1 + margin_z) * scale,
            "is_eligible_scroll": is_eligible_scroll(sc, self.config_path),
            "z_reserved_start_level0": get_reserved_z_start(
                sc, volume_id, level=0, extra_buffer_z=buf, config_path=self.config_path
            ),
            "margin_below_reserved_level0": None,
            "source_dataset": source_dataset,
            "split": split,
            "tag": tag,
        }
        self._write_record(record)
        return record

    @staticmethod
    def _iter_log_rows(path: Path) -> Iterable[Dict[str, Any]]:
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        else:
            with path.open("r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    yield row

    @classmethod
    def verify_log_file(
        cls,
        path: Union[str, Path],
        *,
        config_path: Optional[Union[str, Path]] = None,
        extra_buffer_z: int = 0,
    ) -> Dict[str, Any]:
        """Re-verify every row of a saved CSV or JSONL training disclosure log against
        the Reserved-Z Firewall. Raises ReservedRegionViolationError on the first violation."""
        p = Path(path)
        n_rows = 0
        by_scroll: Dict[str, Dict[str, Any]] = {}

        def _opt_int(val: Any) -> Optional[int]:
            if val is None or val == "":
                return None
            return int(val)

        for row in cls._iter_log_rows(p):
            rec = assert_crop_allowed(
                scroll=str(row["scroll"]),
                volume_id=str(row["volume_id"]) if row.get("volume_id") else None,
                z0=int(row["z0"]),
                z1=int(row["z1"]),
                y0=_opt_int(row.get("y0")),
                y1=_opt_int(row.get("y1")),
                x0=_opt_int(row.get("x0")),
                x1=_opt_int(row.get("x1")),
                margin_z=int(row.get("margin_z") or 0),
                level=int(row.get("level") or 0),
                extra_buffer_z=extra_buffer_z,
                config_path=config_path,
            )
            n_rows += 1
            sc = rec["scroll"]
            entry = by_scroll.setdefault(
                sc,
                {
                    "count": 0,
                    "is_eligible_scroll": rec["is_eligible_scroll"],
                    "volumes": set(),
                    "min_z0_level0": rec["padded_z0_level0"],
                    "max_z1_level0": rec["padded_z1_level0"],
                    "min_margin_below_reserved_level0": rec["margin_below_reserved_level0"],
                },
            )
            entry["count"] += 1
            if rec["volume_id"]:
                entry["volumes"].add(rec["volume_id"])
            entry["min_z0_level0"] = min(entry["min_z0_level0"], rec["padded_z0_level0"])
            entry["max_z1_level0"] = max(entry["max_z1_level0"], rec["padded_z1_level0"])
            if rec["margin_below_reserved_level0"] is not None:
                prev = entry["min_margin_below_reserved_level0"]
                entry["min_margin_below_reserved_level0"] = (
                    rec["margin_below_reserved_level0"]
                    if prev is None
                    else min(prev, rec["margin_below_reserved_level0"])
                )

        summary_scrolls: Dict[str, Dict[str, Any]] = {}
        for sc, info in sorted(by_scroll.items()):
            summary_scrolls[sc] = {**info, "volumes": sorted(info["volumes"])}

        return {
            "log_path": str(p),
            "verified_rows": n_rows,
            "violations": 0,
            "by_scroll": summary_scrolls,
        }


class ReservedZGuard:
    """Stateful firewall combining eligible-scroll enforcement with optional logging."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        *,
        default_margin_z: int = 0,
        extra_buffer_z: int = 0,
        logger: Optional[TrainingRegionLogger] = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.default_margin_z = default_margin_z
        self.extra_buffer_z = extra_buffer_z
        self.logger = logger
        self._cfg = load_eligible_scrolls(self.config_path)

    def check(
        self,
        scroll: str,
        volume_id: Optional[str],
        z0: int,
        z1: int,
        y0: Optional[int] = None,
        y1: Optional[int] = None,
        x0: Optional[int] = None,
        x1: Optional[int] = None,
        margin_z: Optional[int] = None,
        *,
        level: int = 0,
        source_dataset: str = "",
        split: str = "train",
        tag: str = "",
    ) -> Dict[str, Any]:
        return assert_crop_allowed(
            scroll=scroll,
            volume_id=volume_id,
            z0=z0,
            z1=z1,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            margin_z=self.default_margin_z if margin_z is None else margin_z,
            level=level,
            extra_buffer_z=self.extra_buffer_z,
            config_path=self.config_path,
            logger=self.logger,
            source_dataset=source_dataset,
            split=split,
            tag=tag,
        )


def _parse_shard_level(raw_val: Any, label: str, source_key: str) -> int:
    """Strictly parse a non-negative integer pyramid level from shard metadata (fail-closed)."""
    import numpy as np

    if isinstance(raw_val, (bool, np.bool_)):
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Invalid boolean pyramid level={raw_val!r} ({source_key}) in {label}"
        )
    if isinstance(raw_val, (int, np.integer)):
        val = int(raw_val)
    elif isinstance(raw_val, (float, np.floating)):
        fv = float(raw_val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Non-integer pyramid level={raw_val!r} ({source_key}) in {label}"
            )
        val = int(fv)
    elif isinstance(raw_val, (str, bytes, np.str_, np.bytes_)):
        s = raw_val.decode("utf-8", errors="strict") if isinstance(raw_val, (bytes, np.bytes_)) else str(raw_val)
        s = s.strip()
        if not re.fullmatch(r"[+-]?\d+", s):
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Non-integer pyramid level={raw_val!r} ({source_key}) in {label}"
            )
        val = int(s)
    else:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Unsupported pyramid level={raw_val!r} ({source_key}) in {label}"
        )
    if val < 0 or val > 16:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Out-of-range pyramid level={val} ({source_key}) in {label}"
        )
    return val


def _extract_shard_item_level(
    lvl_arr: Any,
    meta_arr: Any,
    idx: int,
    label: str,
) -> int:
    """Resolve item pyramid level from top-level `level` and/or `meta_json['level']` (fail-closed)."""
    top_lvl: Optional[int] = None
    if lvl_arr is not None and len(lvl_arr) > 0:
        raw_top = lvl_arr[min(idx, len(lvl_arr) - 1)]
        top_lvl = _parse_shard_level(raw_top.item() if hasattr(raw_top, "item") else raw_top, label, "level")

    meta_lvl: Optional[int] = None
    if meta_arr is not None and len(meta_arr) > 0:
        raw_m = meta_arr[min(idx, len(meta_arr) - 1)]
        if hasattr(raw_m, "item"):
            raw_m = raw_m.item()
        if isinstance(raw_m, bytes):
            raw_m = raw_m.decode("utf-8", errors="strict")
        ms = str(raw_m).strip()
        if ms:
            try:
                m_obj = json.loads(ms)
            except Exception as exc:
                raise ReservedRegionViolationError(
                    f"FAIL-CLOSED: Malformed meta_json in {label}: {exc}"
                ) from exc
            if isinstance(m_obj, dict) and "level" in m_obj and m_obj["level"] is not None:
                meta_lvl = _parse_shard_level(m_obj["level"], label, "meta_json['level']")

    if top_lvl is not None and meta_lvl is not None and top_lvl != meta_lvl:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Conflicting pyramid level={top_lvl} vs meta_json['level']={meta_lvl} in {label}"
        )
    if top_lvl is not None:
        return top_lvl
    if meta_lvl is not None:
        return meta_lvl
    return 0


def assert_shard_npz_allowed(
    shard_path: Any,
    *,
    heldout_scrolls: Optional[Iterable[str]] = None,
    margin_z: int = 0,
    require_bbox_for_all: bool = False,
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fail-closed training shard guard: rejects missing scroll metadata, unrecognized scrolls,
    held-out validation scrolls, and ANY eligible-scroll shard lacking real `bbox_zyx`/`volume_id`.

    Reads pyramid `level` from top-level `level` and/or `meta_json["level"]` (defaulting to 0 only
    when absent, failing closed on invalid/negative/conflicting values) and scales `bbox_zyx` into
    level-0 coordinates via `assert_crop_allowed(..., level=level)`.

    Accepts a `.npz` filesystem path OR an in-memory `TarShardRef` (zero-extraction `.tar` member).
    """
    import io
    import numpy as np

    if hasattr(shard_path, "open_stream") and hasattr(shard_path, "member_name"):
        label = str(shard_path)
        if not str(shard_path.member_name).lower().endswith(".npz"):
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Cannot verify reserved-region provenance on non-.npz tar member {label}"
            )
        stream_ctx: Any = shard_path.open_stream()
    elif hasattr(shard_path, "read_bytes") and hasattr(shard_path, "member_name"):
        label = str(shard_path)
        if not str(shard_path.member_name).lower().endswith(".npz"):
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Cannot verify reserved-region provenance on non-.npz tar member {label}"
            )
        stream_ctx = io.BytesIO(shard_path.read_bytes())
    else:
        p = Path(shard_path)
        label = str(p)
        if p.suffix.lower() != ".npz":
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: Cannot verify reserved-region provenance on non-.npz shard {p}"
            )
        stream_ctx = None

    heldout_canon = frozenset(
        normalize_scroll_id(s, config_path=config_path, strict=False) for s in (heldout_scrolls or ())
    )
    try:
        npz_src = stream_ctx if stream_ctx is not None else Path(shard_path)
        with np.load(npz_src, allow_pickle=False) as d:
            if "scroll" not in d.files:
                raise ReservedRegionViolationError(
                    f"FAIL-CLOSED: Training shard {label} is missing mandatory 'scroll' metadata!"
                )
            sc_arr = np.atleast_1d(np.asarray(d["scroll"]))
            has_vid = "volume_id" in d.files
            has_bb = "bbox_zyx" in d.files
            vid_arr = np.atleast_1d(np.asarray(d["volume_id"])) if has_vid else None
            bb_arr = np.asarray(d["bbox_zyx"]) if has_bb else None
            if bb_arr is not None and bb_arr.ndim == 1:
                bb_arr = bb_arr[None, :]
            lvl_arr = np.atleast_1d(np.asarray(d["level"])) if "level" in d.files else None
            meta_arr = np.atleast_1d(np.asarray(d["meta_json"])) if "meta_json" in d.files else None

            n_items = max(len(sc_arr), len(bb_arr) if bb_arr is not None else 0)
            checked = 0
            for i in range(n_items):
                sc_raw = str(sc_arr[min(i, len(sc_arr) - 1)])
                sc = normalize_scroll_id(sc_raw, config_path=config_path, strict=True)
                if sc in heldout_canon:
                    raise ReservedRegionViolationError(
                        f"TRAIN LEAK BLOCKED: held-out scroll {sc} found in training shard {label}"
                    )
                level_i = _extract_shard_item_level(lvl_arr, meta_arr, i, label)
                is_elig = sc in _EXPECTED_ELIGIBLE_SCROLLS
                if is_elig or require_bbox_for_all:
                    if not (has_vid and has_bb) or vid_arr is None or bb_arr is None:
                        raise ReservedRegionViolationError(
                            f"FAIL-CLOSED: Eligible/guarded scroll {sc} shard {label} is missing mandatory "
                            f"'volume_id' or 'bbox_zyx' coordinates!"
                        )
                    vid_i = str(vid_arr[min(i, len(vid_arr) - 1)]).strip()
                    if not vid_i:
                        raise ReservedRegionViolationError(
                            f"FAIL-CLOSED: Eligible scroll {sc} shard {label} has empty 'volume_id'!"
                        )
                    row = [int(v) for v in bb_arr[min(i, len(bb_arr) - 1)].reshape(-1)[:6]]
                    if len(row) < 6:
                        raise ReservedRegionViolationError(
                            f"FAIL-CLOSED: Malformed bbox_zyx (len={len(row)}) in {label}"
                        )
                    z0, z1, y0, y1, x0, x1 = row
                    if z1 <= z0 + 1:
                        raise ReservedRegionViolationError(
                            f"FAIL-CLOSED: Placeholder/degenerate bbox_zyx z=[{z0}, {z1}) for eligible scroll {sc} in {label}!"
                        )
                    assert_crop_allowed(
                        sc,
                        vid_i,
                        z0,
                        z1,
                        y0=y0,
                        y1=y1,
                        x0=x0,
                        x1=x1,
                        margin_z=margin_z,
                        level=level_i,
                        config_path=config_path,
                    )
                elif has_vid and has_bb and vid_arr is not None and bb_arr is not None:
                    vid_i = str(vid_arr[min(i, len(vid_arr) - 1)]).strip()
                    row = [int(v) for v in bb_arr[min(i, len(bb_arr) - 1)].reshape(-1)[:6]]
                    if len(row) >= 6:
                        z0, z1, y0, y1, x0, x1 = row
                        assert_crop_allowed(
                            sc,
                            vid_i,
                            z0,
                            z1,
                            y0=y0,
                            y1=y1,
                            x0=x0,
                            x1=x1,
                            margin_z=margin_z,
                            level=level_i,
                            config_path=config_path,
                        )
                checked += 1
        return {"shard": label, "checked": checked}
    finally:
        if stream_ctx is not None:
            stream_ctx.close()
