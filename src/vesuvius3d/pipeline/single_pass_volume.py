"""Exact single-pass seamless whole-volume / z-ROI 3D ink inference engine.

Design guarantees (adapted from `ToukoUrsin/ink3d`'s `SinglePass` algorithm):
  1. **Bit-identical z-ROI vs full-volume output (`max_diff == 0`):** Every crop
     start lies on the global origin-aligned lattice `k * step` (`step = 128` for
     `crop = 256`). Out-of-bounds reads are zero-padded and masked out of
     `valid_dhw`, so any sub-ROI `[z0, z1)` executes the exact same crops in the
     exact same lexicographic float32 accumulation order as `[0, D)`.
  2. **Bit-identical multi-GPU Z-row sharding (`--worker i --workers N`):**
     Workers own disjoint contiguous Z-row ranges. For `crop == 2 * step`, the
     upper worker keeps its first row's 4 `(by, bx)` terms in dedicated slots
     so the `O_EXCL`-locked boundary merge sums lower + slots 0..3 + upper in
     exact reference lexicographic order (`max_diff == 0` vs single worker!).
  3. **Bounded RAM & crash-safe `--resume`:** LRU chunk accumulator cache spills
     dirty chunks to `OUT/.sp_cache/` (Blosc-lz4 if installed, else zlib). Each
     chunk records its `last` crop ordinal so restarted workers skip already-
     accumulated crops and produce bit-identical results.
  4. **Zero-dependency OME-Zarr v0.4 output:** Writes standard Zarr v2/OME-Zarr
     directory layout (`0/z/y/x`, `.zgroup`, `0/.zarray`, `.zattrs` with full
     `multiscales` + SHA-256 weight manifest + `preferred_slab_offsets`) using
     either `numcodecs`/`zarr` or pure Python `zlib`, readable by VC3D, napari,
     and `zarr.open(...)`.
"""
from __future__ import annotations

from collections import OrderedDict
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any, Callable, Sequence
import zlib

import numpy as np

from vesuvius3d.contracts import CropInput, CropPredictor3D


# --------------------------------------------------------------------------- Global Lattice & Blending


def global_crop_starts(
    lo: int,
    hi: int,
    crop: int = 256,
    step: int = 128,
    *,
    core_margin: int = 0,
) -> list[int]:
    """Return all global-lattice crop starts `k * step` whose valid core overlaps `[lo, hi)`.

    Because the lattice is anchored strictly at global origin `0`, for every voxel
    `v in [lo, hi)` the set and order of covering crops is 100% identical to a
    full-volume sweep `[0, V)`. When `core_margin > 0` (e.g. `32` for `PeelFirst`
    `192^3` cores inside `256^3` crops), includes `k = -1` (`-step`) when needed so
    boundary voxels `[0, core_margin)` are seamlessly covered without dead black edges.
    """
    crop_i = int(crop)
    step_i = int(step)
    if crop_i <= 0:
        raise ValueError(f"crop must be > 0, got {crop}")
    if step_i <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    if step_i >= crop_i:
        raise ValueError(f"step must be < crop to guarantee overlap (got step={step_i}, crop={crop_i})")
    m = max(0, int(core_margin))
    if 2 * m >= crop_i:
        raise ValueError(f"core_margin={m} too large for crop={crop_i}")
    if lo >= hi:
        return []
    # Core of crop at k*step is [k*step + m, k*step + crop - m).
    # Need k*step + crop - m > lo  and  k*step + m < hi.
    k_min = 0 if m == 0 else -1
    k_start = max(k_min, (int(lo) - (crop_i - m) + step_i) // step_i)
    while k_start > k_min and (k_start - 1) * step_i + crop_i - m > lo:
        k_start -= 1
    while k_start * step_i + crop_i - m <= lo:
        k_start += 1
    starts: list[int] = []
    k = k_start
    while k * step_i + m < hi:
        starts.append(k * step_i)
        k += 1
    return starts


def make_gaussian_blend_window(crop: int = 256, sigma: float | None = None) -> np.ndarray:
    """Separable 3D Gaussian crop blending window (`sigma=0.1875*crop=48` at `crop=256`, clamped >= 1e-3)."""
    crop_i = int(crop)
    sig = (0.1875 * float(crop_i)) if sigma is None else float(sigma)
    if not math.isfinite(sig) or sig <= 0.0:
        raise ValueError(f"Gaussian blend sigma must be finite and > 0, got {sigma!r}")
    coords = np.arange(crop_i, dtype=np.float32) - 0.5 * (crop_i - 1)
    g1 = np.maximum(np.exp(-0.5 * (coords / sig) ** 2), 1e-3).astype(np.float32)
    return (g1[:, None, None] * g1[None, :, None] * g1[None, None, :]).astype(np.float32)


def make_core_cosine_blend_window(crop: int = 256, margin: int = 32, step: int = 128) -> np.ndarray:
    """C^1-smooth separable raised-cosine window inside `[margin, crop-margin)` forming a partition of unity.

    For `crop=256, margin=32, step=128`: core is `[32, 224)` (`192` vx), adjacent cores overlap by
    `ramp = 64` vx, and `w_left(x) + w_right(x) == 1.0` everywhere with ZERO boundary step cliff!
    """
    m = int(margin)
    core = int(crop) - 2 * m
    if core <= 0:
        raise ValueError(f"Invalid core_margin={m} for crop={crop}")
    overlap = core - int(step)
    if overlap <= 0:
        raise ValueError(
            f"core_margin={m} requires step < crop - 2*core_margin ({core}), got step={step}"
        )
    ramp = min(core // 2, overlap)
    w1 = np.zeros(crop, dtype=np.float32)
    w1[m : crop - m] = 1.0
    t = np.arange(ramp, dtype=np.float32)
    up = 0.5 - 0.5 * np.cos(math.pi * (t + 0.5) / float(ramp))
    w1[m : m + ramp] = up
    w1[crop - m - ramp : crop - m] = up[::-1]
    return (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)


def make_core_gaussian_blend_window(
    crop: int = 256,
    margin: int = 32,
    step: int = 128,
    sigma: float | None = None,
) -> np.ndarray:
    """C^1-smooth center-peaked Gaussian window strictly supported inside `[margin, crop-margin)^3`.

    Product of the parity 3D Gaussian (`sigma = 0.1875 * crop` when `None`, 3D product clamped `>= 1e-3`)
    and `make_core_cosine_blend_window(crop, margin=margin, step=step)`: preserves strong Gaussian
    downweighting of peripheral overlap voxels (`[32..96)` vs `[96..160)`) while tapering C^1-smoothly
    to exact `0.0` at `rel = margin` and `rel = crop - margin` so `valid = 0` outer halos introduce
    ZERO step seams across `k*step ± margin`.
    """
    crop_i = int(crop)
    sig = (0.1875 * float(crop_i)) if sigma is None else float(sigma)
    if not math.isfinite(sig) or sig <= 0.0:
        raise ValueError(f"Gaussian blend sigma must be finite and > 0, got {sig!r}")
    c_win = make_core_cosine_blend_window(crop=crop_i, margin=margin, step=step)
    coords = np.arange(crop_i, dtype=np.float32) - 0.5 * (crop_i - 1)
    g1 = np.exp(-0.5 * (coords / sig) ** 2).astype(np.float32)
    g_win = np.maximum(g1[:, None, None] * g1[None, :, None] * g1[None, None, :], np.float32(1.0e-3))
    return (g_win * c_win).astype(np.float32)


def split_z_rows(rows: Sequence[int], workers: int) -> list[list[int]]:
    """Split Z-rows into `workers` contiguous disjoint ranges."""
    n = len(rows)
    w = max(1, int(workers))
    bounds = [i * n // w for i in range(w + 1)]
    return [list(rows[bounds[i] : bounds[i + 1]]) for i in range(w)]


def compute_weight_manifest(weight_paths: Sequence[str | Path]) -> dict[str, dict[str, Any]]:
    """Compute SHA-256 checksums and file sizes for all model weights without basename collisions.

    Fails closed (`FileNotFoundError`) if any weight path does not exist so missing files can never
    silently bypass provenance allowlist verification.
    """
    manifest: dict[str, dict[str, Any]] = {}
    seen_resolved: set[str] = set()
    for wp in weight_paths:
        p = Path(wp)
        if not p.is_file():
            raise FileNotFoundError(f"Weight file not found: {p}")
        rpath = str(p.resolve())
        if rpath in seen_resolved:
            continue
        seen_resolved.add(rpath)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        key = p.name
        if key in manifest:
            key = f"{p.parent.name}/{p.name}"
            idx = 2
            while key in manifest:
                key = f"{p.parent.name}/{p.name}#{idx}"
                idx += 1
        manifest[key] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": h.hexdigest()}
    return manifest


# --------------------------------------------------------------------------- Optional Umbilicus Table


class UmbilicusTable:
    """Loads scroll umbilicus `(z, y, x)` centerline and computes Exception-1 outward unit vectors."""

    def __init__(self, zyx_points: np.ndarray) -> None:
        pts = np.asarray(zyx_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            raise ValueError(f"Expected (N, 3) ZYX umbilicus table, got shape {pts.shape}")
        order = np.argsort(pts[:, 0])
        self.pts = pts[order]

    @classmethod
    def load(cls, path: str | Path) -> "UmbilicusTable":
        p = Path(path)
        if p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                if "control_points" in obj:
                    cp = obj["control_points"]
                    if cp and isinstance(cp[0], dict):
                        # Official Vesuvius umbilicus JSON dict format: {"z": ..., "y": ..., "x": ...}
                        raw_zyx = np.asarray(
                            [[float(c["z"]), float(c["y"]), float(c["x"])] for c in cp],
                            dtype=np.float64,
                        )
                        return cls(raw_zyx)
                    # List-of-lists [x, y, z] -> convert to [z, y, x]
                    raw = np.asarray(cp, dtype=np.float64)
                    return cls(raw[:, [2, 1, 0]])
                pts = obj.get("zyx", obj.get("points", obj.get("umbilicus")))
                if pts and isinstance(pts[0], dict):
                    raw_zyx = np.asarray(
                        [[float(c["z"]), float(c["y"]), float(c["x"])] for c in pts],
                        dtype=np.float64,
                    )
                    return cls(raw_zyx)
                raw = np.asarray(pts, dtype=np.float64)
                order = str(obj.get("coordinate_order", obj.get("order", ""))).lower()
                if order == "xyz" or (
                    order == ""
                    and len(raw) >= 2
                    and np.all(np.diff(raw[:, 2]) >= 0)
                    and not np.all(np.diff(raw[:, 0]) >= 0)
                ):
                    return cls(raw[:, [2, 1, 0]])
                return cls(raw)
            return cls(np.asarray(obj, dtype=np.float64))
        rows: list[list[float]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [tok for tok in s.replace(",", " ").split() if tok]
            if len(parts) >= 3:
                try:
                    # Standard scrollprize umbilicus text files store x, y, z -> convert to z, y, x
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    rows.append([z, y, x])
                except ValueError:
                    continue
        if not rows:
            raise ValueError(f"No valid umbilicus coordinates found in {p}")
        return cls(np.asarray(rows, dtype=np.float64))

    def at_z(self, z: float) -> tuple[float, float]:
        y = float(np.interp(z, self.pts[:, 0], self.pts[:, 1]))
        x = float(np.interp(z, self.pts[:, 0], self.pts[:, 2]))
        return y, x

    def outward_for_crop(self, cz: int, cy: int, cx: int, crop: int) -> tuple[np.ndarray, tuple[float, float]]:
        zc = cz + 0.5 * (crop - 1)
        yc = cy + 0.5 * (crop - 1)
        xc = cx + 0.5 * (crop - 1)
        uy, ux = self.at_z(zc)
        vec = np.array([0.0, yc - uy, xc - ux], dtype=np.float32)
        n = float(np.linalg.norm(vec))
        if n > 1e-6:
            vec /= n
        else:
            vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return vec, (uy - cy, ux - cx)


# --------------------------------------------------------------------------- Volume Source Abstraction


class VolumeSource:
    """Unified read-only 3D uint8 CT volume source (ndarray, .npy, Zarr v2/v3, .vcd3d.zarr, S3)."""

    def __init__(self, array: Any, shape: tuple[int, int, int], *, source_id: str = "") -> None:
        self._arr = array
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.source_id = str(source_id)

    @classmethod
    def from_array(cls, arr: np.ndarray, *, source_id: str = "ndarray") -> "VolumeSource":
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {arr.shape}")
        return cls(arr, tuple(int(s) for s in arr.shape), source_id=source_id)

    @classmethod
    def open(cls, source: str | Path | np.ndarray, *, level: int = 0) -> "VolumeSource":
        if isinstance(source, np.ndarray):
            return cls.from_array(source)
        s = str(source)
        p = Path(s)
        sid = f"{s}::level={level}"
        if p.is_file() and p.suffix.lower() == ".npy":
            arr = np.load(p, mmap_mode="r")
            return cls.from_array(arr, source_id=sid)
        # Pure-Python local Zarr v2 directory fallback when zarr is not installed
        if p.is_dir() and (p / str(level) / ".zarray").is_file():
            try:
                import zarr  # type: ignore

                z = zarr.open(str(p / str(level)), mode="r")
                return cls(z, tuple(int(v) for v in z.shape), source_id=sid)
            except ImportError:
                store = OMEZarrVolumeStore.open_existing(p, level=level)
                return cls(store, store.shape, source_id=sid)
        # General Zarr v2 / Zarr v3 / .vcd3d.zarr / S3 / HTTPS path
        try:
            import zarr  # type: ignore
        except ImportError as exc:
            raise ImportError(
                f"Opening `{s}` requires `zarr` (and `vc-delta3d` + `fsspec` for `.vcd3d.zarr`/S3)."
            ) from exc
        if ".vcd3d.zarr" in s:
            try:
                import vc_delta3d  # noqa: F401  # registers vcd3d codec
            except ImportError as exc:
                raise ImportError(
                    "Opening .vcd3d.zarr volumes requires vc-delta3d>=0.1.0 (pip install vc-delta3d)."
                ) from exc
        open_target = s.rstrip("/") + f"/{level}" if not s.rstrip("/").endswith(f"/{level}") else s
        if s.startswith(("s3://", "http://", "https://")):
            import fsspec  # type: ignore

            fs_map = fsspec.get_mapper(open_target, anon=True)
            z = zarr.open(fs_map, mode="r")
        else:
            z = zarr.open(open_target, mode="r")
        return cls(z, tuple(int(v) for v in z.shape), source_id=sid)

    def read_crop(self, cz: int, cy: int, cx: int, crop: int) -> np.ndarray:
        """Read `(crop, crop, crop)` uint8 subvolume with zero-padding past volume boundaries."""
        d, h, w = self.shape
        out = np.zeros((crop, crop, crop), dtype=np.uint8)
        z0, y0, x0 = max(0, cz), max(0, cy), max(0, cx)
        z1, y1, x1 = min(d, cz + crop), min(h, cy + crop), min(w, cx + crop)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            return out
        block = np.asarray(self._arr[z0:z1, y0:y1, x0:x1])
        if block.dtype != np.uint8:
            block = np.clip(block, 0, 255).astype(np.uint8)
        out[z0 - cz : z1 - cz, y0 - cy : y1 - cy, x0 - cx : x1 - cx] = block
        return out


# --------------------------------------------------------------------------- Pure-Python OME-Zarr v0.4 Writer/Reader


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via PID-scoped temp file + `os.replace` (multi-worker safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_lock_stale(lock_path: Path, stale_lock_sec: float) -> bool:
    """Return True if an `L{kz}.lock` file belongs to a dead same-host PID or exceeded `stale_lock_sec`."""
    now = time.time()
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        info = json.loads(raw) if raw else {}
    except FileNotFoundError:
        return False
    except Exception:
        info = {}
    host = str(info.get("host", ""))
    pid = int(info.get("pid", 0)) if str(info.get("pid", "")).isdigit() else 0
    if host and host == socket.gethostname() and pid > 0:
        # Same-host live PID is NEVER stale regardless of lock age (long multi-thousand-chunk merges!).
        return not _pid_is_alive(pid)
    ts = info.get("ts")
    if isinstance(ts, (int, float)) and math.isfinite(float(ts)):
        age = now - float(ts)
    else:
        try:
            age = now - lock_path.stat().st_mtime
        except FileNotFoundError:
            return False
    return age >= float(stale_lock_sec)


class OMEZarrVolumeStore:
    """Zero-dependency OME-Zarr v0.4 uint8 chunked store (`0/z/y/x`, zlib, full `.zattrs` manifest)."""

    def __init__(
        self,
        root: str | Path,
        shape: tuple[int, int, int],
        chunk: int = 128,
        *,
        level: int = 0,
        voxel_um: float = 9.362,
        metadata: dict[str, Any] | None = None,
        create: bool = True,
        overwrite_metadata: bool = True,
        stale_lock_sec: float = 600.0,
    ) -> None:
        self.root = Path(root)
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.chunk = int(chunk)
        self.level = int(level)
        self.arr_dir = self.root / str(self.level)
        if create:
            self.arr_dir.mkdir(parents=True, exist_ok=True)
            zgroup_p = self.root / ".zgroup"
            zarray_p = self.arr_dir / ".zarray"
            zattrs_p = self.root / ".zattrs"

            def _build_zarray() -> str:
                return json.dumps(
                    {
                        "chunks": [self.chunk, self.chunk, self.chunk],
                        "compressor": {"id": "zlib", "level": 1},
                        "dtype": "|u1",
                        "fill_value": 0,
                        "filters": None,
                        "order": "C",
                        "shape": list(self.shape),
                        "zarr_format": 2,
                        "dimension_separator": "/",
                    },
                    indent=2,
                )

            def _build_zattrs() -> str:
                zattrs: dict[str, Any] = {
                    "multiscales": [
                        {
                            "version": "0.4",
                            "name": "vesuvius_3d_ink",
                            "axes": [
                                {"name": "z", "type": "space", "unit": "micrometer"},
                                {"name": "y", "type": "space", "unit": "micrometer"},
                                {"name": "x", "type": "space", "unit": "micrometer"},
                            ],
                            "datasets": [
                                {
                                    "path": str(self.level),
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [float(voxel_um)] * 3}
                                    ],
                                }
                            ],
                        }
                    ],
                    "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                if metadata:
                    zattrs.update(metadata)
                return json.dumps(zattrs, indent=2, sort_keys=True)

            def _verify_existing_zarray() -> None:
                za = json.loads(zarray_p.read_text(encoding="utf-8"))
                if list(za.get("shape", [])) != list(self.shape) or list(za.get("chunks", [])) != [self.chunk] * 3:
                    raise ValueError(
                        f"Existing OME-Zarr store {zarray_p} has incompatible shape/chunks "
                        f"({za.get('shape')}/{za.get('chunks')}) vs expected ({list(self.shape)}/{[self.chunk]*3})"
                    )
                if metadata and zattrs_p.is_file():
                    ex_attrs = json.loads(zattrs_p.read_text(encoding="utf-8"))
                    sig_keys = (
                        "run_sig",
                        "crop",
                        "step",
                        "core_margin",
                        "blend_mode",
                        "blend_sigma",
                        "u8_gamma",
                        "u8_tone_tau",
                        "region_zyx",
                        "voxel_um",
                        "weights_sha256",
                    )
                    mismatches = [
                        f"{k}: existing={ex_attrs.get(k)!r} vs incoming={metadata.get(k)!r}"
                        for k in sig_keys
                        if k in ex_attrs and k in metadata and ex_attrs.get(k) != metadata.get(k)
                    ]
                    if mismatches:
                        raise ValueError(
                            f"Existing OME-Zarr store {zattrs_p} has incompatible run signature/metadata "
                            f"for resume/shared-worker execution ({'; '.join(mismatches[:4])}). "
                            "Use a fresh --out directory or match the original run settings."
                        )

            if overwrite_metadata:
                _atomic_write_text(zgroup_p, json.dumps({"zarr_format": 2}, indent=2))
                _atomic_write_text(zarray_p, _build_zarray())
                _atomic_write_text(zattrs_p, _build_zattrs())
            elif zgroup_p.is_file() and zarray_p.is_file() and zattrs_p.is_file():
                _verify_existing_zarray()
            else:
                # Multi-worker / resume safe create-if-absent: serialize first-time metadata write via
                # atomic O_CREAT|O_EXCL lock so out-of-order concurrent workers never clobber metadata.
                lk = self.root / ".zarr_meta.lock"
                fd: int | None = None
                deadline = time.time() + 30.0
                while True:
                    if zgroup_p.is_file() and zarray_p.is_file() and zattrs_p.is_file():
                        _verify_existing_zarray()
                        break
                    try:
                        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        break
                    except FileExistsError:
                        if _is_lock_stale(lk, max(0.01, float(stale_lock_sec))):
                            lk.unlink(missing_ok=True)
                            continue
                        if time.time() >= deadline:
                            raise TimeoutError(f"Timed out waiting for OME-Zarr metadata lock {lk}")
                        time.sleep(0.02)
                if fd is not None:
                    try:
                        with os.fdopen(fd, "w") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "pid": os.getpid(),
                                        "host": socket.gethostname(),
                                        "ts": time.time(),
                                    }
                                )
                            )
                        if not zgroup_p.is_file():
                            _atomic_write_text(zgroup_p, json.dumps({"zarr_format": 2}, indent=2))
                        if not zarray_p.is_file():
                            _atomic_write_text(zarray_p, _build_zarray())
                        else:
                            _verify_existing_zarray()
                        if not zattrs_p.is_file():
                            _atomic_write_text(zattrs_p, _build_zattrs())
                    finally:
                        lk.unlink(missing_ok=True)

    @classmethod
    def open_existing(cls, root: str | Path, level: int = 0) -> "OMEZarrVolumeStore":
        p = Path(root)
        za = json.loads((p / str(level) / ".zarray").read_text(encoding="utf-8"))
        return cls(p, tuple(int(v) for v in za["shape"]), chunk=int(za["chunks"][0]), level=level, create=False)

    def _chunk_path(self, kz: int, ky: int, kx: int) -> Path:
        return self.arr_dir / str(kz) / str(ky) / str(kx)

    def write_chunk(self, kz: int, ky: int, kx: int, data_u8: np.ndarray) -> None:
        c = self.chunk
        buf = np.zeros((c, c, c), dtype=np.uint8)
        dz, dy, dx = data_u8.shape
        buf[:dz, :dy, :dx] = data_u8
        p = self._chunk_path(kz, ky, kx)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_bytes(zlib.compress(np.ascontiguousarray(buf).tobytes(), level=1))
        os.replace(tmp, p)

    def read_chunk(self, kz: int, ky: int, kx: int) -> np.ndarray:
        c = self.chunk
        p = self._chunk_path(kz, ky, kx)
        if not p.is_file():
            return np.zeros((c, c, c), dtype=np.uint8)
        raw = zlib.decompress(p.read_bytes())
        return np.frombuffer(raw, dtype=np.uint8).reshape((c, c, c)).copy()

    def write_box(self, box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]], data_u8: np.ndarray) -> None:
        (az, bz), (ay, by_), (ax, bx) = box
        c = self.chunk
        kz, ky, kx = az // c, ay // c, ax // c
        # Fast path when box aligns to chunk origin
        if az == kz * c and ay == ky * c and ax == kx * c and bz <= (kz + 1) * c and by_ <= (ky + 1) * c and bx <= (kx + 1) * c:
            if (bz - az == c or bz == self.shape[0]) and (by_ - ay == c or by_ == self.shape[1]) and (bx - ax == c or bx == self.shape[2]):
                self.write_chunk(kz, ky, kx, data_u8)
                return
        # Read-modify-write for sub-chunk ROI boundaries
        cur = self.read_chunk(kz, ky, kx)
        cur[az - kz * c : bz - kz * c, ay - ky * c : by_ - ky * c, ax - kx * c : bx - kx * c] = data_u8
        self.write_chunk(kz, ky, kx, cur)

    def __getitem__(self, slices: tuple[slice, slice, slice]) -> np.ndarray:
        zs, ys, xs = slices
        z0, z1 = 0 if zs.start is None else int(zs.start), self.shape[0] if zs.stop is None else int(zs.stop)
        y0, y1 = 0 if ys.start is None else int(ys.start), self.shape[1] if ys.stop is None else int(ys.stop)
        x0, x1 = 0 if xs.start is None else int(xs.start), self.shape[2] if xs.stop is None else int(xs.stop)
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        c = self.chunk
        for kz in range(z0 // c, (z1 - 1) // c + 1):
            cz0, cz1 = max(z0, kz * c), min(z1, (kz + 1) * c)
            for ky in range(y0 // c, (y1 - 1) // c + 1):
                cy0, cy1 = max(y0, ky * c), min(y1, (ky + 1) * c)
                for kx in range(x0 // c, (x1 - 1) // c + 1):
                    cx0, cx1 = max(x0, kx * c), min(x1, (kx + 1) * c)
                    chk = self.read_chunk(kz, ky, kx)
                    out[cz0 - z0 : cz1 - z0, cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = chk[
                        cz0 - kz * c : cz1 - kz * c,
                        cy0 - ky * c : cy1 - ky * c,
                        cx0 - kx * c : cx1 - kx * c,
                    ]
        return out


# --------------------------------------------------------------------------- Spill Codec & Chunk Accumulator


class _SpillCodec:
    def __init__(self) -> None:
        try:
            from numcodecs import Blosc  # type: ignore

            self._blosc = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
        except Exception:
            self._blosc = None

    def encode(self, arr: np.ndarray) -> bytes:
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        if self._blosc is not None:
            return bytes(self._blosc.encode(raw))
        return zlib.compress(raw, level=1)

    def decode(self, blob: bytes, shape: tuple[int, ...]) -> np.ndarray:
        raw = self._blosc.decode(blob) if self._blosc is not None else zlib.decompress(blob)
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()


_SPILL_CODEC = _SpillCodec()


class _ChunkAcc:
    __slots__ = ("acc", "wsum", "sp", "sw", "last", "dirty")

    def __init__(self, shape: tuple[int, int, int], slots: bool) -> None:
        self.acc = np.zeros(shape, dtype=np.float32)
        self.wsum = np.zeros(shape, dtype=np.float32)
        self.sp = np.zeros((4,) + shape, dtype=np.float32) if slots else None
        self.sw = np.zeros((4,) + shape, dtype=np.float32) if slots else None
        self.last = -1
        self.dirty = False

    def nbytes(self) -> int:
        return self.acc.nbytes * 2 + (self.sp.nbytes * 2 if self.sp is not None else 0)

    def save(self, path: Path) -> None:
        arrs = [self.acc, self.wsum] + ([self.sp, self.sw] if self.sp is not None else [])
        blobs = [_SPILL_CODEC.encode(a) for a in arrs]
        header = (
            json.dumps(
                {
                    "shape": list(self.acc.shape),
                    "slots": self.sp is not None,
                    "last": int(self.last),
                    "sizes": [len(b) for b in blobs],
                }
            ).encode("utf-8")
            + b"\n"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            f.write(header)
            for b in blobs:
                f.write(b)
            f.flush()
        os.replace(tmp, path)
        self.dirty = False

    @staticmethod
    def load(path: Path) -> "_ChunkAcc":
        data = path.read_bytes()
        nl = data.index(b"\n")
        h = json.loads(data[:nl].decode("utf-8"))
        off = nl + 1
        shape = tuple(int(v) for v in h["shape"])
        st = _ChunkAcc(shape, bool(h["slots"]))
        arrs = []
        for idx, sz in enumerate(h["sizes"]):
            arr_shape = ((4,) + shape) if idx >= 2 else shape
            arrs.append(_SPILL_CODEC.decode(data[off : off + sz], arr_shape))
            off += sz
        st.acc, st.wsum = arrs[0], arrs[1]
        if h["slots"]:
            st.sp, st.sw = arrs[2], arrs[3]
        st.last = int(h["last"])
        return st


def apply_u8_export_curve(
    prob: np.ndarray,
    *,
    u8_gamma: float = 1.0,
    u8_tone_tau: float = 0.0,
) -> np.ndarray:
    """Apply optional strictly monotonic post-blend display encoding before `uint8` quantization.

    Applied strictly AFTER `float32` overlap blending (`acc / wsum`):
      1. If `u8_tone_tau > 0`: `p = p * (1 + tau) / (p + tau)` (matches `peel_first_3d.py`, `[0, 1] -> [0, 1]`).
      2. If `u8_gamma != 1.0`: `p = np.power(np.clip(p, 0.0, 1.0), u8_gamma)`.
    Returns `prob` unchanged when `u8_tone_tau == 0.0` and `u8_gamma == 1.0` (exact bit-identity).
    """
    tau = float(u8_tone_tau)
    gamma = float(u8_gamma)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"u8_tone_tau must be finite and >= 0.0, got {u8_tone_tau}")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"u8_gamma must be finite and > 0.0, got {u8_gamma}")
    if tau == 0.0 and gamma == 1.0:
        return prob
    out = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    if tau > 0.0:
        out = np.clip(out * (1.0 + tau) / (out + tau), 0.0, 1.0)
    if gamma != 1.0:
        out = np.clip(np.power(out, gamma, dtype=np.float32), 0.0, 1.0)
    return out


def simulate_u8_f32(
    prob: np.ndarray,
    *,
    u8_gamma: float = 1.0,
    u8_tone_tau: float = 0.0,
) -> np.ndarray:
    """Simulate exact `uint8` OME-Zarr export + `/255.0` readback while preserving `NaN` entries."""
    arr = np.asarray(prob, dtype=np.float32)
    fin = np.isfinite(arr)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    if fin.any():
        curved = apply_u8_export_curve(arr[fin], u8_gamma=u8_gamma, u8_tone_tau=u8_tone_tau)
        q_u8 = np.clip(np.rint(np.clip(curved, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        out[fin] = q_u8.astype(np.float32) / 255.0
    return out


def _finalize_u8(
    acc: np.ndarray,
    wsum: np.ndarray,
    *,
    u8_gamma: float = 1.0,
    u8_tone_tau: float = 0.0,
) -> np.ndarray:
    out = np.zeros_like(acc, dtype=np.float32)
    nz = wsum > 0.0
    out[nz] = acc[nz] / np.maximum(wsum[nz], 1e-6)
    if u8_tone_tau > 0.0 or u8_gamma != 1.0:
        out[nz] = apply_u8_export_curve(out[nz], u8_gamma=u8_gamma, u8_tone_tau=u8_tone_tau)
    return np.clip(np.rint(out * 255.0), 0.0, 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- Single-Pass Seamless Runner


class SinglePassVolumeRunner:
    """Exact single-pass whole-volume or z-ROI inference with LRU spill, multi-GPU sharding & resume.

    When `skip_empty_crops=True` (default), strictly all-zero CT crops (`not ct_crop.any()`) bypass
    `predictor.predict_crop` while still advancing chunk completion and resume state; this assumes
    predictors emit `valid_dhw == 0` wherever `ct_u8 == 0` (true for all shipped predictors).
    """

    def __init__(
        self,
        volume: VolumeSource,
        out_dir: str | Path,
        predictor: CropPredictor3D,
        *,
        voxel_um: float = 9.362,
        crop: int = 256,
        step: int = 128,
        chunk: int = 128,
        blend_sigma: float | None = None,
        z_range: tuple[int, int] | None = None,
        y_range: tuple[int, int] | None = None,
        x_range: tuple[int, int] | None = None,
        umbilicus: UmbilicusTable | None = None,
        worker: int = 0,
        workers: int = 1,
        acc_ram_gb: float = 8.0,
        ckpt_crops: int = 32,
        weight_manifest: dict[str, Any] | None = None,
        u8_gamma: float = 1.0,
        u8_tone_tau: float = 0.0,
        stale_lock_sec: float = 600.0,
        skip_empty_crops: bool = True,
    ) -> None:
        crop_i = int(crop)
        step_i = int(step)
        chunk_i = int(chunk)
        worker_i = int(worker)
        workers_i = int(workers)
        if crop_i <= 0:
            raise ValueError(f"crop must be > 0, got {crop}")
        if step_i <= 0:
            raise ValueError(f"step must be > 0, got {step}")
        if step_i >= crop_i:
            raise ValueError(f"step must be < crop to guarantee overlap (got step={step_i}, crop={crop_i})")
        if chunk_i <= 0:
            raise ValueError(f"chunk must be > 0, got {chunk}")
        if workers_i <= 0 or not (0 <= worker_i < workers_i):
            raise ValueError(f"Invalid worker/workers: worker={worker_i}, workers={workers_i}")
        if workers_i > 1 and crop_i > 2 * step_i:
            raise ValueError(f"Multi-worker single-pass requires crop <= 2 * step (got {crop_i}, {step_i})")
        if not math.isfinite(float(u8_gamma)) or float(u8_gamma) <= 0.0:
            raise ValueError(f"u8_gamma must be finite and > 0.0, got {u8_gamma}")
        if not math.isfinite(float(u8_tone_tau)) or float(u8_tone_tau) < 0.0:
            raise ValueError(f"u8_tone_tau must be finite and >= 0.0, got {u8_tone_tau}")
        self.volume = volume
        self.out_dir = Path(out_dir)
        self.predictor = predictor
        self.voxel_um = float(voxel_um)
        self.crop = crop_i
        self.step = step_i
        self.chunk = chunk_i
        self.u8_gamma = float(u8_gamma)
        self.u8_tone_tau = float(u8_tone_tau)
        self.stale_lock_sec = max(0.01, float(stale_lock_sec))
        self.skip_empty_crops = bool(skip_empty_crops)
        raw_margin = max(0, int(getattr(predictor, "core_margin", 0)))
        if raw_margin > 0 and self.crop <= 128 and self.crop - 2 * raw_margin <= self.step:
            self.core_margin = min(raw_margin, 16)
        else:
            self.core_margin = raw_margin
        if blend_sigma is not None:
            bs_f = float(blend_sigma)
            if not math.isfinite(bs_f) or bs_f <= 0.0:
                raise ValueError(f"blend_sigma must be finite and > 0.0, got {blend_sigma!r}")
            self.blend_sigma = bs_f
        else:
            self.blend_sigma = 48.0 * (float(crop_i) / 256.0)
        if self.core_margin > 0:
            self.blend_mode = "core_cosine"
            self.blend_win = make_core_cosine_blend_window(self.crop, margin=self.core_margin, step=self.step)
        else:
            self.blend_mode = "gaussian"
            self.blend_win = make_gaussian_blend_window(self.crop, self.blend_sigma)
        self.umbilicus = umbilicus
        self.worker = worker_i
        self.workers = workers_i
        self.acc_ram_bytes = max(1, int(float(acc_ram_gb) * 1e9))
        self.ckpt_crops = max(1, int(ckpt_crops))
        self.weight_manifest = weight_manifest or {}

        def _validate_axis_range(name: str, rng: tuple[int, int] | None, dim: int) -> tuple[int, int]:
            if rng is not None:
                lo_r, hi_r = int(rng[0]), int(rng[1])
                if hi_r <= lo_r:
                    raise ValueError(f"Invalid {name}_range={rng!r}: require end > start")
                lo_c, hi_c = max(0, lo_r), min(dim, hi_r)
            else:
                lo_c, hi_c = 0, dim
            if hi_c <= lo_c:
                raise ValueError(
                    f"Empty clamped {name} region [{lo_c}, {hi_c}) for volume dim={dim} (from {name}_range={rng!r})"
                )
            return lo_c, hi_c

        d, h, w = self.volume.shape
        z0, z1 = _validate_axis_range("z", z_range, d)
        y0, y1 = _validate_axis_range("y", y_range, h)
        x0, x1 = _validate_axis_range("x", x_range, w)
        self.region = (z0, y0, x0, z1, y1, x1)

        self.zs = global_crop_starts(z0, z1, self.crop, self.step, core_margin=self.core_margin)
        self.ys = global_crop_starts(y0, y1, self.crop, self.step, core_margin=self.core_margin)
        self.xs = global_crop_starts(x0, x1, self.crop, self.step, core_margin=self.core_margin)

        self.parts = split_z_rows(self.zs, self.workers)
        self.rows = self.parts[self.worker]
        self.row_owner = {r: wi for wi, part in enumerate(self.parts) for r in part}
        self.slot_row = self.rows[0] if self.rows and self.rows[0] != self.zs[0] else None

        self.ny, self.nx = len(self.ys), len(self.xs)
        self.yi = {v: i for i, v in enumerate(self.ys)}
        self.xi = {v: i for i, v in enumerate(self.xs)}
        self.ri = {v: i for i, v in enumerate(self.rows)}

        umb_hash = (
            hashlib.sha256(self.umbilicus.pts.tobytes()).hexdigest()[:12]
            if self.umbilicus is not None
            else "none"
        )
        pred_cfg: Any = (
            self.predictor.config_signature()
            if hasattr(self.predictor, "config_signature") and callable(self.predictor.config_signature)
            else {
                k: v
                for k, v in vars(self.predictor).items()
                if not k.startswith("_") and isinstance(v, (bool, int, float, str))
            }
        )
        run_sig = json.dumps(
            {
                "source_id": getattr(self.volume, "source_id", ""),
                "volume_shape": list(self.volume.shape),
                "voxel_um": round(self.voxel_um, 6),
                "region": list(self.region),
                "crop": self.crop,
                "step": self.step,
                "chunk": self.chunk,
                "workers": self.workers,
                "core_margin": self.core_margin,
                "blend_mode": self.blend_mode,
                "blend_sigma": self.blend_sigma,
                "u8_gamma": round(self.u8_gamma, 6),
                "u8_tone_tau": round(self.u8_tone_tau, 6),
                "predictor": self.predictor.name,
                "predictor_config": pred_cfg,
                "preferred_slab_offsets": list(self.predictor.preferred_slab_offsets),
                "weights_sha256": {k: v["sha256"] for k, v in sorted(self.weight_manifest.items())},
                "umbilicus_hash": umb_hash,
                **({"skip_empty_crops": False} if not self.skip_empty_crops else {}),
            },
            sort_keys=True,
        )
        self.run_key = hashlib.sha256(run_sig.encode("utf-8")).hexdigest()[:16]
        self.sp_dir = self.out_dir / ".sp_cache" / self.run_key
        self.wdir = self.sp_dir / f"w{self.worker}"
        self.mdir = self.sp_dir / "merge"

        self.cache: OrderedDict[tuple[int, int, int], _ChunkAcc] = OrderedDict()
        self.cache_bytes = 0

    def _ordinal(self, cz: int, cy: int, cx: int) -> int:
        return (self.ri[cz] * self.ny + self.yi[cy]) * self.nx + self.xi[cx]

    def _axis_chunks(self, lo: int, hi: int, a: int, b: int) -> range:
        a_c, b_c = max(a, lo), min(b, hi)
        if a_c >= b_c:
            return range(0)
        return range(a_c // self.chunk, (b_c - 1) // self.chunk + 1)

    def _chunk_box(self, k: tuple[int, int, int]) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        z0, y0, x0, z1, y1, x1 = self.region
        lo, hi = (z0, y0, x0), (z1, y1, x1)
        return tuple(
            (max(k[i] * self.chunk, lo[i]), min((k[i] + 1) * self.chunk, hi[i])) for i in range(3)
        )  # type: ignore[return-value]

    def _chunk_info(self, k: tuple[int, int, int]) -> tuple[int | None, bool, list[int]]:
        (az, bz), (ay, by_), (ax, bx) = self._chunk_box(k)
        rz = global_crop_starts(az, bz, self.crop, self.step, core_margin=self.core_margin)
        mine = [r for r in rz if r in self.ri]
        owners: list[int] = []
        for r in rz:
            ow = self.row_owner.get(r)
            if ow is not None and ow not in owners:
                owners.append(ow)
        if not mine:
            return None, len(owners) > 1, owners
        ly = global_crop_starts(ay, by_, self.crop, self.step, core_margin=self.core_margin)[-1]
        lx = global_crop_starts(ax, bx, self.crop, self.step, core_margin=self.core_margin)[-1]
        return self._ordinal(mine[-1], ly, lx), len(owners) > 1, owners

    def _acc_path(self, k: tuple[int, int, int], wdir: Path | None = None) -> Path:
        return (wdir or self.wdir) / f"c_{k[0]}_{k[1]}_{k[2]}.acc"

    def _get_acc(self, k: tuple[int, int, int]) -> _ChunkAcc:
        st = self.cache.get(k)
        if st is not None:
            self.cache.move_to_end(k)
            return st
        p = self._acc_path(k)
        if p.is_file():
            st = _ChunkAcc.load(p)
        else:
            (az, bz), (ay, by_), (ax, bx) = self._chunk_box(k)
            ov = self.crop - self.step
            slots = self.slot_row is not None and az < self.slot_row + ov and bz > self.slot_row
            st = _ChunkAcc((bz - az, by_ - ay, bx - ax), slots)
        self.cache[k] = st
        self.cache_bytes += st.nbytes()
        self._evict()
        return st

    def _drop_acc(self, k: tuple[int, int, int]) -> None:
        st = self.cache.pop(k, None)
        if st is not None:
            self.cache_bytes -= st.nbytes()

    def _evict(self) -> None:
        while self.cache_bytes > self.acc_ram_bytes and len(self.cache) > 1:
            k, st = self.cache.popitem(last=False)
            self.cache_bytes -= st.nbytes()
            if st.dirty:
                st.save(self._acc_path(k))

    def _flush_all(self) -> None:
        for k, st in self.cache.items():
            if st.dirty:
                st.save(self._acc_path(k))

    def _add_crop(self, ordinal: int, cz: int, cy: int, cx: int, p_wt: np.ndarray, wt: np.ndarray) -> None:
        z0, y0, x0, z1, y1, x1 = self.region
        c = self.crop
        for kz in self._axis_chunks(z0, z1, cz, cz + c):
            for ky in self._axis_chunks(y0, y1, cy, cy + c):
                for kx in self._axis_chunks(x0, x1, cx, cx + c):
                    k = (kz, ky, kx)
                    (az, bz), (ay, by_), (ax, bx) = self._chunk_box(k)
                    a = (max(cz, az), max(cy, ay), max(cx, ax))
                    b = (min(cz + c, bz), min(cy + c, by_), min(cx + c, bx))
                    if any(u >= v for u, v in zip(a, b)):
                        continue
                    sub_wt = wt[a[0] - cz : b[0] - cz, a[1] - cy : b[1] - cy, a[2] - cx : b[2] - cx]
                    if not sub_wt.any():
                        continue
                    st = self._get_acc(k)
                    if st.last >= ordinal:
                        continue  # Already accumulated before resume!

                    pieces: list[tuple[tuple[int, int, int], tuple[int, int, int], int | None]] = [(a, b, None)]
                    if cz == self.slot_row:
                        ov = self.crop - self.step
                        zm = cz + ov
                        pieces = []
                        if a[0] < zm:
                            ym, xm = cy + ov, cx + ov
                            for byi, (ya, yb) in ((1, (a[1], min(b[1], ym))), (0, (max(a[1], ym), b[1]))):
                                for bxi, (xa, xb) in ((1, (a[2], min(b[2], xm))), (0, (max(a[2], xm), b[2]))):
                                    if ya < yb and xa < xb:
                                        pieces.append(((a[0], ya, xa), (min(b[0], zm), yb, xb), 2 * byi + bxi))
                        if b[0] > zm:
                            pieces.append(((max(a[0], zm), a[1], a[2]), b, None))

                    for pa, pb, slot in pieces:
                        cs = (
                            slice(pa[0] - cz, pb[0] - cz),
                            slice(pa[1] - cy, pb[1] - cy),
                            slice(pa[2] - cx, pb[2] - cx),
                        )
                        ks = (
                            slice(pa[0] - az, pb[0] - az),
                            slice(pa[1] - ay, pb[1] - ay),
                            slice(pa[2] - ax, pb[2] - ax),
                        )
                        if slot is None:
                            st.acc[ks] += p_wt[cs]
                            st.wsum[ks] += wt[cs]
                        else:
                            assert st.sp is not None and st.sw is not None
                            st.sp[slot][ks] += p_wt[cs]
                            st.sw[slot][ks] += wt[cs]
                    st.last = ordinal
                    st.dirty = True

    def _complete_chunk(self, k: tuple[int, int, int], boundary: bool, store: OMEZarrVolumeStore) -> bool:
        st = self.cache.get(k)
        if st is None:
            p = self._acc_path(k)
            if not p.is_file():
                return False
            st = _ChunkAcc.load(p)
        if boundary:
            st.save(self._acc_path(k))
            self._drop_acc(k)
            return False
        ink_u8 = _finalize_u8(
            st.acc, st.wsum, u8_gamma=self.u8_gamma, u8_tone_tau=self.u8_tone_tau
        )
        store.write_box(self._chunk_box(k), ink_u8)
        self._drop_acc(k)
        return True

    def _merge_boundaries(self, store: OMEZarrVolumeStore) -> dict[str, int]:
        if self.workers <= 1:
            return {"layers_merged": 0, "chunks_merged": 0}
        z0, y0, x0, z1, y1, x1 = self.region
        layers = sorted({kz for r in self.zs for kz in self._axis_chunks(z0, z1, r, r + self.crop)})
        merged_layers = 0
        merged_chunks = 0
        for kz in layers:
            _, is_bnd, owners = self._chunk_info((kz, y0 // self.chunk, x0 // self.chunk))
            if not is_bnd:
                continue
            mk = self.mdir / f"L{kz}.merged"
            if mk.is_file():
                continue
            if not all((self.sp_dir / f"w{ow}" / "done.json").is_file() for ow in owners):
                continue
            lk = self.mdir / f"L{kz}.lock"
            fd: int | None = None
            for _attempt in range(2):
                try:
                    fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    if _attempt == 0 and _is_lock_stale(lk, self.stale_lock_sec):
                        lk.unlink(missing_ok=True)
                        continue
                    fd = None
                    break
            if fd is None:
                continue
            try:
                lock_payload = lambda: json.dumps(
                    {
                        "worker": self.worker,
                        "pid": os.getpid(),
                        "host": socket.gethostname(),
                        "ts": time.time(),
                    }
                )
                with os.fdopen(fd, "w") as f:
                    f.write(lock_payload())
                if mk.is_file():
                    continue
                used_files: list[Path] = []
                chunks_in_layer = 0
                already_merged = False
                for ky in sorted({ky for v in self.ys for ky in self._axis_chunks(y0, y1, v, v + self.crop)}):
                    if already_merged:
                        break
                    for kx in sorted({kx for v in self.xs for kx in self._axis_chunks(x0, x1, v, v + self.crop)}):
                        if mk.is_file():
                            already_merged = True
                            break
                        k = (kz, ky, kx)
                        sts: list[_ChunkAcc] = []
                        for ow in owners:
                            fp = self._acc_path(k, self.sp_dir / f"w{ow}")
                            if fp.is_file():
                                sts.append(_ChunkAcc.load(fp))
                                used_files.append(fp)
                        if not sts:
                            continue
                        acc = np.zeros_like(sts[0].acc)
                        wsum = np.zeros_like(sts[0].wsum)
                        for st in sts:
                            if st.sp is not None and st.sw is not None:
                                for s_idx in range(4):
                                    acc += st.sp[s_idx]
                                    wsum += st.sw[s_idx]
                            acc += st.acc
                            wsum += st.wsum
                        store.write_box(
                            self._chunk_box(k),
                            _finalize_u8(acc, wsum, u8_gamma=self.u8_gamma, u8_tone_tau=self.u8_tone_tau),
                        )
                        merged_chunks += 1
                        chunks_in_layer += 1
                        if chunks_in_layer % 32 == 0:
                            try:
                                _atomic_write_text(lk, lock_payload())
                            except OSError:
                                pass
                if not already_merged and not mk.is_file():
                    tmp = self.mdir / f".L{kz}.{os.getpid()}.tmp"
                    tmp.write_text(json.dumps({"layer": kz, "owners": owners, "by": self.worker}), encoding="utf-8")
                    os.replace(tmp, mk)
                    for fp in used_files:
                        fp.unlink(missing_ok=True)
                    merged_layers += 1
            finally:
                lk.unlink(missing_ok=True)
        return {"layers_merged": merged_layers, "chunks_merged": merged_chunks}

    def run(
        self,
        *,
        resume: bool = False,
        stop_after_crops: int | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute single-pass inference, writing an OME-Zarr v0.4 volume to `out_dir`."""
        t0 = time.time()
        meta = {
            "run_sig": self.run_key,
            "predictor": self.predictor.name,
            "predictor_config_signature": (
                self.predictor.config_signature() if hasattr(self.predictor, "config_signature") else None
            ),
            "preferred_slab_offsets": list(self.predictor.preferred_slab_offsets),
            "voxel_um": round(self.voxel_um, 6),
            "crop": self.crop,
            "step": self.step,
            "core_margin": self.core_margin,
            "blend_mode": self.blend_mode,
            "blend_sigma": self.blend_sigma,
            "u8_gamma": self.u8_gamma,
            "u8_tone_tau": self.u8_tone_tau,
            "region_zyx": list(self.region),
            "weights_sha256": self.weight_manifest,
        }
        if not resume:
            if self.workers > 1 and self.mdir.is_dir():
                z0_m, y0_m, x0_m, z1_m, _, _ = self.region
                all_layers = sorted({kz for r in self.zs for kz in self._axis_chunks(z0_m, z1_m, r, r + self.crop)})
                my_bnd_kzs: set[int] = set()
                other_bnd_kzs: set[int] = set()
                for kz in all_layers:
                    _, is_bnd, owners = self._chunk_info((kz, y0_m // self.chunk, x0_m // self.chunk))
                    if not is_bnd:
                        continue
                    if self.worker in owners:
                        my_bnd_kzs.add(kz)
                    else:
                        other_bnd_kzs.add(kz)
                stale_markers: list[Path] = []
                for pat in ("L*.merged", "L*.done"):
                    for mp in sorted(self.mdir.glob(pat)):
                        stem = mp.stem
                        try:
                            kz_m = int(stem[1:]) if stem.startswith("L") else None
                        except ValueError:
                            kz_m = None
                        if kz_m is None or kz_m in my_bnd_kzs or kz_m not in other_bnd_kzs:
                            stale_markers.append(mp)
                if stale_markers:
                    names = ", ".join(p.name for p in stale_markers[:6])
                    raise FileExistsError(
                        f"Stale multi-worker merge markers ({names}) already exist in {self.mdir} "
                        f"with resume=False (workers={self.workers}). Pass --resume to continue an "
                        f"existing run, or specify a fresh --out directory."
                    )
            if self.wdir.exists():
                shutil.rmtree(self.wdir)
            # NEVER wipe shared `out_dir/0` or `mdir` when workers > 1 (avoids Worker-0 rmtree race
            # deleting sibling workers' already-written chunks during parallel multi-GPU launches!).
            if self.workers == 1:
                if self.mdir.exists():
                    shutil.rmtree(self.mdir)
                level0_dir = self.out_dir / "0"
                if level0_dir.exists():
                    shutil.rmtree(level0_dir)
        store = OMEZarrVolumeStore(
            self.out_dir,
            self.volume.shape,
            chunk=self.chunk,
            voxel_um=self.voxel_um,
            metadata=meta,
            create=True,
            overwrite_metadata=(self.workers == 1 and not resume),
            stale_lock_sec=self.stale_lock_sec,
        )
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.mdir.mkdir(parents=True, exist_ok=True)

        done_f = self.wdir / "done.json"
        if resume and done_f.is_file():
            res = json.loads(done_f.read_text(encoding="utf-8"))
            res["resumed_done"] = True
            res["merge"] = self._merge_boundaries(store)
            return res

        prog_f = self.wdir / "progress.json"
        prog = json.loads(prog_f.read_text(encoding="utf-8")) if resume and prog_f.is_file() else {"ord": -1}
        p0 = int(prog["ord"])

        # Precompute completion schedule: ordinal -> chunks whose last crop of this worker it is
        z0, y0, x0, z1, y1, x1 = self.region
        comp: dict[int, list[tuple[int, int, int]]] = {}
        bnd: dict[tuple[int, int, int], bool] = {}
        if self.rows:
            kzs = sorted({kz for r in self.rows for kz in self._axis_chunks(z0, z1, r, r + self.crop)})
            kys = sorted({ky for v in self.ys for ky in self._axis_chunks(y0, y1, v, v + self.crop)})
            kxs = sorted({kx for v in self.xs for kx in self._axis_chunks(x0, x1, v, v + self.crop)})
            for kz in kzs:
                for ky in kys:
                    for kx in kxs:
                        last_o, is_b, _ = self._chunk_info((kz, ky, kx))
                        if last_o is not None:
                            comp.setdefault(last_o, []).append((kz, ky, kx))
                            bnd[(kz, ky, kx)] = is_b

        pending_unlink: list[tuple[int, Path]] = []

        def _checkpoint(ord_done: int, crops_done: int, skipped_empty: int) -> None:
            self._flush_all()
            tmp = self.wdir / ".progress.tmp"
            tmp.write_text(
                json.dumps(
                    {
                        "ord": int(ord_done),
                        "crops": int(crops_done),
                        "crops_skipped_empty": int(skipped_empty),
                    }
                ),
                encoding="utf-8",
            )
            os.replace(tmp, prog_f)
            keep: list[tuple[int, Path]] = []
            for po, fp in pending_unlink:
                if po <= ord_done:
                    fp.unlink(missing_ok=True)
                else:
                    keep.append((po, fp))
            pending_unlink[:] = keep

        crops_run = int(prog.get("crops", 0))
        crops_skipped_empty = int(prog.get("crops_skipped_empty", 0))
        crops_this_call = 0
        total_crops = len(self.rows) * self.ny * self.nx
        last_cb_crops = -1
        o_last = p0
        interrupted = False

        def _emit_progress(row_cz: int) -> None:
            nonlocal last_cb_crops
            if progress_cb is None or crops_run == last_cb_crops:
                return
            last_cb_crops = crops_run
            progress_cb(
                {
                    "worker": self.worker,
                    "workers": self.workers,
                    "row": row_cz,
                    "crops": crops_run,
                    "crops_this_call": crops_this_call,
                    "total_crops": total_crops,
                    "crops_skipped_empty": crops_skipped_empty,
                    "sec": round(time.time() - t0, 2),
                }
            )

        for ri, cz in enumerate(self.rows):
            if interrupted:
                break
            row_end = ri * self.ny * self.nx + self.ny * self.nx - 1
            if row_end <= p0:
                continue
            for cy in self.ys:
                if interrupted:
                    break
                for cx in self.xs:
                    o = self._ordinal(cz, cy, cx)
                    if o <= p0:
                        continue
                    ct_crop = self.volume.read_crop(cz, cy, cx, self.crop)
                    if self.skip_empty_crops and not ct_crop.any():
                        crops_skipped_empty += 1
                    else:
                        outward = None
                        umb_local = None
                        if self.umbilicus is not None:
                            outward, umb_local = self.umbilicus.outward_for_crop(cz, cy, cx, self.crop)
                        pred = self.predictor.predict_crop(
                            CropInput(
                                ct_u8=ct_crop,
                                voxel_um=self.voxel_um,
                                outward_zyx=outward,
                                umbilicus_local_yx=umb_local,
                            )
                        )
                        prob_np = pred.prob_dhw.detach().cpu().numpy().astype(np.float32, copy=False)
                        val_np = pred.valid_dhw.detach().cpu().numpy().astype(np.float32, copy=False)
                        if not (np.isfinite(prob_np).all() and np.isfinite(val_np).all()):
                            raise FloatingPointError(
                                f"Non-finite CropPrediction returned by {self.predictor.name} at crop {(cz, cy, cx)}"
                            )
                        if val_np.any():
                            wt = val_np * self.blend_win
                            if wt.any():
                                self._add_crop(o, cz, cy, cx, prob_np * wt, wt)

                    for k in comp.get(o, ()):
                        wrote = self._complete_chunk(k, bnd[k], store)
                        if wrote:
                            pending_unlink.append((o, self._acc_path(k)))

                    o_last = o
                    crops_run += 1
                    crops_this_call += 1
                    if crops_this_call % self.ckpt_crops == 0:
                        _checkpoint(o_last, crops_run, crops_skipped_empty)
                        _emit_progress(cz)
                    if stop_after_crops is not None and crops_this_call >= int(stop_after_crops):
                        _checkpoint(o_last, crops_run, crops_skipped_empty)
                        interrupted = True
                        break
            _emit_progress(cz)

        if interrupted:
            return {
                "worker": self.worker,
                "completed": False,
                "crops": crops_run,
                "crops_skipped_empty": crops_skipped_empty,
                "last_ord": o_last,
                "out_dir": str(self.out_dir),
            }

        _checkpoint(o_last, crops_run, crops_skipped_empty)
        res: dict[str, Any] = {
            "worker": self.worker,
            "workers": self.workers,
            "completed": True,
            "crops": crops_run,
            "crops_skipped_empty": crops_skipped_empty,
            "region": list(self.region),
            "sec": round(time.time() - t0, 2),
            "out_dir": str(self.out_dir),
        }
        tmp_done = self.wdir / ".done.tmp"
        tmp_done.write_text(json.dumps(res, indent=2), encoding="utf-8")
        os.replace(tmp_done, done_f)
        res["merge"] = self._merge_boundaries(store)
        return res
