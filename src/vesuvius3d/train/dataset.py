"""Canonical shard schema (`ShardDatasetSpec`), chirality-preserving augmentations, and scroll-balanced sampling.

Shared contract between `vesuvius3d.data.harvest_shards` (writer) and
`vesuvius3d.train.train_localized_v5` (reader):
  - `ct_nat`: `(K, H, W)` uint8, ordered `verso -> recto` (K >= 21 for V5)
  - `ct_ssr`: optional `(K, H, W)` uint8 (Fresnel-deconvolved CT, same shape)
  - `ink_mask`: `(H, W)` uint8 with canonical label codes:
      * 0 = ignore
      * 1 = ink
      * 2 = sheet_bg (confirmed non-ink papyrus)
      * 3 = air_gap / crack / cavity (hard-negative FP source!)
  - `centerline`: optional `(H, W)` uint8 (`>0` = medial ink spine for PU / clDice)
  - `d_off`: float32 (surface offset relative to true recto; 0.0 when centered)
  - `scroll`: str (canonical scroll ID for multi-scroll balancing & leak auditing)

Chirality invariant:
  Greek papyrus strokes and papyrus recto/verso fiber layup are chiral.
  H/V mirror flips are NEVER applied; only `rot180`, mild intensity/gamma/noise
  jitter, continuous axial `d_off` resampling, and explicit layer-order reversal
  (strictly for `pol_head` & reverse-face hard-negative supervision) are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import tarfile
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from vesuvius3d.readers.koine_planar import fast_mad

CLASS_IGNORE: int = 0
CLASS_INK: int = 1
CLASS_SHEET_BG: int = 2
CLASS_AIR_CRACK: int = 3


@dataclass(frozen=True)
class ShardDatasetSpec:
    """Canonical on-disk & in-memory schema for 21-layer rectified training shards."""

    ct_nat: np.ndarray  # (K, H, W) uint8, verso -> recto
    ink_mask: np.ndarray  # (H, W) uint8 in {0:ignore, 1:ink, 2:sheet_bg, 3:air_gap/crack}
    d_off: float = 0.0  # float32 initial offset (true recto sits at -d_off)
    scroll: str = "unknown"
    ct_ssr: np.ndarray | None = None  # optional (K, H, W) uint8
    centerline: np.ndarray | None = None  # optional (H, W) uint8 (>0 = ink centerline)
    shard_id: str = ""

    def __post_init__(self) -> None:
        if self.ct_nat.ndim != 3:
            raise ValueError(f"ct_nat must be 3D (K, H, W), got {self.ct_nat.shape}")
        if self.ink_mask.shape != self.ct_nat.shape[1:]:
            raise ValueError(
                f"ink_mask shape {self.ink_mask.shape} != ct_nat spatial shape {self.ct_nat.shape[1:]}"
            )
        if self.ct_ssr is not None and self.ct_ssr.shape != self.ct_nat.shape:
            raise ValueError(f"ct_ssr shape {self.ct_ssr.shape} != ct_nat shape {self.ct_nat.shape}")
        if self.centerline is not None and self.centerline.shape != self.ink_mask.shape:
            raise ValueError(
                f"centerline shape {self.centerline.shape} != ink_mask shape {self.ink_mask.shape}"
            )


def save_shard_npz(path: str | Path, spec: ShardDatasetSpec, compressed: bool = False) -> Path:
    """Save a `ShardDatasetSpec` to a `.npz` file readable by `SlabShardDataset`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "ct_nat": np.asarray(spec.ct_nat, dtype=np.uint8),
        "ink_mask": np.asarray(spec.ink_mask, dtype=np.uint8),
        "d_off": np.float32(spec.d_off),
        "scroll": np.asarray(str(spec.scroll)),
        "shard_id": np.asarray(str(spec.shard_id or p.stem)),
    }
    if spec.ct_ssr is not None:
        payload["ct_ssr"] = np.asarray(spec.ct_ssr, dtype=np.uint8)
    if spec.centerline is not None:
        payload["centerline"] = np.asarray(spec.centerline, dtype=np.uint8)
    saver = np.savez_compressed if compressed else np.savez
    saver(p, **payload)
    return p


_TAR_FD_CACHE: dict[tuple[int, str], int] = {}


def _get_tar_fd(tar_path: Path) -> int:
    key = (os.getpid(), str(tar_path))
    fd = _TAR_FD_CACHE.get(key)
    if fd is None:
        fd = os.open(str(tar_path), os.O_RDONLY)
        _TAR_FD_CACHE[key] = fd
    return fd


class _TarSliceReader(io.RawIOBase):
    """Seekable read-only window over `[offset_data, offset_data + size)` inside a `.tar` file via `os.pread`.

    Lets `np.load` / `zipfile.ZipFile` read tiny `.npz` metadata keys (`scroll`, `volume_id`, `bbox_zyx`)
    in ~2 KB of I/O without ever reading or decompressing multi-MB `ct_nat.npy` arrays!
    """

    def __init__(self, tar_path: Path, offset_data: int, size: int) -> None:
        self._tar_path = tar_path
        self._offset = int(offset_data)
        self._size = int(size)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = int(offset)
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + int(offset)
        elif whence == io.SEEK_END:
            new_pos = self._size + int(offset)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self._pos = min(new_pos, self._size)
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        rem = self._size - self._pos
        if rem <= 0:
            return 0
        n = min(len(b), rem)
        fd = _get_tar_fd(self._tar_path)
        chunk = os.pread(fd, n, self._offset + self._pos)
        got = len(chunk)
        b[:got] = chunk
        self._pos += got
        return got

    def read(self, size: int = -1) -> bytes:
        rem = self._size - self._pos
        if rem <= 0:
            return b""
        n = rem if size is None or size < 0 else min(int(size), rem)
        fd = _get_tar_fd(self._tar_path)
        chunk = os.pread(fd, n, self._offset + self._pos)
        self._pos += len(chunk)
        return chunk


@dataclass(frozen=True)
class TarShardRef:
    """Zero-extraction random-access reference to a `.npz` member inside an uncompressed `.tar` archive."""

    tar_path: Path
    member_name: str
    offset_data: int
    size: int

    def open_stream(self) -> io.BufferedReader:
        return io.BufferedReader(_TarSliceReader(self.tar_path, self.offset_data, self.size), buffer_size=65536)

    def read_bytes(self) -> bytes:
        fd = _get_tar_fd(self.tar_path)
        buf = os.pread(fd, int(self.size), int(self.offset_data))
        if len(buf) != int(self.size):
            raise OSError(f"Short pread on {self}: expected {self.size} bytes, got {len(buf)}")
        return buf

    @property
    def name(self) -> str:
        return Path(self.member_name).name

    @property
    def stem(self) -> str:
        return Path(self.member_name).stem

    @property
    def suffix(self) -> str:
        return Path(self.member_name).suffix

    @property
    def parent(self) -> Path:
        return Path(self.member_name).parent

    def __str__(self) -> str:
        return f"{self.tar_path}::{self.member_name}"


def index_tar_shards(tar_path: str | Path) -> list[TarShardRef]:
    """Scan an uncompressed `.tar` archive and return deterministic `TarShardRef`s for all `.npz` members (0 bytes extracted!)."""
    p = Path(tar_path)
    refs: list[TarShardRef] = []
    with tarfile.open(str(p), "r:") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            nm = m.name
            if nm.lower().endswith(".npz") and not Path(nm).name.startswith("._"):
                refs.append(TarShardRef(tar_path=p, member_name=nm, offset_data=int(m.offset_data), size=int(m.size)))
    refs.sort(key=lambda r: r.member_name)
    return refs


def load_shard(path: str | Path | TarShardRef, sample_idx: int | None = None) -> ShardDatasetSpec:
    """Load a `.npz`, `.pt`, or zero-extraction `TarShardRef` into a validated `ShardDatasetSpec`.

    Supports BOTH single-sample 3D shards (`ct_nat: (K, H, W)`) AND batched 4D shards
    written by `harvest_shards.py` (`ct_nat: (N, K, H, W)` when `sample_idx` is given).
    """
    is_tar_ref = isinstance(path, TarShardRef)
    p = path if is_tar_ref else Path(path)

    def _pick_arr(arr: np.ndarray, idx: int | None) -> np.ndarray:
        return arr[idx] if idx is not None else arr

    def _pick_scalar(arr: Any, idx: int | None, default: Any) -> Any:
        if arr is None:
            return default
        a = np.asarray(arr)
        if idx is not None and a.ndim >= 1:
            return a[idx].item() if hasattr(a[idx], "item") else a[idx]
        return a.item() if a.ndim == 0 else a[0].item()

    if p.suffix.lower() == ".npz":
        src_obj: Any = io.BytesIO(p.read_bytes()) if is_tar_ref else p
        with np.load(src_obj, allow_pickle=False) as d:
            raw_ct = d["ct_nat"]
            if raw_ct.ndim == 4:
                i = 0 if sample_idx is None else int(sample_idx)
            else:
                i = None
            ct_nat = np.asarray(_pick_arr(raw_ct, i), dtype=np.uint8)
            ink_mask = np.asarray(_pick_arr(d["ink_mask"], i), dtype=np.uint8)
            ct_ssr = np.asarray(_pick_arr(d["ct_ssr"], i), dtype=np.uint8) if "ct_ssr" in d.files else None
            centerline = (
                np.asarray(_pick_arr(d["centerline"], i), dtype=np.uint8) if "centerline" in d.files else None
            )
            d_off = float(_pick_scalar(d["d_off"], i, 0.0)) if "d_off" in d.files else 0.0
            scroll = str(_pick_scalar(d["scroll"], i, p.parent.name)) if "scroll" in d.files else p.parent.name
            default_id = f"{p.stem}:{i}" if i is not None else p.stem
            shard_id = str(_pick_scalar(d["shard_id"], i, default_id)) if "shard_id" in d.files else default_id
    elif p.suffix.lower() in (".pt", ".pth"):
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        raw_ct = np.asarray(obj["ct_nat"], dtype=np.uint8)
        i = (0 if sample_idx is None else int(sample_idx)) if raw_ct.ndim == 4 else None
        ct_nat = np.asarray(_pick_arr(raw_ct, i), dtype=np.uint8)
        ink_mask = np.asarray(_pick_arr(np.asarray(obj["ink_mask"], dtype=np.uint8), i), dtype=np.uint8)
        ct_ssr = (
            np.asarray(_pick_arr(np.asarray(obj["ct_ssr"], dtype=np.uint8), i), dtype=np.uint8)
            if obj.get("ct_ssr") is not None
            else None
        )
        centerline = (
            np.asarray(_pick_arr(np.asarray(obj["centerline"], dtype=np.uint8), i), dtype=np.uint8)
            if obj.get("centerline") is not None
            else None
        )
        d_off = float(_pick_scalar(obj.get("d_off"), i, 0.0))
        scroll = str(_pick_scalar(obj.get("scroll"), i, p.parent.name))
        default_id = f"{p.stem}:{i}" if i is not None else p.stem
        shard_id = str(_pick_scalar(obj.get("shard_id"), i, default_id))
    else:
        raise ValueError(f"Unsupported shard file extension: {p}")

    return ShardDatasetSpec(
        ct_nat=ct_nat,
        ink_mask=ink_mask,
        d_off=d_off,
        scroll=scroll,
        ct_ssr=ct_ssr,
        centerline=centerline,
        shard_id=shard_id,
    )


def discover_shards(root: str | Path | Sequence[str | Path]) -> list[Path]:
    """Discover `.npz` and `.pt` shard files from a file, directory, or list of paths."""
    roots = [root] if isinstance(root, (str, Path)) else list(root)
    files: list[Path] = []
    for r in roots:
        p = Path(r)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.npz")))
            files.extend(sorted(p.rglob("*.pt")))
        else:
            raise FileNotFoundError(f"Shard path does not exist: {p}")
    return sorted(set(files))


def _resample_depth_linear(vol_khw: torch.Tensor, shift_layers: float, out_layers: int) -> torch.Tensor:
    """Shift a `(K, H, W)` volume continuously along depth by `+shift_layers` via linear interpolation.

    If `shift_layers = +delta`, sampling at `z_in + delta` moves the surface sitting
    at `0` in `vol_khw` to `-delta` in the returned `(out_layers, H, W)` stack —
    matching `d_off = base_d_off + delta` (true recto sits at `-d_off`).
    """
    k_in = vol_khw.shape[0]
    center_in = 0.5 * float(k_in - 1)
    half_out = 0.5 * float(out_layers - 1)
    coords = torch.linspace(-half_out, half_out, out_layers, dtype=torch.float32) + center_in + float(shift_layers)
    coords = coords.clamp(0.0, float(k_in - 1))
    i0 = coords.floor().long().clamp(0, k_in - 1)
    i1 = (i0 + 1).clamp(0, k_in - 1)
    frac = (coords - i0.float()).view(out_layers, 1, 1)
    return (1.0 - frac) * vol_khw[i0] + frac * vol_khw[i1]


class SlabShardDataset(Dataset):
    """PyTorch Dataset reading `ShardDatasetSpec` shards with chirality-preserving augmentations."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path | TarShardRef],
        *,
        in_ch: int = 1,
        layers: int = 21,
        tile_size: int = 256,
        train: bool = True,
        max_d_off_jitter: float = 5.0,
        fixed_shift: float = 0.0,
        p_rot180: float = 0.5,
        p_reverse_polarity: float = 0.25,
        p_intensity_aug: float = 0.5,
        p_vctomo_aug: float = 0.0,
        p_fresnel_psf_aug: float = 0.0,
        p_crack_aug: float = 0.0,
        return_equiv_view: bool = False,
        mad_bins: int = 2048,
        min_valid: int = 256,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.paths: list[Path | TarShardRef] = [
            p if isinstance(p, TarShardRef) else Path(p) for p in shard_paths
        ]
        if not self.paths:
            raise ValueError("SlabShardDataset requires at least one shard path")
        if in_ch not in (1, 2):
            raise ValueError(f"in_ch must be 1 or 2, got {in_ch}")
        self.in_ch = int(in_ch)
        self.layers = int(layers)
        self.tile_size = int(tile_size)
        self.train = bool(train)
        self.max_d_off_jitter = float(max_d_off_jitter)
        self.fixed_shift = float(fixed_shift)
        self.p_rot180 = float(p_rot180)
        self.p_reverse_polarity = float(p_reverse_polarity)
        self.p_intensity_aug = float(p_intensity_aug)
        self.p_vctomo_aug = float(p_vctomo_aug)
        self.p_fresnel_psf_aug = float(p_fresnel_psf_aug)
        self.p_crack_aug = float(p_crack_aug)
        self.return_equiv_view = bool(return_equiv_view)
        self.mad_bins = int(mad_bins)
        self.min_valid = int(min_valid)
        self._base_seed = int(seed)
        self._epoch = 0
        self._call_counter = 0

        # Expand both single-sample 3D shards and batched 4D shards into flat (path, idx) index
        from concurrent.futures import ThreadPoolExecutor

        self._entries: list[tuple[Path | TarShardRef, int | None]] = []
        self.scrolls: list[str] = []
        if len(self.paths) >= 64:
            with ThreadPoolExecutor(max_workers=16) as ex:
                inspected = list(ex.map(self._inspect_shard_entries, self.paths))
        else:
            inspected = [self._inspect_shard_entries(p) for p in self.paths]
        for p, ent_list in zip(self.paths, inspected):
            for sample_idx, sc in ent_list:
                self._entries.append((p, sample_idx))
                self.scrolls.append(sc)

    @staticmethod
    def _inspect_shard_entries(path: Path | TarShardRef) -> list[tuple[int | None, str]]:
        if path.suffix.lower() == ".npz":
            if isinstance(path, TarShardRef):
                with path.open_stream() as fh:
                    with np.load(fh, allow_pickle=False) as d:
                        if "scroll" in d.files:
                            sc_arr = np.asarray(d["scroll"])
                            if sc_arr.ndim >= 1 and sc_arr.size > 1:
                                return [(i, str(sc_arr[i])) for i in range(int(sc_arr.shape[0]))]
                            if sc_arr.ndim == 0:
                                return [(None, str(sc_arr.item()))]
                            return [(None, str(sc_arr[0]))]
                        if "d_off" in d.files:
                            do_arr = np.asarray(d["d_off"])
                            if do_arr.ndim >= 1 and do_arr.size > 1:
                                return [(i, path.parent.name) for i in range(int(do_arr.shape[0]))]
                        return [(None, path.parent.name)]
            with np.load(path, allow_pickle=False) as d:
                # Peek lightweight metadata first without decompressing huge ct_nat arrays!
                if "scroll" in d.files:
                    sc_arr = np.asarray(d["scroll"])
                    if sc_arr.ndim >= 1 and sc_arr.size > 1:
                        return [(i, str(sc_arr[i])) for i in range(int(sc_arr.shape[0]))]
                if "d_off" in d.files:
                    do_arr = np.asarray(d["d_off"])
                    if do_arr.ndim >= 1 and do_arr.size > 1:
                        n = int(do_arr.shape[0])
                        s0 = str(np.asarray(d["scroll"]).item()) if "scroll" in d.files else path.parent.name
                        return [(i, s0) for i in range(n)]
                # Single-sample 3D shard or N=1 4D shard
                ct_shape = d["ct_nat"].shape
                if len(ct_shape) == 4:
                    n = int(ct_shape[0])
                    if "scroll" in d.files:
                        sc_arr = np.asarray(d["scroll"])
                        if sc_arr.ndim == 0:
                            return [(i, str(sc_arr.item())) for i in range(n)]
                        return [(i, str(sc_arr[i])) for i in range(n)]
                    return [(i, path.parent.name) for i in range(n)]
                sc = str(d["scroll"].item()) if "scroll" in d.files else path.parent.name
                return [(None, sc)]
        return [(None, path.parent.name)]

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _separable_blur3d(ct: torch.Tensor, sigma: float) -> torch.Tensor:
        """Fast separable 3D Gaussian blur on a `(K, H, W)` float32 slab."""
        r = max(1, int(math.ceil(2.5 * sigma)))
        coords = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (coords / sigma) ** 2)
        k = k / k.sum()
        v = ct[None, None]  # (1, 1, K, H, W)
        for ax in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = k.numel()
            pad = [0] * 6
            pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
            v = torch.nn.functional.conv3d(torch.nn.functional.pad(v, pad, mode="replicate"), k.view(shape))
        return v[0, 0]

    def _apply_vctomo_spectral_aug(
        self,
        ct: torch.Tensor,
        valid: torch.Tensor,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Simulate `20261223 vctomo-pag1000` physics (`unsharp(sigma=1.0..1.4, coeff=1.5..4.0)` + Nyquist white noise + air shift)."""
        sigma = float(rng.uniform(0.9, 1.4))
        alpha = float(rng.uniform(0.35, 1.25))  # calibrated residual gain matching ~2.7x hi/lo PSD
        vf = valid.to(ct.dtype)
        blurred = torch.where(
            valid,
            self._separable_blur3d(ct * vf, sigma) / self._separable_blur3d(vf, sigma).clamp_min(1e-4),
            ct,
        )
        x = ct + alpha * (ct - blurred)
        # Nyquist white-noise floor measured on PHerc1447 20261223 (SNR 7.26 vs 8.26)
        valid_sd = float(ct[valid].std().item()) if valid.any() else 25.0
        noise_sd = float(rng.uniform(0.06, 0.16)) * max(valid_sd, 10.0)
        x = x + torch.from_numpy(rng.normal(0.0, noise_sd, size=x.shape).astype(np.float32))
        air_shift = float(rng.uniform(-10.0, -2.0))
        x = x + air_shift
        return torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))

    def _apply_fresnel_psf_aug(
        self,
        ct: torch.Tensor,
        valid: torch.Tensor,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Simulate 1.2 m Fresnel phase-contrast PSF blur + mild edge-ring halo (matching 2.4->9um domain transfer)."""
        sigma_psf = float(rng.uniform(0.55, 1.15))
        vf = valid.to(dtype=ct.dtype)
        blurred = self._separable_blur3d(ct * vf, sigma_psf) / self._separable_blur3d(vf, sigma_psf).clamp_min(1.0e-4)
        halo_amp = float(rng.uniform(0.05, 0.25))
        halo_wide = self._separable_blur3d(blurred * vf, sigma_psf * 2.0) / self._separable_blur3d(
            vf, sigma_psf * 2.0
        ).clamp_min(1.0e-4)
        x = blurred + halo_amp * (blurred - halo_wide)
        return torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))

    def _apply_chirality_preserving_intensity_aug(
        self,
        ct: torch.Tensor,
        valid: torch.Tensor,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Mild brightness/contrast/gamma + Gaussian CT noise strictly on valid pixels."""
        x = ct.clone()
        gamma = float(rng.uniform(0.85, 1.18))
        scale = float(rng.uniform(0.90, 1.12))
        shift = float(rng.uniform(-10.0, 10.0))
        noise_sd = float(rng.uniform(0.0, 4.0))
        x_norm = (x / 255.0).clamp(1e-4, 1.0)
        x = (x_norm.pow(gamma) * 255.0) * scale + shift
        if noise_sd > 0.0:
            x = x + torch.from_numpy(rng.normal(0.0, noise_sd, size=x.shape).astype(np.float32))
        return torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))

    def _apply_crack_delam_and_freq_aug(
        self,
        ct: torch.Tensor,
        valid: torch.Tensor,
        ink_mask: torch.Tensor,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chirality-preserving 3D curved crack clefts + optional +-1..2 vx delamination step + mild recon-freq jitter.

        Simulates real carbonized-papyrus cracks (`w058`, `0211_cracks`):
          1. 1–2 curved/jagged dark clefts (`2–6 vx` wide, `0.10–0.40x` CT attenuation, full or partial depth).
          2. Optional `+-1..2 vx` local delamination depth step across one side of the crack (`p=0.50`).
          3. Keeps border ink intact so readers learn to bridge strokes across cracks; only optionally masks the
             deepest hollow through-crack interior (`1–2 px`) to `CLASS_IGNORE` when enough supervised pixels remain.
          4. Mild `vctomo` unsharp-mask / Gaussian blur frequency jitter (`p=0.30`) for `nabu <-> vctomo` transfer.
        """
        k_sz, h, w = ct.shape
        x = ct.clone()
        m_out = ink_mask.clone()

        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        n_cracks = int(rng.integers(1, 3))
        for _ in range(n_cracks):
            theta = float(rng.uniform(0.0, math.pi))
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            cx = float(rng.uniform(0.15 * w, 0.85 * w))
            cy = float(rng.uniform(0.15 * h, 0.85 * h))
            s = (xx - cx) * cos_t + (yy - cy) * sin_t
            t = -(xx - cx) * sin_t + (yy - cy) * cos_t

            # Curved + jagged fracture centerline
            per1 = float(rng.uniform(0.45 * max(h, w), 1.40 * max(h, w)))
            amp1 = float(rng.uniform(1.5, 7.5))
            phi1 = float(rng.uniform(0.0, 2.0 * math.pi))
            per2 = float(rng.uniform(16.0, 42.0))
            amp2 = float(rng.uniform(0.4, 2.2))
            phi2 = float(rng.uniform(0.0, 2.0 * math.pi))
            curve = amp1 * torch.sin((2.0 * math.pi / per1) * s + phi1) + amp2 * torch.sin(
                (2.0 * math.pi / per2) * s + phi2
            )
            dist = t - curve

            # Longitudinal extent with smooth tapered tips
            half_len = float(rng.uniform(0.25 * min(h, w), 0.75 * max(h, w)))
            span_mask = ((half_len - s.abs()) / 6.0).clamp(0.0, 1.0)

            # Narrow 2–6 vx wide dark cleft
            width_vx = float(rng.uniform(2.0, 6.0))
            sigma_w = max(width_vx / 2.6, 0.65)
            cleft = torch.exp(-0.5 * (dist / sigma_w).square()) * span_mask
            atten = float(rng.uniform(0.10, 0.40))

            # Optional +-1..2 vx local delamination depth step across one side of the crack
            if k_sz >= 5 and rng.random() < 0.50:
                step_z = int(rng.choice([-2, -1, 1, 2]))
                side_w = torch.sigmoid(dist / 1.5) * span_mask  # smooth step across crack
                idx_sh = (torch.arange(k_sz, dtype=torch.long) + step_z).clamp(0, k_sz - 1)
                x_sh = x[idx_sh]
                x = torch.lerp(x, x_sh, side_w.unsqueeze(0))

            # Full-depth through-crack or partial-depth surface fissure covering recto center
            is_through = rng.random() < 0.55
            if is_through or k_sz < 5:
                d_lo, d_hi = 0, k_sz
            else:
                mid = k_sz // 2
                d_lo = int(rng.integers(0, max(1, mid)))
                d_hi = int(rng.integers(min(k_sz, mid + 2), k_sz + 1))

            factor = (1.0 - (1.0 - atten) * cleft).unsqueeze(0)
            x[d_lo:d_hi] = x[d_lo:d_hi] * factor

            # Optionally ignore only the deepest hollow interior (1–2 px) of severe through-cracks,
            # keeping all crack-border ink intact so readers learn to bridge strokes across cracks!
            if is_through and atten < 0.22 and rng.random() < 0.50:
                hollow = cleft > 0.85
                cand_mask = torch.where(hollow, torch.full_like(m_out, CLASS_IGNORE), m_out)
                if int((cand_mask != CLASS_IGNORE).sum().item()) >= 64:
                    m_out = cand_mask

        # Mild recon-frequency jitter (p=0.30): vctomo-style high-pass unsharp vs nabu-style mild Gaussian soften
        if rng.random() < 0.30:
            vf = valid.to(dtype=x.dtype)
            if rng.random() < 0.55:
                sigma_f = float(rng.uniform(0.80, 1.30))
                alpha_f = float(rng.uniform(0.20, 0.70))
                blur_f = self._separable_blur3d(x * vf, sigma_f) / self._separable_blur3d(vf, sigma_f).clamp_min(1.0e-4)
                x = x + alpha_f * (x - blur_f)
            else:
                sigma_f = float(rng.uniform(0.45, 0.90))
                x = self._separable_blur3d(x * vf, sigma_f) / self._separable_blur3d(vf, sigma_f).clamp_min(1.0e-4)

        x = torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))
        return x, m_out

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_path, sample_idx = self._entries[index]
        shard = load_shard(shard_path, sample_idx=sample_idx)
        if self.train:
            w_info = torch.utils.data.get_worker_info()
            worker_id = int(w_info.id) if w_info is not None else 0
            self._call_counter += 1
            rng = np.random.default_rng(
                np.random.SeedSequence([self._base_seed, worker_id, self._epoch, int(index), self._call_counter])
            )
        else:
            rng = np.random.default_rng(self._base_seed + int(index))

        ct_nat = torch.from_numpy(shard.ct_nat.astype(np.float32))
        if self.in_ch == 2:
            if shard.ct_ssr is None:
                raise ValueError(
                    f"in_ch=2 requires ct_ssr in shard {shard_path} (refusing silent fallback to ct_nat)"
                )
            ct_ssr = torch.from_numpy(shard.ct_ssr.astype(np.float32))
        else:
            ct_ssr = None

        ink_mask = torch.from_numpy(shard.ink_mask.astype(np.int64))
        centerline = (
            torch.from_numpy((shard.centerline > 0).astype(np.float32))
            if shard.centerline is not None
            else None
        )

        # Spatial crop or pad to tile_size
        _, h, w = ct_nat.shape
        t = self.tile_size
        if h >= t and w >= t:
            if self.train:
                y0 = int(rng.integers(0, h - t + 1))
                x0 = int(rng.integers(0, w - t + 1))
            else:
                y0 = (h - t) // 2
                x0 = (w - t) // 2
            ct_nat = ct_nat[:, y0 : y0 + t, x0 : x0 + t]
            if ct_ssr is not None:
                ct_ssr = ct_ssr[:, y0 : y0 + t, x0 : x0 + t]
            ink_mask = ink_mask[y0 : y0 + t, x0 : x0 + t]
            if centerline is not None:
                centerline = centerline[y0 : y0 + t, x0 : x0 + t]
        else:
            pad_h = max(0, t - h)
            pad_w = max(0, t - w)
            ct_nat = torch.nn.functional.pad(ct_nat, (0, pad_w, 0, pad_h))[:, :t, :t]
            if ct_ssr is not None:
                ct_ssr = torch.nn.functional.pad(ct_ssr, (0, pad_w, 0, pad_h))[:, :t, :t]
            ink_mask = torch.nn.functional.pad(ink_mask, (0, pad_w, 0, pad_h), value=CLASS_IGNORE)[:t, :t]
            if centerline is not None:
                centerline = torch.nn.functional.pad(centerline, (0, pad_w, 0, pad_h))[:t, :t]

        # Chirality-preserving rotation ONLY: rot180 (NEVER H/V mirror flip!)
        if self.train and rng.random() < self.p_rot180:
            ct_nat = torch.rot90(ct_nat, 2, dims=(1, 2))
            if ct_ssr is not None:
                ct_ssr = torch.rot90(ct_ssr, 2, dims=(1, 2))
            ink_mask = torch.rot90(ink_mask, 2, dims=(0, 1))
            if centerline is not None:
                centerline = torch.rot90(centerline, 2, dims=(0, 1))

        # Continuous axial d_off resampling with strict non-zero-slice margin guard!
        # Never allow delta_z to reach zero-padded boundary layers (prevents both edge-copy AND zero-slice dz shortcuts!)
        k_in = int(ct_nat.shape[0])
        layer_nonzero = (ct_nat > 0.0).any(dim=(1, 2))
        nz_idx = torch.nonzero(layer_nonzero, as_tuple=False).flatten()
        if nz_idx.numel() > 0:
            z_lo_valid = int(nz_idx[0].item())
            z_hi_valid = int(nz_idx[-1].item())
        else:
            z_lo_valid, z_hi_valid = 0, k_in - 1
        center_in = 0.5 * float(k_in - 1)
        half_out = 0.5 * float(self.layers - 1)
        # Valid shift range [min_delta, max_delta] so [center_in + delta - half_out, center_in + delta + half_out]
        # lies strictly inside [z_lo_valid, z_hi_valid] (zero clamped or zero-padded slices!).
        min_safe_delta = float(z_lo_valid) + half_out - center_in
        max_safe_delta = float(z_hi_valid) - half_out - center_in

        eff_lo = max(-max(self.max_d_off_jitter, 3.5), min_safe_delta) if min_safe_delta <= max_safe_delta else 0.0
        eff_hi = min(max(self.max_d_off_jitter, 3.5), max_safe_delta) if min_safe_delta <= max_safe_delta else 0.0
        if self.train and self.max_d_off_jitter > 0.0:
            if k_in < self.layers:
                raise ValueError(
                    f"Shard {shard_path} has K={k_in} array layers (< required layers={self.layers})."
                )
            k_valid = z_hi_valid - z_lo_valid + 1
            if k_valid < self.layers or min_safe_delta > max_safe_delta:
                # Real scroll corner crop may have zero-air outer slices; disable axial jitter safely!
                eff_lo = eff_hi = 0.0
                z_lo_valid, z_hi_valid = 0, k_in - 1
            else:
                # Clamp per-shard jitter strictly within non-zero valid depth (e.g., +-3.5 on K=28, +-5.0 on K=31/33)
                eff_lo = max(-self.max_d_off_jitter, min_safe_delta)
                eff_hi = min(self.max_d_off_jitter, max_safe_delta)
                if eff_lo > eff_hi:
                    eff_lo = eff_hi = 0.5 * (min_safe_delta + max_safe_delta)
            # Still fail-closed if the raw array itself has fewer layers than layers + 2*jitter AND is unpadded
            # (K >= 25 supports clean vincentl065 edge-replicated stacks clamped to +-2.0 vx; K < 25 fails closed!)
            if k_in == k_valid and (0.5 * float(k_in - 1) - half_out) + 1e-6 < self.max_d_off_jitter and k_in < 25:
                min_k = int(math.ceil(self.layers + 2.0 * self.max_d_off_jitter))
                raise ValueError(
                    f"Shard {shard_path} has K={k_in} layers < required K={min_k} for layers={self.layers} "
                    f"and max_d_off_jitter={self.max_d_off_jitter}."
                )
            delta_z = float(rng.uniform(eff_lo, eff_hi))
        elif abs(self.fixed_shift) > 1e-6 and min_safe_delta <= max_safe_delta:
            # Deterministic real-slice shift clamped strictly within valid non-zero layers
            delta_z = float(max(min_safe_delta, min(max_safe_delta, self.fixed_shift)))
        else:
            delta_z = 0.0
        d_off_eff = float(shard.d_off) + delta_z

        ct_nat_eq: torch.Tensor | None = None
        ct_ssr_eq: torch.Tensor | None = None
        valid_ct_eq: torch.Tensor | None = None
        delta_equiv: float = 0.0
        has_equiv: bool = False

        if self.train and self.return_equiv_view:
            # Slice to valid non-zero depth first so 3D physics augs NEVER bleed zero-padded layers,
            # then extract BOTH views as 100% real unclamped slices (ZERO edge-copy shortcut!).
            ct_nat_v = ct_nat[z_lo_valid : z_hi_valid + 1]
            valid_v = ct_nat_v > 0.0
            if self.p_fresnel_psf_aug > 0.0 and rng.random() < self.p_fresnel_psf_aug:
                ct_nat_v = self._apply_fresnel_psf_aug(ct_nat_v, valid_v, rng)
            if self.p_vctomo_aug > 0.0 and rng.random() < self.p_vctomo_aug:
                ct_nat_v = self._apply_vctomo_spectral_aug(ct_nat_v, valid_v, rng)
            if self.p_crack_aug > 0.0 and rng.random() < self.p_crack_aug:
                ct_nat_v, ink_mask = self._apply_crack_delam_and_freq_aug(ct_nat_v, valid_v, ink_mask, rng)
            if rng.random() < self.p_intensity_aug:
                ct_nat_v = self._apply_chirality_preserving_intensity_aug(ct_nat_v, valid_v, rng)
            ct_ssr_v: torch.Tensor | None = None
            if ct_ssr is not None:
                ct_ssr_v = ct_ssr[z_lo_valid : z_hi_valid + 1]
                if rng.random() < self.p_intensity_aug:
                    ct_ssr_v = self._apply_chirality_preserving_intensity_aug(ct_ssr_v, ct_ssr_v > 0.0, rng)

            k_v = int(ct_nat_v.shape[0])
            z_bias = center_in - float(z_lo_valid) - 0.5 * float(k_v - 1)
            ct_nat = _resample_depth_linear(ct_nat_v, delta_z + z_bias, self.layers)
            if ct_ssr_v is not None:
                ct_ssr = _resample_depth_linear(ct_ssr_v, delta_z + z_bias, self.layers)
            valid_ct = ct_nat > 0.0

            if eff_hi - eff_lo >= 1.5:
                mid = 0.5 * (eff_lo + eff_hi)
                if delta_z >= mid:
                    lo2 = max(eff_lo, delta_z - 4.0)
                    hi2 = max(lo2, delta_z - 1.2)
                else:
                    hi2 = min(eff_hi, delta_z + 4.0)
                    lo2 = min(hi2, delta_z + 1.2)
                delta_z2 = float(rng.uniform(lo2, hi2)) if (hi2 - lo2) > 1e-4 else float(lo2)
                has_equiv = abs(delta_z2 - delta_z) >= 0.5
            else:
                delta_z2 = delta_z
                has_equiv = False
            delta_equiv = float(delta_z2 - delta_z)
            ct_nat_eq = _resample_depth_linear(ct_nat_v, delta_z2 + z_bias, self.layers)
            if ct_ssr_v is not None:
                ct_ssr_eq = _resample_depth_linear(ct_ssr_v, delta_z2 + z_bias, self.layers)
            valid_ct_eq = ct_nat_eq > 0.0
        else:
            ct_nat = _resample_depth_linear(ct_nat, delta_z, self.layers)
            if ct_ssr is not None:
                ct_ssr = _resample_depth_linear(ct_ssr, delta_z, self.layers)

            valid_ct = ct_nat > 0.0
            if self.train and self.p_fresnel_psf_aug > 0.0 and rng.random() < self.p_fresnel_psf_aug:
                ct_nat = self._apply_fresnel_psf_aug(ct_nat, valid_ct, rng)
            if self.train and self.p_vctomo_aug > 0.0 and rng.random() < self.p_vctomo_aug:
                ct_nat = self._apply_vctomo_spectral_aug(ct_nat, valid_ct, rng)
            if self.train and self.p_crack_aug > 0.0 and rng.random() < self.p_crack_aug:
                ct_nat, ink_mask = self._apply_crack_delam_and_freq_aug(ct_nat, valid_ct, ink_mask, rng)
            if self.train and rng.random() < self.p_intensity_aug:
                ct_nat = self._apply_chirality_preserving_intensity_aug(ct_nat, valid_ct, rng)
                if ct_ssr is not None:
                    ct_ssr = self._apply_chirality_preserving_intensity_aug(ct_ssr, ct_ssr > 0.0, rng)

        # Random layer-order reversal strictly for pol_head & reverse-face hard-negative supervision
        is_reversed = bool(self.train and rng.random() < self.p_reverse_polarity)
        if is_reversed:
            ct_nat = ct_nat.flip(0)
            if ct_ssr is not None:
                ct_ssr = ct_ssr.flip(0)
            valid_ct = valid_ct.flip(0)
            d_off_eff = -d_off_eff
            if ct_nat_eq is not None and valid_ct_eq is not None:
                ct_nat_eq = ct_nat_eq.flip(0)
                if ct_ssr_eq is not None:
                    ct_ssr_eq = ct_ssr_eq.flip(0)
                valid_ct_eq = valid_ct_eq.flip(0)
                delta_equiv = -delta_equiv

        # Normalize per channel via fast_mad strictly over valid CT voxels
        if self.in_ch == 2 and ct_ssr is not None:
            x_raw = torch.stack([ct_nat, ct_ssr], dim=0).unsqueeze(0)  # (1, 2, K, H, W)
            v_raw = torch.stack([valid_ct, ct_ssr > 0.0], dim=0).unsqueeze(0)
        else:
            x_raw = ct_nat.unsqueeze(0).unsqueeze(0)  # (1, 1, K, H, W)
            v_raw = valid_ct.unsqueeze(0).unsqueeze(0)
        x_norm = fast_mad(x_raw, v_raw, nb=self.mad_bins, min_valid=self.min_valid)[0]  # (C, K, H, W)

        x_norm_eq: torch.Tensor | None = None
        if ct_nat_eq is not None and valid_ct_eq is not None:
            if self.in_ch == 2 and ct_ssr_eq is not None:
                xe_raw = torch.stack([ct_nat_eq, ct_ssr_eq], dim=0).unsqueeze(0)
                ve_raw = torch.stack([valid_ct_eq, ct_ssr_eq > 0.0], dim=0).unsqueeze(0)
            else:
                xe_raw = ct_nat_eq.unsqueeze(0).unsqueeze(0)
                ve_raw = valid_ct_eq.unsqueeze(0).unsqueeze(0)
            x_norm_eq = fast_mad(xe_raw, ve_raw, nb=self.mad_bins, min_valid=self.min_valid)[0]

        # Build canonical label & mask tensors
        valid_2d = (ink_mask != CLASS_IGNORE) & valid_ct[self.layers // 2]
        if is_reversed:
            # Reversed (verso-up) slabs MUST predict zero recto ink; all valid pixels become hard negatives
            y_ink = torch.zeros((1, t, t), dtype=torch.float32)
            hard_neg = valid_2d.unsqueeze(0)
            pu_pos = torch.zeros((1, t, t), dtype=torch.bool)
            pu_unl = torch.zeros((1, t, t), dtype=torch.bool)
            pol_target = torch.tensor(0.0, dtype=torch.float32)
        else:
            y_ink = (ink_mask == CLASS_INK).float().unsqueeze(0)
            # Cracks/air gaps + confirmed blank papyrus serve as hard-negative candidates
            hard_neg = ((ink_mask == CLASS_AIR_CRACK) | (ink_mask == CLASS_SHEET_BG)).unsqueeze(0) & valid_2d.unsqueeze(0)
            # Only enable PU loss on genuinely sparse-scribble tiles (no confirmed sheet_bg or air/crack labels).
            # On sparse-scribble tiles, truly unlabeled pixels are CLASS_IGNORE inside valid CT!
            # On dense-labeled tiles, dense BCE+Dice + SoftCLDice + TopKFocalHardNeg + GaussianDepth supervise directly.
            has_dense_bg = bool(((ink_mask == CLASS_SHEET_BG) | (ink_mask == CLASS_AIR_CRACK)).any().item())
            if (not has_dense_bg) and centerline is not None and float(centerline.sum().item()) > 0.0:
                pu_pos = (centerline > 0.5).unsqueeze(0) & valid_ct[self.layers // 2].unsqueeze(0)
                pu_unl = (ink_mask == CLASS_IGNORE).unsqueeze(0) & valid_ct[self.layers // 2].unsqueeze(0) & (~pu_pos)
                pu_exclude_dense = True
            else:
                pu_pos = torch.zeros((1, t, t), dtype=torch.bool)
                pu_unl = torch.zeros((1, t, t), dtype=torch.bool)
                pu_exclude_dense = False
            pol_target = torch.tensor(1.0, dtype=torch.float32)

        if is_reversed:
            pu_exclude_dense = False

        out: dict[str, Any] = {
            "x": x_norm,  # (C, K, H, W) float32
            "y_ink": y_ink,  # (1, H, W) float32
            "valid_mask": valid_2d.unsqueeze(0),  # (1, H, W) bool
            "hard_neg_mask": hard_neg,  # (1, H, W) bool
            "pu_pos_mask": pu_pos,  # (1, H, W) bool
            "pu_unlabeled_mask": pu_unl,  # (1, H, W) bool
            "pu_exclude_dense": torch.tensor(pu_exclude_dense, dtype=torch.bool),
            "d_off": torch.tensor(d_off_eff, dtype=torch.float32),
            "pol_target": pol_target,
            "is_reversed": torch.tensor(is_reversed, dtype=torch.bool),
            "scroll": shard.scroll,
            "shard_id": shard.shard_id,
        }
        if x_norm_eq is not None:
            out["x_equiv"] = x_norm_eq
            out["delta_equiv"] = torch.tensor(delta_equiv, dtype=torch.float32)
            out["has_equiv"] = torch.tensor(has_equiv, dtype=torch.bool)
        return out


class ScrollBalancedSampler(Sampler[int]):
    """DDP-compatible scroll-balanced sampler with temperature `balance_alpha` & optional fragment collapsing.

    Group sampling weight is proportional to `count ** balance_alpha`:
      - `balance_alpha = 0.0` (default): exact uniform per-scroll probability (legacy behavior).
      - `balance_alpha = 0.5`: square-root temperature balancing (prevents 2-patch scrolls from
        500x memorization while keeping small scrolls well-represented alongside huge scrolls).
      - `collapse_fragments = True`: groups `Frag1..Frag6` into a single `"Fragments"` bucket so
        detached flat fragments do not receive 6x scroll weight over wrapped scrolls.
    """

    def __init__(
        self,
        scrolls: Sequence[str],
        *,
        num_samples: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        balance_alpha: float = 0.0,
        collapse_fragments: bool = False,
    ) -> None:
        self.scrolls = list(scrolls)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.balance_alpha = float(balance_alpha)
        self.collapse_fragments = bool(collapse_fragments)
        self.epoch = 0

        def _grp(s: str) -> str:
            if self.collapse_fragments and s.lower().startswith("frag"):
                return "Fragments"
            return s

        groups = [_grp(s) for s in self.scrolls]
        counts: dict[str, int] = {}
        for g in groups:
            counts[g] = counts.get(g, 0) + 1
        # Total weight of group g is count[g] * (count[g] ** (alpha - 1)) = count[g] ** alpha
        weights = np.array([float(counts[g]) ** (self.balance_alpha - 1.0) for g in groups], dtype=np.float64)
        self.probs = weights / weights.sum()
        total = len(self.scrolls) if num_samples is None else int(num_samples)
        # Round up to multiple of world_size so every DDP rank gets exact equal steps
        self.num_samples_per_rank = int(math.ceil(total / self.world_size))
        self.total_size = self.num_samples_per_rank * self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.choice(len(self.scrolls), size=self.total_size, replace=True, p=self.probs)
        rank_indices = indices[self.rank : self.total_size : self.world_size]
        return iter(rank_indices.tolist())

    def __len__(self) -> int:
        return self.num_samples_per_rank
