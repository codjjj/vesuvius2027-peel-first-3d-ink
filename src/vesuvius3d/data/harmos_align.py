"""Exact Upstream MIT `HARMOS` (`AndreasHad04/vctomo-align`, schema v2) Non-Rigid Alignment.

Direct adaptation of MIT-licensed `AndreasHad04/vctomo-align/align.py`
(commit `a257f104a8124a20679e09ee5203cf07704103d5`), preserving the EXACT non-rigid
view-dependent tomography model (affine + missing-slice steps + smooth polynomial +
1D z-drift + multi-view helical turn/joint warps + jump table + compressed 3D residual
grid) achieving `~0.11 vx` median accuracy between `2025*` nabu and `20261223*`
`vctomo-pag1000` reconstructions (vs `10–41 vx` error if affine-only!).

Exposes:
  - `Transform`: exact upstream XYZ API (`__call__(pts_xyz, back=False, normal=None)`).
  - `HarmosAlignV2`: convenience wrapper supporting BOTH XYZ and ZYX coordinate orders
    plus `sheet_normals_zyx()` for `--sheet` mode mesh/slab projection.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
import zlib

import numpy as np


class Transform:
    """Exact upstream `AndreasHad04/vctomo-align` v2 non-rigid transform (XYZ coordinates)."""

    def __init__(self, source: Union[str, Path, Dict[str, Any]]) -> None:
        if isinstance(source, dict):
            t = source
        else:
            t = json.loads(Path(source).read_text(encoding="utf-8"))
        self.spec = t
        mat = t.get("transformation_matrix")
        if mat is None:
            mat = t.get("affine") or t.get("matrix") or t.get("new_to_old_xyz")
        if mat is None:
            raise ValueError("HARMOS transform JSON missing 'transformation_matrix'/'affine'")
        a = np.asarray(mat, dtype=np.float64)
        if a.shape == (3, 4):
            self.new_to_old = np.vstack([a, [0.0, 0.0, 0.0, 1.0]])
        elif a.shape == (4, 4):
            self.new_to_old = a.copy()
        else:
            raise ValueError(f"Expected (3, 4) or (4, 4) transformation_matrix, got {a.shape}")
        self.bend = t.get("deformation")
        self.fine = t.get("fit", {}).get("fine")
        if self.fine and self.fine.get("version") != 2:
            raise ValueError(f"Unsupported HARMOS fine version: {self.fine.get('version')} (expected 2)")
        self._missing_slices_fallback = tuple(int(z) for z in t.get("missing_slices_in_old", ()))

    def __call__(
        self,
        p: np.ndarray,
        back: bool = False,
        normal: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Move `(N, 3)` XYZ points: old (`2025*`) -> new (`20261223*`), or new -> old if `back=True`."""
        p_arr = np.asarray(p, dtype=np.float64)
        orig_shape = p_arr.shape
        pts = p_arr.reshape(-1, 3)
        if pts.shape[0] == 0:
            return pts.reshape(orig_shape)

        if self.fine:
            if normal is None:
                n = np.full(pts.shape, np.nan, dtype=np.float64)
            else:
                n = np.asarray(normal, dtype=np.float64).reshape(-1, 3)
            q = np.empty(pts.shape, dtype=np.float64)
            known = np.isfinite(n).all(axis=1)
            for part, k in (("sheet", np.flatnonzero(known)), ("point", np.flatnonzero(~known))):
                if len(k) == 0:
                    continue
                for idx in np.array_split(k, len(k) // 50000 + 1):
                    q[idx] = (self.to_old if back else self.to_new)(pts[idx], part, n[idx])
            return q.reshape(orig_shape)

        # Fallback for schema-1.3.0 affine + optional TPS deformation (no fine v2 block)
        pts_work = pts.copy()
        if not back and self._missing_slices_fallback:
            for mz in self._missing_slices_fallback:
                pts_work[:, 2] += (pts_work[:, 2] >= mz).astype(np.float64)
        m = self.new_to_old if back else np.linalg.inv(self.new_to_old)
        q = pts_work @ m[:3, :3].T + m[:3, 3]
        if self.bend:
            q = q + _spline(self.bend if back else self.bend["inverse"], pts_work)
        if back and self._missing_slices_fallback:
            for mz in reversed(self._missing_slices_fallback):
                q[:, 2] -= (q[:, 2] > mz).astype(np.float64)
        return q.reshape(orig_shape)

    def to_new(self, p: np.ndarray, part: str, normal: np.ndarray) -> np.ndarray:
        e, g = self.fine, self.fine[part]
        p = p.copy()
        z = p[:, 2].copy()
        for first in e["missing_slices"]:
            p[:, 2] += np.clip(z - first + 1, 0, 1)
        d, z = p[:, :2] - e["centre"], p[:, 2]
        x, y = d.T / 4000.0
        q = p + np.stack([np.ones(len(p)), x, y, x * x, x * y, y * y, z / 1e4 - 1.0], axis=1) @ g["smooth"]
        q += np.stack([np.interp(z, e["z"], a) for a in np.transpose(g["drift"])], axis=1)
        q += _views(e, g, d, z, normal if part == "sheet" else None) + _grid(g["rest"], p)
        return q + _jump(e, g["jump"], d, z) if "jump" in g else q

    def to_old(self, q: np.ndarray, part: str, normal: np.ndarray) -> np.ndarray:
        m = self.new_to_old[:3]
        p = q @ m[:, :3].T + m[:, 3]
        for _ in range(4):
            p -= (self.to_new(p, part, normal) - q) @ m[:, :3].T
        return p


def _views(e: Dict[str, Any], g: Dict[str, Any], d: np.ndarray, z: np.ndarray, normal: Optional[np.ndarray]) -> np.ndarray:
    s, n, weight = np.array(e["s"]), e["views"], _facing(e["facing"], normal)
    h, left, right = z / e["height"] - 0.5, np.zeros((3, 3, len(d))), np.zeros((3, len(d)))
    joint, floors = np.array(e["joint"]), np.array(e["floors"])
    k0, w = _cell(floors, z)
    for f in np.arange(n) * 2.0 * np.pi / n:
        c, b = np.cos(f), np.sin(f)
        a, t, u = d @ [c, b], d @ [-b, c] / 3000.0, (z / e["pitch"] - e["sense"] * f / (2.0 * np.pi)) % 1.0
        (i, x), (i0, x0), off = _cell(s, a), _cell(joint, a), []
        for part in ("across", "along"):
            v = {k: np.array(wv) for k, wv in g[part].items()}
            m = v["turn"].shape[1]
            j = np.floor(u * m).astype(int)
            y, j, k = u * m - j, j % m, (j + 1) % m
            r = (
                (1.0 - x) * ((1.0 - y) * v["turn"][i, j] + y * v["turn"][i, k])
                + x * ((1.0 - y) * v["turn"][i + 1, j] + y * v["turn"][i + 1, k])
            )
            r += np.interp(a, s, v["still"][:, :4] @ [c, b, np.cos(2.0 * f), np.sin(2.0 * f)]) + h * np.interp(
                a, s, v["still"][:, 4:] @ [1.0, c, b]
            )
            r += t * (
                np.interp(a, s, v["deep"] @ [1.0, 0.0, c, b])
                + h * np.interp(a, s, v["deep"][:, 1])
                + (1.0 - y) * v["late"][j]
                + y * v["late"][k]
            )
            qv = v["moves"] @ [1.0, c, b]
            r += (
                (1.0 - x0) * ((1.0 - w) * qv[i0, k0] + w * qv[i0, k0 + 1])
                + x0 * ((1.0 - w) * qv[i0 + 1, k0] + w * qv[i0 + 1, k0 + 1])
            )
            off.append(r)
        share, (hh, hz, zz) = np.clip(0.5 - a / (2.0 * e["overlap"]), 0.0, 1.0), weight(c, b)
        left += share * np.array(
            np.broadcast_arrays(
                hh * c * c,
                hh * c * b,
                hz * c,
                hh * c * b,
                hh * b * b,
                hz * b,
                hz * c,
                hz * b,
                zz * np.ones(len(d)),
            )
        ).reshape(3, 3, -1)
        along_f = hh * off[0] + hz * off[1]
        right += share * np.stack([along_f * c, along_f * b, hz * off[0] + zz * off[1]])
    return np.linalg.solve(left.transpose(2, 0, 1), right.T[..., None])[..., 0]


def _cell(knots: np.ndarray, x: np.ndarray):
    i = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(knots) - 2)
    return i, np.clip((x - knots[i]) / (knots[i + 1] - knots[i]), 0.0, 1.0)


def _facing(table: Dict[str, Any], normal: Optional[np.ndarray]):
    if normal is None:
        return lambda c, b: (1.0, 0.0, 1.0)
    flat = np.hypot(normal[:, 0], normal[:, 1])
    k = np.clip(
        np.interp(np.abs(normal[:, 2]), table["slope"], np.arange(len(table["slope"]))),
        0.0,
        len(table["slope"]) - 1.001,
    )
    i, r = k.astype(int), np.arange(len(k))
    rows = [
        np.array(table[w])[i] * (1.0 - k + i)[:, None] + np.array(table[w])[i + 1] * (k - i)[:, None]
        for w in ("across", "mixed", "along")
    ]

    def weight(c: float, b: float):
        q = (normal[:, 0] * c + normal[:, 1] * b) / np.maximum(flat, 1e-6)
        x = np.clip(np.degrees(np.arccos(np.clip(np.abs(q), 0.0, 1.0))) / 10.0 - 0.5, 0.0, 7.999)
        j = x.astype(int)
        hh, hz, zz = (v[r, j] * (1.0 - x + j) + v[r, j + 1] * (x - j) for v in rows)
        return hh, hz * np.sign(q) * np.sign(normal[:, 2]), zz

    return weight


def _jump(e: Dict[str, Any], v: Dict[str, Any], d: np.ndarray, z: np.ndarray) -> np.ndarray:
    f, r, shift = np.arctan2(d[:, 1], d[:, 0]), np.array(v["radius"]), np.array(v["shift"])
    a, m = np.hypot(d[:, 0], d[:, 1]), shift.shape[1]
    u = (z / e["pitch"] - e["sense"] * f / (2.0 * np.pi)) % 1.0 * m
    (i, x), j = _cell(r, a), np.floor(u).astype(int)
    x, y, j, k = x[:, None], (u - j)[:, None], j % m, (j + 1) % m
    s = (1.0 - x) * ((1.0 - y) * shift[i, j] + y * shift[i, k]) + x * ((1.0 - y) * shift[i + 1, j] + y * shift[i + 1, k])
    return np.stack([s[:, 0] * np.cos(f) - s[:, 1] * np.sin(f), s[:, 0] * np.sin(f) + s[:, 1] * np.cos(f), s[:, 2]], axis=1)


def _grid(r: Dict[str, Any], p: np.ndarray) -> np.ndarray:
    if isinstance(r["shift"], str):
        r["shift"] = np.frombuffer(zlib.decompress(base64.b64decode(r["shift"])), "<i2").reshape(*r["nodes"], 3) * r["unit"]
    q = np.clip((p - r["corner"]) / r["step"], 0.0, np.array(r["nodes"]) - 1.0)
    i = np.minimum(q.astype(int), np.array(r["nodes"]) - 2)
    t, out = q - i, 0.0
    for c in np.ndindex(2, 2, 2):
        out = out + np.prod(np.where(c, t, 1.0 - t), axis=1)[:, None] * r["shift"][tuple((i + c).T)]
    return out


def _spline(d: Dict[str, Any], p: np.ndarray) -> np.ndarray:
    centre, knots, weights, affine = (np.array(d[k], float) for k in ("centre", "control_points", "weights", "affine"))
    knots = (knots - centre) / d["scale"]
    out = np.empty_like(p)
    for i in range(0, len(p), 20000):
        u = (p[i : i + 20000] - centre) / d["scale"]
        r2 = (u * u).sum(1)[:, None] + (knots * knots).sum(1) - 2.0 * u @ knots.T
        out[i : i + 20000] = affine[0] + u @ affine[1:] - np.sqrt(np.maximum(r2, 0.0)) @ weights
    return out


def unit(v: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sheet_normals_xyz(c_xyz: np.ndarray) -> np.ndarray:
    """Compute grid unit normals for `(H, W, 3)` XYZ mesh coordinates (`nan` for holes)."""
    def step(axis: int) -> np.ndarray:
        a = np.moveaxis(c_xyz, axis, 0)
        on, off = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
        on[:-1], off[1:] = a[1:] - a[:-1], a[1:] - a[:-1]
        return np.moveaxis(np.where(np.isfinite(on), np.where(np.isfinite(off), on + off, on), off), 0, axis)

    return unit(np.cross(step(0), step(1)))


class HarmosAlignV2:
    """ZYX-friendly wrapper over exact upstream MIT `HARMOS` v2 `Transform`."""

    def __init__(self, source: Union[str, Path, Dict[str, Any]]) -> None:
        self._tx = Transform(source)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "HarmosAlignV2":
        return cls(Path(path))

    @property
    def is_fine_v2(self) -> bool:
        return bool(self._tx.fine is not None)

    def old_xyz_to_new_xyz(
        self,
        pts_old_xyz: np.ndarray,
        normal_old_xyz: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return self._tx(pts_old_xyz, back=False, normal=normal_old_xyz).astype(np.float32)

    def new_xyz_to_old_xyz(
        self,
        pts_new_xyz: np.ndarray,
        normal_new_xyz: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return self._tx(pts_new_xyz, back=True, normal=normal_new_xyz).astype(np.float32)

    def old_zyx_to_new_zyx(
        self,
        pts_old_zyx: np.ndarray,
        normal_old_zyx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        pts_xyz = np.asarray(pts_old_zyx, dtype=np.float64)[..., ::-1]
        nrm_xyz = None if normal_old_zyx is None else np.asarray(normal_old_zyx, dtype=np.float64)[..., ::-1]
        out_xyz = self._tx(pts_xyz, back=False, normal=nrm_xyz)
        return out_xyz[..., ::-1].astype(np.float32)

    def new_zyx_to_old_zyx(
        self,
        pts_new_zyx: np.ndarray,
        normal_new_zyx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        pts_xyz = np.asarray(pts_new_zyx, dtype=np.float64)[..., ::-1]
        nrm_xyz = None if normal_new_zyx is None else np.asarray(normal_new_zyx, dtype=np.float64)[..., ::-1]
        out_xyz = self._tx(pts_xyz, back=True, normal=nrm_xyz)
        return out_xyz[..., ::-1].astype(np.float32)

    def transform_normals_zyx(self, normals_old_zyx: np.ndarray, back: bool = False) -> np.ndarray:
        """Rotate surface normals via the inverse-transpose linear part of the transform."""
        m = self._tx.new_to_old[:3, :3] if back else np.linalg.inv(self._tx.new_to_old[:3, :3])
        nrm_xyz = np.asarray(normals_old_zyx, dtype=np.float64)[..., ::-1]
        rot_xyz = nrm_xyz @ np.linalg.inv(m)
        return unit(rot_xyz)[..., ::-1].astype(np.float32)
