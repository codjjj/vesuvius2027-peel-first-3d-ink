"""HARMOS non-rigid volume alignment between 2025* and 20261223* (vctomo-pag1000) reconstructions.

Adapted from MIT-licensed AndreasHad04/vctomo-align (Copyright (c) 2026 Andreas Hadjinicolaou).
Transforms (z, y, x) level-0 coordinates between original 2025* reconstructions and the Dec 23 2026
vctomo-pag1000 reconstructions (~0.11 voxel median accuracy, accounting for the 0.32% helical-pitch
error that shifts papyrus by -73 to +54 slices between 2025* and 20261223*).
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
import zlib
from pathlib import Path

import numpy as np

HARMOS_RAW_BASE = "https://raw.githubusercontent.com/AndreasHad04/vctomo-align/main/transforms"

HARMOS_PAIRS: dict[str, str] = {
    "PHerc1447": "PHerc1447/20261223155235-to-20250521151220/transform.json",
    "PHerc0125": "PHerc0125/20261223220532-to-20250821151825/transform.json",
    "PHerc0191": "PHerc0191/20261223220531-to-20250821151635/transform.json",
    "PHerc0211": "PHerc0211/20261223201402-to-20250821151803/transform.json",
    "PHerc0257": "PHerc0257/20261223202814-to-20250821151750/transform.json",
    "PHerc0268": "PHerc0268/20261223214137-to-20251110183117/transform.json",
    "PHerc0358": "PHerc0358/20261223203033-to-20250821151737/transform.json",
    "PHerc0813": "PHerc0813/20261223203449-to-20250821151723/transform.json",
    "PHerc1203": "PHerc1203/20261223201356-to-20250820131727/transform.json",
    "PHerc1218": "PHerc1218/20261223210333-to-20250521120456/transform.json",
}


def _cell(knots: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(knots) - 2)
    return i, np.clip((x - knots[i]) / (knots[i + 1] - knots[i]), 0.0, 1.0)


def _facing(table: dict, normal: np.ndarray | None):
    if normal is None:
        return lambda c, b: (1.0, 0.0, 1.0)
    flat = np.hypot(normal[:, 0], normal[:, 1])
    k = np.clip(
        np.interp(np.abs(normal[:, 2]), table["slope"], np.arange(len(table["slope"]))),
        0,
        len(table["slope"]) - 1.001,
    )
    i, r = k.astype(int), np.arange(len(k))
    rows = [
        np.array(table[w])[i] * (1 - k + i)[:, None] + np.array(table[w])[i + 1] * (k - i)[:, None]
        for w in ("across", "mixed", "along")
    ]

    def weight(c: float, b: float):
        q = (normal[:, 0] * c + normal[:, 1] * b) / np.maximum(flat, 1e-6)
        x = np.clip(np.degrees(np.arccos(np.clip(np.abs(q), 0, 1))) / 10 - 0.5, 0, 7.999)
        j = x.astype(int)
        hh, hz, zz = (v[r, j] * (1 - x + j) + v[r, j + 1] * (x - j) for v in rows)
        return hh, hz * np.sign(q) * np.sign(normal[:, 2]), zz

    return weight


def _views(e: dict, g: dict, d: np.ndarray, z: np.ndarray, normal: np.ndarray | None) -> np.ndarray:
    s, n, weight = np.array(e["s"]), e["views"], _facing(e["facing"], normal)
    h = z / e["height"] - 0.5
    left = np.zeros((3, 3, len(d)))
    right = np.zeros((3, len(d)))
    joint, floors = np.array(e["joint"]), np.array(e["floors"])
    k0, w = _cell(floors, z)
    for f in np.arange(n) * 2 * np.pi / n:
        c, b = np.cos(f), np.sin(f)
        a = d @ [c, b]
        t = d @ [-b, c] / 3000.0
        u = (z / e["pitch"] - e["sense"] * f / (2 * np.pi)) % 1.0
        (i, x), (i0, x0), off = _cell(s, a), _cell(joint, a), []
        for part in ("across", "along"):
            v = {k: np.array(wv) for k, wv in g[part].items()}
            m = v["turn"].shape[1]
            j = np.floor(u * m).astype(int)
            y, j, k = u * m - j, j % m, (j + 1) % m
            r = (
                (1 - x) * ((1 - y) * v["turn"][i, j] + y * v["turn"][i, k])
                + x * ((1 - y) * v["turn"][i + 1, j] + y * v["turn"][i + 1, k])
            )
            r += np.interp(a, s, v["still"][:, :4] @ [c, b, np.cos(2 * f), np.sin(2 * f)])
            r += h * np.interp(a, s, v["still"][:, 4:] @ [1, c, b])
            r += t * (
                np.interp(a, s, v["deep"] @ [1, 0, c, b])
                + h * np.interp(a, s, v["deep"][:, 1])
                + (1 - y) * v["late"][j]
                + y * v["late"][k]
            )
            q = v["moves"] @ [1, c, b]
            r += (
                (1 - x0) * ((1 - w) * q[i0, k0] + w * q[i0, k0 + 1])
                + x0 * ((1 - w) * q[i0 + 1, k0] + w * q[i0 + 1, k0 + 1])
            )
            off.append(r)
        share = np.clip(0.5 - a / (2 * e["overlap"]), 0.0, 1.0)
        hh, hz, zz = weight(c, b)
        left += share * np.array(
            np.broadcast_arrays(
                hh * c * c, hh * c * b, hz * c,
                hh * c * b, hh * b * b, hz * b,
                hz * c, hz * b, zz * np.ones(len(d)),
            )
        ).reshape(3, 3, -1)
        along_f = hh * off[0] + hz * off[1]
        right += share * np.stack([along_f * c, along_f * b, hz * off[0] + zz * off[1]])
    return np.linalg.solve(left.transpose(2, 0, 1), right.T[..., None])[..., 0]


def _jump(e: dict, v: dict, d: np.ndarray, z: np.ndarray) -> np.ndarray:
    f = np.arctan2(d[:, 1], d[:, 0])
    r = np.array(v["radius"])
    shift = np.array(v["shift"])
    a, m = np.hypot(d[:, 0], d[:, 1]), shift.shape[1]
    u = (z / e["pitch"] - e["sense"] * f / (2 * np.pi)) % 1.0 * m
    (i, x), j = _cell(r, a), np.floor(u).astype(int)
    x, y, j, k = x[:, None], (u - j)[:, None], j % m, (j + 1) % m
    s = (1 - x) * ((1 - y) * shift[i, j] + y * shift[i, k]) + x * ((1 - y) * shift[i + 1, j] + y * shift[i + 1, k])
    return np.stack([s[:, 0] * np.cos(f) - s[:, 1] * np.sin(f), s[:, 0] * np.sin(f) + s[:, 1] * np.cos(f), s[:, 2]], 1)


def _grid(r: dict, p: np.ndarray) -> np.ndarray:
    if isinstance(r["shift"], str):
        r["shift"] = np.frombuffer(zlib.decompress(base64.b64decode(r["shift"])), "<i2").reshape(*r["nodes"], 3) * r["unit"]
    q = np.clip((p - r["corner"]) / r["step"], 0, np.array(r["nodes"]) - 1)
    i = np.minimum(q.astype(int), np.array(r["nodes"]) - 2)
    t, out = q - i, 0
    for c in np.ndindex(2, 2, 2):
        out = out + np.prod(np.where(c, t, 1 - t), 1)[:, None] * r["shift"][tuple((i + c).T)]
    return out


class HarmosTransform:
    """Exact HARMOS point transform between old (2025*) and new (20261223*) volumes."""

    def __init__(self, json_path: str | Path):
        t = json.loads(Path(json_path).read_text())
        self.new_to_old = np.vstack([t["transformation_matrix"], [0, 0, 0, 1]])
        self.fine = t.get("fit", {}).get("fine")

    def transform_xyz(self, p_xyz: np.ndarray, *, back: bool = False, normal_xyz: np.ndarray | None = None) -> np.ndarray:
        """Transform (N, 3) (x, y, z) coordinates: old->new (back=False) or new->old (back=True)."""
        p = np.asarray(p_xyz, dtype=np.float64)
        if self.fine:
            n = np.full(p.shape, np.nan) if normal_xyz is None else np.asarray(normal_xyz, dtype=np.float64)
            q = np.empty_like(p)
            known = np.isfinite(n).all(axis=1)
            for part, k in (("sheet", np.flatnonzero(known)), ("point", np.flatnonzero(~known))):
                if len(k) == 0:
                    continue
                for idx in np.array_split(k, len(k) // 50000 + 1):
                    q[idx] = (self._to_old if back else self._to_new)(p[idx], part, n[idx])
            return q
        m = self.new_to_old if back else np.linalg.inv(self.new_to_old)
        return p @ m[:3, :3].T + m[:3, 3]

    def transform_zyx(self, p_zyx: np.ndarray, *, back: bool = False, normal_zyx: np.ndarray | None = None) -> np.ndarray:
        """Transform (N, 3) (z, y, x) coordinates: old->new (back=False) or new->old (back=True)."""
        p_xyz = np.asarray(p_zyx, dtype=np.float64)[..., ::-1]
        n_xyz = None if normal_zyx is None else np.asarray(normal_zyx, dtype=np.float64)[..., ::-1]
        q_xyz = self.transform_xyz(p_xyz, back=back, normal_xyz=n_xyz)
        return q_xyz[..., ::-1]

    def _to_new(self, p: np.ndarray, part: str, normal: np.ndarray) -> np.ndarray:
        e, g = self.fine, self.fine[part]
        p = p.copy()
        z = p[:, 2].copy()
        for first in e["missing_slices"]:
            p[:, 2] += np.clip(z - first + 1, 0, 1)
        d, z = p[:, :2] - e["centre"], p[:, 2]
        x, y = d.T / 4000.0
        q = p + np.stack([np.ones(len(p)), x, y, x * x, x * y, y * y, z / 1e4 - 1.0], 1) @ g["smooth"]
        q += np.stack([np.interp(z, e["z"], a) for a in np.transpose(g["drift"])], 1)
        q += _views(e, g, d, z, normal if part == "sheet" else None) + _grid(g["rest"], p)
        return q + _jump(e, g["jump"], d, z) if "jump" in g else q

    def _to_old(self, q: np.ndarray, part: str, normal: np.ndarray) -> np.ndarray:
        m = self.new_to_old[:3]
        p = q @ m[:, :3].T + m[:, 3]
        for _ in range(4):
            p -= (self._to_new(p, part, normal) - q) @ m[:, :3].T
        return p


def load_harmos_transform(scroll: str, cache_dir: str | Path) -> HarmosTransform:
    if scroll not in HARMOS_PAIRS:
        raise ValueError(f"No HARMOS transform registered for {scroll}")
    rel = HARMOS_PAIRS[scroll]
    dst = Path(cache_dir) / "harmos" / f"{scroll}_transform.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(".json.part")
        urllib.request.urlretrieve(f"{HARMOS_RAW_BASE}/{rel}", tmp)
        os.replace(tmp, dst)
    return HarmosTransform(dst)
