"""Mesh-free 256^3 lift predictors (yupengtang lift + compliant planar readers).

Supports standard surface-score linear interpolation writeback across compliant MIT planar
readers (`argus-v3`, `reader-v3`, `reader-v4`, `rectina-m6`, `kalamos-s`) via
`vesuvius3d.readers.koine_planar.load_koine_planar`.
"""
from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..eval.predictor import CropPredictor

# Compliant whitelisted planar checkpoints (zero dependency on dev-only baselines.readers)
_COMPLIANT_PLANAR_CHECKPOINTS: dict[str, dict[str, str]] = {
    "argus-v3": {
        "repo": "ruiconte/argus-v3",
        "filename": "argus-v3.pth",
        "revision": "dc8eaad65adda3722a8c57d93fb5cb98811e845b",
        "sha256": "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
        "kind": "planar17",
    },
    "reader-v3": {
        "repo": "domenicor046/reader-v3",
        "filename": "reader-v3.pth",
        "revision": "aee1d64bced4eb35546348f3d276b9e2a0b99c46",
        "sha256": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
        "kind": "planar17",
    },
    "reader-v4": {
        "repo": "domenicor046/reader-v4",
        "filename": "reader-v4.pth",
        "revision": "56c942feb4",
        "sha256": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
        "kind": "planar17",
    },
}


def _optional_dev_readers():
    try:
        return importlib.import_module("vesuvius3d.baselines.readers")
    except ImportError as exc:
        raise ImportError(
            "Non-compliant dev reference readers are intentionally excluded from the public release tree."
        ) from exc


def _fetch_compliant_planar_checkpoint(name: str, cache_dir: str | Path) -> Path:
    if name not in _COMPLIANT_PLANAR_CHECKPOINTS:
        return _optional_dev_readers().fetch_checkpoint(name, cache_dir)
    from huggingface_hub import hf_hub_download

    meta = _COMPLIANT_PLANAR_CHECKPOINTS[name]
    out_dir = Path(cache_dir) / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = Path(
            hf_hub_download(
                repo_id=meta["repo"],
                filename=meta["filename"],
                revision=meta["revision"],
                local_dir=str(out_dir / name),
            )
        )
    except Exception:
        path = Path(
            hf_hub_download(
                repo_id=meta["repo"],
                filename=meta["filename"],
                local_dir=str(out_dir / name),
            )
        )
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != meta["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {name}: got {h.hexdigest()}, expected {meta['sha256']}")
    return path


def _gauss1d(s: float, dev: torch.device) -> torch.Tensor:
    r = max(1, int(3 * s + 0.5))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / s) ** 2)
    return k / k.sum()


def _blur3d(v: torch.Tensor, s: float) -> torch.Tensor:
    k = _gauss1d(s, v.device)
    r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]
        sh[ax] = len(k)
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v


def _tensor_field(x: torch.Tensor, sig_grad: float = 1.0, sig_int: float = 4.0) -> torch.Tensor:
    v = F.avg_pool3d(_blur3d(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((x[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [_blur3d(j, sig_int / 4.0)[0, 0] for j in J]
    return torch.stack([
        torch.stack([J[0], J[3], J[4]], -1),
        torch.stack([J[3], J[1], J[5]], -1),
        torch.stack([J[4], J[5], J[2]], -1),
    ], -2)


def eigh_3x3_symmetric(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form GPU-safe eigendecomposition for batched (..., 3, 3) real symmetric matrices.

    Avoids cuSOLVER's syevjBatched 66+ GiB workspace blowup on CUDA 12.x for large 3D batches
    such as (64, 64, 64, 3, 3) structure tensors. Returns (evals_asc (..., 3), principal_vec (..., 3))
    in float32, where evals_asc[..., 2] is the largest eigenvalue and principal_vec is its unit eigenvector.
    """
    A = M.to(torch.float64)
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a11, a12, a22 = A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]

    # Exact Cardano trigonometric formula (Smith 1961) for eigenvalues of 3x3 real symmetric matrix
    p1 = a01 * a01 + a02 * a02 + a12 * a12
    q = (a00 + a11 + a22) / 3.0
    b00, b11, b22 = a00 - q, a11 - q, a22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1
    p = torch.sqrt((p2 / 6.0).clamp_min(0.0))
    inv_p = torch.where(p > 1e-12, 1.0 / p.clamp_min(1e-12), torch.zeros_like(p))

    # B = (A - qI) / p; det(B) / 2 in [-1, 1]
    c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
    c01, c02, c12 = a01 * inv_p, a02 * inv_p, a12 * inv_p
    det_b = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = (0.5 * det_b).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3.0

    eig2 = q + 2.0 * p * torch.cos(phi)
    eig0 = q + 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    eig1 = 3.0 * q - eig2 - eig0

    # Handle diagonal/isotropic fallback cleanly
    diag_sorted, _ = torch.sort(torch.stack([a00, a11, a22], dim=-1), dim=-1)
    is_diag = (p1 <= 1e-24)
    evals = torch.where(is_diag[..., None], diag_sorted, torch.stack([eig0, eig1, eig2], dim=-1))
    lmax = evals[..., 2]

    # Principal eigenvector of (A - lmax * I) via largest-norm cross product of its 3 rows
    r0 = torch.stack([a00 - lmax, a01, a02], dim=-1)
    r1 = torch.stack([a01, a11 - lmax, a12], dim=-1)
    r2 = torch.stack([a02, a12, a22 - lmax], dim=-1)
    u01 = torch.linalg.cross(r0, r1, dim=-1)
    u02 = torch.linalg.cross(r0, r2, dim=-1)
    u12 = torch.linalg.cross(r1, r2, dim=-1)
    cands = torch.stack([u01, u02, u12], dim=-2)          # (..., 3, 3)
    norms2 = (cands * cands).sum(dim=-1)                  # (..., 3)
    best_i = norms2.argmax(dim=-1)                        # (...)
    vec = cands.gather(-2, best_i[..., None, None].expand(*best_i.shape, 1, 3)).squeeze(-2)
    vn = torch.linalg.norm(vec, dim=-1, keepdim=True)

    # Fallback for diagonal / degenerate matrices: canonical axis of largest diagonal entry
    diag_idx = torch.stack([a00, a11, a22], dim=-1).argmax(dim=-1)
    eye3 = torch.eye(3, dtype=torch.float64, device=M.device)
    fallback = eye3[diag_idx]
    vec = torch.where(vn > 1e-12, vec / vn.clamp_min(1e-12), fallback)
    return evals.float(), vec.float()


def sheet_normals(x: torch.Tensor, sig_grad: float = 1.0, sig_int: float = 4.0) -> tuple[torch.Tensor, torch.Tensor]:
    M = _tensor_field(x, sig_grad, sig_int)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    M = M / (tr[..., None, None] + 1e-6)
    ev, n = eigh_3x3_symmetric(M)
    conf = (ev[..., 2] - ev[..., 1]) * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)
    return n.permute(3, 0, 1, 2), conf


def fast_mad(x: torch.Tensor, valid: torch.Tensor, nb: int = 2048) -> torch.Tensor:
    """Histogram-based robust_mad per tile (clip p1..p99, center on median, scale by 1.4826 * MAD)."""
    N = x.shape[0]
    bw = 256.0 / nb
    dev = x.device
    idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).double()
    n = h.sum(1, keepdim=True)
    c = h.cumsum(1)

    def qt(f: float) -> torch.Tensor:
        t = f * n
        i = torch.searchsorted(c, t).clamp(max=nb - 1)
        p = c.gather(1, i) - h.gather(1, i)
        return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw

    lo, hi, med = qt(0.01), qt(0.99), qt(0.50)
    d = (((torch.arange(nb, device=dev) + 0.5) * bw)[None] - med).abs()
    o = d.argsort(1)
    i = torch.searchsorted(h.gather(1, o).cumsum(1), 0.5 * n).clamp(max=nb - 1)
    mad = 1.4826 * d.gather(1, o).gather(1, i)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1) for t in (lo, hi, med, mad))
    y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x))
    return y * (n.view(N, 1, 1, 1) >= 2000)


class LiftCropPredictor(CropPredictor):
    """Unified yupengtang-style 256^3 lift supporting argus-v3, reader-v3, reader-v4, and reader-v5.

    For Reader V5:
    - writeback="interp": standard linear interpolation of surface ink probabilities across height fields.
    - writeback="autofocus": uses Reader V5's predicted per-pixel focus offset dz to splat ink
      probabilities onto the auto-focused sheet depth h_focus = h_s + k_focus * nl with Gaussian
      kernel sigma_focus and soft focus-density gating tau!
    """

    def __init__(
        self,
        reader_name: str,
        *,
        ckpt_path: str | Path | None = None,
        cache_dir: str | Path = "/tmp/vesuvius_cache",
        device: str = "cuda",
        name: str | None = None,
        # Released yupengtang lift settings (reproduces ~0.876-0.878 on PHerc0841 PR #2877)
        step: int = 4,
        tile: int = 256,
        grid: int = 8,
        batch: int = 12,
        smooth: float = 4.0,
        flip_w: bool = True,
        mirror: bool = False,
        rot180: bool = True,
        iters: int = 8,
        lam: float = 0.05,
        anch: float = 0.03,
        smax: float = 96.0,
        weigh: bool = True,
        cg: int = 30,
        amp: bool = True,
        # Reader V5 writeback options
        writeback: str = "interp",        # "interp" | "autofocus" | "both"
        autofocus_sigma: float = 1.5,     # Gaussian depth kernel width in voxels
        autofocus_tau: float = 0.35,      # Soft background-gating prior in denominator
        autofocus_dz_sigma: float = 4.5,  # Down-weight large |dz| surfaces (>4 layers)
        autofocus_sign: float = 1.0,      # +1.0 uses exact derived sign (-1 if flip_w else +1); -1.0 for ablation
        use_v5_side: bool = False,        # Optional: use V5's polarity head instead of umbilicus
        recalibrate_ls: float = 0.0,      # Optional: undo BCE label smoothing (e.g. 0.5 for ls=0.5 models)
    ):
        self.reader_name = reader_name
        self.name = name or (f"lift_{reader_name}" if writeback == "interp" else f"lift_{reader_name}_{writeback}")
        self.dev = torch.device(device)
        self._ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self._cache_dir = Path(cache_dir)

        if reader_name in _COMPLIANT_PLANAR_CHECKPOINTS:
            kind = _COMPLIANT_PLANAR_CHECKPOINTS[reader_name]["kind"]
        elif reader_name == "reader-v5" or (self._ckpt_path and str(self._ckpt_path).endswith(".pt")):
            kind = "reader_v5"
        else:
            kind = "planar17"
        self.is_v5 = (kind == "reader_v5")
        self.layers = 21 if self.is_v5 else 17
        self.net: nn.Module | None = None
        self.side_scores: list[float] = []

        if writeback in ("autofocus", "both") and not self.is_v5:
            raise ValueError("writeback='autofocus'/'both' requires Reader V5")
        self.output_names: list[str] = (
            [f"lift_{reader_name}_interp", f"lift_{reader_name}_autofocus"]
            if writeback == "both"
            else [self.name]
        )

        self.step = step
        self.tile = tile
        self.grid = grid
        self.batch = batch if not self.is_v5 else min(batch, 8)
        self.smooth = smooth
        self.flip_w = flip_w
        self.mirror = mirror
        self.rot180 = rot180
        self.iters = iters
        self.lam = lam
        self.anch = anch
        self.smax = smax
        self.weigh = weigh
        self.cg = cg
        self.amp = amp
        self.writeback = writeback
        self.autofocus_sigma = autofocus_sigma
        self.autofocus_tau = autofocus_tau
        self.autofocus_dz_sigma = autofocus_dz_sigma
        self.autofocus_sign = autofocus_sign
        self.use_v5_side = use_v5_side
        self.recalibrate_ls = float(recalibrate_ls)

    def _frame(self, n: torch.Tensor, conf: torch.Tensor, outward: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
        w = torch.linalg.eigh(T.double().cpu())[1][:, 2].float().to(self.dev)
        if outward is not None:
            o = torch.tensor(outward, dtype=torch.float32, device=self.dev)
            w = w if (w @ o) >= 0 else -w
        z = torch.tensor([1.0, 0.0, 0.0], device=self.dev)
        v = -(z - (z @ w) * w)
        v = v / v.norm().clamp_min(1e-6)
        u = -torch.linalg.cross(w, -v)
        if self.mirror:
            u = -u
        return u / u.norm().clamp_min(1e-6), v, w

    @torch.no_grad()
    def _heights(
        self,
        n: torch.Tensor,
        conf: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        G = self.tile // self.grid
        a = (torch.arange(G, device=self.dev) + 0.5) * self.grid - self.tile / 2.0
        R = 0.5 * size * math.sqrt(3.0)
        s = torch.arange(-R, R, self.step, device=self.dev)
        half = size / 2.0 - 0.5
        ext = half * w.abs().sum()
        s = s[(s >= -ext) & (s <= ext) & (s.abs() <= self.smax)]
        S = len(s)

        nw = torch.einsum("azyx,a->zyx", n, w)
        sg = torch.where(nw < 0, -1.0, 1.0)
        nw = (nw * sg).clamp_min(0.25)
        slope = torch.stack([
            -torch.einsum("azyx,a->zyx", n, u) * sg / nw,
            -torch.einsum("azyx,a->zyx", n, v) * sg / nw,
            torch.ones_like(nw),
        ])
        fld = _blur3d((slope * conf)[None].transpose(0, 1), self.smooth / 4.0).transpose(0, 1)
        V, U = torch.meshgrid(a, a, indexing="ij")
        base = U[..., None] * u + V[..., None] * v

        def at(h_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            P = base[None] + h_cur[..., None] * w
            q = P / (size / 2.0)
            f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]

        h = s[:, None, None].expand(S, G, G).clone()
        r2 = U ** 2 + V ** 2
        anchor = self.anch * torch.exp(-r2 / (2.0 * (2 * self.grid) ** 2))

        for it in range(self.iters):
            gu, gv, cw = at(h)
            cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1])
            wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * self.grid
            bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * self.grid

            def A(t: torch.Tensor) -> torch.Tensor:
                du = wu * (t[:, :, 1:] - t[:, :, :-1])
                dv = wv * (t[:, 1:] - t[:, :-1])
                o = anchor * t
                o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                for d_ax in (1, 2):
                    k = t.narrow(d_ax, 2, G - 2) - 2 * t.narrow(d_ax, 1, G - 2) + t.narrow(d_ax, 0, G - 2)
                    p = [0, 0, 0, 0]
                    i_ax = 2 * (2 - d_ax)
                    for off_p, m in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        pp = list(p)
                        pp[i_ax] = off_p
                        pp[i_ax + 1] = 2 - off_p
                        o = o + self.lam * m * F.pad(k, pp)
                return o

            b = anchor * s[:, None, None]
            tu, tv = wu * bu, wv * bv
            b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x_cg = h.clone()
            r = b - A(x_cg)
            p_cg = r.clone()
            rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(self.cg):
                Ap = A(p_cg)
                al = rs / (p_cg * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12)
                x_cg = x_cg + al * p_cg
                r = r - al * Ap
                rn = (r * r).sum((1, 2), keepdim=True)
                p_cg = r + rn / rs.clamp_min(1e-12) * p_cg
                rs = rn
            h = 0.3 * h + 0.7 * x_cg if it < self.iters - 1 else x_cg

        h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=self.dev)[:, None, None]
        return s, h

    def _writeback_interp(
        self,
        H: torch.Tensor,
        P: torch.Tensor,
        G: torch.Tensor,
        wi: torch.Tensor,
    ) -> torch.Tensor:
        S, T, _ = H.shape
        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous()
        Pc = P.permute(1, 2, 0).reshape(-1, S)
        W = wi[None].expand(Hc.shape[0], -1).contiguous()
        j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j)
        t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0.0, 1.0)
        mixw = lambda A: A.gather(1, j - 1) * (1.0 - t) + A.gather(1, j) * t
        Rv = mixw(Pc)
        if self.weigh:
            inr = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float()
            Gc = G.permute(1, 2, 0).reshape(-1, S)
            Rv = torch.stack([Rv * inr, mixw(Gc) * inr], dim=0)
        else:
            Rv = Rv[None]
        return Rv.reshape(-1, T * T, len(wi)).transpose(1, 2).reshape(1, -1, len(wi), T, T)

    def _writeback_autofocus(
        self,
        H: torch.Tensor,
        P: torch.Tensor,
        DZ: torch.Tensor,
        NL: torch.Tensor,
        G: torch.Tensor,
        wi: torch.Tensor,
    ) -> torch.Tensor:
        """Auto-focus localized writeback for Reader V5.

        Each lifted surface s at (u, v) splats its predicted ink probability P_s(u, v) onto its
        auto-focused depth h_focus = H_s + k_focus * nl_s with narrow Gaussian width autofocus_sigma.
        """
        S, T, _ = H.shape
        L = len(wi)
        sign_dir = (-1.0 if self.flip_w else 1.0) * self.autofocus_sign
        H_focus = H + sign_dir * DZ * NL  # (S, T, T)

        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous()
        Hf = H_focus.permute(1, 2, 0).reshape(-1, S).contiguous()
        Pc = P.permute(1, 2, 0).reshape(-1, S).contiguous()
        Gc = G.permute(1, 2, 0).reshape(-1, S).contiguous()
        Dz_c = DZ.permute(1, 2, 0).reshape(-1, S).contiguous()

        N_pix = Hc.shape[0]
        rv_ink = torch.zeros((N_pix, L), dtype=torch.float32, device=self.dev)
        rv_val = torch.zeros((N_pix, L), dtype=torch.float32, device=self.dev) if self.weigh else None

        inv_2sig2 = 0.5 / (self.autofocus_sigma ** 2)
        inv_2dz2 = 0.5 / (self.autofocus_dz_sigma ** 2)
        tau = self.autofocus_tau
        chunk_sz = 8192

        for start in range(0, N_pix, chunk_sz):
            end = min(start + chunk_sz, N_pix)
            hf = Hf[start:end]   # (C, S)
            pc = Pc[start:end]   # (C, S)
            gc = Gc[start:end]   # (C, S)
            dz = Dz_c[start:end] # (C, S)
            hc = Hc[start:end]   # (C, S)

            # Weight each surface vote by validity * reliability(|dz|) * Gaussian(w - h_focus)
            rel_w = gc * torch.exp(-(dz ** 2) * inv_2dz2)  # (C, S)
            diff = wi[None, :, None] - hf[:, None, :]      # (C, L, S)
            kern = torch.exp(-(diff ** 2) * inv_2sig2) * rel_w[:, None, :]  # (C, L, S)
            den = kern.sum(dim=2)                          # (C, L)
            num = (kern * pc[:, None, :]).sum(dim=2)       # (C, L)
            # Soft focus-density gated probability: suppresses off-sheet bleed where den ~ 0!
            p_loc = num / (den + tau)
            inr = ((wi[None, :] >= hc[:, :1]) & (wi[None, :] <= hc[:, -1:])).float()
            rv_ink[start:end] = p_loc * inr

            if rv_val is not None:
                # Keep standard validity support so crop Gaussian blending averages valid 3D space
                W_c = wi[None].expand(end - start, -1).contiguous()
                j = torch.searchsorted(hc, W_c).clamp(1, S - 1)
                h0, h1 = hc.gather(1, j - 1), hc.gather(1, j)
                t = ((W_c - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0.0, 1.0)
                g_interp = gc.gather(1, j - 1) * (1.0 - t) + gc.gather(1, j) * t
                rv_val[start:end] = g_interp * inr

        if rv_val is not None:
            Rv = torch.stack([rv_ink, rv_val], dim=0)
        else:
            Rv = rv_ink[None]
        return Rv.reshape(-1, T * T, L).transpose(1, 2).reshape(1, -1, L, T, T)

    def _ensure_loaded(self) -> nn.Module:
        if self.net is None:
            path = (
                self._ckpt_path
                if self._ckpt_path is not None
                else _fetch_compliant_planar_checkpoint(self.reader_name, self._cache_dir)
            )
            if self.is_v5:
                self.net = _optional_dev_readers().load_reader_v5(path, device=str(self.dev))
            else:
                # Prefer canonical load_koine_planar (supports argus-v3, reader-v3, reader-v4, rectina-m6, kalamos-s!)
                try:
                    from ..readers.koine_planar import load_koine_planar
                    loaded = load_koine_planar(path, device=str(self.dev))
                    self.net = loaded[0] if isinstance(loaded, tuple) else loaded
                except Exception:
                    self.net = _optional_dev_readers().load_planar_reader(path, device=str(self.dev))
        return self.net

    def reset_stats(self) -> None:
        self.side_scores.clear()

    @torch.inference_mode()
    def predict_crop(
        self,
        crop_u8: np.ndarray,
        outward_zyx: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        net = self._ensure_loaded()
        x = torch.as_tensor(crop_u8, device=self.dev, dtype=torch.float32)
        size = x.shape[0]
        half = size / 2.0 - 0.5
        T = self.tile

        n, conf = sheet_normals(x)
        u, v, w = self._frame(n, conf, outward_zyx)
        s, h = self._heights(n, conf, u, v, w, size)
        S = len(s)

        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]
        a = torch.arange(T, device=self.dev) + 0.5 - T / 2.0
        V, U = torch.meshgrid(a, a, indexing="ij")
        base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]
        gv = torch.gradient(H, dim=1)[0]
        nl = torch.sqrt(1.0 + gu ** 2 + gv ** 2)
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]

        ks = torch.arange(self.layers, device=self.dev, dtype=torch.float32) - self.layers // 2
        if self.flip_w:
            ks = -ks

        P = torch.zeros((S, T, T), device=self.dev)
        DZ = torch.zeros((S, T, T), device=self.dev) if self.is_v5 else None
        G = torch.zeros((S, T, T), device=self.dev)
        vol = x[None, None]
        fl = [(), (3, 4)] if self.rot180 else [()]

        for i in range(0, S, self.batch):
            c = base[None] + H[i : i + self.batch][..., None] * w
            B = c.shape[0]
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N[i : i + self.batch][:, None]
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(
                vol,
                (q / (size / 2.0)).flip(-1).view(1, B * self.layers, T, T, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0].view(B, self.layers, T, T)
            ok = ins & (lay > 0)
            if not (ok.float().mean((1, 2, 3)) > 0.02).any():
                continue
            inp = fast_mad(lay, ok)[:, None]
            p_acc = torch.zeros((B, T, T), device=self.dev)
            dz_acc = torch.zeros((B, T, T), device=self.dev) if self.is_v5 else None

            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp and self.dev.type == "cuda"):
                for f_dims in fl:
                    x_f = torch.flip(inp, f_dims) if f_dims else inp
                    if self.is_v5:
                        logit, off = net(x_f)
                        if not f_dims and len(self.side_scores) < 200 and i == (S // 2 // self.batch) * self.batch:
                            self.side_scores.append(float(torch.sigmoid(net.side(x_f[:2])).mean().item()))
                        prob = torch.sigmoid(logit.float())[:, 0]
                        off_f = off.float()[:, 0]
                        if f_dims:
                            sp = [d - 2 for d in f_dims]
                            prob = torch.flip(prob, sp)
                            off_f = torch.flip(off_f, sp)
                        p_acc = p_acc + prob
                        dz_acc = dz_acc + off_f
                    else:
                        logit = net(x_f)
                        if isinstance(logit, dict):
                            logit = logit["ink"]
                        if isinstance(logit, (list, tuple)):
                            logit = logit[0]
                        prob = torch.sigmoid(logit.float()).reshape(B, T, T)
                        if f_dims:
                            prob = torch.flip(prob, [d - 2 for d in f_dims])
                        p_acc = p_acc + prob

            g_mask = (ok.float().mean(1) > 0.5).float()
            G[i : i + B] = g_mask
            p_mean = p_acc / len(fl)
            if self.recalibrate_ls > 0.0:
                from ..readers.koine_planar import recalibrate_label_smoothed_prob
                p_mean = recalibrate_label_smoothed_prob(p_mean, label_smoothing=self.recalibrate_ls)
            P[i : i + B] = p_mean * g_mask
            if DZ is not None:
                DZ[i : i + B] = (dz_acc / len(fl)) * g_mask

        wi = torch.arange(int(math.floor(float(s[0]))) - 2, int(math.ceil(float(s[-1]))) + 3, device=self.dev).float()
        g_c = torch.arange(size, device=self.dev, dtype=torch.float32) - half
        Z, Y, X = torch.meshgrid(g_c, g_c, g_c, indexing="ij")
        Q = torch.stack([Z, Y, X], -1)
        cu, cv, cw = Q @ u, Q @ v, Q @ w
        co = torch.stack([cu / (T / 2.0), cv / (T / 2.0), 2.0 * (cw - wi[0] + 0.5) / len(wi) - 1.0], -1)[None]
        mask_x = (x > 0)

        def _sample_back(Rv_vol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            out = F.grid_sample(Rv_vol, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            valid = out[1] if self.weigh else None
            pred = out[0] * mask_x
            return pred, valid

        if self.writeback == "both" and DZ is not None:
            Rv_interp = self._writeback_interp(H, P, G, wi)
            Rv_af = self._writeback_autofocus(H, P, DZ, nl, G, wi)
            return {
                self.output_names[0]: _sample_back(Rv_interp),
                self.output_names[1]: _sample_back(Rv_af),
            }
        elif self.writeback == "autofocus" and DZ is not None:
            Rv = self._writeback_autofocus(H, P, DZ, nl, G, wi)
            return _sample_back(Rv)
        else:
            Rv = self._writeback_interp(H, P, G, wi)
            return _sample_back(Rv)

    def close(self) -> None:
        del self.net
        self.net = None


@torch.inference_mode()
def run_2d_oracle_on_window(
    reader_name: str,
    ct_stack: np.ndarray,
    *,
    cache_dir: str | Path = "/tmp/vesuvius_cache",
    device: str = "cuda",
    tile: int = 256,
    stride: int = 128,
    reverse_layers: bool = False,
) -> np.ndarray:
    """Run a 2D/2.5D reader directly on a rendered (K, H, W) GT-mesh CT stack as a 2D oracle."""
    path = _fetch_compliant_planar_checkpoint(reader_name, cache_dir)
    is_v5 = reader_name == "reader-v5"
    need_k = 21 if is_v5 else 17
    K, H, W = ct_stack.shape
    s = ct_stack[::-1] if reverse_layers else ct_stack
    mid = K // 2
    half = need_k // 2
    idx = np.clip(np.arange(mid - half, mid + half + 1), 0, K - 1)
    s = np.ascontiguousarray(s[idx], dtype=np.float32)

    dev = torch.device(device)
    if is_v5:
        net = _optional_dev_readers().load_reader_v5(path, device=device)
    else:
        from ..readers.koine_planar import load_koine_planar

        loaded = load_koine_planar(path, device=device)
        net = loaded[0] if isinstance(loaded, tuple) else loaded

    pad_h = max(0, tile - H)
    pad_w = max(0, tile - W)
    s_pad = np.pad(s, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect") if (pad_h or pad_w) else s
    Hp, Wp = s_pad.shape[1:]
    ys = list(range(0, max(1, Hp - tile + 1), stride))
    if ys[-1] + tile < Hp:
        ys.append(Hp - tile)
    xs = list(range(0, max(1, Wp - tile + 1), stride))
    if xs[-1] + tile < Wp:
        xs.append(Wp - tile)

    g1 = torch.exp(-0.5 * ((torch.arange(tile, device=dev) - (tile - 1) / 2.0) / (tile * 0.1875)) ** 2)
    win = (g1[:, None] * g1[None]).clamp_min(1e-3)
    acc = torch.zeros((Hp, Wp), device=dev)
    ws = torch.zeros((Hp, Wp), device=dev)

    st_t = torch.from_numpy(s_pad).to(dev)
    for y in ys:
        for x in xs:
            patch = st_t[None, :, y : y + tile, x : x + tile]
            ok = patch > 0
            if ok.float().mean() < 0.02:
                continue
            inp = fast_mad(patch, ok)[:, None]
            p_acc = torch.zeros((tile, tile), device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                for f_dims in ((), (3, 4)):
                    xf = torch.flip(inp, f_dims) if f_dims else inp
                    if is_v5:
                        logit, _ = net(xf)
                        pr = torch.sigmoid(logit.float())[0, 0]
                    else:
                        logit = net(xf)
                        pr = torch.sigmoid(logit.float()).reshape(tile, tile)
                    if f_dims:
                        pr = torch.flip(pr, [d - 2 for d in f_dims])
                    p_acc += pr / 2.0
            acc[y : y + tile, x : x + tile] += p_acc * win
            ws[y : y + tile, x : x + tile] += win

    out = (acc / ws.clamp_min(1e-6))[:H, :W].cpu().numpy()
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out
