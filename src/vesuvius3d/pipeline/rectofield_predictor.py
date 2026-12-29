"""RectoField3DPredictor: unified <=256^3 CropPredictor3D combining restoration, geometry, readers & splatting.

Strict 3D Ink Detection Prize compliance:
  - Consumes ONLY `CropInput` (`max(shape) * voxel_um <= 2500.0 um`) + optional
    Exception-1 `outward_zyx` umbilicus vector.
  - Zero cross-crop state or external mesh dependency -> verified bit-exact
    locality (`max_diff == 0.0` when mutating voxels outside the crop!).
  - Built-in non-papyrus / empty-crop guard (`< min_nonzero_frac` non-zero CT).
  - Pluggable geometry backend (`extract_sheets(ct, outward_zyx) -> list[SheetPatch]`),
    shipping with a fast GPU/CPU `FastStructureTensorLifter` (adaptive 1/2/3-frame
    CG height-field lifter) so it runs immediately standalone and plugs directly
    into `AtlasMiniH + _sheets10` mode-linking once available.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius3d.contracts import CropInput, CropPrediction, SurfaceSlabReader
from vesuvius3d.core.restorer import UNet3DRestorer, restore_crop_tiled
from vesuvius3d.core.splat import (
    apply_rev_penalty_and_face_competition,
    harmonic_bridge_sheets,
    splat_autofocus_raised_cosine,
    splat_tapered_voronoi,
)
from vesuvius3d.geometry.atlas_minih import (
    AtlasMiniHOutput,
    eigh_3x3_symmetric as _atlas_eigh_3x3_symmetric,
)
from vesuvius3d.geometry.polarity import (
    SignedFiberHead,
    fibre_side_dir,
    fuse_triple_cue_polarity,
)
from vesuvius3d.geometry.sheet_extract import (
    ExtractedSheet,
    extract_sheets_adaptive_heightfield,
    extract_sheets_mode_linking,
)
from vesuvius3d.readers.koine_planar import recalibrate_label_smoothed_prob


@dataclass
class SheetPatch:
    """One extracted 2D papyrus surface sheet embedded inside a crop `(D, H, W)`.

    Convention:
      - `pts`: `(H_s, W_s, 3)` float32 crop-local ZYX coordinates.
      - `normals`: `(H_s, W_s, 3)` float32 unit normals whose sign orientation is
        explicitly tagged by `normal_direction` (`"verso_to_recto"` = toward
        umbilicus / `-outward_zyx`; `"recto_to_verso"` = away from umbilicus).
      - `mask`: `(H_s, W_s)` bool mask marking valid sheet pixels.
      - `weight`: optional scalar frame/sheet confidence weight for multi-frame fusion.
    """

    pts: torch.Tensor
    normals: torch.Tensor
    mask: torch.Tensor
    weight: float = 1.0
    normal_direction: Literal["verso_to_recto", "recto_to_verso"] = "verso_to_recto"


GeometryExtractorFn = Callable[[torch.Tensor, np.ndarray | None], list[SheetPatch]]


# --------------------------------------------------------------------------- Built-in Adaptive Structure-Tensor CG Lifter


def _gauss1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = max(1, int(3.0 * sigma + 0.5))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def eigh_3x3_symmetric(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Matrix-form wrapper delegating to canonical `vesuvius3d.geometry.atlas_minih.eigh_3x3_symmetric`."""
    ev, vec_leading = _atlas_eigh_3x3_symmetric(
        mat[..., 0, 0],
        mat[..., 1, 1],
        mat[..., 2, 2],
        mat[..., 0, 1],
        mat[..., 0, 2],
        mat[..., 1, 2],
    )
    return ev.to(mat.dtype), vec_leading.movedim(0, -1).to(mat.dtype)


def _blur3d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on `(N, 1, D, H, W)` float32 tensor."""
    if sigma <= 1e-3:
        return v
    k = _gauss1d(sigma, v.device)
    r = k.numel() // 2
    out = v
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]
        sh[ax] = k.numel()
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(sh))
    return out


class FastStructureTensorLifter:
    """Fast GPU/CPU adaptive multi-frame structure-tensor + batched CG height-field lifter.

    Implements `yupengtang/vesuvius-3d-ink`'s CG height-field solver extended with
    adaptive multi-axis frame selection (`ericnyt`-style: spawns up to 3 local
    frames when high-confidence normal spread exceeds `spread_deg`, default 30 deg).
    """

    def __init__(
        self,
        *,
        step: int = 4,
        grid: int = 8,
        tile: int | None = None,
        iters: int = 4,
        cg_iters: int = 30,
        lam: float = 0.05,
        smooth: float = 3.0,
        max_frames: int = 3,
        spread_deg: float = 30.0,
    ) -> None:
        self.step = int(step)
        self.grid = int(grid)
        self.tile = tile
        self.iters = int(iters)
        self.cg_iters = int(cg_iters)
        self.lam = float(lam)
        self.smooth = float(smooth)
        self.max_frames = int(max_frames)
        self.spread_rad = math.radians(float(spread_deg))

    @staticmethod
    def compute_normals(
        ct_f32: torch.Tensor,
        sig_grad: float = 1.0,
        sig_int: float = 3.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unsigned sheet normals `(3, d, h, w)` ZYX and anisotropy confidence `(d, h, w)`."""
        min_dim = min(ct_f32.shape)
        pool1 = 2 if min_dim >= 96 else 1
        pool2 = 2 if min_dim >= 128 else 1
        x = ct_f32[None, None]
        v = _blur3d(x, sig_grad)
        if pool1 > 1:
            v = F.avg_pool3d(v, pool1)
            inside = (F.avg_pool3d((x > 0).float(), pool1) > 0.95).float()
        else:
            inside = (x > 0).float()
        inside = -F.max_pool3d(-inside, 3, 1, 1)

        grads = []
        for ax in (2, 3, 4):
            pad = [0] * 6
            pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
            p = F.pad(v, pad, mode="replicate")
            n = p.shape[ax]
            grads.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)

        j_terms = []
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            prod = grads[a] * grads[b]
            if pool2 > 1:
                prod = F.avg_pool3d(prod, pool2)
            j_terms.append(_blur3d(prod, sig_int / float(pool1 * pool2))[0, 0])

        m = torch.stack(
            [
                torch.stack([j_terms[0], j_terms[3], j_terms[4]], dim=-1),
                torch.stack([j_terms[3], j_terms[1], j_terms[5]], dim=-1),
                torch.stack([j_terms[4], j_terms[5], j_terms[2]], dim=-1),
            ],
            dim=-2,
        )
        tr = m.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        m_norm = m / (tr[..., None, None] + 1e-6)
        ev, normals = eigh_3x3_symmetric(m_norm)
        pos_tr = tr[tr > 0]
        tr_ok = tr > (0.02 * pos_tr.median()) if pos_tr.numel() > 0 else (tr > 0)
        conf = (ev[..., 2] - ev[..., 1]).clamp_min(0.0) * tr_ok.float()
        return normals.permute(3, 0, 1, 2), conf

    def _select_frames(
        self,
        normals: torch.Tensor,
        conf: torch.Tensor,
        outward_zyx: np.ndarray | None,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Select 1..max_frames orthonormal `(u, v, w)` bases where `w` points outward (recto->verso)."""
        dev = normals.device
        t_mat = torch.einsum("azyx,bzyx,zyx->ab", normals, normals, conf)
        _, evecs = torch.linalg.eigh(t_mat.double().cpu())
        w0 = evecs[:, 2].float().to(dev)
        if outward_zyx is not None:
            o_vec = torch.tensor(outward_zyx, dtype=torch.float32, device=dev)
            if float((w0 @ o_vec).item()) < 0.0:
                w0 = -w0
        elif float(w0[0].item()) < 0.0:
            w0 = -w0

        axes = [w0]
        if self.max_frames > 1:
            # Measure weighted angular spread around w0
            cos0 = torch.einsum("azyx,a->zyx", normals, w0).abs().clamp(0.0, 1.0)
            angles = torch.acos(cos0)
            w_sum = conf.sum().clamp_min(1e-6)
            mean_ang = float(((angles * conf).sum() / w_sum).item())
            if mean_ang > self.spread_rad:
                # Add secondary axes where normals tilt strongly away from existing axes
                for _ in range(self.max_frames - 1):
                    min_cos = torch.stack(
                        [torch.einsum("azyx,a->zyx", normals, ax).abs() for ax in axes], dim=0
                    ).amax(dim=0)
                    rem_w = conf * (min_cos < math.cos(self.spread_rad)).float()
                    if float(rem_w.sum().item()) < 0.12 * float(w_sum.item()):
                        break
                    t_rem = torch.einsum("azyx,bzyx,zyx->ab", normals, normals, rem_w)
                    _, ev_rem = torch.linalg.eigh(t_rem.double().cpu())
                    wi = ev_rem[:, 2].float().to(dev)
                    if outward_zyx is not None:
                        o_vec = torch.tensor(outward_zyx, dtype=torch.float32, device=dev)
                        if float((wi @ o_vec).item()) < 0.0:
                            wi = -wi
                    elif float((wi @ w0).item()) < 0.0:
                        wi = -wi
                    axes.append(wi)

        frames: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        z_ref = torch.tensor([1.0, 0.0, 0.0], device=dev)
        y_ref = torch.tensor([0.0, 1.0, 0.0], device=dev)
        for w in axes:
            ref = z_ref if abs(float((z_ref @ w).item())) < 0.92 else y_ref
            v = -(ref - (ref @ w) * w)
            v = v / v.norm().clamp_min(1e-6)
            u = -torch.linalg.cross(w, -v)
            u = u / u.norm().clamp_min(1e-6)
            frames.append((u, v, w))
        return frames

    def _solve_heights_one_frame(
        self,
        normals: torch.Tensor,
        conf: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        side: int,
        tile_sz: int,
    ) -> list[SheetPatch]:
        dev = normals.device
        g_dim = max(4, tile_sz // self.grid)
        grid_pitch = float(tile_sz) / float(g_dim)
        a = (torch.arange(g_dim, device=dev, dtype=torch.float32) + 0.5) * grid_pitch - 0.5 * tile_sz

        half = 0.5 * side - 0.5
        ext = half * float(w.abs().sum().item())
        s_vals = torch.arange(-ext, ext + 1e-3, float(self.step), device=dev, dtype=torch.float32)
        if s_vals.numel() == 0:
            s_vals = torch.zeros(1, device=dev, dtype=torch.float32)
        n_s = int(s_vals.numel())

        nw = torch.einsum("azyx,a->zyx", normals, w)
        sg = torch.where(nw < 0.0, -1.0, 1.0)
        nw_abs = (nw * sg).clamp_min(0.25)
        slope = torch.stack(
            [
                -torch.einsum("azyx,a->zyx", normals, u) * sg / nw_abs,
                -torch.einsum("azyx,a->zyx", normals, v) * sg / nw_abs,
                torch.ones_like(nw_abs),
            ],
            dim=0,
        )
        fld = (slope * conf.unsqueeze(0)).unsqueeze(0)  # (1, 3, d, h, w)
        if self.smooth > 0.0:
            fld = _blur3d(fld.transpose(0, 1), self.smooth / 4.0).transpose(0, 1)

        gv_grid, gu_grid = torch.meshgrid(a, a, indexing="ij")
        base_g = gu_grid[..., None] * u + gv_grid[..., None] * v  # (G, G, 3)

        def _sample_slope(h_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            p = base_g[None] + h_cur[..., None] * w
            q = (p / (0.5 * side)).clamp(-1.0, 1.0)
            f = F.grid_sample(
                fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False
            )[0]
            w_f = f[2]
            return f[0] / w_f.clamp_min(1e-4), f[1] / w_f.clamp_min(1e-4), w_f

        h = s_vals[:, None, None].expand(n_s, g_dim, g_dim).clone()
        r2 = gu_grid * gu_grid + gv_grid * gv_grid
        anchor = torch.exp(-r2 / (2.0 * (2.0 * grid_pitch) ** 2))

        for it in range(self.iters):
            gu_s, gv_s, cw = _sample_slope(h)
            cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1])
            wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu_s[:, :, 1:] + gu_s[:, :, :-1]) * grid_pitch
            bv = 0.5 * (gv_s[:, 1:] + gv_s[:, :-1]) * grid_pitch

            def _apply_a(t: torch.Tensor) -> torch.Tensor:
                du = wu * (t[:, :, 1:] - t[:, :, :-1])
                dv = wv * (t[:, 1:] - t[:, :-1])
                out = anchor * t
                out = out - F.pad(du, (0, 1)) + F.pad(du, (1, 0))
                out = out - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                if g_dim >= 3 and self.lam > 0.0:
                    for dim_i in (1, 2):
                        k = t.narrow(dim_i, 2, g_dim - 2) - 2.0 * t.narrow(dim_i, 1, g_dim - 2) + t.narrow(
                            dim_i, 0, g_dim - 2
                        )
                        pad_base = [0, 0, 0, 0]
                        idx_p = 2 * (2 - dim_i)
                        for off, mult in ((0, 1.0), (1, -2.0), (2, 1.0)):
                            pp = list(pad_base)
                            pp[idx_p] = off
                            pp[idx_p + 1] = 2 - off
                            out = out + self.lam * mult * F.pad(k, pp)
                return out

            rhs = anchor * s_vals[:, None, None]
            tu, tv = wu * bu, wv * bv
            rhs = rhs - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x = h.clone()
            r = rhs - _apply_a(x)
            p_cg = r.clone()
            rs = (r * r).sum(dim=(1, 2), keepdim=True)
            for _ in range(self.cg_iters):
                ap = _apply_a(p_cg)
                denom = (p_cg * ap).sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
                alpha = rs / denom
                x = x + alpha * p_cg
                r = r - alpha * ap
                rn = (r * r).sum(dim=(1, 2), keepdim=True)
                p_cg = r + (rn / rs.clamp_min(1e-12)) * p_cg
                rs = rn
            h = 0.3 * h + 0.7 * x if it < self.iters - 1 else x

        h = torch.cummax(h, dim=0)[0] + 1e-3 * torch.arange(n_s, device=dev, dtype=torch.float32)[:, None, None]
        h_full = F.interpolate(h[:, None], size=(tile_sz, tile_sz), mode="bilinear", align_corners=False)[:, 0]

        a_t = torch.arange(tile_sz, device=dev, dtype=torch.float32) + 0.5 - 0.5 * tile_sz
        vt, ut = torch.meshgrid(a_t, a_t, indexing="ij")
        base_t = ut[..., None] * u + vt[..., None] * v  # (T, T, 3)

        dh_du = torch.gradient(h_full, dim=2)[0]
        dh_dv = torch.gradient(h_full, dim=1)[0]
        # Surface normal pointing outward (along +w) is (w - dh/du * u - dh/dv * v) normalized;
        # verso -> recto normal points inward (-w)!
        n_out = w[None, None, None, :] - dh_du[..., None] * u[None, None, None, :] - dh_dv[..., None] * v[None, None, None, :]
        n_recto = -F.normalize(n_out, dim=-1, eps=1e-6)

        center = torch.full((3,), half, device=dev, dtype=torch.float32)
        patches: list[SheetPatch] = []
        for si in range(n_s):
            pts = center[None, None, :] + base_t + h_full[si, ..., None] * w[None, None, :]
            inside = ((pts >= 0.0) & (pts <= float(side - 1))).all(dim=-1)
            if int(inside.sum().item()) >= 16:
                patches.append(SheetPatch(pts=pts, normals=n_recto[si], mask=inside, weight=1.0))
        return patches

    @torch.inference_mode()
    def __call__(self, ct_f32: torch.Tensor, outward_zyx: np.ndarray | None) -> list[SheetPatch]:
        side = int(ct_f32.shape[0])
        tile_sz = int(self.tile) if self.tile is not None else max(32, (side // 32) * 32)
        normals, conf = self.compute_normals(ct_f32)
        if float(conf.sum().item()) <= 1e-6:
            return []
        frames = self._select_frames(normals, conf, outward_zyx)
        patches: list[SheetPatch] = []
        for u, v, w in frames:
            patches.extend(self._solve_heights_one_frame(normals, conf, u, v, w, side, tile_sz))
        return patches


# --------------------------------------------------------------------------- Slab sampling & Predictor


def sample_sheet_slabs(
    vol_dhw: torch.Tensor,
    pts_shw3: torch.Tensor,
    normals_shw3: torch.Tensor,
    mask_shw: torch.Tensor,
    *,
    num_layers: int,
    read_depth_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(S, K, H, W)` CT layers strictly inside `vol_dhw` along `verso -> recto` normals.

    Returns `(raw_layers, valid_mask)` where out-of-crop voxels are strictly `0.0`
    and `valid_mask` marks strictly in-bounds voxels with `ct > 0`.
    """
    d_sz, h_sz, w_sz = vol_dhw.shape
    dev = vol_dhw.device
    s_n, h_s, w_s = mask_shw.shape
    half_k = 0.5 * float(num_layers - 1)
    ks = torch.linspace(-half_k, half_k, num_layers, device=dev, dtype=torch.float32) + float(read_depth_shift)

    # coords: (S, K, H, W, 3) in ZYX
    coords = pts_shw3[:, None] + ks[None, :, None, None, None] * normals_shw3[:, None]
    in_bounds = (
        (coords[..., 0] >= 0.0)
        & (coords[..., 0] <= float(d_sz - 1))
        & (coords[..., 1] >= 0.0)
        & (coords[..., 1] <= float(h_sz - 1))
        & (coords[..., 2] >= 0.0)
        & (coords[..., 2] <= float(w_sz - 1))
    )
    # Normalize ZYX -> XYZ in [-1, 1] for F.grid_sample(..., align_corners=True)
    scale = torch.tensor([max(1, d_sz - 1), max(1, h_sz - 1), max(1, w_sz - 1)], device=dev, dtype=torch.float32)
    grid_xyz = (2.0 * (coords / scale) - 1.0).flip(-1)

    vol_5d = vol_dhw[None, None].float()
    # Grid-sample one sheet at a time to keep peak memory small for 256^3 crops
    slabs = []
    for i in range(s_n):
        g = grid_xyz[i : i + 1]  # (1, K, H, W, 3)
        sl = F.grid_sample(vol_5d, g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        slabs.append(sl)
    raw = torch.stack(slabs, dim=0)  # (S, K, H, W)
    valid = in_bounds & (raw > 0.0) & mask_shw[:, None]
    raw = torch.where(valid, raw, torch.zeros_like(raw))
    return raw, valid


class RectoField3DPredictor:
    """Unified `CropPredictor3D` connecting restoration, AtlasMiniH/SignedFiber/mode-linking geometry,
    multi-readers, and sharp 3D splatting.

    Supports three built-in geometry modes (plus custom `geometry_extractor`):
      - `"fast_lift"`: pure CT adaptive structure-tensor CG lifter (`FastStructureTensorLifter`).
      - `"atlas_peel"`: `AtlasMiniH` -> optional `SignedFiberHead` + `fuse_triple_cue_polarity` ->
        zero-seed `extract_sheets_mode_linking` (non-crossing peeled sheets).
      - `"hybrid_peel_lift"`: `AtlasMiniH` + `SignedFiberHead` + `extract_sheets_mode_linking`
        primary peeled sheets supplemented by neural-Q guided `extract_sheets_adaptive_heightfield`.
    """

    def __init__(
        self,
        readers: Sequence[SurfaceSlabReader],
        *,
        name: str = "RectoField3D",
        reader_weights: Sequence[float] | None = None,
        restorer: UNet3DRestorer | None = None,
        restorer_tile: int = 128,
        restorer_overlap: int = 16,
        geometry_mode: Literal["fast_lift", "atlas_peel", "hybrid_peel_lift"] = "fast_lift",
        geometry_extractor: GeometryExtractorFn | None = None,
        atlas_minih: object | None = None,
        signed_fiber_head: SignedFiberHead | None = None,
        use_fibre_side_cue: bool = True,
        mode_link_peak_thresh: float = 0.35,
        mode_link_lat_stride: int = 2,
        hybrid_lift_step: int = 8,
        writeback: Literal["autofocus_cosine", "tapered_voronoi", "dense"] = "autofocus_cosine",
        use_harmonic_bridge: bool = True,
        bridge_closing_r: int = 12,
        bridge_max_d: float = 18.0,
        bridge_iters: int = 30,
        use_rev_penalty: bool = True,
        rev_penalty: float = 0.35,
        competition_beta: float = 2.0,
        zero_vx: float = 2.1,
        read_depth_shift: float = 0.0,
        ensemble_fusion: Literal["prob", "logit", "geom"] = "logit",
        min_nonzero_frac: float = 0.05,
        preferred_slab_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
        device: str | torch.device = "cpu",
        sheet_batch_size: int = 4,
    ) -> None:
        if not readers:
            raise ValueError("RectoField3DPredictor requires at least one SurfaceSlabReader")
        if geometry_mode not in ("fast_lift", "atlas_peel", "hybrid_peel_lift"):
            raise ValueError(f"Unsupported geometry_mode: {geometry_mode!r}")
        if ensemble_fusion not in ("prob", "logit", "geom"):
            raise ValueError(f"Unsupported ensemble_fusion: {ensemble_fusion!r}")
        if restorer is None and any(int(r.spec.in_channels) == 2 for r in readers):
            raise ValueError(
                "Readers with in_channels == 2 (DualPhysics) require a non-None `restorer`; "
                "refusing to silently duplicate native CT into channel 1."
            )
        self.name = str(name)
        self.readers = list(readers)
        if reader_weights is None:
            w = [1.0 / len(self.readers)] * len(self.readers)
        else:
            if len(reader_weights) != len(self.readers):
                raise ValueError("reader_weights length must match readers length")
            s = sum(float(v) for v in reader_weights)
            w = [float(v) / max(s, 1e-8) for v in reader_weights]
        self.reader_weights = w
        self.restorer = restorer
        self.restorer_tile = int(restorer_tile)
        self.restorer_overlap = int(restorer_overlap)
        self.geometry_mode = geometry_mode
        self.atlas_minih = atlas_minih
        self.signed_fiber_head = signed_fiber_head
        self.use_fibre_side_cue = bool(use_fibre_side_cue)
        self.mode_link_peak_thresh = float(mode_link_peak_thresh)
        self.mode_link_lat_stride = int(mode_link_lat_stride)
        self.hybrid_lift_step = int(hybrid_lift_step)
        self._custom_extractor: GeometryExtractorFn | None = geometry_extractor
        self._fast_lifter = FastStructureTensorLifter()
        self.writeback = writeback
        self.use_harmonic_bridge = bool(use_harmonic_bridge)
        self.bridge_closing_r = int(bridge_closing_r)
        self.bridge_max_d = float(bridge_max_d)
        self.bridge_iters = int(bridge_iters)
        self.use_rev_penalty = bool(use_rev_penalty)
        self.rev_penalty = float(rev_penalty)
        self.competition_beta = float(competition_beta)
        self.zero_vx = float(zero_vx)
        self.read_depth_shift = float(read_depth_shift)
        self.ensemble_fusion = ensemble_fusion
        self.min_nonzero_frac = float(min_nonzero_frac)
        self.preferred_slab_offsets = tuple(int(o) for o in preferred_slab_offsets)
        self.device = torch.device(device)
        self.sheet_batch_size = max(1, int(sheet_batch_size))

    @staticmethod
    def _extracted_to_patches(
        sheets: Sequence[ExtractedSheet],
        *,
        weight: float = 1.0,
        normal_direction: Literal["verso_to_recto", "recto_to_verso"] = "verso_to_recto",
    ) -> list[SheetPatch]:
        return [
            SheetPatch(
                pts=sh.pts_zyx,
                normals=sh.normals_zyx,
                mask=sh.valid_mask.bool(),
                weight=weight,
                normal_direction=normal_direction,
            )
            for sh in sheets
            if int(sh.valid_mask.sum().item()) >= 16
        ]

    @torch.inference_mode()
    def _run_atlas_surface_and_polarity(
        self,
        ct_nat: torch.Tensor,
        outward_zyx: np.ndarray | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run AtlasMiniH + optional SignedFiberHead + triple-cue polarity -> `(band_prob, oriented_nrm)`."""
        inward_t = (
            -torch.tensor(outward_zyx, device=ct_nat.device, dtype=torch.float32)
            if outward_zyx is not None
            else None
        )
        if self.atlas_minih is not None:
            if hasattr(self.atlas_minih, "predict_crop_256"):
                atlas_out: AtlasMiniHOutput = self.atlas_minih.predict_crop_256(  # type: ignore[attr-defined]
                    ct_nat, return_features=(self.signed_fiber_head is not None)
                )
            elif callable(self.atlas_minih):
                atlas_out = self.atlas_minih(ct_nat)
            else:
                raise TypeError("atlas_minih must expose predict_crop_256() or be callable")
            band_prob = atlas_out.band_prob.to(ct_nat.device).float()
            nrm_zyx = atlas_out.normal_zyx.to(ct_nat.device).float()
            feats_32 = atlas_out.feats_32.to(ct_nat.device).float() if atlas_out.feats_32 is not None else None
        else:
            # Lightweight CT-only fallback when atlas_minih weights are not loaded
            nrm_coarse, conf_coarse = FastStructureTensorLifter.compute_normals(ct_nat)
            nrm_zyx = F.interpolate(
                nrm_coarse[None], size=ct_nat.shape, mode="trilinear", align_corners=False
            )[0]
            nrm_zyx = F.normalize(nrm_zyx, dim=0, eps=1e-6)
            ct_valid = (ct_nat > 0).float()
            mu = ct_nat[ct_nat > 0].mean() if (ct_nat > 0).any() else ct_nat.mean()
            sd = ct_nat[ct_nat > 0].std().clamp_min(1.0) if (ct_nat > 0).any() else torch.tensor(1.0, device=ct_nat.device)
            band_prob = torch.sigmoid((ct_nat - mu) / sd) * ct_valid
            feats_32 = None

        sf_logit: torch.Tensor | None = None
        if self.signed_fiber_head is not None and feats_32 is not None:
            sf_out = self.signed_fiber_head(
                feats_32.unsqueeze(0),
                ct_nat.unsqueeze(0).unsqueeze(0),
                nrm_zyx.unsqueeze(0),
                band_prob.unsqueeze(0).unsqueeze(0),
            )
            sf_logit = sf_out.sign_logit[0, 0]

        fibre_t6: float | None = None
        if self.use_fibre_side_cue and int((band_prob > 0.45).sum().item()) >= 64:
            fres = fibre_side_dir(ct_nat, nrm_zyx, band_prob > 0.45)
            if fres.confident:
                fibre_t6 = float(fres.t6)

        pol_out = fuse_triple_cue_polarity(
            nrm_zyx,
            inward_umb_zyx=inward_t,
            signed_fiber_logit=sf_logit,
            fibre_t6=fibre_t6,
        )
        return band_prob, pol_out.oriented_normal_zyx

    @torch.inference_mode()
    def _extract_geometry(
        self,
        ct_nat: torch.Tensor,
        outward_zyx: np.ndarray | None,
        ct_ssr: torch.Tensor | None = None,
    ) -> list[SheetPatch]:
        if self._custom_extractor is not None:
            return self._custom_extractor(ct_nat, outward_zyx)

        if self.geometry_mode == "fast_lift":
            has_learned_pol = (self.signed_fiber_head is not None) or any(
                bool(r.spec.outputs_polarity) for r in self.readers
            )
            if outward_zyx is None and not has_learned_pol:
                raise ValueError(
                    "FastStructureTensorLifter requires an umbilicus `outward_zyx` vector unless "
                    "learned polarity (`SignedFiberHead` or a reader with `outputs_polarity=True`) is enabled."
                )
            patches = self._fast_lifter(ct_nat, outward_zyx)
            if outward_zyx is None and patches:
                pol_readers = [r for r in self.readers if bool(r.spec.outputs_polarity)]
                if pol_readers:
                    pr = pol_readers[0]
                    k_pol = int(pr.spec.input_layers)
                    for patch in patches:
                        raw_n, val_m = sample_sheet_slabs(
                            ct_nat,
                            patch.pts.unsqueeze(0),
                            patch.normals.unsqueeze(0),
                            patch.mask.unsqueeze(0),
                            num_layers=k_pol,
                            read_depth_shift=self.read_depth_shift,
                        )
                        if pr.spec.in_channels == 2:
                            if ct_ssr is None:
                                raise ValueError("in_channels==2 polarity probe requires restored ct_ssr")
                            raw_s, _ = sample_sheet_slabs(
                                ct_ssr,
                                patch.pts.unsqueeze(0),
                                patch.normals.unsqueeze(0),
                                patch.mask.unsqueeze(0),
                                num_layers=k_pol,
                                read_depth_shift=self.read_depth_shift,
                            )
                            inp_p = torch.stack([raw_n, raw_s], dim=1)
                        else:
                            inp_p = raw_n
                        inp_p, _ = self._pad_to_multiple(inp_p, max(1, int(pr.spec.tile_divisibility)))
                        val_m, _ = self._pad_to_multiple(val_m, max(1, int(pr.spec.tile_divisibility)))
                        pol_l = pr.predict_polarity(inp_p, val_m)
                        if pol_l is not None and float(pol_l.mean().item()) < 0.0:
                            patch.normals = -patch.normals
            return patches

        band_prob, oriented_nrm = self._run_atlas_surface_and_polarity(ct_nat, outward_zyx)
        inward_np = (-np.asarray(outward_zyx, dtype=np.float32)) if outward_zyx is not None else None
        side = int(ct_nat.shape[0])
        mode_res = extract_sheets_mode_linking(
            band_prob,
            inward_zyx=inward_np,
            normal_zyx=oriented_nrm,
            width=max(32, (side // 16) * 16),
            lat_stride=self.mode_link_lat_stride,
            peak_thresh=self.mode_link_peak_thresh,
        )
        patches = self._extracted_to_patches(
            mode_res.sheets, weight=1.0, normal_direction="verso_to_recto"
        )

        if self.geometry_mode == "atlas_peel":
            return patches

        # hybrid_peel_lift: supplement mode-linked sheets with neural-Q guided adaptive CG height-field lift
        lift_res = extract_sheets_adaptive_heightfield(
            ct_nat,
            inward_zyx=inward_np,
            neural_normal_zyx=oriented_nrm,
            neural_band_prob=band_prob,
            mix_neural=0.5,
            step=self.hybrid_lift_step,
            grid=8,
            iters=3,
            cg_iters=15,
        )
        lift_patches = self._extracted_to_patches(
            lift_res.sheets, weight=0.65, normal_direction="verso_to_recto"
        )
        return patches + lift_patches

    @staticmethod
    def _pad_to_multiple(t: torch.Tensor, mult: int) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = t.shape[-2], t.shape[-1]
        ph = (mult - h % mult) % mult
        pw = (mult - w % mult) % mult
        if ph == 0 and pw == 0:
            return t, (0, 0)
        return F.pad(t, (0, pw, 0, ph)), (ph, pw)

    @torch.inference_mode()
    def _score_sheets_for_reader(
        self,
        reader: SurfaceSlabReader,
        ct_nat: torch.Tensor,
        ct_ssr: torch.Tensor | None,
        pts_b: torch.Tensor,
        nrm_b: torch.Tensor,
        msk_b: torch.Tensor,
        normal_direction: Literal["verso_to_recto", "recto_to_verso"] = "verso_to_recto",
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        k_layers = int(reader.spec.input_layers)
        # Always sample along verso -> recto direction first
        sample_nrm = -nrm_b if normal_direction == "recto_to_verso" else nrm_b
        raw_nat, valid = sample_sheet_slabs(
            ct_nat, pts_b, sample_nrm, msk_b, num_layers=k_layers, read_depth_shift=self.read_depth_shift
        )
        if reader.spec.in_channels == 2:
            if ct_ssr is None:
                raise ValueError(
                    "DualPhysics (in_channels == 2) reader requires non-None restored `ct_ssr`."
                )
            raw_ssr, _ = sample_sheet_slabs(
                ct_ssr, pts_b, sample_nrm, msk_b, num_layers=k_layers, read_depth_shift=self.read_depth_shift
            )
            inp_fwd = torch.stack([raw_nat, raw_ssr], dim=1)  # (S, 2, K, H, W)
        else:
            inp_fwd = raw_nat  # (S, K, H, W)

        # Honor readers trained in recto_to_verso order (e.g. KALAMOS S per Opus audit!)
        flip_dim = 2 if inp_fwd.ndim == 5 else 1
        if reader.spec.layer_order == "recto_to_verso":
            inp_fwd = inp_fwd.flip(flip_dim)
            valid = valid.flip(1)

        mult = max(1, int(reader.spec.tile_divisibility))
        inp_pad, (ph, pw) = self._pad_to_multiple(inp_fwd, mult)
        val_pad, _ = self._pad_to_multiple(valid, mult)
        # Koine InstanceNorm2d requires >= 64x64 (5 downsamples > 1x1)
        min_hw = 64 if reader.spec.arch == "koine_3d_stem_2d" else mult
        extra_h = max(0, min_hw - inp_pad.shape[-2])
        extra_w = max(0, min_hw - inp_pad.shape[-1])
        if extra_h or extra_w:
            inp_pad = F.pad(inp_pad, (0, extra_w, 0, extra_h))
            val_pad = F.pad(val_pad, (0, extra_w, 0, extra_h))
            ph += extra_h
            pw += extra_w

        n_s = inp_pad.shape[0]
        probs_f_list: list[torch.Tensor] = []
        probs_r_list: list[torch.Tensor] = []
        dz_list: list[torch.Tensor] = []
        h_orig, w_orig = msk_b.shape[1], msk_b.shape[2]
        ls = float(reader.spec.label_smoothing)
        already_recalibrated = bool(getattr(reader, "recalibrate_prob", False))

        for i in range(0, n_s, self.sheet_batch_size):
            sl_in = inp_pad[i : i + self.sheet_batch_size]
            sl_vm = val_pad[i : i + self.sheet_batch_size]
            out_f = reader.predict_slab(sl_in, sl_vm)
            pf_i = out_f.ink_prob[:, :h_orig, :w_orig]
            # Auto-recalibrate label_smoothing=0.5 ONLY if adapter did not already recalibrate (no double-recal!)
            if ls > 0.0 and not already_recalibrated:
                pf_i = recalibrate_label_smoothed_prob(pf_i, label_smoothing=ls, eps=1e-4)
            probs_f_list.append(pf_i)
            if out_f.dz_layers is not None:
                dz_i = out_f.dz_layers[:, :h_orig, :w_orig]
                if reader.spec.layer_order == "recto_to_verso":
                    dz_i = -dz_i
                dz_list.append(dz_i)
            if self.use_rev_penalty:
                out_r = reader.predict_slab(sl_in.flip(flip_dim), sl_vm.flip(1))
                pr_i = out_r.ink_prob[:, :h_orig, :w_orig]
                if ls > 0.0 and not already_recalibrated:
                    pr_i = recalibrate_label_smoothed_prob(pr_i, label_smoothing=ls, eps=1e-4)
                probs_r_list.append(pr_i)

        p_fwd = torch.cat(probs_f_list, dim=0)
        p_rev = torch.cat(probs_r_list, dim=0) if probs_r_list else None
        dz = torch.cat(dz_list, dim=0) if dz_list else None
        return p_fwd, p_rev, dz

    @torch.inference_mode()
    def predict_crop(self, inp: CropInput) -> CropPrediction:
        shape = inp.shape
        ct_np = inp.ct_u8
        nonzero_frac = float((ct_np > 0).mean())
        if nonzero_frac < self.min_nonzero_frac:
            zero = torch.zeros(shape, device=self.device, dtype=torch.float32)
            return CropPrediction(
                prob_dhw=zero,
                valid_dhw=zero.clone(),
                aux={"skipped_empty": torch.tensor(1.0, device=self.device)},
            )

        ct_nat = torch.from_numpy(ct_np.astype(np.float32, copy=False)).to(self.device)
        ct_ssr: torch.Tensor | None = None
        if self.restorer is not None:
            ct_ssr = restore_crop_tiled(
                ct_nat,
                self.restorer,
                tile=self.restorer_tile,
                overlap=self.restorer_overlap,
                return_2x=False,
                preserve_scale=True,
                device=self.device,
            )

        patches = self._extract_geometry(ct_nat, inp.outward_zyx, ct_ssr=ct_ssr)
        if not patches:
            zero = torch.zeros(shape, device=self.device, dtype=torch.float32)
            return CropPrediction(
                prob_dhw=zero,
                valid_dhw=zero.clone(),
                aux={"num_sheets": torch.tensor(0, device=self.device)},
            )

        # Group patches by identical spatial shape (H_s, W_s) AND normal_direction for clean batching
        groups: dict[tuple[int, int, str], list[SheetPatch]] = {}
        for patch in patches:
            key = (int(patch.mask.shape[0]), int(patch.mask.shape[1]), patch.normal_direction)
            groups.setdefault(key, []).append(patch)

        all_pts: list[torch.Tensor] = []
        all_nrm: list[torch.Tensor] = []
        all_prob: list[torch.Tensor] = []
        all_dz: list[torch.Tensor] = []
        have_dz = False

        for (_, _, norm_dir), grp in groups.items():
            pts_b = torch.stack([g.pts.to(self.device) for g in grp], dim=0)
            nrm_b = torch.stack([g.normals.to(self.device) for g in grp], dim=0)
            msk_b = torch.stack([g.mask.to(self.device).bool() for g in grp], dim=0)
            sheet_w = torch.tensor([float(g.weight) for g in grp], device=self.device, dtype=torch.float32).view(-1, 1, 1)

            if self.use_harmonic_bridge:
                pts_b, nrm_b, msk_b = harmonic_bridge_sheets(
                    pts_b,
                    nrm_b,
                    msk_b,
                    side=max(shape),
                    closing_r=self.bridge_closing_r,
                    max_d=self.bridge_max_d,
                    n_iter=self.bridge_iters,
                )

            p_fwd_acc = torch.zeros_like(msk_b, dtype=torch.float32)
            p_rev_acc = torch.zeros_like(msk_b, dtype=torch.float32) if self.use_rev_penalty else None
            dz_acc = torch.zeros_like(msk_b, dtype=torch.float32)
            dz_w = 0.0
            eps_f = 1e-4

            def _to_fusion_space(p_t: torch.Tensor) -> torch.Tensor:
                p_c = p_t.clamp(eps_f, 1.0 - eps_f)
                if self.ensemble_fusion == "logit":
                    return torch.logit(p_c)
                if self.ensemble_fusion == "geom":
                    return torch.log(p_c)
                return p_t

            def _from_fusion_space(acc_t: torch.Tensor) -> torch.Tensor:
                if self.ensemble_fusion == "logit":
                    return torch.sigmoid(acc_t)
                if self.ensemble_fusion == "geom":
                    return torch.exp(acc_t).clamp(0.0, 1.0)
                return acc_t.clamp(0.0, 1.0)

            for reader, rw in zip(self.readers, self.reader_weights):
                pf, pr, dz_r = self._score_sheets_for_reader(
                    reader,
                    ct_nat,
                    ct_ssr,
                    pts_b,
                    nrm_b,
                    msk_b,
                    normal_direction=norm_dir,  # type: ignore[arg-type]
                )
                p_fwd_acc = p_fwd_acc + rw * _to_fusion_space(pf)
                if p_rev_acc is not None and pr is not None:
                    p_rev_acc = p_rev_acc + rw * _to_fusion_space(pr)
                if dz_r is not None:
                    dz_acc = dz_acc + rw * dz_r
                    dz_w += rw

            p_fwd_ens = _from_fusion_space(p_fwd_acc)
            p_rev_ens = _from_fusion_space(p_rev_acc) if p_rev_acc is not None else None

            if p_rev_ens is not None:
                p_clean, _, _ = apply_rev_penalty_and_face_competition(
                    p_fwd_ens,
                    p_rev_ens,
                    rev_penalty=self.rev_penalty,
                    competition_beta=self.competition_beta,
                    mask=msk_b,
                    label_smoothing=0.0,  # already recalibrated per-reader above
                )
            else:
                p_clean = p_fwd_ens * msk_b.float()

            p_clean = (p_clean * sheet_w).clamp(0.0, 1.0)
            # Canonicalize normals to verso_to_recto before concatenating across groups
            nrm_canon = -nrm_b if norm_dir == "recto_to_verso" else nrm_b
            all_pts.append(pts_b[msk_b])
            all_nrm.append(nrm_canon[msk_b])
            all_prob.append(p_clean[msk_b])
            if dz_w > 0.0:
                have_dz = True
                all_dz.append((dz_acc / dz_w)[msk_b])
            else:
                all_dz.append(torch.zeros(int(msk_b.sum().item()), device=self.device, dtype=torch.float32))

        pts_cat = torch.cat(all_pts, dim=0)
        nrm_cat = torch.cat(all_nrm, dim=0)
        prob_cat = torch.cat(all_prob, dim=0)
        dz_cat = torch.cat(all_dz, dim=0) if have_dz else None

        if self.writeback == "autofocus_cosine":
            prob_3d, cov_3d = splat_autofocus_raised_cosine(
                pts_cat,
                nrm_cat,
                prob_cat,
                side=shape,
                dz=dz_cat,
                normal_direction="verso_to_recto",
                zero_vx=self.zero_vx,
            )
        elif self.writeback == "tapered_voronoi":
            prob_3d, cov_3d = splat_tapered_voronoi(
                pts_cat,
                nrm_cat,
                prob_cat,
                side=shape,
                dz=dz_cat,
                normal_direction="verso_to_recto",
            )
        elif self.writeback == "dense":
            prob_3d, cov_3d = splat_tapered_voronoi(
                pts_cat,
                nrm_cat,
                prob_cat,
                side=shape,
                dz=dz_cat,
                normal_direction="verso_to_recto",
                slab_offsets=(-2.0, -1.0, 0.0, 1.0, 2.0),
                sigma=1.1,
                a4=1.0,
                a5=1.0,
            )
        else:
            raise ValueError(f"Unsupported writeback mode: {self.writeback}")

        ct_mask = (ct_nat > 0.0).float()
        prob_3d = (prob_3d * ct_mask).clamp(0.0, 1.0)
        # Every valid CT voxel observed by this crop casts an authoritative vote (0.0 in inter-sheet gaps,
        # NOT NaN!). Keeping valid_3d = (cov_3d > 0) caused benchmark.py to drop clean gap voxels as NaN
        # AND caused single_pass_volume.py to let 1 hallucinating crop override 7 clean crops!
        valid_3d = ct_mask
        return CropPrediction(
            prob_dhw=prob_3d,
            valid_dhw=valid_3d,
            aux={
                "num_sheets": torch.tensor(len(patches), device=self.device),
                "nonzero_frac": torch.tensor(nonzero_frac, device=self.device),
                "sheet_cov_dhw": ((cov_3d > 0.0).float() * ct_mask).clamp(0.0, 1.0),
                "geometry_mode_id": torch.tensor(
                    {"fast_lift": 0, "atlas_peel": 1, "hybrid_peel_lift": 2}[self.geometry_mode],
                    device=self.device,
                ),
            },
        )
