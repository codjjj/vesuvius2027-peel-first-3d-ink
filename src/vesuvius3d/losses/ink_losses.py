"""Composite papyrological legibility & single-sheet 3D localization losses.

Combines six complementary supervision terms tailored to Herculaneum papyri:
  1. `BCEDiceLoss`: masked BCE-with-logits + soft Dice on full labeled regions.
  2. `BrierNNPULoss` (No-Ascent, MIT, adapted from `DomRusso2/scribble-pu`) +
     `certain_blank_brier_loss`: positive-unlabeled supervision for thin/partial
     ink scribbles without Kiryo gradient-ascent collapse.
  3. `SoftCLDiceLoss`: differentiable morphological soft-skeleton Dice preserving
     open letter counters (e.g. O, A, P, Omega) and separated thin strokes.
  4. `TopKFocalHardNegLoss`: focal hard-negative mining targeting the hardest
     blank/crack/hole/reverse-face false positives (53.1% of real FPs per KALAMOS).
  5. `SmoothL1(dz, -d_off)` & `BCE(recto_logit, pol_target)`: sub-voxel AutoFocus
     and recto-verso polarity supervision.
  6. `GaussianDepthLoss`: axial Gaussian localization loss on `ink_3d_logit`
     (`sigma = 1.0 vx` around `-d_off`), enforcing razor-thin single-sheet ink
     with zero bleed onto adjacent wraps.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """Masked BCE-with-logits + soft Dice loss on dense labeled ink masks."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        label_smoothing: float = 0.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.label_smoothing = float(label_smoothing)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        tgt_f = targets.float().view_as(logits_f)
        if valid_mask is None:
            mask = torch.ones_like(tgt_f, dtype=torch.bool)
        else:
            mask = valid_mask.bool().view_as(logits_f)
        if not mask.any():
            return logits_f.sum() * 0.0

        t_smooth = (
            tgt_f * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            if self.label_smoothing > 0.0
            else tgt_f
        )
        bce = F.binary_cross_entropy_with_logits(logits_f[mask], t_smooth[mask])

        # Guard all-blank batches (zero positive ink pixels): avoid unstable -eps/(sum_p+eps)^2 Dice gradient!
        if float(tgt_f[mask].sum().item()) < 1.0:
            return self.bce_weight * bce

        probs = torch.sigmoid(logits_f)
        m_f = mask.float()
        inter = (probs * tgt_f * m_f).sum()
        denom = (probs * m_f).sum() + (tgt_f * m_f).sum()
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        return self.bce_weight * bce + self.dice_weight * dice


class BrierNNPULoss(nn.Module):
    """No-Ascent non-negative Brier Positive-Unlabeled loss for sparse ink scribbles.

    Replaces Kiryo et al.'s gradient-ascent branch (`R_neg < 0`) with a non-negative
    clamp (`clamp(R_neg, min=0.0)`) while keeping `pi_tot * R_p_pos` active so
    confirmed positive ink strokes are never pushed toward background.
    """

    def __init__(
        self,
        y_lo: float = 0.0,
        y_hi: float = 1.0,
        rho: float = 0.96,
        min_pos_px: int = 16,
        min_unlabeled_px: int = 32,
        pi_u_cap: float = 0.55,
        pi_tot_cap: float = 0.65,
        mode: str = "no_ascent",
    ) -> None:
        super().__init__()
        if mode not in ("no_ascent", "no_ascent_batch", "kiryo"):
            raise ValueError(f"Unsupported BrierNNPULoss mode: {mode}")
        self.y_lo = float(y_lo)
        self.y_hi = float(y_hi)
        self.rho = float(rho)
        self.min_pos_px = int(min_pos_px)
        self.min_unlabeled_px = int(min_unlabeled_px)
        self.pi_u_cap = float(pi_u_cap)
        self.pi_tot_cap = float(pi_tot_cap)
        self.mode = mode

    def forward(
        self,
        logits: torch.Tensor,
        pos_mask: torch.Tensor,
        unlabeled_mask: torch.Tensor,
        alpha: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p = torch.sigmoid(logits.float())
        pm = (pos_mask > 0.5) if pos_mask.dtype != torch.bool else pos_mask
        um = (unlabeled_mask > 0.5) if unlabeled_mask.dtype != torch.bool else unlabeled_mask
        pm = pm.view_as(p)
        um = um.view_as(p)

        l_pos = (p - self.y_hi) ** 2
        l_neg = (p - self.y_lo) ** 2
        eff_alpha = max(1.05, float(alpha) * self.rho)

        if self.mode == "no_ascent_batch":
            n_p = float(pm.sum().item())
            n_u = float(um.sum().item())
            if n_p < self.min_pos_px or n_u < self.min_unlabeled_px:
                return logits.float().sum() * 0.0, {"n_used": 0.0, "n_clamped": 0.0, "neg_risk": 0.0}
            n_v = n_p + n_u
            frac_u = n_u / n_v
            pi_u = min(self.pi_u_cap, max(0.0, (eff_alpha - 1.0) * n_p / n_u))
            pi_tot = min(self.pi_tot_cap, max(0.01, eff_alpha * n_p / n_v))
            rp_pos = l_pos[pm].mean()
            rp_neg = l_neg[pm].mean()
            ru_neg = l_neg[um].mean()
            r_neg = ru_neg - pi_u * rp_neg
            loss = pi_tot * rp_pos + frac_u * torch.clamp(r_neg, min=0.0)
            return loss, {
                "n_used": float(p.shape[0]),
                "n_clamped": 1.0 if float(r_neg.item()) < 0.0 else 0.0,
                "neg_risk": float(r_neg.item()),
            }

        losses = []
        n_clamped = 0
        neg_risks = []
        for i in range(p.shape[0]):
            pi = pm[i]
            ui = um[i]
            n_p = float(pi.sum().item())
            n_u = float(ui.sum().item())
            if n_p < self.min_pos_px or n_u < self.min_unlabeled_px:
                continue
            n_v = n_p + n_u
            frac_u = n_u / n_v
            pi_u = min(self.pi_u_cap, max(0.0, (eff_alpha - 1.0) * n_p / n_u))
            pi_tot = min(self.pi_tot_cap, max(0.01, eff_alpha * n_p / n_v))
            rp_pos = l_pos[i][pi].mean()
            rp_neg = l_neg[i][pi].mean()
            ru_neg = l_neg[i][ui].mean()
            r_neg = ru_neg - pi_u * rp_neg
            rv = float(r_neg.item())
            neg_risks.append(rv)
            if self.mode == "no_ascent":
                if rv < 0.0:
                    n_clamped += 1
                losses.append(pi_tot * rp_pos + frac_u * torch.clamp(r_neg, min=0.0))
            else:
                if rv >= 0.0:
                    losses.append(pi_tot * rp_pos + frac_u * r_neg)
                else:
                    n_clamped += 1
                    losses.append(-frac_u * r_neg)

        loss = torch.stack(losses).mean() if losses else logits.float().sum() * 0.0
        return loss, {
            "n_used": float(len(losses)),
            "n_clamped": float(n_clamped),
            "neg_risk": float(sum(neg_risks) / len(neg_risks)) if neg_risks else 0.0,
        }


def certain_blank_brier_loss(
    logits: torch.Tensor,
    certain_blank_mask: torch.Tensor,
    y_lo: float = 0.0,
) -> Tuple[torch.Tensor, float]:
    """Brier anchor pushing confirmed blank papyrus pixels down toward `y_lo`."""
    p = torch.sigmoid(logits.float()).view_as(certain_blank_mask)
    m = certain_blank_mask.bool()
    if not m.any():
        return logits.float().sum() * 0.0, 0.0
    vals = p[m]
    return ((vals - y_lo) ** 2).mean(), float(vals.detach().mean().item())


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img: torch.Tensor, iters: int) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(iters):
        cur = _soft_erode(cur)
        img1 = _soft_open(cur)
        delta = F.relu(cur - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftCLDiceLoss(nn.Module):
    """Differentiable soft centerline Dice loss preserving open Greek letter counters & thin strokes."""

    def __init__(self, iters: int = 5, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = int(iters)
        self.smooth = float(smooth)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        probs = torch.sigmoid(logits.float())
        tgt = targets.float().view_as(probs)
        if valid_mask is not None:
            m = valid_mask.float().view_as(probs)
            probs = probs * m
            tgt = tgt * m
        if tgt.sum().item() < 1.0:
            return logits.float().sum() * 0.0

        skel_pred = _soft_skel(probs, self.iters)
        skel_true = _soft_skel(tgt, self.iters)
        tprec = ((skel_pred * tgt).sum() + self.smooth) / (skel_pred.sum() + self.smooth)
        tsens = ((skel_true * probs).sum() + self.smooth) / (skel_true.sum() + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-7)
        return 1.0 - cl_dice


class TopKFocalHardNegLoss(nn.Module):
    """Top-K Focal hard-negative loss suppressing crack, hole, and reverse-face false positives."""

    def __init__(
        self,
        gamma: float = 2.0,
        top_frac: float = 0.05,
        min_k: int = 32,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.top_frac = float(top_frac)
        self.min_k = int(min_k)

    def forward(
        self,
        logits: torch.Tensor,
        hard_neg_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = logits.float()
        m = hard_neg_mask.bool().view_as(logits_f)
        if not m.any():
            return logits_f.sum() * 0.0
        neg_logits = logits_f[m]
        neg_probs = torch.sigmoid(neg_logits)
        bce = F.softplus(neg_logits)  # exact BCE(logit, 0)
        focal = (neg_probs ** self.gamma) * bce
        n = focal.numel()
        k = min(n, max(self.min_k, int(round(self.top_frac * n))))
        topk_vals, _ = torch.topk(focal, k=k, sorted=False)
        return topk_vals.mean()


class GaussianDepthLoss(nn.Module):
    """Supervises 3D depth-selective ink logits `(B, D_out, H, W)` with an axial Gaussian envelope.

    For positive ink pixels (`y_ink == 1`), target probability at depth plane `d` is:
        `exp(-0.5 * ((d - target_depth) / sigma)^2)`
    where `target_depth = -d_off`. For blank pixels (`y_ink == 0`), target is `0`
    across ALL depth planes, directly penalizing cross-sheet bleed!
    """

    def __init__(
        self,
        d_out: int = 11,
        sigma: float = 1.0,
        pos_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_out = int(d_out)
        self.sigma = float(sigma)
        self.pos_weight = float(pos_weight)
        half = 0.5 * float(self.d_out - 1)
        self.register_buffer("depth_grid", torch.linspace(-half, half, self.d_out), persistent=False)

    def forward(
        self,
        ink_3d_logit: torch.Tensor,
        y_ink: torch.Tensor,
        target_depth: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked axial Gaussian BCE loss.

        Args:
            ink_3d_logit: `(B, D_out, H, W)` raw depth-selective logits.
            y_ink: `(B, 1, H, W)` or `(B, H, W)` binary ink label in `[0, 1]`.
            target_depth: `(B, 1, H, W)`, `(B, H, W)`, or `(B,)` target plane (`-d_off`).
            valid_mask: Optional `(B, 1, H, W)` or `(B, H, W)` bool valid spatial mask.
        """
        logits_f = ink_3d_logit.float()
        b, d, h, w = logits_f.shape
        if d != self.d_out:
            half = 0.5 * float(d - 1)
            z = torch.linspace(-half, half, d, device=logits_f.device, dtype=torch.float32).view(1, d, 1, 1)
        else:
            z = self.depth_grid.to(device=logits_f.device, dtype=torch.float32).view(1, d, 1, 1)

        y = y_ink.float()
        if y.ndim == 3:
            y = y.unsqueeze(1)
        td = target_depth.float()
        if td.ndim == 1:
            td = td.view(b, 1, 1, 1)
        elif td.ndim == 3:
            td = td.unsqueeze(1)

        gauss = torch.exp(-0.5 * ((z - td) / self.sigma) ** 2)
        tgt_3d = (y * gauss).clamp(0.0, 1.0)
        weights = 1.0 + (self.pos_weight - 1.0) * (y > 0.5).float()

        loss_map = F.binary_cross_entropy_with_logits(logits_f, tgt_3d, reduction="none") * weights
        if valid_mask is not None:
            m = valid_mask.bool()
            if m.ndim == 3:
                m = m.unsqueeze(1)
            m = m.expand_as(loss_map)
            if not m.any():
                return logits_f.sum() * 0.0
            return loss_map[m].mean()
        return loss_map.mean()


class CompositeInkLoss(nn.Module):
    """Unified papyrological loss for `LocalizedReaderV5` training.

    Combines:
      - `w_bce_dice` * `BCEDiceLoss` (full-mask pixels)
      - `w_pu` * `BrierNNPULoss` (optional sparse scribble PU tiles)
      - `w_cldice` * `SoftCLDiceLoss` (open counters & separated strokes)
      - `w_hard_neg` * `TopKFocalHardNegLoss` (crack/hole/reverse-face FPs)
      - `w_dz` * `SmoothL1(dz_layers, -d_off)`
      - `w_pol` * `BCE(recto_logit, pol_target)`
      - `w_depth_3d` * `GaussianDepthLoss(ink_3d_logit, y_ink, -d_off, sigma=1.0)`
    """

    def __init__(
        self,
        *,
        w_bce_dice: float = 1.0,
        w_pu: float = 0.5,
        w_cldice: float = 0.25,
        w_hard_neg: float = 0.5,
        w_dz: float = 0.25,
        w_pol: float = 0.20,
        w_depth_3d: float = 0.0,
        depth_out_slices: int = 11,
        depth_sigma: float = 1.0,
        cldice_iters: int = 5,
        pu_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_bce_dice = float(w_bce_dice)
        self.w_pu = float(w_pu)
        self.w_cldice = float(w_cldice)
        self.w_hard_neg = float(w_hard_neg)
        self.w_dz = float(w_dz)
        self.w_pol = float(w_pol)
        self.w_depth_3d = float(w_depth_3d)
        self.pu_alpha = float(pu_alpha)

        self.bce_dice = BCEDiceLoss()
        self.brier_nnpu = BrierNNPULoss(y_lo=0.0, y_hi=1.0, mode="no_ascent")
        self.soft_cldice = SoftCLDiceLoss(iters=cldice_iters)
        self.hard_neg = TopKFocalHardNegLoss(gamma=2.0, top_frac=0.05)
        self.depth_loss = GaussianDepthLoss(d_out=depth_out_slices, sigma=depth_sigma)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        *,
        y_ink: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        d_off: torch.Tensor | None = None,
        pol_target: torch.Tensor | None = None,
        hard_neg_mask: torch.Tensor | None = None,
        pu_pos_mask: torch.Tensor | None = None,
        pu_unlabeled_mask: torch.Tensor | None = None,
        pu_exclude_dense: torch.Tensor | bool = False,
        depth_3d_target: torch.Tensor | None = None,
        y_ink_3d: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ink_logit = outputs["ink_logit"]
        total = ink_logit.float().sum() * 0.0
        metrics: Dict[str, float] = {}

        # Exclude PU-unlabeled pixels from dense supervision & hard-negative mining
        # ONLY for genuinely sparse-scribble tiles (`pu_exclude_dense=True` or per-sample bool
        # tensor), NEVER on dense-labeled shards where confirmed sheet-bg / crack masks exist!
        dense_valid = valid_mask
        exclude_mask: torch.Tensor | None = None
        if pu_unlabeled_mask is not None:
            if isinstance(pu_exclude_dense, bool):
                if pu_exclude_dense:
                    exclude_mask = pu_unlabeled_mask.bool().view_as(ink_logit)
            else:
                ex = pu_exclude_dense.bool().to(ink_logit.device)
                if ex.ndim == 1:
                    ex = ex.view(-1, 1, 1, 1)
                else:
                    ex = ex.view_as(ink_logit)
                if ex.any():
                    exclude_mask = pu_unlabeled_mask.bool().view_as(ink_logit) & ex

        if exclude_mask is not None:
            if dense_valid is None:
                dense_valid = ~exclude_mask
            else:
                dense_valid = dense_valid.bool().view_as(ink_logit) & (~exclude_mask)

        if self.w_bce_dice > 0.0:
            l_bd = self.bce_dice(ink_logit, y_ink, valid_mask=dense_valid)
            total = total + self.w_bce_dice * l_bd
            metrics["bce_dice"] = float(l_bd.detach().item())

        if self.w_cldice > 0.0:
            l_cl = self.soft_cldice(ink_logit, y_ink, valid_mask=dense_valid)
            total = total + self.w_cldice * l_cl
            metrics["cldice"] = float(l_cl.detach().item())

        if self.w_pu > 0.0 and pu_pos_mask is not None and pu_unlabeled_mask is not None:
            l_pu, pu_stats = self.brier_nnpu(ink_logit, pu_pos_mask, pu_unlabeled_mask, alpha=self.pu_alpha)
            total = total + self.w_pu * l_pu
            metrics["brier_nnpu"] = float(l_pu.detach().item())
            metrics["pu_clamped"] = pu_stats["n_clamped"]

        if self.w_hard_neg > 0.0:
            if hard_neg_mask is None:
                neg = (y_ink.view_as(ink_logit) < 0.5)
                if dense_valid is not None:
                    neg = neg & dense_valid.bool().view_as(ink_logit)
                hn_mask = neg
            else:
                hn_mask = hard_neg_mask
                if exclude_mask is not None:
                    hn_mask = hn_mask.bool().view_as(ink_logit) & (~exclude_mask)
            l_hn = self.hard_neg(ink_logit, hn_mask)
            total = total + self.w_hard_neg * l_hn
            metrics["hard_neg"] = float(l_hn.detach().item())

        if self.w_dz > 0.0 and d_off is not None and "dz_layers" in outputs:
            dz = outputs["dz_layers"].float()
            tgt_dz = (-d_off.float()).view_as(dz) if d_off.numel() == dz.numel() else (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz)
            if valid_mask is not None:
                m = valid_mask.bool().view_as(dz)
                l_dz = F.smooth_l1_loss(dz[m], tgt_dz[m]) if m.any() else dz.float().sum() * 0.0
            else:
                l_dz = F.smooth_l1_loss(dz, tgt_dz)
            total = total + self.w_dz * l_dz
            metrics["dz_smooth_l1"] = float(l_dz.detach().item())

        if self.w_pol > 0.0 and pol_target is not None and "recto_logit" in outputs:
            pol_logit = outputs["recto_logit"].float()
            pol_t = pol_target.float().view_as(pol_logit)
            l_pol = F.binary_cross_entropy_with_logits(pol_logit, pol_t)
            if "pol_map" in outputs:
                pm = outputs["pol_map"].float()
                l_pol = 0.5 * l_pol + 0.5 * F.binary_cross_entropy_with_logits(
                    pm, pol_t.view(-1, 1, 1, 1).expand_as(pm)
                )
            total = total + self.w_pol * l_pol
            metrics["pol_bce"] = float(l_pol.detach().item())

        if self.w_depth_3d > 0.0 and "ink_3d_logit" in outputs:
            ink_3d = outputs["ink_3d_logit"]
            if depth_3d_target is not None:
                tgt_depth = depth_3d_target.float()
            elif d_off is None:
                tgt_depth = torch.zeros(ink_3d.shape[0], device=ink_3d.device, dtype=torch.float32)
            else:
                tgt_depth = -d_off.float()
            y_3d = y_ink_3d if y_ink_3d is not None else y_ink
            l_d3 = self.depth_loss(ink_3d, y_3d, tgt_depth, valid_mask=dense_valid)
            total = total + self.w_depth_3d * l_d3
            metrics["depth_3d"] = float(l_d3.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
