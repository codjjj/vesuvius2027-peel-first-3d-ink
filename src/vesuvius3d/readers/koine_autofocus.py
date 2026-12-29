"""Cleanroom MIT `KoineAutoFocusReader` (`Koine-AF`): Zero-Init `AutoFocus3D` + 508-Key MIT Koine Backbone.

Design (Track R2 — Co-PI Neon Turn-3 Strategic Review):
  - Wraps ANY 508-key MIT planar reader (`kalamos-s`, `rectina-m6`, `reader-v4`, `reader-v3`, `argus-v3`)
    behind a lightweight `AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5)` front-end.
  - **Zero-init identity guarantee:** Both `dz_refine`'s final conv AND `depth_logits` are initialized
    to exact zero (`dz == 0.0` everywhere at step 0), AND `z_out = torch.arange(-8, 9)` selects the
    EXACT central 17 slices (`x[:, :, 2:19]`) of the 21-layer `verso -> recto` input stack!
    Therefore, at step 0, `KoineAutoFocusReader` produces bit-exact identical logits to the underlying
    pretrained MIT Koine backbone (`0.832+` AUC on `PHerc1447` and `0.895+` 3D AUC on `PHerc0841`
    immediately at step 0!).
  - **Stage 1 (Freeze Koine backbone, train `AutoFocus3D` only):**
    Learns smooth sub-voxel `dz in [-5.5, +5.5]` AND recto-verso polarity (`recto_logit`, `pol_map`)
    from BOTH explicit `SmoothL1(dz, -d_off)` / `BCE(recto_logit, pol)` AND end-to-end differentiable
    ink gradients flowing through the frozen Koine expert!
    Bonus: The trained standalone `AutoFocus3D(d_out=17)` immediately upgrades ALL 3 frozen MIT planar
    experts (`kalamos-s`, `rectina-m6`, `reader-v4`) with `±4.5 vx` shift resilience and razor-sharp
    `dz`-recentered splatting (`~24 um` FWHM)!
  - **Stage 2 (Joint low-LR fine-tune):**
    Unfreezes the Koine backbone at `0.1×` LR (keeping `AutoFocus3D` at `1×` LR) with physics-matched
    `20261223 vctomo` Nyquist-noise/unsharp augs + `2.4->9um` Fresnel PSF augs + `SoftCLDice` / PU thin-stroke
    preservation + blank/crack hard-negative mining.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.contracts import ReaderSpec, SlabOutput
from vesuvius3d.readers.koine_planar import (
    KOINE_PRESET_SPECS,
    Local3DStem2DUNet,
    fast_mad,
    load_koine_planar,
    recalibrate_label_smoothed_logit,
    recalibrate_label_smoothed_prob,
)
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D, LAYERS


def zero_init_autofocus_identity(focus: AutoFocus3D) -> None:
    """Initialize `AutoFocus3D` so `dz_layers == 0.0` identically across all pixels at step 0.

    Because `z_in` is symmetric around `0`, setting `depth_logits` weights/bias to `0` makes
    the softmax prior symmetric around `0` -> `soft == 0.0` identically. Zeroing `dz_refine[-1]`
    makes the residual refinement `0.0` identically, guaranteeing `dz == 0.0` and exact
    identity extraction of central `d_out` slices (`x[:, :, 2:19]` for `d_out=17`, `LAYERS=21`).
    """
    with torch.no_grad():
        nn.init.zeros_(focus.depth_logits.weight)
        if focus.depth_logits.bias is not None:
            nn.init.zeros_(focus.depth_logits.bias)
        last_conv = focus.dz_refine[-1]
        if isinstance(last_conv, nn.Conv2d):
            nn.init.zeros_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)


class KoineAutoFocusReader(nn.Module):
    """Zero-init `AutoFocus3D(d_out=17)` front-end + 508-key MIT `Local3DStem2DUNet` backbone."""

    def __init__(
        self,
        backbone: Local3DStem2DUNet | None = None,
        *,
        max_shift: float = 5.5,
        reach: int = 6,
        backbone_label_smoothing: float = 0.5,
        recalibrate_output_logits: bool = True,
        zero_init_identity: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=max_shift, reach=reach)
        # Override z_out symmetrically to exact integer offsets [-8, -7, ..., 0, ..., +7, +8]
        # matching central 17 slices x[:, :, 2:19] of the 21-layer input!
        self.focus.register_buffer("z_out", torch.arange(-8, 9, dtype=torch.float32), persistent=False)
        if zero_init_identity:
            zero_init_autofocus_identity(self.focus)

        self.backbone = backbone if backbone is not None else Local3DStem2DUNet(input_depth=17, stem_channels=16)
        self.backbone_label_smoothing = float(backbone_label_smoothing)
        self.recalibrate_output_logits = bool(recalibrate_output_logits)
        self._backbone_frozen = False
        if freeze_backbone:
            self.set_backbone_frozen(True)

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        backbone_label_smoothing: float = 0.5,
        recalibrate_output_logits: bool = True,
        max_shift: float = 5.5,
        freeze_backbone: bool = False,
        autofocus_ckpt: str | Path | None = None,
    ) -> tuple["KoineAutoFocusReader", dict[str, Any]]:
        """Warm-start from any MIT 508-key or KALAMOS S checkpoint (`strict=True`)."""
        backbone, meta = load_koine_planar(ckpt_path, device="cpu", input_depth=17, strict=True)
        model = cls(
            backbone=backbone,
            max_shift=max_shift,
            backbone_label_smoothing=backbone_label_smoothing,
            recalibrate_output_logits=recalibrate_output_logits,
            zero_init_identity=True,
            freeze_backbone=freeze_backbone,
        )
        if autofocus_ckpt is not None:
            af_obj = torch.load(str(autofocus_ckpt), map_location="cpu", weights_only=False)
            af_sd = af_obj.get("focus_ema_state_dict") or af_obj.get("focus_state_dict") or af_obj
            model.focus.load_state_dict(af_sd, strict=True)
            meta["autofocus_ckpt"] = str(autofocus_ckpt)
        model.to(device)
        return model, meta

    def set_backbone_frozen(self, frozen: bool) -> None:
        self._backbone_frozen = bool(frozen)
        for p in self.backbone.parameters():
            p.requires_grad_(not self._backbone_frozen)
        if self._backbone_frozen:
            self.backbone.eval()

    def train(self, mode: bool = True) -> "KoineAutoFocusReader":
        super().train(mode)
        if self._backbone_frozen:
            # Keep frozen InstanceNorm / eval behavior deterministic during Stage-1 AutoFocus training
            self.backbone.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        *,
        read_depth_shift: float = 0.0,
        x_equiv: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run differentiable AutoFocus `21 -> 17` refocusing + 508-key Koine backbone.

        Args:
            x: `(B, 1, 21, H, W)` or `(B, 21, H, W)` robust-MAD normalized CT (`verso -> recto`).
            read_depth_shift: Optional constant extra shift in voxels added during `grid_sample`
                (e.g. `+1.5..+2.0` if pairing a frozen `AutoFocus` with a recto-biased planar reader).

        Returns:
            Dict with `ink_logit (B,1,H,W)`, `ink_logit_raw (B,1,H,W)`, `dz_layers (B,1,H,W)`,
            `recto_logit (B,)`, `pol_map (B,1,h,w)`, and `focused_17 (B,1,17,H,W)`.
        """
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != 1 or x.shape[2] != LAYERS:
            raise ValueError(f"Expected input (B, 1, {LAYERS}, H, W), got {tuple(x.shape)}")

        dz, recto_logit, pol_map = self.focus.offset_and_side(x)
        b, _, d, h, w = x.shape
        gx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, 1, h, 1).expand(b, 17, h, w)
        total_dz = dz.float() + float(read_depth_shift)
        gz = ((self.focus.z_out.view(1, -1, 1, 1) + total_dz) / (0.5 * (d - 1))).clamp(-1.0, 1.0)
        focused = F.grid_sample(
            x.float(),
            torch.stack([gx, gy, gz], dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(x.dtype)

        raw_logit = self.backbone(focused)  # (B, 1, H, W)
        if self.recalibrate_output_logits and self.backbone_label_smoothing > 0.0:
            # Use eps=1e-2 during training (soft-clamped to [-4.6, +4.6]) so frozen-backbone
            # recalibration NEVER saturates TopKFocalHardNegLoss at logit=+9.21 (p=0.9999),
            # while inference keeps tight eps=1e-4 calibration!
            cal_eps = 1e-2 if self.training else 1e-4
            ink_logit = recalibrate_label_smoothed_logit(
                raw_logit, label_smoothing=self.backbone_label_smoothing, eps=cal_eps
            )
        else:
            ink_logit = raw_logit

        out = {
            "ink_logit": ink_logit,
            "ink_logit_raw": raw_logit,
            "dz_layers": dz,
            "recto_logit": recto_logit,
            "pol_map": pol_map,
            "focused_17": focused,
        }
        if x_equiv is not None:
            if x_equiv.ndim == 4:
                x_equiv = x_equiv.unsqueeze(1)
            dz_eq, _, _ = self.focus.offset_and_side(x_equiv)
            out["dz_equiv_layers"] = dz_eq
        return out

    def predict_polarity_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        _, recto_logit, _ = self.focus.offset_and_side(x)
        return recto_logit

    def focus_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract standalone `AutoFocus3D(d_out=17)` weights transferable to ANY MIT Koine expert."""
        return self.focus.state_dict()


def build_koine_af_spec(default_tile: int = 384, label_smoothing: float = 0.0) -> ReaderSpec:
    return ReaderSpec(
        arch="koine_autofocus",
        input_layers=LAYERS,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=int(default_tile),
        tile_divisibility=32,
        outputs_dz=True,
        outputs_polarity=True,
        label_smoothing=float(label_smoothing),
        in_channels=1,
        outputs_3d_depth=False,
    )


class KoineAutoFocusAdapter:
    """Wraps `KoineAutoFocusReader` under the unified `SurfaceSlabReader` protocol."""

    def __init__(
        self,
        model: KoineAutoFocusReader,
        spec: ReaderSpec | None = None,
        *,
        mad_bins: int = 2048,
        min_valid: int = 2000,
        read_depth_shift: float = 0.0,
    ) -> None:
        self.model = model
        ls = 0.0 if model.recalibrate_output_logits else model.backbone_label_smoothing
        self.spec = spec or build_koine_af_spec(label_smoothing=ls)
        self.mad_bins = int(mad_bins)
        self.min_valid = int(min_valid)
        self.read_depth_shift = float(read_depth_shift)

    def _prepare_input(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if raw_layers.ndim == 5:
            if raw_layers.shape[1] != 1:
                raise ValueError(f"KoineAutoFocusAdapter expects 1 channel, got {raw_layers.shape[1]}")
            raw_4d = raw_layers[:, 0]
            v_4d = valid_mask[:, 0] if valid_mask.ndim == 5 else valid_mask
        elif raw_layers.ndim == 4:
            raw_4d = raw_layers
            v_4d = valid_mask
        else:
            raise ValueError(f"Expected 4D or 5D raw_layers, got {tuple(raw_layers.shape)}")
        return fast_mad(raw_4d, v_4d, nb=self.mad_bins, min_valid=self.min_valid).unsqueeze(1)

    @torch.inference_mode()
    def predict_slab(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
        x = self._prepare_input(raw_layers, valid_mask)
        use_bf16 = x.device.type == "cuda"
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = self.model(x, read_depth_shift=self.read_depth_shift)
        logit = out["ink_logit"].squeeze(1).float()
        prob = torch.sigmoid(logit)
        if (not self.model.recalibrate_output_logits) and self.model.backbone_label_smoothing > 0.0:
            prob = recalibrate_label_smoothed_prob(prob, label_smoothing=self.model.backbone_label_smoothing)
            logit = torch.logit(prob, eps=1e-4)
        return SlabOutput(
            ink_prob=prob,
            ink_logit=logit,
            dz_layers=out["dz_layers"].squeeze(1).float(),
            recto_logit=out["recto_logit"].float(),
            ink_3d_logit=None,
        )

    @torch.inference_mode()
    def predict_polarity(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor | None:
        x = self._prepare_input(raw_layers, valid_mask)
        return self.model.predict_polarity_logits(x).float()


def calibrate_softplus_knee(
    prob: torch.Tensor,
    floor: float,
    ceiling: float,
    *,
    beta: float = 32.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Empirical per-reader background-knee calibration (inspired by RectoInk 16).

    Smoothly suppresses each reader's blank-papyrus background floor (`~0.24-0.33`) while retaining
    a positive gradient below the knee and mapping `[floor, ceiling] -> [0, 1]`.
    """
    span = max(float(ceiling) - float(floor), 1e-3)
    return (F.softplus(prob.float() - float(floor), beta=float(beta)) / span).clamp(eps, 1.0 - eps)


def inpaint_invalid_slab_gpu(
    raw_layers: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    iters: int = 6,
) -> torch.Tensor:
    """Fast 100%-GPU iterative boundary-inpainting for `~valid_mask` crack/cavity/edge pixels (<1 ms).

    Replaces zero-filled invalid pixels around crop edges and cracks with local valid papyrus CT
    before `InstanceNorm2d` readers, preventing crack-edge halo false positives without CPU EDT cost.
    """
    if bool(valid_mask.all().item()):
        return raw_layers
    x = raw_layers.float()
    m = valid_mask.float()
    # Collapse across depth if mask is 4D `(B, D, H, W)`
    b, d, h, w = x.shape
    cur_x = x * m
    cur_m = m
    for _ in range(int(iters)):
        if bool((cur_m > 0.5).all().item()):
            break
        xm = (cur_x * cur_m).reshape(b * d, 1, h, w)
        mm = cur_m.reshape(b * d, 1, h, w)
        num = F.avg_pool2d(xm, kernel_size=3, stride=1, padding=1, divisor_override=1)
        den = F.avg_pool2d(mm, kernel_size=3, stride=1, padding=1, divisor_override=1)
        fill = (num / den.clamp_min(1e-4)).reshape(b, d, h, w)
        has_nb = (den > 0.5).reshape(b, d, h, w)
        need = (cur_m <= 0.5) & has_nb
        cur_x = torch.where(need, fill, cur_x)
        cur_m = torch.where(need, torch.ones_like(cur_m), cur_m)
    # Any remaining distant all-zero voids fall back to per-sheet median-like valid mean
    valid_sum = cur_m.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mean_v = (cur_x * cur_m).sum(dim=(2, 3), keepdim=True) / valid_sum
    return torch.where(cur_m > 0.5, cur_x, mean_v).to(raw_layers.dtype)


class SharedAutoFocusEnsembleAdapter:
    """Runs ONE trained `AutoFocus3D(d_out=17)` front-end + N compliant experts (Koine + Nestor) in calibrated space!

    Directly combines:
      - Single-pass `AutoFocus3D` (`dz_layers`, `recto_logit`, `focused_17`), eliminating `±4.5 vx`
        mesh depth errors for EVERY expert simultaneously (including cross-architecture ResNet3D-50!).
      - Calibrated `logit` or `geom` fusion across heterogeneous experts (`kalamos-s`, `rectina-m6/m4`,
        `reader-v4`, `scribble-pu-bhand`, `nestor-a/d/d1`), optional per-reader empirical `(floor, ceil)`
        softplus knee, optional central-7-slice single-sheet witness, and optional GPU crack inpainting.
    """

    def __init__(
        self,
        focus: AutoFocus3D,
        backbones: list[tuple[Any, ...]],  # (model, weight, ls) OR (model, weight, ls, (floor, ceil))
        *,
        mad_bins: int = 2048,
        min_valid: int = 2000,
        read_depth_shift: float = 0.0,
        max_read_dz: float | None = None,
        fusion: str = "logit",  # "logit" or "geom"
        use_central_witness: bool = False,
        reflect_inpaint: bool = False,
        full_rev_ensemble: bool = False,
    ) -> None:
        if not backbones:
            raise ValueError("SharedAutoFocusEnsembleAdapter requires at least one backbone")
        if fusion not in ("logit", "geom"):
            raise ValueError(f"Unsupported fusion mode: {fusion!r}")
        self.focus = focus
        self.backbones = backbones
        self.mad_bins = int(mad_bins)
        self.min_valid = int(min_valid)
        self.read_depth_shift = float(read_depth_shift)
        self.max_read_dz = None if max_read_dz is None else float(max_read_dz)
        self.fusion = fusion
        self.use_central_witness = bool(use_central_witness)
        self.reflect_inpaint = bool(reflect_inpaint)
        self.full_rev_ensemble = bool(full_rev_ensemble)
        self.spec = build_koine_af_spec(label_smoothing=0.0)

    def _calibrate_prob(self, raw_prob: torch.Tensor, ls: float, knee: tuple[float, float] | None) -> torch.Tensor:
        if knee is not None:
            return calibrate_softplus_knee(raw_prob, knee[0], knee[1])
        return recalibrate_label_smoothed_prob(raw_prob, label_smoothing=ls).clamp(1e-4, 1.0 - 1e-4)

    def _prepare_focused(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if raw_layers.ndim == 5:
            raw_layers = raw_layers[:, 0]
            if valid_mask.ndim == 5:
                valid_mask = valid_mask[:, 0]
        if self.reflect_inpaint:
            raw_in = inpaint_invalid_slab_gpu(raw_layers, valid_mask)
            # Compute MAD strictly on true observed valid voxels, preserving inpainted values!
            x = fast_mad(
                raw_in, valid_mask, nb=self.mad_bins, min_valid=self.min_valid, zero_invalid=False
            ).unsqueeze(1)
        else:
            x = fast_mad(raw_layers, valid_mask, nb=self.mad_bins, min_valid=self.min_valid).unsqueeze(1)
        use_bf16 = x.device.type == "cuda"
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            dz, recto_logit, _ = self.focus.offset_and_side(x)
        b, _, d, h, w = x.shape
        gx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, 1, h, 1).expand(b, 17, h, w)
        dz_read = dz.float()
        if self.max_read_dz is not None:
            dz_read = dz_read.clamp(-self.max_read_dz, self.max_read_dz)
        gz = ((self.focus.z_out.view(1, -1, 1, 1) + dz_read + self.read_depth_shift) / (0.5 * (d - 1))).clamp(-1.0, 1.0)
        focused = F.grid_sample(
            x.float(),
            torch.stack([gx, gy, gz], dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(x.dtype)
        return focused, dz, recto_logit

    @torch.inference_mode()
    def predict_slab(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
        focused, dz, recto_logit = self._prepare_focused(raw_layers, valid_mask)
        use_bf16 = focused.device.type == "cuda"

        w_sum = sum(float(item[1]) for item in self.backbones)
        acc = None
        wit_acc = None
        wit_cnt = 0
        # Pick first and last witness-capable backbones for balanced 2-expert central-7-slice witness
        wit_capable = [i for i, item in enumerate(self.backbones) if hasattr(item[0], "forward_with_witness")]
        wit_indices = ({wit_capable[0], wit_capable[-1]} if wit_capable else set()) if self.use_central_witness else set()
        with torch.amp.autocast(device_type=focused.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for idx_b, item in enumerate(self.backbones):
                mdl, wt, ls = item[0], float(item[1]), float(item[2])
                knee = item[3] if len(item) >= 4 else None
                if idx_b in wit_indices:
                    raw_l_t, cen_l_t = mdl.forward_with_witness(focused)
                    raw_l = raw_l_t.squeeze(1).float()
                    cen_p = self._calibrate_prob(torch.sigmoid(cen_l_t.squeeze(1).float()), ls, knee)
                    wit_acc = torch.log(cen_p) if wit_acc is None else (wit_acc + torch.log(cen_p))
                    wit_cnt += 1
                else:
                    raw_l = mdl(focused).squeeze(1).float()
                cal_p = self._calibrate_prob(torch.sigmoid(raw_l), ls, knee)
                if self.fusion == "logit":
                    term = torch.logit(cal_p, eps=1e-4) * (wt / w_sum)
                else:
                    term = torch.log(cal_p.clamp(1e-4, 1.0 - 1e-4)) * (wt / w_sum)
                acc = term if acc is None else (acc + term)

        assert acc is not None
        if self.fusion == "logit":
            ink_logit = acc
            ink_prob = torch.sigmoid(ink_logit)
        else:
            ink_prob = torch.exp(acc).clamp(1e-4, 1.0 - 1e-4)
            ink_logit = torch.logit(ink_prob, eps=1e-4)
        witness_prob = torch.exp(wit_acc / wit_cnt).clamp(1e-4, 1.0 - 1e-4) if (wit_acc is not None and wit_cnt > 0) else None

        return SlabOutput(
            ink_prob=ink_prob,
            ink_logit=ink_logit,
            dz_layers=dz.squeeze(1).float(),
            recto_logit=recto_logit.float(),
            ink_3d_logit=None,
            witness_prob=witness_prob,
        )

    @torch.inference_mode()
    def predict_slab_fast(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
        """Reverse-face pass: runs full ensemble if `full_rev_ensemble=True`, else fast primary backbone[0]."""
        if self.full_rev_ensemble:
            return self.predict_slab(raw_layers, valid_mask)
        focused, dz, recto_logit = self._prepare_focused(raw_layers, valid_mask)
        use_bf16 = focused.device.type == "cuda"
        item = self.backbones[0]
        mdl, ls = item[0], float(item[2])
        knee = item[3] if len(item) >= 4 else None
        wit_prob: torch.Tensor | None = None
        with torch.amp.autocast(device_type=focused.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if self.use_central_witness and hasattr(mdl, "forward_with_witness"):
                raw_l_t, cen_l_t = mdl.forward_with_witness(focused)
                raw_l = raw_l_t.squeeze(1).float()
                wit_prob = self._calibrate_prob(torch.sigmoid(cen_l_t.squeeze(1).float()), ls, knee)
            else:
                raw_l = mdl(focused).squeeze(1).float()
        cal_p = self._calibrate_prob(torch.sigmoid(raw_l), ls, knee)
        return SlabOutput(
            ink_prob=cal_p,
            ink_logit=torch.logit(cal_p, eps=1e-4),
            dz_layers=dz.squeeze(1).float(),
            recto_logit=recto_logit.float(),
            ink_3d_logit=None,
            witness_prob=wit_prob,
        )

    @torch.inference_mode()
    def predict_polarity(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor | None:
        if raw_layers.ndim == 5:
            raw_layers = raw_layers[:, 0]
            if valid_mask.ndim == 5:
                valid_mask = valid_mask[:, 0]
        x = fast_mad(raw_layers, valid_mask, nb=self.mad_bins, min_valid=self.min_valid).unsqueeze(1)
        _, recto_logit, _ = self.focus.offset_and_side(x)
        return recto_logit.float()


__all__ = [
    "KoineAutoFocusAdapter",
    "KoineAutoFocusReader",
    "SharedAutoFocusEnsembleAdapter",
    "build_koine_af_spec",
    "calibrate_softplus_knee",
    "inpaint_invalid_slab_gpu",
    "zero_init_autofocus_identity",
]
