"""Shared evaluation, calibration, weight-discovery, and Peel-First builder helpers.

Centralizes reusable helpers previously imported across standalone scripts so that every
exported CLI and evaluation script in the public release tree has zero dangling sibling-script
dependencies and zero hardcoded cluster paths.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius3d.baselines import LiftCropPredictor
from vesuvius3d.contracts import CropInput
from vesuvius3d.eval import (
    OFFSETS,
    CropPredictor,
    render_comparison_grid,
    render_depth_profiles,
    render_five_panel,
)
from vesuvius3d.eval.benchmark import _crops_covering_points
from vesuvius3d.eval.datasets import assert_non_reserved, load_umbilicus
from vesuvius3d.eval.metrics import IDX_SLAB_2, IDX_ZERO
from vesuvius3d.eval.visualize import _pick_best_cross_sheet_row
from vesuvius3d.pipeline.factorized_3d import FactorizedLift3DPredictor, _ct_normals_and_conf
from vesuvius3d.readers.koine_planar import (
    Local3DStem2DUNet,
    fast_mad,
    load_koine_planar,
    recalibrate_label_smoothed_prob,
)
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D


# --------------------------------------------------------------------------- Weight Discovery & Crop Selection


def discover_weight(w_dir: Path, *patterns: str) -> Path | None:
    """Return the first sorted match for any glob pattern under `w_dir`."""
    for pat in patterns:
        hits = sorted(w_dir.rglob(pat))
        if hits:
            return hits[0]
    return None


def _select_stratified_starts(
    segments,
    max_crops: int | None,
    stride: int = 128,
    crop_size: int = 256,
) -> set[tuple[int, int, int]] | None:
    """Deterministically pick `max_crops` as compact overlapping clusters centered on each segment's densest GT region."""
    if max_crops is None or max_crops <= 0:
        return None
    per_seg_ranked: list[list[tuple[int, int, int]]] = []
    for seg in segments:
        pts = seg.points_zyx
        sts = _crops_covering_points(pts, stride=stride, crop_size=crop_size)
        if not sts:
            per_seg_ranked.append([])
            continue
        if seg.vis_windows and seg.vis_windows[0]["valid_mask"].any():
            vm = seg.vis_windows[0]["valid_mask"]
            anchor = np.median(seg.vis_windows[0]["points_zyx"][vm], axis=0)
        else:
            anchor = np.median(pts, axis=0)
        scored = []
        for st in sts:
            ctr = np.array([st[0] + 128.0, st[1] + 128.0, st[2] + 128.0], dtype=np.float64)
            dist = float(np.linalg.norm(ctr - anchor))
            scored.append((dist, st))
        scored.sort()
        per_seg_ranked.append([st for _, st in scored])

    picked: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    idx = 0
    while len(picked) < max_crops:
        added = False
        for lst in per_seg_ranked:
            if idx < len(lst):
                st = lst[idx]
                if st not in seen:
                    seen.add(st)
                    picked.append(st)
                    added = True
                    if len(picked) >= max_crops:
                        break
        if not added:
            break
        idx += 1
    return set(picked)


def _print_joint_table(suite: str, res: dict, blank_res: dict | None = None) -> None:
    """Print compact apples-to-apples multi-model evaluation table."""
    offs = res.get("offsets", list(OFFSETS))
    im6, ip6 = offs.index(-6), offs.index(6)
    print(f"\n=== JOINT APPLES-TO-APPLES TABLE: {suite} ===", flush=True)
    for name, md in res["models"].items():
        ms = md["mean_of_segments"]
        pl = md["pooled"]
        cp = pl.get("profile_contrast", [])
        pk = max(cp) if cp else 1.0
        b56 = 0.5 * (cp[im6] + cp[ip6]) / max(pk, 1e-6) if len(cp) > ip6 else float("nan")
        b_str = ""
        if blank_res and name in blank_res.get("models", {}):
            bm = blank_res["models"][name]
            b_str = f" | 0800 max={bm.get('max')} p99={bm.get('p99')} >0.35={bm.get('frac_gt_0.35')}"
        print(
            f"  {name:32s} | mean={ms.get('auc_surface'):.4f}/{ms.get('auc_slab'):.4f} "
            f"pool={pl.get('auc_surface'):.4f}/{pl.get('auc_slab'):.4f} AP={pl.get('ap_slab'):.4f} "
            f"FPR@80={pl.get('fpr80_slab'):.4f} FWHM={pl.get('fwhm', {}).get('fwhm_um')}um "
            f"b56={b56:.3f} {md.get('s_per_crop')}s/c{b_str}",
            flush=True,
        )


# --------------------------------------------------------------------------- Functional Nestor Readers & Calibration


def _load_safetensors_clean(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    raw = load_file(str(path), device="cpu")
    return {k: v.float().to(device=device) for k, v in raw.items() if ".all_modules." not in k}


class NestorResNet3D50Reader:
    """Functional Kinetics ResNet3D-50-FPN reader (`nestor_d`, `nestor_d1`, 282 tensors, MIT code)."""

    def __init__(self, weights_path: Path, device: torch.device) -> None:
        self.w = _load_safetensors_clean(weights_path, device)
        if len(self.w) != 282:
            raise ValueError(f"Expected 282 tensors for Nestor ResNet3D-50, got {len(self.w)} in {weights_path}")

    def _norm(self, x: torch.Tensor, stem: str) -> torch.Tensor:
        w = self.w
        return F.batch_norm(
            x,
            w[stem + ".running_mean"],
            w[stem + ".running_var"],
            w[stem + ".weight"],
            w[stem + ".bias"],
            training=False,
        )

    def _unit(self, x: torch.Tensor, tag: str, bn: str, s: Any = 1, pad: Any = 0) -> torch.Tensor:
        return self._norm(F.conv3d(x, self.w[tag + ".weight"], stride=s, padding=pad), bn)

    @torch.inference_mode()
    def predict_prob(self, x17: torch.Tensor) -> torch.Tensor:
        """Predict raw sigmoid probability `(B, 1, H, W)` from MAD-normalized `(B, 1, 17, H, W)` with pad_xy=16."""
        w = self.w
        h0, w0 = x17.shape[-2], x17.shape[-1]
        p = 16
        x_in = F.pad(x17, (p, p, p, p, 0, 0), mode="reflect")
        h_in, w_in = x_in.shape[-2], x_in.shape[-1]
        x = self._unit(x_in, "backbone.conv1", "backbone.bn1", (1, 2, 2), 3)
        x = F.max_pool3d(x.relu_(), (1, 3, 3), (1, 2, 2), (0, 1, 1))
        skips: list[torch.Tensor] = []
        for stage, count in enumerate((3, 4, 6, 3), 1):
            for block in range(count):
                key = f"backbone.layer{stage}.{block}."
                stride = 2 if (stage > 1 and block == 0) else 1
                residual = x if block else self._unit(x, key + "downsample.0", key + "downsample.1", stride)
                x = self._unit(x, key + "conv1", key + "bn1").relu_()
                x = self._unit(x, key + "conv2", key + "bn2", stride, 1).relu_()
                x = (self._unit(x, key + "conv3", key + "bn3") + residual).relu_()
            skips.append(x.amax(2))
        x = skips.pop()
        for i in (2, 1, 0):
            key = f"decoder.convs.{i}."
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = torch.cat([skips[i], x], dim=1)
            x = self._norm(F.conv2d(x, w[key + "0.weight"], padding=1), key + "1").relu_()
        logits = F.conv2d(x, w["decoder.logit.weight"], w["decoder.logit.bias"])
        prob = F.interpolate(torch.sigmoid(logits.float()), size=(h_in, w_in), mode="bilinear", align_corners=False)
        return prob[..., p : p + h0, p : p + w0]


class NestorHybrid7Reader:
    """Functional 7-stage deep hybrid 3D-stem + 2D ResEnc U-Net (`nestor_a`, 318 tensors, MIT code)."""

    def __init__(self, weights_path: Path, device: torch.device) -> None:
        self.w = _load_safetensors_clean(weights_path, device)
        if len(self.w) != 318:
            raise ValueError(f"Expected 318 tensors for Nestor-A 7-stage hybrid, got {len(self.w)} in {weights_path}")
        self.blocks = [
            sum(
                k.startswith(f"network.shared_encoder.stages.{i}.blocks.") and k.endswith(".conv1.conv.weight")
                for k in self.w
            )
            for i in range(7)
        ]

    def _conv(self, x: torch.Tensor, tag: str, *, stride: int = 1, act: bool = True) -> torch.Tensor:
        w = self.w
        weight = w[tag + ".conv.weight"]
        x = F.conv2d(x, weight, w.get(tag + ".conv.bias"), stride, weight.shape[-1] // 2)
        x = F.instance_norm(x, weight=w[tag + ".norm.weight"], bias=w[tag + ".norm.bias"])
        return F.leaky_relu(x, 0.01) if act else x

    @torch.inference_mode()
    def predict_prob(self, x17: torch.Tensor) -> torch.Tensor:
        """Predict raw sigmoid probability `(B, 1, H, W)` from MAD-normalized `(B, 1, 17, H, W)` with pad_xy=32."""
        w = self.w
        h0, w0 = x17.shape[-2], x17.shape[-1]
        p = 32
        x = F.pad(x17, (p, p, p, p, 0, 0), mode="reflect")
        for c in (0, 3):
            key = "depth_fusion.features."
            x = F.conv3d(x, w[key + str(c) + ".weight"], None, padding=1)
            x = F.instance_norm(x, weight=w[key + str(c + 1) + ".weight"], bias=w[key + str(c + 1) + ".bias"])
            x = F.leaky_relu(x, 0.01)
        att = F.conv3d(x, w["depth_fusion.attention_logits.weight"], w["depth_fusion.attention_logits.bias"])
        a = att.float().softmax(dim=2).to(x.dtype)
        x = torch.cat([(x * a).sum(2), x.amax(2)], dim=1)
        x = self._conv(x, "network.shared_encoder.stem.convs.0")
        skips: list[torch.Tensor] = []
        for i, n in enumerate(self.blocks):
            for j in range(n):
                k = f"network.shared_encoder.stages.{i}.blocks.{j}"
                stride = 2 if (i and j == 0) else 1
                s = F.avg_pool2d(x, 2) if stride == 2 else x
                if s.size(1) != w[k + ".conv1.conv.weight"].shape[0]:
                    s = self._conv(s, k + ".skip.1", act=False)
                x = self._conv(x, k + ".conv1", stride=stride)
                x = F.leaky_relu(self._conv(x, k + ".conv2", act=False) + s, 0.01)
            skips.append(x)
        for i in range(len(self.blocks) - 1):
            k = f"network.shared_decoder.transpconvs.{i}"
            x = F.conv_transpose2d(x, w[k + ".weight"], w[k + ".bias"], stride=2)
            x = self._conv(torch.cat([x, skips[-i - 2]], dim=1), f"network.shared_decoder.stages.{i}.convs.0")
        logits = F.conv2d(x, w["network.task_heads.ink.weight"], w["network.task_heads.ink.bias"])
        return torch.sigmoid(logits.float())[..., p : p + h0, p : p + w0]


def _load_koine_or_s2(path: Path, device: torch.device, is_s2: bool = False) -> torch.nn.Module:
    if is_s2:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        m = Local3DStem2DUNet(input_depth=17, stem_channels=16)
        m.load_state_dict({k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
        return m.to(device).eval()
    m, _ = load_koine_planar(path, device=device, input_depth=17, strict=True)
    return m.eval()


def calibrate_softplus_np(p: np.ndarray, floor: float, ceil: float, beta: float = 32.0) -> np.ndarray:
    """Smooth background-knee calibration preserving positive slope below floor."""
    x = beta * (p.astype(np.float64) - float(floor))
    sp = np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -60.0, 30.0)))) / float(beta)
    span = max(float(ceil) - float(floor), 1e-4)
    return np.clip(sp / span, 1e-5, 1.0 - 1e-5).astype(np.float32)


def calibrate_ls05_np(p: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(p.astype(np.float32))
    return recalibrate_label_smoothed_prob(t, label_smoothing=0.5, eps=1e-4).numpy()


@torch.inference_mode()
def extract_blank_af_slabs(
    blank_crop_dir: Path,
    eval_cache: Path,
    focus: AutoFocus3D,
    device: torch.device,
    *,
    read_depth_shift: float = 1.0,
    max_read_dz: float = 2.5,
    max_slabs_per_crop: int = 8,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Lift real AutoFocus-centered 17-slice blank papyrus slabs using `FactorizedLift3DPredictor` foliation."""
    starts = [(12032 + dz, 4608 + dy, 4608 + dx) for dz in (0, 256) for dy in (0, 256) for dx in (0, 256)]
    bdir = blank_crop_dir / "blocks"
    cp = load_umbilicus("PHerc0800", eval_cache)

    lifter = FactorizedLift3DPredictor(
        readers=[None],  # type: ignore[list-item]
        gate_mode="none",
        step=4,
        grid=8,
        tile=256,
        smax=128.0,
        device=str(device),
    )
    T = 256
    size = 256
    half = size / 2.0 - 0.5
    a_lin = torch.arange(T, device=device, dtype=torch.float32) - (T - 1) / 2.0
    V_g, U_g = torch.meshgrid(a_lin, a_lin, indexing="ij")
    ks_v2r = torch.linspace(-10.0, 10.0, 21, device=device)
    z_out = torch.arange(-8, 9, device=device, dtype=torch.float32).view(1, 17, 1, 1)
    gx = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, 1, T)
    gy = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, T, 1)

    slabs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for st in starts:
        c = np.zeros((256, 256, 256), dtype=np.uint8)
        for dz in (0, 128):
            for dy in (0, 128):
                for dx in (0, 128):
                    bp = bdir / f"b_{st[0]+dz}_{st[1]+dy}_{st[2]+dx}.npz"
                    d = np.load(bp)
                    c[dz : dz + 128, dy : dy + 128, dx : dx + 128] = d["block" if "block" in d else d.files[0]]
        zc = st[0] + 128.0
        out_v = np.array(
            [
                0.0,
                st[1] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 2])),
                st[2] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 1])),
            ],
            dtype=np.float32,
        )
        out_v = out_v / max(float(np.linalg.norm(out_v)), 1e-6)

        ct = torch.from_numpy(c.astype(np.float32)).to(device)
        n_ds, conf_ds = _ct_normals_and_conf(ct)
        u, v, w = lifter._compute_frame(n_ds, conf_ds, out_v)
        s_vec, h_lo = lifter._solve_heights(n_ds, conf_ds, u, v, w, size)
        S = len(s_vec)
        if S == 0:
            continue
        H = F.interpolate(h_lo[:, None], (T, T), mode="bilinear", align_corners=False)[:, 0]
        du_h = torch.gradient(H, dim=2)[0]
        dv_h = torch.gradient(H, dim=1)[0]
        N = w - du_h[..., None] * u - dv_h[..., None] * v
        N_unit = N / N.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        base = U_g[..., None] * u + V_g[..., None] * v
        vol_5d = ct[None, None]

        lo_i = min(4, max(0, S // 8))
        hi_i = max(lo_i + 1, S - lo_i)
        pick = np.linspace(lo_i, hi_i - 1, min(hi_i - lo_i, max_slabs_per_crop)).round().astype(int)
        for idx in sorted(set(pick.tolist())):
            c_pts = base[None] + H[idx : idx + 1][..., None] * w
            q = c_pts[:, None] - ks_v2r.view(1, 21, 1, 1, 1) * N_unit[idx : idx + 1][:, None]
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(
                vol_5d,
                (q / (size / 2.0)).flip(-1).view(1, 21, T, T, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0].view(1, 21, T, T)
            ok = ins & (lay > 0.0)
            valid_mid = ok[0].float().mean(0) > 0.5
            if float(valid_mid.float().mean().item()) < 0.35:
                continue
            x21 = fast_mad(lay, ok, nb=2048, min_valid=2000).unsqueeze(1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                dz_p, _, _ = focus.offset_and_side(x21)
            dz_r = dz_p.float().clamp(-max_read_dz, max_read_dz)
            gz = ((z_out + dz_r + float(read_depth_shift)) / 10.0).clamp(-1.0, 1.0)
            foc17 = F.grid_sample(
                x21.float(),
                torch.stack([gx.expand(1, 17, T, T), gy.expand(1, 17, T, T), gz], dim=-1),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            slabs.append((foc17.cpu(), valid_mid.unsqueeze(0).cpu()))
    return slabs


# --------------------------------------------------------------------------- Offline Predictors & Visuals


class MultiHeadRectoFieldAdapter(CropPredictor):
    """Runs geometry extraction ONCE per crop and scores multiple RectoField variants simultaneously."""

    def __init__(
        self,
        variants: list[tuple[str, object]],
        *,
        geometry_predictor,
        name: str = "rf3d_multi",
        voxel_um: float = 9.0,
    ) -> None:
        self.variants = variants
        self.geometry_predictor = geometry_predictor
        self.name = name
        self.output_names = [v[0] for v in variants]
        self.voxel_um = float(voxel_um)

    @torch.inference_mode()
    def predict_crop(
        self,
        crop_u8: np.ndarray,
        outward_zyx: np.ndarray | None = None,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
        dev = self.geometry_predictor.device
        shape = tuple(int(s) for s in crop_u8.shape)
        if float((crop_u8 > 0).mean()) < self.geometry_predictor.min_nonzero_frac:
            zero = torch.zeros(shape, device=dev, dtype=torch.float32)
            return {h: (zero, zero) for h in self.output_names}

        ct_nat = torch.from_numpy(crop_u8.astype(np.float32, copy=False)).to(dev)
        patches = self.geometry_predictor._extract_geometry(ct_nat, outward_zyx, ct_ssr=None)

        out_map: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        inp = CropInput(ct_u8=crop_u8, voxel_um=self.voxel_um, outward_zyx=outward_zyx)
        for head_name, rf in self.variants:
            orig_ext = rf._custom_extractor
            rf._custom_extractor = lambda _ct, _out, _p=patches: _p
            try:
                res = rf.predict_crop(inp)
                out_map[head_name] = (res.prob_dhw, res.valid_dhw)
            finally:
                rf._custom_extractor = orig_ext
        return out_map

    def close(self) -> None:
        self.variants = []
        self.geometry_predictor = None


class MultiModeFactorizedAdapter(CropPredictor):
    """Wraps `FactorizedLift3DPredictor.predict_crop_multi(...)` for 1-pass 3D evaluation."""

    def __init__(
        self,
        predictor,
        *,
        name: str,
        voxel_um: float = 9.0,
        plateau_sweep: bool = False,
        v3_zerobleed: bool = False,
        v3p1_snap: bool = False,
        drop_outward: bool = False,
    ) -> None:
        self.predictor = predictor
        self.name = name
        self.voxel_um = float(voxel_um)
        self.plateau_sweep = bool(plateau_sweep)
        self.v3_zerobleed = bool(v3_zerobleed)
        self.v3p1_snap = bool(v3p1_snap)
        self.drop_outward = bool(drop_outward)
        if self.v3p1_snap:
            self.output_names = [
                f"{predictor.name}_rival_snap48",
                f"{predictor.name}_rival_snap36",
                f"{predictor.name}_rival_snap26",
                f"{predictor.name}_rival_snap48_rev",
                f"{predictor.name}_rival_snap36_rev",
            ]
        elif self.v3_zerobleed:
            self.output_names = [
                f"{predictor.name}_voronoi",
                f"{predictor.name}_rival_voronoi",
                f"{predictor.name}_rival_attractor",
            ]
            if predictor.atlas_minih is not None:
                self.output_names.extend([f"{predictor.name}_rival_ridge36", f"{predictor.name}_rival_ridge24"])
        elif self.plateau_sweep:
            self.output_names = [
                f"{predictor.name}_voronoi",
                f"{predictor.name}_dz_sharp",
                f"{predictor.name}_dz_plateau",
                f"{predictor.name}_focus_snap",
            ]
            if predictor.atlas_minih is not None:
                self.output_names.append(f"{predictor.name}_atlas_plateau")
        else:
            self.output_names = [f"{predictor.name}_voronoi", f"{predictor.name}_dzgate"]
            if predictor.atlas_minih is not None:
                self.output_names.append(f"{predictor.name}_atlasgate")

    @torch.inference_mode()
    def predict_crop(self, crop_u8: np.ndarray, outward_zyx: np.ndarray | None = None):
        eff_outward = None if self.drop_outward else outward_zyx
        inp = CropInput(ct_u8=crop_u8, voxel_um=self.voxel_um, outward_zyx=eff_outward)
        res = self.predictor.predict_crop_multi(
            inp,
            return_all_modes=(not self.plateau_sweep and not self.v3_zerobleed and not self.v3p1_snap),
            return_plateau_sweep=self.plateau_sweep,
            return_v3_zerobleed=self.v3_zerobleed,
            return_v3p1_snap=self.v3p1_snap,
        )
        allowed = set(self.output_names)
        return {k: (v.prob_dhw, v.valid_dhw) for k, v in res.items() if k in allowed}

    def close(self) -> None:
        self.predictor = None


def _build_rectofield_bundle(
    w_dir: Path,
    pfs_root: Path,
    *,
    tag: str,
    device: str = "cuda",
    voxel_um: float = 9.0,
) -> CropPredictor:
    from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference
    from vesuvius3d.pipeline.rectofield_predictor import RectoField3DPredictor
    from vesuvius3d.readers.koine_planar import KOINE_PRESET_SPECS, KoinePlanarAdapter

    def _load_koine(fname_pat: str, preset: str) -> tuple[torch.nn.Module, KoinePlanarAdapter]:
        p = discover_weight(w_dir, fname_pat)
        if p is None:
            raise FileNotFoundError(f"Missing weight matching {fname_pat} under {w_dir}")
        m, _ = load_koine_planar(p, device=device)
        return m, KoinePlanarAdapter(m, spec=KOINE_PRESET_SPECS[preset], recalibrate_prob=True)

    m_ka, r_ka = _load_koine("kalamos_s_a.safetensors", "kalamos-s")
    m_kb, r_kb = _load_koine("kalamos_s_b.safetensors", "kalamos-s")
    m_m6, r_m6 = _load_koine("*ckpt_020000*.pth", "rectina-m6")
    m_v4, r_v4 = _load_koine("reader-v4.pth", "reader-v4")

    af_adapter = None
    focus_ckpt = pfs_root / "runs" / "koine_af_s1_clean_v2" / "focus_best.pt"
    if focus_ckpt.is_file():
        from vesuvius3d.readers.koine_autofocus import SharedAutoFocusEnsembleAdapter

        ckpt_d = torch.load(focus_ckpt, map_location="cpu", weights_only=False)
        sd_f = ckpt_d.get("focus_ema_state_dict") or ckpt_d.get("focus_state_dict") or ckpt_d.get("state_dict") or ckpt_d
        af_net = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, reach=6)
        af_net.load_state_dict(sd_f, strict=True)
        af_net = af_net.to(device).eval()
        af_adapter = SharedAutoFocusEnsembleAdapter(
            focus=af_net,
            backbones=[(m_ka, 0.30, 0.5), (m_kb, 0.30, 0.5), (m_m6, 0.25, 0.5), (m_v4, 0.15, 0.5)],
            read_depth_shift=1.0,
            fusion="logit",
        )

    use_atlas = tag.startswith("rf3d-atlas")
    atlas_inf = None
    if use_atlas:
        p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
        p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
        if p_dec is None or p_bb is None:
            raise FileNotFoundError(f"Missing AtlasMiniH weights under {w_dir}")
        atlas_inf = AtlasMiniHInference.from_pretrained(
            weights_path=p_dec,
            backbone_path=p_bb,
            device=device,
            tile_size=128,
            tile_stride=128,
            batch_size=9,
            add_center_tile=True,
        )

    geom_mode = "atlas_peel" if use_atlas else "fast_lift"
    prefix = "rf3d_atlas" if use_atlas else "rf3d_fast"

    def _mk_rf(head_name: str, rlist, rw, d_shift: float, use_rev: bool = True, wb: str = "autofocus_cosine"):
        return RectoField3DPredictor(
            readers=rlist,
            name=head_name,
            reader_weights=rw,
            geometry_mode=geom_mode,
            atlas_minih=atlas_inf,
            use_fibre_side_cue=True,
            writeback=wb,
            use_harmonic_bridge=True,
            use_rev_penalty=use_rev,
            rev_penalty=0.35,
            competition_beta=2.0,
            zero_vx=2.1,
            read_depth_shift=d_shift,
            ensemble_fusion="logit",
            device=device,
            sheet_batch_size=8,
        )

    variants: list[tuple[str, object]] = [
        (f"{prefix}_kalamos_d0", _mk_rf(f"{prefix}_kalamos_d0", [r_ka, r_kb], [0.5, 0.5], d_shift=0.0)),
        (f"{prefix}_ens3_d2", _mk_rf(f"{prefix}_ens3_d2", [r_ka, r_kb, r_m6, r_v4], [0.30, 0.30, 0.25, 0.15], d_shift=2.0)),
        (f"{prefix}_ens3_d0_norev", _mk_rf(f"{prefix}_ens3_d0_norev", [r_ka, r_kb, r_m6, r_v4], [0.30, 0.30, 0.25, 0.15], d_shift=0.0, use_rev=False)),
    ]
    if af_adapter is not None:
        variants.append(
            (f"{prefix}_af_ens3_d1", _mk_rf(f"{prefix}_af_ens3_d1", [af_adapter], [1.0], d_shift=0.0, use_rev=True))
        )

    return MultiHeadRectoFieldAdapter(
        variants=variants,
        geometry_predictor=variants[0][1],
        name=tag,
        voxel_um=voxel_um,
    )


def _build_factorized_bundle(
    w_dir: Path,
    pfs_root: Path,
    *,
    tag: str,
    device: str = "cuda",
    voxel_um: float = 9.0,
) -> CropPredictor:
    from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference
    from vesuvius3d.readers.koine_autofocus import SharedAutoFocusEnsembleAdapter

    p_ka = discover_weight(w_dir, "kalamos_s_a.safetensors")
    p_kb = discover_weight(w_dir, "kalamos_s_b.safetensors")
    p_m6 = discover_weight(w_dir, "*rectina*m6*.pth", "*ckpt_020000*.pth")
    p_v4 = discover_weight(w_dir, "reader-v4.pth")
    if not (p_ka and p_kb and p_m6 and p_v4):
        raise FileNotFoundError(f"Missing MIT weights under {w_dir}")

    m_ka, _ = load_koine_planar(p_ka, device=device)
    m_kb, _ = load_koine_planar(p_kb, device=device)
    m_m6, _ = load_koine_planar(p_m6, device=device)
    m_v4, _ = load_koine_planar(p_v4, device=device)

    is_v3p1 = tag in ("fact-afv3p1-snap", "fact-afv3p1-snap-s2")
    is_v3_zb = tag in ("fact-afv3-zerobleed", "fact-afv3-zerobleed-noatlas")
    is_v2_plateau = tag in ("fact-afv2-plateau", "fact-afv2-plateau-noatlas", "fact-afv2-optB2", "fact-afv2-zeroumb")
    is_zeroumb = tag == "fact-afv2-zeroumb"

    if tag == "fact-afv3p1-snap-s2":
        def _maybe_load_s2_backbone(dst_model, run_name: str) -> bool:
            ck_p = pfs_root / "runs" / run_name / "best.pt"
            if not ck_p.is_file():
                return False
            raw = torch.load(str(ck_p), map_location="cpu", weights_only=False)
            sd = raw.get("ema_state_dict") or raw.get("state_dict") or {}
            bb_sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
            if bb_sd:
                dst_model.load_state_dict(bb_sd, strict=True)
                return True
            return False

        _maybe_load_s2_backbone(m_ka, "koine_af_s2_kalamos_v2")
        _maybe_load_s2_backbone(m_kb, "koine_af_s2_kalamos_b_v2_short")
        _maybe_load_s2_backbone(m_m6, "koine_af_s2_rectina_v2_short")
        _maybe_load_s2_backbone(m_v4, "koine_af_s2_reader_v4_v2_short")

    if is_v2_plateau or is_v3_zb or is_v3p1:
        focus_ckpt = pfs_root / "runs" / "koine_af_s1_v2_full" / "latest.pt"
        if not focus_ckpt.is_file():
            focus_ckpt = pfs_root / "runs" / "koine_af_s1_v2_full" / "focus_best.pt"
    else:
        focus_ckpt = pfs_root / "runs" / "koine_af_s1_clean_v2" / "focus_best.pt"
    if not focus_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage-1 AutoFocus checkpoint: {focus_ckpt}")
    fck = torch.load(str(focus_ckpt), map_location="cpu", weights_only=False)
    focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
    sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck["focus_state_dict"]
    focus.load_state_dict(sd_f, strict=True)
    focus.to(device).eval()

    af_adapter = SharedAutoFocusEnsembleAdapter(
        focus=focus,
        backbones=[(m_ka, 0.30, 0.5), (m_kb, 0.30, 0.5), (m_m6, 0.25, 0.5), (m_v4, 0.15, 0.5)],
        read_depth_shift=1.0,
        max_read_dz=2.5 if (is_v3_zb or is_v3p1) else None,
        fusion="geom" if (is_v3_zb or is_v3p1) else "logit",
    )

    atlas_inf = None
    if tag in ("fact-af-optBC", "fact-afv2-plateau", "fact-afv3-zerobleed", "fact-afv3p1-snap", "fact-afv3p1-snap-s2"):
        p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
        p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
        if p_dec is None or p_bb is None:
            raise FileNotFoundError(f"Missing AtlasMiniH weights under {w_dir}")
        atlas_inf = AtlasMiniHInference.from_pretrained(
            weights_path=p_dec,
            backbone_path=p_bb,
            device=device,
            tile_size=128,
            tile_stride=128,
            batch_size=9,
            add_center_tile=True,
        )

    pred_name = (
        "fact_afv3p1_s2"
        if tag == "fact-afv3p1-snap-s2"
        else (
            "fact_afv3p1"
            if tag == "fact-afv3p1-snap"
            else (
                "fact_afv3_zb"
                if tag == "fact-afv3-zerobleed"
                else (
                    "fact_afv3_zb_noatlas"
                    if tag == "fact-afv3-zerobleed-noatlas"
                    else (
                        "fact_afv2_zeroumb"
                        if is_zeroumb
                        else (
                            "fact_afv2_noatlas"
                            if tag in ("fact-afv2-plateau-noatlas", "fact-afv2-optB2")
                            else ("fact_afv2_ens3" if is_v2_plateau else "fact_af_ens3")
                        )
                    )
                )
            )
        )
    )
    pred = FactorizedLift3DPredictor(
        readers=[af_adapter],
        name=pred_name,
        reader_weights=[1.0],
        gate_mode=(
            "sheet_atlas_snap"
            if is_v3p1
            else ("atlas_ridge" if (is_v3_zb and atlas_inf is not None) else ("atlas_band" if atlas_inf is not None else "focus_snap"))
        ),
        atlas_minih=atlas_inf,
        auto_polarity_mode="always" if is_zeroumb else ("smart" if is_v3p1 else "grazing"),
        rival_ownership_beta=1.5 if (is_v3_zb or is_v3p1) else 0.0,
        rival_ownership_margin=1.0 if is_v3p1 else 0.6,
        attractor_filter=is_v3_zb,
        rev_veto_gamma=0.75 if is_v3p1 else 0.0,
        step=4,
        grid=8,
        tile=256,
        smax=128.0,
        zero_vx=2.8 if is_v3p1 else (3.0 if is_v3_zb else (4.5 if is_v2_plateau else 2.1)),
        flat_vx=1.0 if (is_v3_zb or is_v3p1) else (2.0 if is_v2_plateau else 0.0),
        read_depth_shift=0.0,
        rot180=True,
        ensemble_fusion="geom" if (is_v3_zb or is_v3p1) else "logit",
        sheet_batch_size=8,
        device=device,
    )
    return MultiModeFactorizedAdapter(
        pred,
        name=tag,
        voxel_um=voxel_um,
        plateau_sweep=is_v2_plateau,
        v3_zerobleed=is_v3_zb,
        v3p1_snap=is_v3p1,
        drop_outward=is_zeroumb,
    )


def _load_koine_af_ckpt_adapter(
    ckpt_path: Path,
    *,
    device: str = "cuda",
    use_ema: bool = True,
    read_depth_shift: float = 0.0,
):
    from vesuvius3d.readers.koine_autofocus import KoineAutoFocusAdapter, KoineAutoFocusReader

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ls = float(ck.get("backbone_label_smoothing", 0.5))
    cfg = ck.get("config") or {}
    max_shift = float(cfg.get("max_shift", 5.5))
    model = KoineAutoFocusReader(
        max_shift=max_shift,
        backbone_label_smoothing=ls,
        recalibrate_output_logits=True,
        zero_init_identity=False,
        freeze_backbone=False,
    )
    sd_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ck) else "state_dict"
    model.load_state_dict(ck[sd_key], strict=True)
    model.to(device).eval()
    return KoineAutoFocusAdapter(model, read_depth_shift=read_depth_shift), ck


def _load_locv5_ckpt_adapter(ckpt_path: Path, *, device: str = "cuda", use_ema: bool = True):
    from vesuvius3d.readers.volumetric_v5 import LocalizedReaderV5, LocalizedReaderV5Adapter

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    model = LocalizedReaderV5(
        in_ch=int(ck.get("in_ch", 1)),
        widths=tuple(ck.get("widths", (16, 48, 96, 256, 384, 512))),
        depth_out_slices=int(ck.get("depth_out_slices", 11)),
        fpn_3d_ch=int(ck.get("fpn_3d_ch", 24)),
        single_pass_focused=bool(cfg.get("single_pass_focused", True)),
    )
    sd_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ck) else "state_dict"
    model.load_state_dict(ck[sd_key], strict=True)
    model.to(device).eval()
    return LocalizedReaderV5Adapter(model, return_3d=False), ck


def _resolve_run_ckpt(pfs_root: Path, run_names: tuple[str, ...], prefer: tuple[str, ...] = ("best.pt", "latest.pt")) -> Path:
    for rname in run_names:
        rdir = pfs_root / "runs" / rname
        for fn in prefer:
            cand = rdir / fn
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Could not locate checkpoint {prefer} in runs {run_names} under {pfs_root / 'runs'}")


def _build_trained_factorized_bundle(
    w_dir: Path,
    pfs_root: Path,
    *,
    tag: str,
    device: str = "cuda",
    voxel_um: float = 9.0,
) -> CropPredictor:
    from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference

    is_zeroumb = tag.endswith("-zeroumb")
    base_tag = tag[:-8] if is_zeroumb else tag
    use_atlas = base_tag.endswith("-atlas")
    core_tag = base_tag[:-6] if use_atlas else base_tag

    readers = []
    rweights = []
    if core_tag == "koine-s2-kalamos":
        ad, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_kalamos_v2", "koine_af_s2_kalamos")), device=device)
        readers, rweights = [ad], [1.0]
    elif core_tag == "koine-s2-rectina":
        ad, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_rectina_v2", "koine_af_s2_rectina")), device=device)
        readers, rweights = [ad], [1.0]
    elif core_tag == "koine-s2-ens":
        ad_k, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_kalamos_v2", "koine_af_s2_kalamos")), device=device)
        ad_r, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_rectina_v2", "koine_af_s2_rectina")), device=device)
        readers, rweights = [ad_k, ad_r], [0.55, 0.45]
    elif core_tag == "locv5-clean":
        ad, _ = _load_locv5_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("locv5_v2_clean_4g", "locv5_v2_clean")), device=device)
        readers, rweights = [ad], [1.0]
    elif core_tag == "locv5-d3d":
        ad, _ = _load_locv5_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("locv5_v2_d3d_4g", "locv5_v2_d3d")), device=device)
        readers, rweights = [ad], [1.0]
    elif core_tag == "grand-ens-v2":
        ad_k, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_kalamos_v2", "koine_af_s2_kalamos")), device=device)
        ad_r, _ = _load_koine_af_ckpt_adapter(_resolve_run_ckpt(pfs_root, ("koine_af_s2_rectina_v2", "koine_af_s2_rectina")), device=device)
        readers = [ad_k, ad_r]
        rweights = [0.35, 0.30]
        for rnames, w_v5 in ((("locv5_v2_clean_4g", "locv5_v2_clean"), 0.20), (("locv5_v2_d3d_4g", "locv5_v2_d3d"), 0.15)):
            try:
                ad_v, _ = _load_locv5_ckpt_adapter(_resolve_run_ckpt(pfs_root, rnames), device=device)
                readers.append(ad_v)
                rweights.append(w_v5)
            except FileNotFoundError:
                pass
    else:
        raise ValueError(f"Unknown trained factorized tag: {tag}")

    atlas_inf = None
    if use_atlas:
        p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
        p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
        if p_dec is None or p_bb is None:
            raise FileNotFoundError(f"Missing AtlasMiniH weights under {w_dir}")
        atlas_inf = AtlasMiniHInference.from_pretrained(
            weights_path=p_dec,
            backbone_path=p_bb,
            device=device,
            tile_size=128,
            tile_stride=128,
            batch_size=9,
            add_center_tile=True,
        )

    pred_name = tag.replace("-", "_")
    pred = FactorizedLift3DPredictor(
        readers=readers,
        name=pred_name,
        reader_weights=rweights,
        gate_mode="atlas_band" if atlas_inf is not None else "focus_snap",
        atlas_minih=atlas_inf,
        auto_polarity_mode="always" if is_zeroumb else "grazing",
        step=4,
        grid=8,
        tile=256,
        smax=128.0,
        zero_vx=4.0,
        flat_vx=1.5,
        read_depth_shift=0.0,
        rot180=True,
        ensemble_fusion="logit",
        sheet_batch_size=8,
        device=device,
    )
    return MultiModeFactorizedAdapter(pred, name=tag, voxel_um=voxel_um, plateau_sweep=True, drop_outward=is_zeroumb)


def _build_fixed_d2_ens3_bundle(
    w_dir: Path,
    *,
    tag: str,
    device: str = "cuda",
    voxel_um: float = 9.0,
) -> CropPredictor:
    from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference
    from vesuvius3d.readers.koine_planar import KOINE_PRESET_SPECS, KoinePlanarAdapter

    def _load(pat: str, preset: str) -> KoinePlanarAdapter:
        p = discover_weight(w_dir, pat)
        if p is None:
            raise FileNotFoundError(f"Missing weight {pat} under {w_dir}")
        m, _ = load_koine_planar(p, device=device)
        return KoinePlanarAdapter(m, spec=KOINE_PRESET_SPECS[preset], recalibrate_prob=True)

    r_ka = _load("kalamos_s_a.safetensors", "kalamos-s")
    r_kb = _load("kalamos_s_b.safetensors", "kalamos-s")
    r_m6 = _load("*ckpt_020000*.pth", "rectina-m6")
    r_v4 = _load("reader-v4.pth", "reader-v4")

    atlas_inf = None
    use_atlas = tag.endswith("-atlas")
    if use_atlas:
        p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
        p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
        if p_dec is None or p_bb is None:
            raise FileNotFoundError(f"Missing AtlasMiniH weights under {w_dir}")
        atlas_inf = AtlasMiniHInference.from_pretrained(
            weights_path=p_dec,
            backbone_path=p_bb,
            device=device,
            tile_size=128,
            tile_stride=128,
            batch_size=9,
            add_center_tile=True,
        )

    pred_name = "fact_fixed_d2_ens3_atlas" if use_atlas else "fact_fixed_d2_ens3"
    pred = FactorizedLift3DPredictor(
        readers=[r_ka, r_kb, r_m6, r_v4],
        name=pred_name,
        reader_weights=[0.30, 0.30, 0.25, 0.15],
        gate_mode="atlas_band" if use_atlas else "none",
        atlas_minih=atlas_inf,
        auto_polarity_mode="off",
        step=4,
        grid=8,
        tile=256,
        smax=128.0,
        zero_vx=4.5,
        flat_vx=2.0,
        read_depth_shift=2.0,
        rot180=True,
        ensemble_fusion="logit",
        sheet_batch_size=8,
        device=device,
    )
    ad = MultiModeFactorizedAdapter(pred, name=tag, voxel_um=voxel_um, plateau_sweep=use_atlas)
    ad.output_names = [f"{pred_name}_voronoi", f"{pred_name}_atlas_plateau"] if use_atlas else [f"{pred_name}_voronoi"]
    return ad


def build_offline_predictors(
    w_dir: Path,
    tags: list[str],
    device: str = "cuda",
    ref_dir: Path | None = None,
    voxel_um: float = 9.0,
    pfs_root: Path | None = None,
) -> list[CropPredictor]:
    """Instantiate compliant offline 3D predictors from a weights directory."""
    del ref_dir  # retained in signature for backward compatibility; non-compliant refs are excluded
    preds: list[CropPredictor] = []
    pfs_r = pfs_root if pfs_root is not None else w_dir.parent
    for tag in tags:
        if tag in ("rf3d-atlas-bundle", "rf3d-fast-bundle"):
            preds.append(_build_rectofield_bundle(w_dir, pfs_r, tag=tag, device=device, voxel_um=voxel_um))
            continue
        if tag in ("fact-fixed-d2-ens3", "fact-fixed-d2-ens3-atlas"):
            preds.append(_build_fixed_d2_ens3_bundle(w_dir, tag=tag, device=device, voxel_um=voxel_um))
            continue
        if tag in (
            "fact-af-optB",
            "fact-af-optBC",
            "fact-afv2-plateau",
            "fact-afv2-plateau-noatlas",
            "fact-afv2-optB2",
            "fact-afv2-zeroumb",
            "fact-afv3-zerobleed",
            "fact-afv3-zerobleed-noatlas",
            "fact-afv3p1-snap",
            "fact-afv3p1-snap-s2",
        ):
            preds.append(_build_factorized_bundle(w_dir, pfs_r, tag=tag, device=device, voxel_um=voxel_um))
            continue
        if any(tag.startswith(pfx) for pfx in ("koine-s2-", "locv5-", "grand-ens-v2")):
            preds.append(_build_trained_factorized_bundle(w_dir, pfs_r, tag=tag, device=device, voxel_um=voxel_um))
            continue
        if tag == "argus-v3":
            p = discover_weight(w_dir, "argus-v3.pth")
            if p:
                preds.append(LiftCropPredictor("argus-v3", ckpt_path=p, device=device, name="lift_argus_v3"))
        elif tag == "reader-v3":
            p = discover_weight(w_dir, "reader-v3.pth")
            if p:
                preds.append(LiftCropPredictor("reader-v3", ckpt_path=p, device=device, name="lift_reader_v3"))
        elif tag == "reader-v4":
            p = discover_weight(w_dir, "reader-v4.pth")
            if p:
                preds.append(LiftCropPredictor("reader-v4", ckpt_path=p, device=device, name="lift_reader_v4"))
        elif tag == "rectina-m6":
            p = discover_weight(w_dir, "*ckpt_020000*.pth", "*rectina*m6*.pth", "*m6*.pth")
            if p:
                preds.append(LiftCropPredictor("rectina-m6", ckpt_path=p, device=device, name="lift_rectina_m6"))
        elif tag == "kalamos-s-v2r":
            pa = discover_weight(w_dir, "kalamos_s_a.safetensors")
            if pa:
                preds.append(
                    LiftCropPredictor(
                        "kalamos-s", ckpt_path=pa, device=device, name="lift_kalamos_s_a_v2r",
                        flip_w=True, recalibrate_ls=0.5,
                    )
                )
            pb = discover_weight(w_dir, "kalamos_s_b.safetensors")
            if pb:
                preds.append(
                    LiftCropPredictor(
                        "kalamos-s", ckpt_path=pb, device=device, name="lift_kalamos_s_b_v2r",
                        flip_w=True, recalibrate_ls=0.5,
                    )
                )
        elif tag == "kalamos-s-orient":
            pa = discover_weight(w_dir, "kalamos_s_a.safetensors")
            if pa:
                preds.append(LiftCropPredictor("kalamos-s", ckpt_path=pa, device=device, name="lift_kalamos_s_a_v2r", flip_w=True))
                preds.append(LiftCropPredictor("kalamos-s", ckpt_path=pa, device=device, name="lift_kalamos_s_a_r2v", flip_w=False))
            pb = discover_weight(w_dir, "kalamos_s_b.safetensors")
            if pb:
                preds.append(LiftCropPredictor("kalamos-s", ckpt_path=pb, device=device, name="lift_kalamos_s_b_v2r", flip_w=True))
                preds.append(LiftCropPredictor("kalamos-s", ckpt_path=pb, device=device, name="lift_kalamos_s_b_r2v", flip_w=False))
        else:
            raise ValueError(f"Unknown model tag: {tag}")
    return preds


def save_suite_visuals(suite_name: str, res: dict, eval_outputs: dict, out_dir: Path) -> list[str]:
    """Render depth profiles, comparison grids, and 5-panel verification PNGs for an evaluation suite."""
    vis_dir = out_dir / "visuals" / suite_name
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    prof_png = vis_dir / f"{suite_name}_depth_profiles.png"
    render_depth_profiles(
        prof_png,
        title=f"{suite_name}: Depth Contrast Profile & Single-Sheet FWHM",
        model_metrics=res["models"],
        voxel_um=res["voxel_um"],
    )
    saved.append(str(prof_png))

    model_names = list(eval_outputs.keys())
    if not model_names:
        return saved
    ref_outs = eval_outputs[model_names[0]]

    for seg_idx, seg_out in enumerate(ref_outs):
        seg = seg_out.segment
        for win_idx, win in enumerate(seg.vis_windows):
            win_id = win["window_id"]
            ct_off = seg_out.vis_ct_offsets[win_idx]
            ink_m = win["ink_mask"]
            sup_m = win["sup_mask"]
            val_m = win["valid_mask"]
            row_y = _pick_best_cross_sheet_row(ink_m, val_m)

            oracle_name = "argus-v3" if "argus-v3" in win["oracles_2d"] else ("v8in_2d" if "v8in_2d" in win["oracles_2d"] else "N/A")
            oracle_map = win["oracles_2d"].get(oracle_name)

            panels = []
            for m_name in model_names:
                m_out = eval_outputs[m_name][seg_idx]
                p_off = m_out.vis_preds_offsets[win_idx]
                p_slab = np.nan_to_num(np.nanmean(p_off[IDX_SLAB_2], axis=0), nan=0.0)
                p_xz = np.nan_to_num(p_off[:, row_y, :], nan=0.0)
                m_seg = res["models"][m_name]["segments"].get(seg.name, {})
                sub = (
                    f"slab={m_seg.get('auc_slab', float('nan')):.3f} "
                    f"FWHM={m_seg.get('fwhm', {}).get('fwhm_um', float('nan')):.0f}um\n"
                    f"med={m_seg.get('ink_p50', float('nan')):.3f} "
                    f"blk={100*(m_seg.get('ink_lt_0.01_blackout') or 0.0):.0f}%"
                )
                panels.append((m_name, p_slab, p_xz, sub))

            grid_png = vis_dir / f"compare_{win_id}.png"
            render_comparison_grid(
                grid_png,
                title=f"{suite_name} | {win_id} ({seg.voxel_um:.3f} um/vx)",
                ct_recto=ct_off[IDX_ZERO],
                ink_mask=ink_m,
                sup_mask=sup_m,
                oracle_2d=oracle_map,
                oracle_name=oracle_name,
                model_panels=panels,
                voxel_um=seg.voxel_um,
                offsets=OFFSETS,
            )
            saved.append(str(grid_png))

            if win_idx == 0:
                for m_name in model_names:
                    if not any(k in m_name for k in ("argus", "rectina", "kalamos", "rf3d", "fact_")):
                        continue
                    m_out = eval_outputs[m_name][seg_idx]
                    p_off = m_out.vis_preds_offsets[win_idx]
                    m_seg = res["models"][m_name]["segments"].get(seg.name, {})
                    summary = (
                        f"AUC@surf={m_seg.get('auc_surface')} | AUC@slab={m_seg.get('auc_slab')} | "
                        f"AP={m_seg.get('ap_slab')} | FPR@80%={m_seg.get('fpr80_slab')} | "
                        f"loc={m_seg.get('loc')} | FWHM={m_seg.get('fwhm', {}).get('fwhm_um')} um"
                    )
                    fp_png = vis_dir / f"fivepanel_{win_id}_{m_name}.png"
                    render_five_panel(
                        fp_png,
                        title=f"{suite_name} | {win_id} | {m_name}",
                        ct_offsets=ct_off,
                        pred_offsets=p_off,
                        ink_mask=ink_m,
                        sup_mask=sup_m,
                        valid_mask=val_m,
                        oracle_2d=oracle_map,
                        oracle_label=f"2D Oracle ({oracle_name})",
                        voxel_um=seg.voxel_um,
                        offsets=OFFSETS,
                        metrics_summary=summary,
                    )
                    saved.append(str(fp_png))

    return saved


def eval_unlabeled_block_suite(
    suite: str,
    scroll: str,
    starts: list[tuple[int, int, int]],
    crop_dir: Path,
    eval_cache: Path,
    preds: list[Any],
    out_dir: Path,
) -> tuple[dict, list[str]]:
    """Evaluate 3D predictors on an unlabeled 512^3 control block (blank papyrus FP or compressed scroll)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for z0, _, _ in starts:
        assert_non_reserved(scroll, z0, z0 + 256, margin_z=0.0)

    bdir = crop_dir / "blocks"
    crops: dict[tuple[int, int, int], np.ndarray] = {}
    for st in starts:
        cf = crop_dir / f"crop_{st[0]}_{st[1]}_{st[2]}.npz"
        if cf.exists():
            crops[st] = np.load(cf)["crop"].astype(np.uint8)
        else:
            c = np.zeros((256, 256, 256), dtype=np.uint8)
            for dz in (0, 128):
                for dy in (0, 128):
                    for dx in (0, 128):
                        bp = bdir / f"b_{st[0]+dz}_{st[1]+dy}_{st[2]+dx}.npz"
                        d = np.load(bp)
                        c[dz : dz + 128, dy : dy + 128, dx : dx + 128] = d["block" if "block" in d else d.files[0]]
            crops[st] = c

    cp = None
    try:
        cp = load_umbilicus(scroll, eval_cache)
    except Exception:
        cp = None

    res: dict = {"suite": suite, "scroll": scroll, "n_crops": len(crops), "models": {}}
    vis_st = starts[0]
    ct_vis = crops[vis_st]
    slice_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for pred_obj in preds:
        head_names = list(getattr(pred_obj, "output_names", [pred_obj.name]))
        vals_by_head: dict[str, list[np.ndarray]] = {h: [] for h in head_names}
        t_gpu = 0.0
        with torch.inference_mode():
            for st, c in crops.items():
                if cp is not None:
                    zc = st[0] + 128.0
                    d = np.array(
                        [
                            0.0,
                            st[1] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 2])),
                            st[2] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 1])),
                        ],
                        dtype=np.float32,
                    )
                    outward = d / max(float(np.linalg.norm(d)), 1e-6)
                else:
                    outward = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                raw = pred_obj.predict_crop(c, outward)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_gpu += time.perf_counter() - t0
                out_d = raw if isinstance(raw, dict) else {head_names[0]: raw}
                mask = c > 0
                for h, (p3, _) in out_d.items():
                    p_np = p3.detach().float().cpu().numpy() if isinstance(p3, torch.Tensor) else np.asarray(p3, dtype=np.float32)
                    vals_by_head[h].append(p_np[mask][::8])
                    if st == vis_st:
                        slice_preds[h] = (p_np[128].copy(), p_np[:, 128, :].copy())
        for h, chunks in vals_by_head.items():
            v = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
            res["models"][h] = {
                "mean": round(float(v.mean()), 5),
                "std": round(float(v.std()), 5),
                "max": round(float(v.max()), 5),
                "p50": round(float(np.percentile(v, 50)), 5),
                "p95": round(float(np.percentile(v, 95)), 5),
                "p99": round(float(np.percentile(v, 99)), 5),
                "frac_gt_0.30": round(float((v > 0.30).mean()), 5),
                "frac_gt_0.35": round(float((v > 0.35).mean()), 5),
                "frac_gt_0.50": round(float((v > 0.50).mean()), 5),
                "frac_gt_0.70": round(float((v > 0.70).mean()), 5),
                "s_per_crop": round(t_gpu / max(len(crops), 1), 3),
            }
            print(
                f"[CONTROL] {suite} | {h:34s} | mean={res['models'][h]['mean']:.4f} "
                f"max={res['models'][h]['max']:.3f} p99={res['models'][h]['p99']:.4f} "
                f">0.35={res['models'][h]['frac_gt_0.35']:.4f} >0.5={res['models'][h]['frac_gt_0.50']:.4f}",
                flush=True,
            )
        pred_obj.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    vis_dir = out_dir / "visuals" / suite
    vis_dir.mkdir(parents=True, exist_ok=True)
    mnames = list(slice_preds.keys())
    ncols = 1 + len(mnames)
    fig, axes = plt.subplots(2, ncols, figsize=(3.2 * ncols, 6.4), dpi=140)
    axes[0, 0].imshow(ct_vis[128], cmap="gray")
    axes[0, 0].set_title(f"{suite} Raw CT XY\nz={vis_st[0]+128}")
    axes[1, 0].imshow(ct_vis[:, 128, :], cmap="gray")
    axes[1, 0].set_title(f"Raw CT XZ\ny={vis_st[1]+128}")
    for ci, h in enumerate(mnames, start=1):
        xy, xz = slice_preds[h]
        st_m = res["models"][h]
        axes[0, ci].imshow(xy, cmap="inferno", vmin=0.0, vmax=0.8)
        axes[0, ci].set_title(f"{h}\nmean={st_m['mean']:.3f} p99={st_m['p99']:.2f}", fontsize=8)
        axes[1, ci].imshow(xz, cmap="inferno", vmin=0.0, vmax=0.8)
        axes[1, ci].set_title(f">0.5={st_m['frac_gt_0.50']:.4f}", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{suite} ({scroll}) — 3D Mesh-Free Stress Test / FP Control Slices", fontsize=11, fontweight="bold")
    fig.tight_layout()
    png = vis_dir / f"slices_{suite}.png"
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    return res, [str(png)]


# --------------------------------------------------------------------------- Shared Peel-First CLI & Builder Helpers


def _restore_ct_u8_preserve_air(crop_u8: np.ndarray, restorer: Any, device: Any, *, blend_alpha: float = 1.0) -> np.ndarray:
    """Apply 3D CT deconvolution while preserving exact `(crop_u8 == 0)` masked air."""
    from vesuvius3d.core.restorer import restore_crop_tiled

    if not crop_u8.any():
        return crop_u8
    amp_dt = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    t_sz = 136 if min(crop_u8.shape) >= 136 else 128
    out_t = restore_crop_tiled(
        crop_u8, restorer, tile=t_sz, overlap=16, return_2x=False, preserve_scale=True, amp_dtype=amp_dt, device=device
    )
    out_f = out_t.detach().float().cpu().numpy()
    if blend_alpha < 0.999:
        out_f = (1.0 - float(blend_alpha)) * crop_u8.astype(np.float32) + float(blend_alpha) * out_f
    return np.where(crop_u8 > 0, np.clip(np.rint(out_f), 1.0, 255.0), 0.0).astype(np.uint8)


def _predict_pf4_with_geom_ct(
    pf4: Any,
    ct_raw_u8: np.ndarray,
    ct_geom_u8: np.ndarray,
    outward_zyx: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Peel-First using `ct_geom_u8` for M7+AtlasMiniH sheet extraction and `ct_raw_u8` for ink readers."""
    from vesuvius3d.geometry.sheet_peel import (
        DEFAULT_CHART_WIDTH,
        DEFAULT_CORE_SIZE,
        crop_chart_pass,
        dominant_frame_pair_xyz,
        extract_sheet_pass,
        project_charts_to_core_192,
    )
    from vesuvius3d.geometry.surface_m7 import anchor_surface_field, predict_atlas_hann_grid, ridge_enhance_band

    with torch.inference_mode():
        ct_raw_t = torch.from_numpy(np.ascontiguousarray(ct_raw_u8)).to(pf4.device)
        ct_geom_t = torch.from_numpy(np.ascontiguousarray(ct_geom_u8)).to(pf4.device)
        if float((ct_raw_t > 0).float().mean().item()) < 0.005:
            z = np.zeros(ct_raw_u8.shape, dtype=np.float32)
            return z, z

        inward_xyz: np.ndarray | None = None
        if outward_zyx is not None:
            v_zyx = -np.asarray(outward_zyx, dtype=np.float64)
            nrm = float(np.linalg.norm(v_zyx))
            if nrm > 1.0e-6:
                inward_xyz = (v_zyx / nrm)[::-1].copy()

        m7_field = pf4.m7.predict_crop(ct_geom_t)
        atlas_pair = None
        if pf4.atlas_model is not None:
            atlas_band, atlas_axes_xyz = predict_atlas_hann_grid(
                pf4.atlas_model, ct_geom_t, starts=pf4.atlas_starts, tile_size=128
            )
            atlas_pair = (atlas_band, atlas_axes_xyz)
            peaks = ridge_enhance_band(atlas_band)
            surf_field = anchor_surface_field(m7_field, peaks)
        else:
            peaks = None
            surf_field = m7_field

        R, R_fold, fold_ratio = dominant_frame_pair_xyz(surf_field, inward_xyz)
        primary = extract_sheet_pass(
            ct_raw_t, surf_field, R, inward_xyz=inward_xyz, pitch_um=pf4.voxel_um, atlas=atlas_pair,
            width=DEFAULT_CHART_WIDTH, core=DEFAULT_CORE_SIZE, apply_pitch_phase=pf4.apply_pitch_phase,
            crest_lock=pf4.crest_lock, crest_lock_max_shift=pf4.crest_lock_max_shift,
            soft_crack_support=pf4.soft_crack_support, gate_meanshift=pf4.gate_meanshift,
        )
        aux = None
        if pf4.use_aux_pass and peaks is not None:
            aux_raw = extract_sheet_pass(
                ct_raw_t, peaks, R, inward_xyz=inward_xyz, pitch_um=pf4.voxel_um, atlas=atlas_pair,
                width=256, core=DEFAULT_CORE_SIZE, apply_pitch_phase=pf4.apply_pitch_phase,
                crest_lock=pf4.crest_lock, crest_lock_max_shift=pf4.crest_lock_max_shift,
                soft_crack_support=pf4.soft_crack_support, gate_meanshift=pf4.gate_meanshift,
            )
            aux = crop_chart_pass(aux_raw, margin=16)
            if len(aux.heights) == 0:
                aux = None

        fold_pass = None
        if pf4.adaptive_dual_frame and fold_ratio >= pf4.dual_frame_ratio:
            cand_fold = extract_sheet_pass(
                ct_raw_t, surf_field, R_fold, inward_xyz=inward_xyz, pitch_um=pf4.voxel_um, atlas=atlas_pair,
                width=DEFAULT_CHART_WIDTH, core=DEFAULT_CORE_SIZE, apply_pitch_phase=pf4.apply_pitch_phase,
                exclude_axis_xyz=R[2], exclude_abs_cos=0.55,
                crest_lock=pf4.crest_lock, crest_lock_max_shift=pf4.crest_lock_max_shift,
                soft_crack_support=pf4.soft_crack_support, gate_meanshift=pf4.gate_meanshift,
            )
            if len(cand_fold.heights) > 0:
                fold_pass = cand_fold

        if len(primary.heights) == 0 and aux is None and fold_pass is None:
            z = torch.zeros(ct_raw_u8.shape, device=pf4.device, dtype=torch.float32)
            valid_c = torch.zeros(ct_raw_u8.shape, device=pf4.device, dtype=torch.float32)
            valid_c[32:224, 32:224, 32:224] = (ct_raw_t[32:224, 32:224, 32:224] > 0).float()
            return z.cpu().numpy(), valid_c.cpu().numpy()

        prim_21 = pf4._prepare_21_stacks(primary) if len(primary.heights) > 0 else None
        aux_21 = pf4._prepare_21_stacks(aux) if (aux is not None and len(aux.heights) > 0) else None
        fold_21 = pf4._prepare_21_stacks(fold_pass) if (fold_pass is not None and len(fold_pass.heights) > 0) else None

        p_sc = pf4._score_oriented_stacks(prim_21[0], prim_21[1], primary.sign, run_af=pf4.use_autofocus) if prim_21 else None
        a_sc = pf4._score_oriented_stacks(aux_21[0], aux_21[1], aux.sign, run_af=pf4.use_autofocus) if (aux is not None and aux_21) else None
        f_sc = pf4._score_oriented_stacks(fold_21[0], fold_21[1], fold_pass.sign, run_af=pf4.use_autofocus) if (fold_pass is not None and fold_21) else None

        do_shift = pf4.snap_heights_with_af or (abs(pf4.fixed_height_shift) >= 1e-6)
        mode = pf4.photometry_mode
        if p_sc is not None and len(primary.heights) > 0:
            hp = pf4._snap_heights(primary, p_sc["dz_fwd"]) if do_shift else primary.heights
            ink_p = pf4._fuse_sheet_photometry(primary, p_sc, heights_use=hp, mode=mode, tone_curve_tau=pf4.tone_curve_tau)
        else:
            hp = primary.heights
            ink_p = primary.heights
        aux_arg = None
        if aux is not None and a_sc is not None and len(aux.heights) > 0:
            ha = pf4._snap_heights(aux, a_sc["dz_fwd"]) if do_shift else aux.heights
            ink_a = pf4._fuse_sheet_photometry(aux, a_sc, heights_use=ha, mode=mode, tone_curve_tau=pf4.tone_curve_tau)
            aux_arg = (aux.R, ha, aux.ok, aux.cos_w, ink_a)
        fold_arg = None
        if fold_pass is not None and f_sc is not None and len(fold_pass.heights) > 0:
            hf = pf4._snap_heights(fold_pass, f_sc["dz_fwd"]) if do_shift else fold_pass.heights
            ink_f = pf4._fuse_sheet_photometry(fold_pass, f_sc, heights_use=hf, mode=mode, tone_curve_tau=pf4.tone_curve_tau)
            fold_arg = (fold_pass.R, hf, fold_pass.ok, fold_pass.cos_w, ink_f)
        core_192 = project_charts_to_core_192(
            primary.R, hp, primary.ok, primary.cos_w, ink_p,
            aux_tuple=aux_arg, fold_tuple=fold_arg,
            flat_vx=pf4.flat_vx, zero_vx=pf4.zero_vx, aux_amp=pf4.aux_amp, aux_radius=pf4.aux_radius,
            adaptive_aux_amp=pf4.adaptive_aux_amp,
        )
        cp = pf4._embed_core_192(core_192, ct_raw_t)
        return cp.prob_dhw.detach().cpu().numpy().astype(np.float32), cp.valid_dhw.detach().cpu().numpy().astype(np.float32)


def _build_predictor_callable(
    model_tag: str,
    pfs_root: Path,
    voxel_um: float,
    device: str = "cuda",
    pf4_cfg: dict[str, Any] | None = None,
):
    """Instantiate a clean `(crop_u8, outward_zyx) -> (prob_np, valid_np)` callable + closer."""
    ext_root = pfs_root / "ext_baselines"
    w_dir = pfs_root / "weights"
    r16_w = ext_root / "rectoink16" / "weights"

    if model_tag == "rectoink16":
        ext_mod = importlib.import_module("eval_external_wave2_lpai")
        pred = ext_mod.RectoInk16CropPredictor(ext_root, voxel_um=voxel_um, device=device)

        def _fn(crop_u8, outward_zyx):
            pr, va = pred.predict_crop(crop_u8, outward_zyx=outward_zyx)
            return pr.detach().cpu().numpy().astype(np.float32), va.detach().cpu().numpy().astype(np.float32)

        return pred.name, _fn, pred.close

    if model_tag == "gbm-v2p8":
        ext_mod = importlib.import_module("eval_external_wave2_lpai")
        pred = ext_mod.GBMv28CropPredictor(ext_root, w_dir, device=device)

        def _fn(crop_u8, outward_zyx):
            pr, va = pred.predict_crop(crop_u8, outward_zyx=outward_zyx)
            return pr.detach().cpu().numpy().astype(np.float32), va.detach().cpu().numpy().astype(np.float32)

        return pred.name, _fn, pred.close

    if model_tag in (
        "ours_pf4",
        "ours_pf4_lean8",
        "ours_pf4_lean5",
        "ours_pf4_lean4",
        "ours_pf4_koine5",
        "ours_pf4_v9_reweight",
        "ours_pf4_v9_fast5",
        "ours_pf4_v9_both5",
        "ours_pf4_v85_bal",
        "ours_pf4_v85_heavyd1",
    ):
        from vesuvius3d.geometry.atlas_minih import AtlasMiniHModel
        from vesuvius3d.geometry.surface_m7 import SurfaceM7Inference
        from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor
        from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone

        cfg = dict(pf4_cfg or {})
        eff_recipe = str(cfg.get("recipe") or (model_tag[len("ours_pf4_") :] if model_tag.startswith("ours_pf4_") else "lean8"))
        dev = torch.device(device)
        m7_path = Path(cfg["m7_ckpt"]) if cfg.get("m7_ckpt") else (w_dir / "surface_m7_nnunet_fold0_best.pth")
        if "native.safetensors" in m7_path.name.lower():
            raise ValueError("Forbidden url:null M7 weight (native.safetensors); use official surface_m7_nnunet_fold0_best.pth")
        if not m7_path.is_file():
            raise FileNotFoundError(f"Official Apache-2.0 M7 checkpoint missing at {m7_path}.")
        m7 = SurfaceM7Inference.from_checkpoint(
            m7_path,
            device=dev,
            slab=cfg.get("m7_slab", 32),
            slab_encoder=True,
            tta=True,
            tta_views=int(cfg.get("m7_tta_views", 2)),
        )
        p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
        p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
        assert p_dec is not None and p_bb is not None
        atlas_model = AtlasMiniHModel.from_pretrained(weights_path=p_dec, backbone_path=p_bb, device=dev)

        focus_p = Path(cfg.get("focus_ckpt") or (pfs_root / "runs" / "koine_af_s1_v2_full" / "latest.pt"))
        fck = torch.load(focus_p, map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck["focus_state_dict"]
        focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        focus.load_state_dict(sd_f, strict=True)
        focus.to(dev).eval()

        ka_p = Path(cfg["s2p_ka_ckpt"]) if cfg.get("s2p_ka_ckpt") else (pfs_root / "runs" / "koine_af_s2p_kalamos_a" / "best.pt")
        if not ka_p.is_file():
            ka_p = pfs_root / "weights_s2p_v32" / "koine_af_s2p_kalamos_a_508ema.pth"
        m6_p = Path(cfg["m6_ckpt"]) if cfg.get("m6_ckpt") else (w_dir / "rectina_m6_ckpt_020000.pth")
        m4_p = Path(cfg["m4_ckpt"]) if cfg.get("m4_ckpt") else (w_dir / "rectina_m4.safetensors")
        dec_p = Path(cfg["deconly_ckpt"]) if cfg.get("deconly_ckpt") else (r16_w / "scribble_pu_deconly_soup50.safetensors")
        na_p = Path(cfg["nestor_a_ckpt"]) if cfg.get("nestor_a_ckpt") else (r16_w / "nestor_a.safetensors")
        nd_p = Path(cfg["nestor_d_ckpt"]) if cfg.get("nestor_d_ckpt") else (r16_w / "nestor_d.safetensors")
        nd1_p = Path(cfg["nestor_d1_ckpt"]) if cfg.get("nestor_d1_ckpt") else (r16_w / "nestor_d1.safetensors")
        if eff_recipe == "lean8":
            specs = [
                ("s2p_ka", "koine", ka_p, 0.18, True, 0.5),
                ("m6", "koine", m6_p, 0.13, True, 0.5),
                ("m4", "koine", m4_p, 0.13, True, 0.5),
                ("v4", "koine", w_dir / "reader-v4.pth", 0.08, True, 0.5),
                ("deconly", "koine", dec_p, 0.10, False, 0.5),
                ("nestor_a", "nestor", na_p, 0.06, False, 0.5),
                ("nestor_d", "nestor", nd_p, 0.16, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.16, False, 0.5),
            ]
        elif eff_recipe == "lean5":
            specs = [
                ("koine_ka", "koine", ka_p, 0.25, True, 0.5),
                ("koine_m6", "koine", m6_p, 0.25, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.17, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.17, False, 0.5),
            ]
        elif eff_recipe == "v9_reweight":
            specs = [
                ("koine_ka", "koine", ka_p, 0.18, True, 0.5),
                ("koine_m6", "koine", m6_p, 0.16, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.14, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.38, False, 0.5),
            ]
        elif eff_recipe == "v9_fast5":
            specs = [
                ("koine_ka", "koine", ka_p, 0.18, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.10, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.27, False, 0.5),
            ]
        elif eff_recipe == "v9_both5":
            specs = [
                ("koine_ka", "koine", ka_p, 0.15, True, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.27, False, 0.5),
            ]
        elif eff_recipe == "v85_bal":
            specs = [
                ("koine_ka", "koine", ka_p, 0.20, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.16, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.34, False, 0.5),
                ("nestor_a", "nestor", na_p, 0.14, False, 0.5),
            ]
        elif eff_recipe == "v85_heavyd1":
            specs = [
                ("koine_ka", "koine", ka_p, 0.16, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.14, False, 0.5),
                ("nestor_d1", "nestor", nd1_p, 0.44, False, 0.5),
                ("nestor_a", "nestor", na_p, 0.14, False, 0.5),
            ]
        elif eff_recipe == "lean4":
            specs = [
                ("koine_ka", "koine", ka_p, 0.28, True, 0.5),
                ("koine_m6", "koine", m6_p, 0.28, True, 0.5),
                ("nestor_d", "nestor", nd_p, 0.28, False, 0.5),
            ]
        else:
            specs = [
                ("s2p_ka", "koine", ka_p, 0.28, True, 0.5),
                ("m6", "koine", m6_p, 0.22, True, 0.5),
                ("m4", "koine", m4_p, 0.18, True, 0.5),
                ("v4", "koine", w_dir / "reader-v4.pth", 0.14, True, 0.5),
                ("deconly", "koine", dec_p, 0.18, False, 0.5),
            ]
        if cfg.get("swin3d_ckpt"):
            specs.append(("swin3d", "swin3d", Path(cfg["swin3d_ckpt"]), float(cfg.get("swin3d_weight", 0.14)), False, 0.5))
        if cfg.get("convnext_ckpt"):
            specs.append(("convnext_b", "convnext", Path(cfg["convnext_ckpt"]), float(cfg.get("convnext_weight", 0.14)), False, 0.04))
        if cfg.get("paranke_ckpt"):
            specs.append(("paranke_main", "resunet3d", Path(cfg["paranke_ckpt"]), float(cfg.get("paranke_weight", 0.30)), False, float(cfg.get("paranke_ls", 0.45))))
        if cfg.get("paranke_cpt_ckpt"):
            specs.append(("paranke_cpt", "resunet3d", Path(cfg["paranke_cpt_ckpt"]), float(cfg.get("paranke_cpt_weight", 0.25)), False, float(cfg.get("paranke_cpt_ls", 0.0))))

        nestor_doff = float(cfg.get("nestor_depth_offset", 0.0))
        nestor_a_doff = cfg.get("nestor_a_depth_offset", None)
        swin3d_doff = float(cfg.get("swin3d_depth_offset", 0.0))
        koine_doff = float(cfg.get("koine_depth_offset", 0.0))
        paranke_rot = cfg.get("paranke_rot_tta", None)
        entries: list[BackboneEntry] = []
        for bname, fam, bpath, wt, use_wit, default_ls in specs:
            mdl, meta = load_any_compliant_backbone(bpath, device=dev, strict=True)
            ls = 2.0 * float(meta["target_lo"]) if (fam == "convnext" and "target_lo" in meta) else float(default_ls)
            in_norm = str(meta.get("input_norm", "fast_mad"))
            if bname == "nestor_a" and nestor_a_doff is not None:
                d_off = float(nestor_a_doff)
            elif fam == "nestor":
                d_off = nestor_doff
            elif fam == "swin3d":
                d_off = swin3d_doff
            elif fam == "koine":
                d_off = koine_doff
            else:
                d_off = 0.0
            r_ovr = (int(paranke_rot) if (fam == "resunet3d" and paranke_rot is not None) else None)
            entries.append(
                BackboneEntry(
                    name=bname,
                    family=fam,  # type: ignore[arg-type]
                    model=mdl,
                    weight=wt,
                    label_smoothing=ls,
                    use_witness=use_wit,
                    input_norm=in_norm,  # type: ignore[arg-type]
                    depth_offset=d_off,
                    rot_tta_override=r_ovr,
                )
            )

        phot = str(cfg.get("photometry_mode", "p2_shares"))
        pf4 = PeelFirstAutoFocus3DPredictor(
            m7=m7,
            atlas_model=atlas_model,
            backbones=entries,
            focus=focus,
            name=f"ours_pf4_{eff_recipe}",
            voxel_um=voxel_um,
            use_aux_pass=bool(cfg.get("use_aux_pass", True)),
            use_autofocus=bool(cfg.get("use_autofocus", True)),
            snap_heights_with_af=bool(cfg.get("snap_heights_with_af", True)),
            max_af_dz=float(cfg.get("max_af_dz", 1.6)),
            af_dz_smooth_sigma=float(cfg.get("af_dz_smooth", 4.0)),
            af_write_scale=float(cfg.get("af_write_scale", 1.0)),
            fixed_height_shift=float(cfg.get("fixed_height_shift", 0.0)),
            read_depth_shift=float(cfg.get("read_depth_shift", 0.0)),
            apply_pitch_phase=bool(cfg.get("apply_pitch_phase", True)),
            soft_crack_support=bool(cfg.get("soft_crack_support", False)),
            bridge_crack_px=int(cfg.get("bridge_crack_px", 0)),
            gate_meanshift=bool(cfg.get("gate_meanshift", False)),
            adaptive_aux_amp=bool(cfg.get("adaptive_aux_amp", False)),
            dropout_aux_amp=cfg.get("dropout_aux_amp", None),
            m7_blur_sigma=float(cfg.get("m7_blur_sigma", 0.0)),
            chiral_agree_mode=str(cfg.get("chiral_agree_mode", "legacy")),  # type: ignore[arg-type]
            tone_curve_tau=float(cfg.get("tone_curve_tau", 0.0)),
            af_polarity_rescue=bool(cfg.get("af_polarity_rescue", False)),
            adaptive_dual_frame=bool(cfg.get("adaptive_dual_frame", False)),
            crest_lock=bool(cfg.get("crest_lock", False)),
            crest_lock_max_shift=float(cfg.get("crest_lock_max_shift", 2.5)),
            focal_scout_offsets=tuple(float(x) for x in (cfg.get("focal_scout_offsets") or ())),
            focal_scout_mode=str(cfg.get("focal_scout_mode", "primary")),  # type: ignore[arg-type]
            focal_scout_smooth_sigma=float(cfg.get("focal_scout_smooth_sigma", 7.0)),
            focal_scout_temp=float(cfg.get("focal_scout_temp", 0.25)),
            focal_scout_snap_heights=bool(cfg.get("focal_scout_snap_heights", False)),
            focal_scout_snap_scale=cfg.get("focal_scout_snap_scale", None),
            focal_scout_max_dz=float(cfg.get("focal_scout_max_dz", 3.0)),
            scout_blank_skip_thr=float(cfg.get("scout_blank_skip_thr", 0.0)),
            scout_prepass_skip_thr=float(cfg.get("scout_prepass_skip_thr", 0.0)),
            aux_fast=bool(cfg.get("aux_fast", False)),
            aux_dropout_only=bool(cfg.get("aux_dropout_only", False)),
            atlas_batch_size=cfg.get("atlas_batch_size", 4),
            chart_width=int(cfg.get("chart_width", 224)),
            rot180=bool(cfg.get("rot180", False)),
            rot_tta=cfg.get("rot_tta", None),
            fusion=str(cfg.get("fusion", "geom")),
            geom_prob_floor=float(cfg.get("geom_prob_floor", 1.0e-4)),
            recal_mode=str(cfg.get("recal_mode", "piecewise")),  # type: ignore[arg-type]
            photometry_mode=phot,  # type: ignore[arg-type]
            rival_margin=float(cfg.get("rival_margin", 0.65)),
            aux_amp=float(cfg.get("aux_amp", 0.85)),
            flat_vx=float(cfg.get("flat_vx", 0.50)),
            zero_vx=float(cfg.get("zero_vx", 2.10)),
            device=dev,
        )

        ssr_mode = str(cfg.get("ssr_mode", "none"))
        restorer = None
        if ssr_mode != "none":
            from vesuvius3d.core.restorer import load_restorer

            ssr_p = Path(cfg["ssr_ckpt"]) if cfg.get("ssr_ckpt") else (w_dir / "v2e_lite16_hybrid.pt")
            if not ssr_p.is_file():
                raise FileNotFoundError(f"MIT SSR restorer checkpoint missing: {ssr_p}")
            restorer, _ = load_restorer(ssr_p, device=dev)

        def _fn(crop_u8, outward_zyx):
            if restorer is None or ssr_mode == "none":
                out = pf4.predict_crop(CropInput(ct_u8=crop_u8, voxel_um=voxel_um, outward_zyx=outward_zyx))
                return out.prob_dhw.detach().cpu().numpy().astype(np.float32), out.valid_dhw.detach().cpu().numpy().astype(np.float32)
            if ssr_mode == "geom_only":
                ct_ssr = _restore_ct_u8_preserve_air(crop_u8, restorer, dev, blend_alpha=1.0)
                return _predict_pf4_with_geom_ct(pf4, crop_u8, ct_ssr, outward_zyx)
            alpha = 0.5 if ssr_mode == "blend50" else 1.0
            ct_in = _restore_ct_u8_preserve_air(crop_u8, restorer, dev, blend_alpha=alpha)
            out = pf4.predict_crop(CropInput(ct_u8=ct_in, voxel_um=voxel_um, outward_zyx=outward_zyx))
            return out.prob_dhw.detach().cpu().numpy().astype(np.float32), out.valid_dhw.detach().cpu().numpy().astype(np.float32)

        refs = [pf4, atlas_model, m7, focus, entries, restorer]

        def _close():
            refs.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return model_tag, _fn, _close

    if model_tag == "ours_v32_s2p6":
        from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference
        from vesuvius3d.readers.koine_autofocus import SharedAutoFocusEnsembleAdapter
        from vesuvius3d.readers.koine_planar import _expand_all_modules_aliases

        dev = torch.device(device)
        focus_p = pfs_root / "runs" / "koine_af_s1_v2_full" / "latest.pt"
        fck = torch.load(focus_p, map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
        focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        focus.load_state_dict(sd_f, strict=True)
        focus.to(dev).eval()

        def _load_bb(p: Path):
            if p.suffix == ".pt":
                raw = torch.load(p, map_location="cpu", weights_only=False)
                sd = raw.get("ema_state_dict") or raw.get("state_dict") or raw
                bb_sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
                m = Local3DStem2DUNet(input_depth=17, stem_channels=16)
                m.load_state_dict(_expand_all_modules_aliases(bb_sd), strict=True)
                return m.to(dev).eval()
            m, _ = load_koine_planar(p, device=dev, strict=True)
            return m

        ka_p = pfs_root / "weights_s2p_v32" / "koine_af_s2p_kalamos_a_508ema.pth"
        kb_p = pfs_root / "weights_s2p_v32" / "koine_af_s2p_kalamos_b_508ema.pth"
        if not ka_p.is_file():
            ka_p = pfs_root / "runs" / "koine_af_s2p_kalamos_a" / "best.pt"
        if not kb_p.is_file():
            kb_p = pfs_root / "runs" / "koine_af_s2p_kalamos_b" / "best.pt"
        backbones = [
            (_load_bb(ka_p if ka_p.is_file() else w_dir / "kalamos_s_a.safetensors"), 0.22, 0.5),
            (_load_bb(kb_p if kb_p.is_file() else w_dir / "kalamos_s_b.safetensors"), 0.18, 0.5),
            (_load_bb(w_dir / "rectina_m6_ckpt_020000.pth"), 0.18, 0.5),
            (_load_bb(w_dir / "rectina_m4.safetensors"), 0.18, 0.5),
            (_load_bb(w_dir / "reader-v4.pth"), 0.12, 0.5),
            (_load_bb(w_dir / "scribble_pu_bhand.safetensors"), 0.12, 0.5),
        ]
        adapter = SharedAutoFocusEnsembleAdapter(
            focus=focus, backbones=backbones, read_depth_shift=1.0, max_read_dz=2.5,
            fusion="geom", use_central_witness=True,
        )
        atlas = AtlasMiniHInference.from_pretrained(
            weights_path=w_dir / "atlas-mini-h-3DINKOK.safetensors",
            backbone_path=w_dir / "g256_compass_qknorm_checkpoint_step_781000.pt",
            device=dev, tile_size=128, tile_stride=128, batch_size=9, add_center_tile=True,
        )
        fp = FactorizedLift3DPredictor(
            readers=[adapter], name="ours_v32_s2p6", reader_weights=[1.0],
            gate_mode="sheet_atlas_snap", atlas_minih=atlas, auto_polarity_mode="smart",
            rival_ownership_beta=1.5, rival_ownership_margin=1.0, rev_veto_gamma=0.75,
            flat_vx=0.0, zero_vx=2.6, read_depth_shift=0.0, rot180=True,
            ensemble_fusion="geom", sheet_batch_size=16, device=dev,
        )

        def _fn(crop_u8, outward_zyx):
            out = fp.predict_crop(CropInput(ct_u8=crop_u8, voxel_um=voxel_um, outward_zyx=outward_zyx))
            return out.prob_dhw.detach().cpu().numpy().astype(np.float32), out.valid_dhw.detach().cpu().numpy().astype(np.float32)

        refs_v32 = [fp, atlas, adapter, focus]

        def _close():
            refs_v32.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return "ours_v32_s2p6", _fn, _close

    preds = build_offline_predictors(w_dir, [model_tag], device=device, voxel_um=voxel_um, pfs_root=pfs_root)
    pred = preds[0]
    out_key = pred.output_names[0]

    def _fn(crop_u8, outward_zyx):
        res = pred.predict_crop(crop_u8, outward_zyx=outward_zyx)
        pr, va = res[out_key] if isinstance(res, dict) else res
        return pr.detach().cpu().numpy().astype(np.float32), va.detach().cpu().numpy().astype(np.float32)

    return out_key, _fn, getattr(pred, "close", lambda: None)


def add_pf4_cli_args(ap: argparse.ArgumentParser, *, default_photometry: str = "p2_shares") -> None:
    """Shared CLI flags (both `--pf4-*` and clean short aliases) for Peel-First evaluation."""
    ap.add_argument("--pf4-recipe", "--recipe", dest="pf4_recipe", default=None, choices=["lean8", "lean5", "lean4", "koine5", "v9_reweight", "v9_fast5", "v9_both5", "v85_bal", "v85_heavyd1"])
    ap.add_argument(
        "--pf4-photometry-mode", "--photometry-mode",
        dest="pf4_photometry_mode",
        default=default_photometry,
        choices=[
            "chiral_pure", "chiral_pure_r50", "chiral_pure_r40", "chiral_pure_log60",
            "chiral_agreed_p70", "chiral_agreed_p80", "chiral_agreed_p90", "chiral_agreed_p100",
            "chiral_dual_b16_a80", "chiral_dual_b20_a80", "chiral_dual_b20_a100",
            "chiral_dual_b24_a80", "chiral_dual_b24_a100",
            "chiral_agreed_p100_r45", "chiral_agreed_p100_r50", "chiral_agreed_p100_r55",
            "chiral_agreed_p100_r60", "chiral_agreed_p100_t04",
            "chiral_linear", "chiral_p12", "chiral_resp",
            "p2_shares", "p2_shares_r40", "p2_shares_r50", "p2_shares_log60",
            "p15_shares", "p1_shares",
        ],
    )
    ap.add_argument("--pf4-fusion", "--fusion", dest="pf4_fusion", default="geom", choices=["geom", "hybrid", "logit", "arith"])
    ap.add_argument(
        "--pf4-recal-mode", "--recal-mode",
        dest="pf4_recal_mode",
        default="piecewise",
        choices=["piecewise", "softplus32", "softplus32_zero", "softplus20_f23", "raw_chiral_pw"],
    )
    ap.add_argument(
        "--pf4-chiral-agree-mode", "--chiral-agree-mode",
        dest="pf4_chiral_agree_mode",
        default="legacy",
        choices=["legacy", "strong3", "pure_kn", "soft_3fam", "quorum_2of3_knr", "strict_knr"],
    )
    ap.add_argument("--pf4-tone-curve-tau", "--tone-curve-tau", dest="pf4_tone_curve_tau", type=float, default=0.0)
    ap.add_argument("--pf4-u8-gamma", "--u8-gamma", dest="u8_gamma", type=float, default=1.0)
    ap.add_argument("--pf4-u8-tone-tau", "--u8-tone-tau", dest="u8_tone_tau", type=float, default=0.0)
    ap.add_argument("--pf4-max-af-dz", "--max-af-dz", dest="pf4_max_af_dz", type=float, default=1.6)
    ap.add_argument("--pf4-af-dz-smooth", "--af-dz-smooth", dest="pf4_af_dz_smooth", type=float, default=4.0)
    ap.add_argument("--pf4-af-write-scale", "--af-write-scale", dest="pf4_af_write_scale", type=float, default=1.0)
    ap.add_argument("--pf4-fixed-height-shift", "--fixed-height-shift", dest="pf4_fixed_height_shift", type=float, default=0.0)
    ap.add_argument("--pf4-read-depth-shift", "--pf-read-depth-shift", dest="pf4_read_depth_shift", type=float, default=0.0)
    ap.add_argument("--pf4-no-pitch-phase", "--no-pitch-phase", dest="pf4_no_pitch_phase", action="store_true")
    ap.add_argument("--pf4-soft-crack-support", "--soft-crack-support", dest="pf4_soft_crack_support", action="store_true")
    ap.add_argument("--pf4-bridge-crack-px", "--bridge-crack-px", dest="pf4_bridge_crack_px", type=int, default=0)
    ap.add_argument("--pf4-gate-meanshift", "--gate-meanshift", dest="pf4_gate_meanshift", action="store_true")
    ap.add_argument("--pf4-adaptive-aux-amp", "--adaptive-aux-amp", dest="pf4_adaptive_aux_amp", action="store_true")
    ap.add_argument("--pf4-dropout-aux-amp", "--dropout-aux-amp", dest="pf4_dropout_aux_amp", type=float, default=None)
    ap.add_argument("--pf4-scout-blank-skip-thr", "--scout-blank-skip-thr", dest="pf4_scout_blank_skip_thr", type=float, default=0.0)
    ap.add_argument("--pf4-scout-prepass-skip-thr", "--scout-prepass-skip-thr", dest="pf4_scout_prepass_skip_thr", type=float, default=0.0)
    ap.add_argument("--pf4-aux-fast", "--aux-fast", dest="pf4_aux_fast", action="store_true")
    ap.add_argument("--pf4-no-aux-fast", "--no-aux-fast", dest="pf4_aux_fast", action="store_false")
    ap.add_argument("--pf4-atlas-batch-size", "--atlas-batch-size", dest="pf4_atlas_batch_size", default="4")
    ap.add_argument("--pf4-nestor-depth-offset", "--nestor-depth-offset", dest="pf4_nestor_depth_offset", type=float, default=0.0)
    ap.add_argument("--pf4-nestor-a-depth-offset", "--nestor-a-depth-offset", dest="pf4_nestor_a_depth_offset", type=float, default=None)
    ap.add_argument("--pf4-swin3d-depth-offset", "--swin3d-depth-offset", dest="pf4_swin3d_depth_offset", type=float, default=0.0)
    ap.add_argument("--pf4-koine-depth-offset", "--koine-depth-offset", dest="pf4_koine_depth_offset", type=float, default=0.0)
    ap.add_argument("--pf4-geom-prob-floor", "--geom-prob-floor", dest="pf4_geom_prob_floor", type=float, default=1.0e-4)
    ap.add_argument("--pf4-paranke-rot-tta", "--paranke-rot-tta", dest="pf4_paranke_rot_tta", type=int, default=None, choices=[1, 2, 4])
    ap.add_argument("--pf4-paranke-ckpt", "--paranke-ckpt", dest="pf4_paranke_ckpt", default=None)
    ap.add_argument("--pf4-paranke-weight", "--paranke-weight", dest="pf4_paranke_weight", type=float, default=0.30)
    ap.add_argument("--pf4-paranke-ls", "--paranke-ls", dest="pf4_paranke_ls", type=float, default=0.45)
    ap.add_argument("--pf4-paranke-cpt-ckpt", "--paranke-cpt-ckpt", dest="pf4_paranke_cpt_ckpt", default=None)
    ap.add_argument("--pf4-paranke-cpt-weight", "--paranke-cpt-weight", dest="pf4_paranke_cpt_weight", type=float, default=0.25)
    ap.add_argument("--pf4-paranke-cpt-ls", "--paranke-cpt-ls", dest="pf4_paranke_cpt_ls", type=float, default=0.0)
    ap.add_argument("--pf4-aux-dropout-only", "--aux-dropout-only", dest="pf4_aux_dropout_only", action="store_true")
    ap.add_argument("--pf4-chart-width", "--chart-width", dest="pf4_chart_width", type=int, default=224, choices=[192, 224, 256])
    ap.add_argument("--pf4-m7-slab", "--m7-slab", dest="pf4_m7_slab", default="32")
    ap.add_argument("--pf4-m7-blur-sigma", "--m7-blur-sigma", dest="pf4_m7_blur_sigma", type=float, default=0.0)
    ap.add_argument("--pf4-m7-tta-views", "--m7-tta-views", dest="pf4_m7_tta_views", type=int, default=2, choices=[2, 4])
    ap.add_argument("--pf4-rival-margin", "--rival-margin", dest="pf4_rival_margin", type=float, default=0.65)
    ap.add_argument("--pf4-aux-amp", "--aux-amp", dest="pf4_aux_amp", type=float, default=0.85)
    ap.add_argument("--pf4-flat-vx", "--flat-vx", dest="pf4_flat_vx", type=float, default=0.50)
    ap.add_argument("--pf4-zero-vx", "--zero-vx", dest="pf4_zero_vx", type=float, default=2.10)
    ap.add_argument("--pf4-adaptive-dual-frame", "--adaptive-dual-frame", dest="pf4_adaptive_dual_frame", action="store_true")
    ap.add_argument("--pf4-af-polarity-rescue", "--af-polarity-rescue", dest="pf4_af_polarity_rescue", action="store_true")
    ap.add_argument("--pf4-crest-lock", "--crest-lock", dest="pf4_crest_lock", action="store_true")
    ap.add_argument("--pf4-crest-lock-max-shift", "--crest-lock-max-shift", dest="pf4_crest_lock_max_shift", type=float, default=2.5)
    ap.add_argument("--pf4-focal-scout-offsets", "--focal-scout-offsets", dest="pf4_focal_scout_offsets", default="")
    ap.add_argument(
        "--pf4-focal-scout-mode", "--focal-scout-mode",
        dest="pf4_focal_scout_mode",
        default="primary",
        choices=["primary", "primary_chiral", "dual_kn", "dual_kn_chiral"],
    )
    ap.add_argument("--pf4-focal-scout-smooth-sigma", "--focal-scout-smooth-sigma", dest="pf4_focal_scout_smooth_sigma", type=float, default=7.0)
    ap.add_argument("--pf4-focal-scout-temp", "--focal-scout-temp", dest="pf4_focal_scout_temp", type=float, default=0.25)
    ap.add_argument("--pf4-focal-scout-snap-heights", "--focal-scout-snap-heights", dest="pf4_focal_scout_snap_heights", action="store_true")
    ap.add_argument("--pf4-focal-scout-snap-scale", "--focal-scout-snap-scale", dest="pf4_focal_scout_snap_scale", type=float, default=None)
    ap.add_argument("--pf4-focal-scout-max-dz", "--focal-scout-max-dz", dest="pf4_focal_scout_max_dz", type=float, default=3.0)
    ap.add_argument("--pf4-no-af", dest="pf4_no_af", action="store_true")
    ap.add_argument("--pf4-no-af-snap", dest="pf4_no_af_snap", action="store_true")
    ap.add_argument("--pf4-rot180", "--rot180", dest="pf4_rot180", action="store_true")
    ap.add_argument("--pf4-rot-tta", "--rot-tta", dest="pf4_rot_tta", type=int, default=None, choices=[1, 2, 4])
    ap.add_argument("--pf4-no-aux", "--no-aux", dest="pf4_no_aux", action="store_true")
    ap.add_argument("--pf4-focus-ckpt", "--focus-ckpt", dest="pf4_focus_ckpt", default=None)
    ap.add_argument("--pf4-m7-ckpt", "--m7-ckpt", dest="pf4_m7_ckpt", default=None)
    ap.add_argument("--pf4-s2p-ka-ckpt", "--s2p-ka-ckpt", dest="pf4_s2p_ka_ckpt", default=None)
    ap.add_argument("--pf4-m6-ckpt", "--m6-ckpt", dest="pf4_m6_ckpt", default=None)
    ap.add_argument("--pf4-m4-ckpt", "--m4-ckpt", dest="pf4_m4_ckpt", default=None)
    ap.add_argument("--pf4-deconly-ckpt", "--deconly-ckpt", dest="pf4_deconly_ckpt", default=None)
    ap.add_argument("--pf4-nestor-a-ckpt", "--nestor-a-ckpt", dest="pf4_nestor_a_ckpt", default=None)
    ap.add_argument("--pf4-nestor-d-ckpt", "--nestor-d-ckpt", dest="pf4_nestor_d_ckpt", default=None)
    ap.add_argument("--pf4-nestor-d1-ckpt", "--nestor-d1-ckpt", dest="pf4_nestor_d1_ckpt", default=None)
    ap.add_argument("--pf4-swin3d-ckpt", "--swin3d-ckpt", dest="pf4_swin3d_ckpt", default=None)
    ap.add_argument("--pf4-swin3d-weight", "--swin3d-weight", dest="pf4_swin3d_weight", type=float, default=0.14)
    ap.add_argument("--pf4-convnext-ckpt", "--convnext-ckpt", dest="pf4_convnext_ckpt", default=None)
    ap.add_argument("--pf4-convnext-weight", "--convnext-weight", dest="pf4_convnext_weight", type=float, default=0.14)
    ap.add_argument("--pf4-ssr-ckpt", "--ssr-ckpt", dest="pf4_ssr_ckpt", default=None)
    ap.add_argument("--pf4-ssr-mode", "--ssr-mode", dest="pf4_ssr_mode", default="none", choices=["none", "full", "geom_only", "blend50"])
    ap.add_argument("--pf4-cache-tag", default="")


def _pf4_cfg_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "recipe": getattr(args, "pf4_recipe", None),
        "photometry_mode": args.pf4_photometry_mode,
        "fusion": getattr(args, "pf4_fusion", "geom"),
        "recal_mode": getattr(args, "pf4_recal_mode", "piecewise"),
        "chiral_agree_mode": getattr(args, "pf4_chiral_agree_mode", "legacy"),
        "tone_curve_tau": getattr(args, "pf4_tone_curve_tau", 0.0),
        "u8_gamma": float(getattr(args, "u8_gamma", 1.0)),
        "u8_tone_tau": float(getattr(args, "u8_tone_tau", 0.0)),
        "max_af_dz": args.pf4_max_af_dz,
        "af_dz_smooth": args.pf4_af_dz_smooth,
        "af_write_scale": getattr(args, "pf4_af_write_scale", 1.0),
        "fixed_height_shift": getattr(args, "pf4_fixed_height_shift", 0.0),
        "read_depth_shift": getattr(args, "pf4_read_depth_shift", 0.0),
        "apply_pitch_phase": not getattr(args, "pf4_no_pitch_phase", False),
        "soft_crack_support": getattr(args, "pf4_soft_crack_support", False),
        "bridge_crack_px": int(getattr(args, "pf4_bridge_crack_px", 0)),
        "gate_meanshift": getattr(args, "pf4_gate_meanshift", False),
        "adaptive_aux_amp": getattr(args, "pf4_adaptive_aux_amp", False),
        "dropout_aux_amp": getattr(args, "pf4_dropout_aux_amp", None),
        "scout_blank_skip_thr": float(getattr(args, "pf4_scout_blank_skip_thr", 0.0)),
        "scout_prepass_skip_thr": float(getattr(args, "pf4_scout_prepass_skip_thr", 0.0)),
        "aux_fast": bool(getattr(args, "pf4_aux_fast", False)),
        "atlas_batch_size": (
            "auto"
            if str(getattr(args, "pf4_atlas_batch_size", "4")).lower() == "auto"
            else int(getattr(args, "pf4_atlas_batch_size", "4"))
        ),
        "aux_dropout_only": bool(getattr(args, "pf4_aux_dropout_only", False)),
        "chart_width": int(getattr(args, "pf4_chart_width", 224)),
        "m7_slab": str(getattr(args, "pf4_m7_slab", "32")),
        "m7_blur_sigma": float(getattr(args, "pf4_m7_blur_sigma", 0.0)),
        "m7_tta_views": int(getattr(args, "pf4_m7_tta_views", 2)),
        "rival_margin": args.pf4_rival_margin,
        "aux_amp": args.pf4_aux_amp,
        "flat_vx": getattr(args, "pf4_flat_vx", 0.50),
        "zero_vx": args.pf4_zero_vx,
        "adaptive_dual_frame": args.pf4_adaptive_dual_frame,
        "af_polarity_rescue": args.pf4_af_polarity_rescue,
        "crest_lock": getattr(args, "pf4_crest_lock", False),
        "crest_lock_max_shift": getattr(args, "pf4_crest_lock_max_shift", 2.5),
        "focal_scout_offsets": tuple(
            float(s.strip()) for s in str(getattr(args, "pf4_focal_scout_offsets", "") or "").split(",") if s.strip()
        ),
        "focal_scout_mode": str(getattr(args, "pf4_focal_scout_mode", "primary")),
        "focal_scout_smooth_sigma": float(getattr(args, "pf4_focal_scout_smooth_sigma", 7.0)),
        "focal_scout_temp": float(getattr(args, "pf4_focal_scout_temp", 0.25)),
        "focal_scout_snap_heights": bool(getattr(args, "pf4_focal_scout_snap_heights", False)),
        "focal_scout_snap_scale": getattr(args, "pf4_focal_scout_snap_scale", None),
        "focal_scout_max_dz": float(getattr(args, "pf4_focal_scout_max_dz", 3.0)),
        "use_autofocus": not getattr(args, "pf4_no_af", False),
        "snap_heights_with_af": not getattr(args, "pf4_no_af_snap", False),
        "rot180": args.pf4_rot180,
        "rot_tta": getattr(args, "pf4_rot_tta", None),
        "use_aux_pass": not getattr(args, "pf4_no_aux", False),
        "focus_ckpt": getattr(args, "pf4_focus_ckpt", None),
        "m7_ckpt": args.pf4_m7_ckpt,
        "s2p_ka_ckpt": args.pf4_s2p_ka_ckpt,
        "m6_ckpt": getattr(args, "pf4_m6_ckpt", None),
        "m4_ckpt": getattr(args, "pf4_m4_ckpt", None),
        "deconly_ckpt": getattr(args, "pf4_deconly_ckpt", None),
        "nestor_a_ckpt": args.pf4_nestor_a_ckpt,
        "nestor_d_ckpt": args.pf4_nestor_d_ckpt,
        "nestor_d1_ckpt": args.pf4_nestor_d1_ckpt,
        "swin3d_ckpt": getattr(args, "pf4_swin3d_ckpt", None),
        "swin3d_weight": getattr(args, "pf4_swin3d_weight", 0.14),
        "convnext_ckpt": getattr(args, "pf4_convnext_ckpt", None),
        "convnext_weight": getattr(args, "pf4_convnext_weight", 0.14),
        "nestor_depth_offset": float(getattr(args, "pf4_nestor_depth_offset", 0.0)),
        "nestor_a_depth_offset": getattr(args, "pf4_nestor_a_depth_offset", None),
        "swin3d_depth_offset": float(getattr(args, "pf4_swin3d_depth_offset", 0.0)),
        "koine_depth_offset": float(getattr(args, "pf4_koine_depth_offset", 0.0)),
        "geom_prob_floor": float(getattr(args, "pf4_geom_prob_floor", 1.0e-4)),
        "paranke_rot_tta": getattr(args, "pf4_paranke_rot_tta", None),
        "paranke_ckpt": getattr(args, "pf4_paranke_ckpt", None),
        "paranke_weight": float(getattr(args, "pf4_paranke_weight", 0.30)),
        "paranke_ls": float(getattr(args, "pf4_paranke_ls", 0.45)),
        "paranke_cpt_ckpt": getattr(args, "pf4_paranke_cpt_ckpt", None),
        "paranke_cpt_weight": float(getattr(args, "pf4_paranke_cpt_weight", 0.25)),
        "paranke_cpt_ls": float(getattr(args, "pf4_paranke_cpt_ls", 0.0)),
        "ssr_ckpt": getattr(args, "pf4_ssr_ckpt", None),
        "ssr_mode": getattr(args, "pf4_ssr_mode", "none"),
    }


def _format_u8_export_suffix(u8_gamma: float = 1.0, u8_tone_tau: float = 0.0) -> str:
    """Return canonical disambiguation suffix (e.g. `u8g0p45`, `u8t0p15g0p55`) or `""` when `(1.0, 0.0)`."""
    g = float(u8_gamma)
    t = float(u8_tone_tau)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"--u8-gamma must be finite and > 0.0, got {u8_gamma}")
    if not np.isfinite(t) or t < 0.0:
        raise ValueError(f"--u8-tone-tau must be finite and >= 0.0, got {u8_tone_tau}")
    if abs(g - 1.0) <= 1e-6 and t <= 1e-6:
        return ""
    s = "u8"
    if t > 1e-6:
        s += f"t{t:.2f}".replace(".", "p")
    if abs(g - 1.0) > 1e-6:
        s += f"g{g:.2f}".replace(".", "p")
    return s


__all__ = [
    "MultiHeadRectoFieldAdapter",
    "MultiModeFactorizedAdapter",
    "NestorHybrid7Reader",
    "NestorResNet3D50Reader",
    "_build_predictor_callable",
    "_format_u8_export_suffix",
    "_load_koine_or_s2",
    "_pf4_cfg_from_args",
    "_predict_pf4_with_geom_ct",
    "_print_joint_table",
    "_restore_ct_u8_preserve_air",
    "_select_stratified_starts",
    "add_pf4_cli_args",
    "build_offline_predictors",
    "calibrate_ls05_np",
    "calibrate_softplus_np",
    "discover_weight",
    "eval_unlabeled_block_suite",
    "extract_blank_af_slabs",
    "save_suite_visuals",
]
