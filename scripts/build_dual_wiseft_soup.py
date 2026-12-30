#!/usr/bin/env python3
"""Exact 1-ch / 2-ch WiSE-FT Model Souper for All Compliant 3D Ink Backbones.

Supports linear weight interpolation `(1 - alpha) * parent + alpha * finetuned` across:
  - `paranke_resunet3d` (1-ch `raw_ct200` parent zero-expanded into `ch1`, `ch0=fast_mad` zero-init)
  - `nestor_resnet3d50_fpn` (1-ch `fast_mad` parent zero-expanded into `ch0`, `ch1=raw_ct200` zero-init)
  - `koine_6stage_unet` / `nestor_hybrid7_unet` (1-ch `fast_mad` -> `ch0`, `ch1=0`)
  - `swin3d_stem_2d_unet` (1-ch `fast_mad` -> `ch0`, `ch1=0`; or 1-ch `raw_ct200` <-> 1-ch `raw_ct200`)

All 1-ch -> 2-ch stem expansions delegate strictly to `load_any_compliant_backbone(..., in_ch=target_in_ch)`
so channel placement matches training & `PeelFirst` inference bit-for-bit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import torch

from vesuvius3d.readers.nestor_crossarch import PaddedLocal3DStem2DUNet, load_any_compliant_backbone


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sd(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    src = model.inner if isinstance(model, PaddedLocal3DStem2DUNet) else model
    return {
        k: v.detach().cpu().contiguous()
        for k, v in src.state_dict().items()
        if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
    }


def state_dict_cosine(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for k in sorted(sd_a.keys()):
        ta = sd_a[k]
        tb = sd_b[k]
        if not (ta.is_floating_point() and tb.is_floating_point()):
            continue
        fa = ta.float().reshape(-1)
        fb = tb.float().reshape(-1)
        dot += float(torch.dot(fa, fb).item())
        na += float(torch.dot(fa, fa).item())
        nb += float(torch.dot(fb, fb).item())
    denom = float(np.sqrt(max(na, 1e-30) * max(nb, 1e-30)))
    return float(np.clip(dot / denom, -1.0, 1.0))


def build_dual_wiseft_soup(
    *,
    parent_ckpt: Path,
    ft_ckpt: Path,
    alpha: float,
    out_path: Path,
    input_norm_override: str | None = None,
    min_warn_cosine: float = 0.40,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Compute `(1 - alpha) * parent + alpha * ft`, save atomic `.safetensors`, and verify reload."""
    a = float(alpha)
    if not np.isfinite(a) or not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be finite in [0.0, 1.0], got {alpha!r}")

    ft_path = Path(ft_ckpt)
    parent_path = Path(parent_ckpt)
    ft_mdl, ft_meta = load_any_compliant_backbone(ft_path, device="cpu", strict=True)
    target_in_ch = int(ft_meta.get("in_ch", 1))
    ft_arch = str(ft_meta.get("arch", "unknown"))

    parent_mdl, parent_meta = load_any_compliant_backbone(
        parent_path, device="cpu", in_ch=target_in_ch, strict=True
    )
    parent_arch = str(parent_meta.get("arch", "unknown"))
    if parent_arch != ft_arch:
        raise ValueError(f"Architecture mismatch: parent={parent_arch!r} vs ft={ft_arch!r}")

    sd_ft = _canonical_sd(ft_mdl)
    sd_parent = _canonical_sd(parent_mdl)
    if set(sd_ft.keys()) != set(sd_parent.keys()):
        missing = sorted(set(sd_ft.keys()) - set(sd_parent.keys()))[:5]
        extra = sorted(set(sd_parent.keys()) - set(sd_ft.keys()))[:5]
        raise ValueError(f"Key mismatch between parent and ft: missing={missing}, extra={extra}")

    for k in sd_ft:
        if tuple(sd_ft[k].shape) != tuple(sd_parent[k].shape):
            raise ValueError(f"Shape mismatch on {k!r}: parent={tuple(sd_parent[k].shape)} vs ft={tuple(sd_ft[k].shape)}")

    cos_sim = state_dict_cosine(sd_parent, sd_ft)
    blended: dict[str, torch.Tensor] = {}
    for k in sorted(sd_ft.keys()):
        t_ft = sd_ft[k]
        t_p = sd_parent[k]
        if t_ft.is_floating_point():
            acc = t_p.float().mul(1.0 - a).add_(t_ft.float(), alpha=a)
            blended[k] = acc.to(dtype=t_ft.dtype).contiguous()
        else:
            blended[k] = t_ft.clone().contiguous()

    eff_norm = str(input_norm_override or ft_meta.get("input_norm") or ("dual_mad_raw200" if target_in_ch == 2 else "fast_mad"))
    eff_depth = str(ft_meta.get("input_depth", 16 if ft_arch.startswith("paranke_") else 17))
    parent_sha = sha256_file(parent_path)
    ft_sha = sha256_file(ft_path)

    from safetensors.torch import save_file

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
    st_meta = {
        "arch": ft_arch,
        "in_ch": str(target_in_ch),
        "input_norm": eff_norm,
        "input_depth": eff_depth,
        "wiseft_alpha": f"{a:.4f}",
        "parent_sha256": parent_sha,
        "ft_sha256": ft_sha,
    }
    save_file(blended, str(tmp), metadata=st_meta)
    os.replace(tmp, out_p)

    out_sha = sha256_file(out_p)
    reloaded_arch = ft_arch
    reloaded_in_ch = target_in_ch
    if verify_reload:
        _, rmeta = load_any_compliant_backbone(out_p, device="cpu", strict=True)
        reloaded_arch = str(rmeta.get("arch", "unknown"))
        reloaded_in_ch = int(rmeta.get("in_ch", -1))
        if reloaded_arch != ft_arch or reloaded_in_ch != target_in_ch:
            raise RuntimeError(
                f"Reload verification mismatch for {out_p}: got arch={reloaded_arch!r} in_ch={reloaded_in_ch}, "
                f"expected arch={ft_arch!r} in_ch={target_in_ch}"
            )

    return {
        "out_path": str(out_p),
        "sha256": out_sha,
        "size_bytes": int(out_p.stat().st_size),
        "arch": reloaded_arch,
        "in_ch": reloaded_in_ch,
        "input_norm": eff_norm,
        "alpha": a,
        "cosine_similarity": round(cos_sim, 5),
        "basin_warning": bool(cos_sim < float(min_warn_cosine)),
        "parent_ckpt": str(parent_path),
        "parent_sha256": parent_sha,
        "parent_zero_expanded": bool(parent_meta.get("zero_init_expanded", False)),
        "ft_ckpt": str(ft_path),
        "ft_sha256": ft_sha,
        "reload_verified": bool(verify_reload),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build exact 1-ch / 2-ch WiSE-FT safetensors soup.")
    ap.add_argument("--parent", required=True, type=Path, help="Parent (1-ch or 2-ch) checkpoint path")
    ap.add_argument("--ft", required=True, type=Path, help="Fine-tuned (1-ch or 2-ch) checkpoint path")
    ap.add_argument("--alpha", required=True, type=float, help="Weight on --ft in [0, 1] (parent gets 1 - alpha)")
    ap.add_argument("--out", required=True, type=Path, help="Output .safetensors path")
    ap.add_argument("--input-norm", default=None, help="Optional explicit input_norm metadata override")
    ap.add_argument("--meta-json", default=None, type=Path, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    rep = build_dual_wiseft_soup(
        parent_ckpt=args.parent,
        ft_ckpt=args.ft,
        alpha=args.alpha,
        out_path=args.out,
        input_norm_override=args.input_norm,
    )
    if args.meta_json is not None:
        args.meta_json.parent.mkdir(parents=True, exist_ok=True)
        args.meta_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
