#!/usr/bin/env python3
"""Verified SHA-256 Weight Downloader for Vesuvius Challenge 2027 3D Ink Detection Inference.

Reads `config/weights_provenance.json` (and optional `--extra-manifest` for released fine-tuned
checkpoints such as `config/v7_trained_weights_provenance.json`), downloads required checkpoints
with streaming SHA-256 verification and atomic rename, and refuses any checkpoint matching a
forbidden SHA-256 or failing hash verification.

Examples:
  # Preview exact 9 files needed for v11.0 Peel-First inference (zero network I/O):
  python scripts/download_weights.py --group v11_required \
      --extra-manifest config/v7_trained_weights_provenance.json --dest weights/ --dry-run

  # Download & SHA-256 verify all 9 exact v11_champ files (3 upstream base + 6 trained/souped):
  python scripts/download_weights.py --group v11_required \
      --extra-manifest config/v7_trained_weights_provenance.json --dest weights/

  # Download & SHA-256 verify the frozen 8-file v10_champ baseline (2 upstream base + 6 trained/souped):
  python scripts/download_weights.py --group v10_required \
      --extra-manifest config/v7_trained_weights_provenance.json --dest weights/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Exact base upstream weights needed by the Peel-First v10_champ / v9_champ / v8_champ / v7.0 pipelines
# v10_required: 2 upstream base weights (+ 6 exact trained/souped keys in WEIGHT_GROUP_EXTRA_KEYS = 8 files total).
# v9_required: 2 upstream base weights (+ 7 exact trained/souped keys in WEIGHT_GROUP_EXTRA_KEYS = 9 files total).
# v8_required: 4 base weights (+ 5 exact trained/souped keys in WEIGHT_GROUP_EXTRA_KEYS = 9 files total,
# dropping unused nestor_d / swin3d_v3p1_long / nestor_d_v4_master to save ~813 MB).
WEIGHT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "v13_required": (
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
    ),
    "v12_required": (
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
    ),
    "v11_required": (
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m4",
    ),
    "v10_required": (
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
    ),
    "v9_required": (
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
    ),
    "v8_required": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m6",
    ),
    "v7_required": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "rectina_m6",
        "nestor_d",
    ),
    "v13_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "clean_aff18_open_v1_1",
        "kalamos_s_a",
        "rectina_m4",
        "nestor_d1",
    ),
    "v12_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "rectina_m4",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
    "v11_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "rectina_m4",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
    "v10_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
    "v9_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "nestor_a",
        "nestor_d",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
    "v8_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "rectina_m6",
        "nestor_d",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
    "v7_base_inits": (
        "surface_m7_nnunet_official",
        "dinovol_781k",
        "atlas_mini_h_3dinkok",
        "kalamos_s_a",
        "rectina_m6",
        "nestor_d",
        "nestor_d1",
        "swin3d_4scroll_384",
    ),
}

# Exact subset of `--extra-manifest` trained weights selected for curated lean groups
WEIGHT_GROUP_EXTRA_KEYS: Dict[str, Tuple[str, ...]] = {
    "v13_required": (
        "m7_v2b_w40",
        "autofocus3d_v2",
        "w51b_d1_2ch_s50",
        "w51b_d1_1ch_s50",
        "w36c_koine_1ch_mapped_s35",
        "w50a_pslim_fin",
    ),
    "v12_required": (
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "d1_2ch_r2_s50",
        "d1_1ch_w33h50_w38gbest50",
        "w36c_koine_1ch_mapped_s35",
        "swin_r2_s50",
    ),
    "v11_required": (
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "w25b_d1_2ch_v10data_wiseft50_v10",
        "w25b_d1_1ch_v10data_wiseft50_d1w50",
        "ka_v4_w35",
        "w25b_swin_v10data_wiseft50_v10",
    ),
    "v10_required": (
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "w18m_kd_dual_d1",
        "nestor_d1_w50",
        "ka_v4_w35",
        "w18i_raw200_swin",
    ),
    "v9_required": (
        "m7_vctomo_wiseft_w50",
        "autofocus3d_v2",
        "nestor_d1_w50",
        "ka_v4_w35",
        "nestor_d_v2_w65",
        "nestor_a_v2",
        "swin3d_v3p1_long",
    ),
    "v8_required": (
        "autofocus3d_v2",
        "ka_v4_master",
        "v7_nestor_d_w30",
        "nestor_d1_w50",
        "v7_swin3d_w35",
    ),
}

# Canonical key aliases across internal/public extra manifests
WEIGHT_KEY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "nestor_a_v2": ("nestor_a_af_vctomo_nokd",),
}

# Exact 9-file canonical Wave-52B v13_champ weight spec (3 upstream base + 6 trained/souped;
# verified 64-hex SHA-256 provenance audit; 0 GP reserved overlap, 0 Lockbox overlap).
V13_REQUIRED_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "dinovol_781k": {
        "filename": "g256_compass_qknorm_checkpoint_step_781000.pt",
        "sha256": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
    },
    "atlas_mini_h_3dinkok": {
        "filename": "atlas-mini-h-3DINKOK.safetensors",
        "sha256": "68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966",
    },
    "rectina_m4": {
        "filename": "rectina_m4.safetensors",
        "sha256": "4554e63c5d7e0573f734ba5e127051ff9655fa15090eede62b5872583fb8ea1c",
    },
    "m7_v2b_w40": {
        "filename": "m7_v2b_w40.safetensors",
        "sha256": "b942ab13737b7e95d903bbf743cd746fb38563e08ba4f0a75a98b4d16bd99c5a",
    },
    "autofocus3d_v2": {
        "filename": "autofocus3d_v2.pt",
        "sha256": "2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578",
    },
    "w51b_d1_2ch_s50": {
        "filename": "w51b_d1_2ch_s50.safetensors",
        "sha256": "5109d39609eaf484a4bae2882a1421c395368fb02a1404131b7830baeae2f659",
    },
    "w51b_d1_1ch_s50": {
        "filename": "w51b_d1_1ch_s50.safetensors",
        "sha256": "805c3d0e5f779fffe8a4074855a017e14ab31d8b7e910637c68e34b8829de1aa",
    },
    "w36c_koine_1ch_mapped_s35": {
        "filename": "w36c_koine_1ch_mapped_s35.safetensors",
        "sha256": "056e70d5cde56042c8cb0af237b1ddae785890a34a7b96f1fc54fc9bf454087e",
    },
    "w50a_pslim_fin": {
        "filename": "w50a_pslim_fin.safetensors",
        "sha256": "f5f688becc3979b65b84a788f6667767a7ca023f0687d957581c1bcea0fc9062",
    },
}

# Exact 9-file canonical Wave-39C v12_champ weight spec (3 upstream base + 6 trained/souped;
# verified 64-hex SHA-256 provenance audit; 0 GP reserved overlap, 0 Lockbox overlap).
V12_REQUIRED_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "dinovol_781k": {
        "filename": "g256_compass_qknorm_checkpoint_step_781000.pt",
        "sha256": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
    },
    "atlas_mini_h_3dinkok": {
        "filename": "atlas-mini-h-3DINKOK.safetensors",
        "sha256": "68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966",
    },
    "rectina_m4": {
        "filename": "rectina_m4.safetensors",
        "sha256": "4554e63c5d7e0573f734ba5e127051ff9655fa15090eede62b5872583fb8ea1c",
    },
    "m7_vctomo_wiseft_w50": {
        "filename": "m7_vctomo_wiseft_w50.safetensors",
        "sha256": "1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278",
    },
    "autofocus3d_v2": {
        "filename": "autofocus3d_v2.pt",
        "sha256": "2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578",
    },
    "d1_2ch_r2_s50": {
        "filename": "d1_2ch_r2_s50.safetensors",
        "sha256": "519e949e559166417b469618844ec0f6377cd2986eb239297565e83b3ef0f981",
    },
    "d1_1ch_w33h50_w38gbest50": {
        "filename": "d1_1ch_w33h50_w38gbest50.safetensors",
        "sha256": "222ab9278ac6d1717db7b103fc00b52dc1313f3ffa9b00dee448969b0e9358af",
    },
    "w36c_koine_1ch_mapped_s35": {
        "filename": "w36c_koine_1ch_mapped_s35.safetensors",
        "sha256": "056e70d5cde56042c8cb0af237b1ddae785890a34a7b96f1fc54fc9bf454087e",
    },
    "swin_r2_s50": {
        "filename": "swin_r2_s50.safetensors",
        "sha256": "604f0ec7aa2312cbafd3e650052a91b22623923a882213d812784b106c9bdf29",
    },
}

# Exact 9-file canonical Wave-30B v11_champ weight spec (3 upstream base + 6 trained/souped;
# verified 64-hex SHA-256 provenance audit; 0 GP reserved overlap).
V11_REQUIRED_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "dinovol_781k": {
        "filename": "g256_compass_qknorm_checkpoint_step_781000.pt",
        "sha256": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
    },
    "atlas_mini_h_3dinkok": {
        "filename": "atlas-mini-h-3DINKOK.safetensors",
        "sha256": "68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966",
    },
    "rectina_m4": {
        "filename": "rectina_m4.safetensors",
        "sha256": "4554e63c5d7e0573f734ba5e127051ff9655fa15090eede62b5872583fb8ea1c",
    },
    "m7_vctomo_wiseft_w50": {
        "filename": "m7_vctomo_wiseft_w50.safetensors",
        "sha256": "1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278",
    },
    "autofocus3d_v2": {
        "filename": "autofocus3d_v2.pt",
        "sha256": "2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578",
    },
    "w25b_d1_2ch_v10data_wiseft50_v10": {
        "filename": "w25b_d1_2ch_v10data_wiseft50_v10.safetensors",
        "sha256": "d401f18c9536d92186d95ee3ccea5901b327f9eebb61636623858fcf897c29aa",
    },
    "w25b_d1_1ch_v10data_wiseft50_d1w50": {
        "filename": "w25b_d1_1ch_v10data_wiseft50_d1w50.safetensors",
        "sha256": "bb761915ba2c86affd0fddcf7f2e472b1686fb902654f06108ebc35a8e87e00b",
    },
    "ka_v4_w35": {
        "filename": "ka_v4_w35.safetensors",
        "sha256": "ab5c63601f946a37fb7081033d8579280ba47ded5568d40fa37dae4d63fe7a07",
    },
    "w25b_swin_v10data_wiseft50_v10": {
        "filename": "w25b_swin_v10data_wiseft50_v10.safetensors",
        "sha256": "0c018432f02e929f0db6270ce756a33dcd9e3524dc0aee9bf7cdf131669d703f",
    },
}

# Exact 8-file canonical Wave-18 v10_champ weight spec (2 base + 6 trained/souped;
# verified 64-hex SHA-256 provenance audit; 0 GP reserved overlap).
V10_REQUIRED_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "dinovol_781k": {
        "filename": "g256_compass_qknorm_checkpoint_step_781000.pt",
        "sha256": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
    },
    "atlas_mini_h_3dinkok": {
        "filename": "atlas-mini-h-3DINKOK.safetensors",
        "sha256": "68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966",
    },
    "m7_vctomo_wiseft_w50": {
        "filename": "m7_vctomo_wiseft_w50.safetensors",
        "sha256": "1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278",
    },
    "autofocus3d_v2": {
        "filename": "autofocus3d_v2.pt",
        "sha256": "2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578",
    },
    "w18m_kd_dual_d1": {
        "filename": "w18m_kd_dual_d1.safetensors",
        "sha256": "c68ceefd0014350808c80d96d361f240711fba0c0362e0a8f7a03426e19ac621",
    },
    "nestor_d1_w50": {
        "filename": "nestor_d1_w50.safetensors",
        "sha256": "b2599eb379e4cdd9d414345a3576d69b65b550b6267a6314b4a2b2753a4b3890",
    },
    "ka_v4_w35": {
        "filename": "ka_v4_w35.safetensors",
        "sha256": "ab5c63601f946a37fb7081033d8579280ba47ded5568d40fa37dae4d63fe7a07",
    },
    "w18i_raw200_swin": {
        "filename": "w18i_raw200_swin.safetensors",
        "sha256": "cc0db74cd683da68862f4a4ffdd696eb7b452de0780f98b65435583e5f9e4cca",
    },
}

# Exact 9-file canonical Wave-17B v9_champ weight spec (synced with infer_volume.V9_CHAMP_WEIGHT_FILES
# and verified 64-hex SHA-256 provenance audit; 0 GP reserved overlap).
V9_REQUIRED_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "m7_vctomo_wiseft_w50": {
        "filename": "m7_vctomo_wiseft_w50.safetensors",
        "sha256": "1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278",
    },
    "dinovol_781k": {
        "filename": "g256_compass_qknorm_checkpoint_step_781000.pt",
        "sha256": "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b",
    },
    "atlas_mini_h_3dinkok": {
        "filename": "atlas-mini-h-3DINKOK.safetensors",
        "sha256": "68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966",
    },
    "autofocus3d_v2": {
        "filename": "autofocus3d_v2.pt",
        "sha256": "2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578",
    },
    "nestor_d1_w50": {
        "filename": "nestor_d1_w50.safetensors",
        "sha256": "b2599eb379e4cdd9d414345a3576d69b65b550b6267a6314b4a2b2753a4b3890",
    },
    "ka_v4_w35": {
        "filename": "ka_v4_w35.safetensors",
        "sha256": "ab5c63601f946a37fb7081033d8579280ba47ded5568d40fa37dae4d63fe7a07",
    },
    "nestor_d_v2_w65": {
        "filename": "nestor_d_v2_w65.safetensors",
        "sha256": "c3d8e838323ad8cb19a81a68e0bc9fbebc616ebc3506eecf56d67230b63188ea",
    },
    "nestor_a_v2": {
        "filename": "nestor_a_v2.safetensors",
        "sha256": "db92ab4a9a7f1ad0f044598d66e9c485470a03967e66a9007e1b8b8fec194ca4",
    },
    "swin3d_v3p1_long": {
        "filename": "swin3d_v3p1.safetensors",
        "sha256": "6623a441dc8e663eb4db1ee12441cc70be90a2e57ecbcb0aab47f212305b0bc3",
    },
}

# Zero-torch standalone forbidden blocklist (synced 1-to-1 with
# vesuvius3d.pipeline.roster_builder.FORBIDDEN_CKPT_SHA256S / FORBIDDEN_CKPT_MARKERS;
# exact set-equality enforced by tests/test_release_packaging.py).
FORBIDDEN_SHA256S: Dict[str, str] = {
    "44e453692ecd7be215fbc74db9e1064679ebe4441e7c27a16e4e575a63f91def": "banned url:null RectoInk native.safetensors",
    "61744bb29ff6ae1e8cdd16f6cb9cc19f86578fddcfd3c57ddc1738020ff3f181": (
        "superseded pre-purge w18m_kd_dual_d1 trained on unrecorded chen_*_hand Dreamskid zones (replaced by clean w18w_kd_dual_d1_clean)"
    ),
}

FORBIDDEN_NAME_MARKERS: Tuple[str, ...] = (
    "reader-v5",
    "reader_v5",
    "kalamos_l",
    "kalamos-l",
    "winding_surface_model_v1",
    "wsm_v1",
    "wsm-v1",
    "yupengtang/vesuvius-3d-ink",
    "ink96-im1",
    "native.safetensors",
    "paranke/vesuvius-surface-model-v2",
    "vesuvius-surface-model-v2",
    "vesuvius_surface_model_v2",
    "dinovol_v3_9.6um",
    "dinovol-v3-9.6um",
    "dinovol_v3",
    "dinovol-v3",
    "dinovol_9.6um",
    "dinovol-9.6um",
    "vesuvius-hard-negatives",
    "vesuvius_hard_negatives",
)


class WeightVerificationError(RuntimeError):
    """Raised when a weight manifest entry or downloaded file fails compliance or SHA-256 checks."""


def sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_provenance_entries(
    manifest_path: Path,
    extra_manifests: Sequence[Path] = (),
) -> Dict[str, Dict[str, Any]]:
    """Load and merge weight provenance manifests, failing closed on banned/reserved entries."""
    merged: Dict[str, Dict[str, Any]] = {}
    all_paths = [manifest_path, *extra_manifests]
    for mp in all_paths:
        data = json.loads(mp.read_text(encoding="utf-8"))
        if data.get("reserved_third_zero_overlap_verified") is not True:
            raise WeightVerificationError(
                f"Manifest {mp} does not assert reserved_third_zero_overlap_verified=true"
            )
        weights = data.get("weights")
        if not isinstance(weights, dict):
            raise WeightVerificationError(f"Manifest {mp} missing 'weights' mapping")
        for key, entry in weights.items():
            if not isinstance(entry, dict):
                raise WeightVerificationError(f"Manifest {mp} entry {key!r} is not a dict")
            if entry.get("grand_prize_reserved_overlap") is not False:
                raise WeightVerificationError(
                    f"Manifest {mp} entry {key!r} does not set grand_prize_reserved_overlap=false"
                )
            sha = str(entry.get("sha256") or "").strip().lower()
            if sha in FORBIDDEN_SHA256S:
                raise WeightVerificationError(
                    f"Manifest {mp} entry {key!r} matches forbidden SHA-256 ({FORBIDDEN_SHA256S[sha]})"
                )
            low_id = (
                f"{key} {entry.get('filename', '')} "
                f"{entry.get('upstream_repo', '')} {entry.get('upstream_url', '')}"
            ).lower()
            for mk in FORBIDDEN_NAME_MARKERS:
                if mk in low_id:
                    raise WeightVerificationError(
                        f"Manifest {mp} entry {key!r} matches forbidden marker {mk!r}"
                    )
            enriched = dict(entry)
            enriched["_manifest"] = str(mp)
            enriched["_is_extra"] = mp != manifest_path
            merged[key] = enriched
    return merged


def select_weight_entries(
    entries: Dict[str, Dict[str, Any]],
    *,
    group: str = "v13_required",
    download_all: bool = False,
    names: Optional[Sequence[str]] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Select ordered `(key, entry)` list according to `--all`, `--names`, or `--group`."""
    if download_all:
        return sorted(entries.items())
    if names:
        out: List[Tuple[str, Dict[str, Any]]] = []
        for n in names:
            if n not in entries:
                raise KeyError(f"Weight key {n!r} not found in manifest(s). Available: {sorted(entries)}")
            out.append((n, entries[n]))
        return out
    if group not in WEIGHT_GROUPS:
        raise ValueError(f"Unknown --group {group!r}; choose from {sorted(WEIGHT_GROUPS)} or pass --all")
    selected_keys = list(WEIGHT_GROUPS[group])
    has_extra = any(bool(e.get("_is_extra")) for e in entries.values())
    if has_extra:
        if group in WEIGHT_GROUP_EXTRA_KEYS:
            for k in WEIGHT_GROUP_EXTRA_KEYS[group]:
                resolved_k = k
                if resolved_k not in entries:
                    for alt in WEIGHT_KEY_ALIASES.get(k, ()):
                        if alt in entries:
                            resolved_k = alt
                            break
                if resolved_k in entries and resolved_k not in selected_keys:
                    selected_keys.append(resolved_k)
        else:
            for k, e in sorted(entries.items()):
                if e.get("_is_extra") and k not in selected_keys:
                    selected_keys.append(k)
    elif group in WEIGHT_GROUP_EXTRA_KEYS:
        n_base = len(selected_keys)
        n_extra = len(WEIGHT_GROUP_EXTRA_KEYS[group])
        print(
            f"[WARN] --group {group!r} selected only the {n_base} upstream base weight(s) because "
            f"--extra-manifest was omitted; pass `--extra-manifest config/v7_trained_weights_provenance.json` "
            f"to also fetch the {n_extra} trained/souped checkpoint(s) ({n_base + n_extra} total).",
            file=sys.stderr,
            flush=True,
        )
    missing = [k for k in selected_keys if k not in entries]
    if missing:
        raise KeyError(f"Group {group!r} references missing manifest keys: {missing}")
    return [(k, entries[k]) for k in selected_keys]


def _resolve_download_url(entry: Dict[str, Any]) -> str:
    url = str(entry.get("download_url") or entry.get("upstream_url") or "").strip()
    if not url or not url.startswith(("https://", "http://", "file://")):
        raise WeightVerificationError(
            f"Entry {entry.get('filename')!r} has no downloadable URL ({url!r}). "
            f"If it is a release checkpoint pending HF upload, pass a published --extra-manifest."
        )
    if "/tree/" in url and "huggingface.co" in url:
        raise WeightVerificationError(
            f"Entry {entry.get('filename')!r} points to a Hugging Face directory tree URL ({url!r}) "
            f"rather than a direct file /resolve/ URL; please provide the direct file URL."
        )
    return url


def _download_with_sha256(
    url: str,
    dest_path: Path,
    expected_sha256: str,
    *,
    timeout: float = 120.0,
    retries: int = 3,
    hf_token: Optional[str] = None,
) -> Tuple[int, str]:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.part.{os.getpid()}")
    headers = {"User-Agent": "vesuvius3d-download-weights/1.0"}
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            h = hashlib.sha256()
            n_bytes = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    h.update(chunk)
                    n_bytes += len(chunk)
            got_sha = h.hexdigest().lower()
            if got_sha in FORBIDDEN_SHA256S:
                tmp_path.unlink(missing_ok=True)
                raise WeightVerificationError(
                    f"Downloaded file for {dest_path.name} matched FORBIDDEN SHA-256: {got_sha}"
                )
            if got_sha != expected_sha256.lower():
                tmp_path.unlink(missing_ok=True)
                raise WeightVerificationError(
                    f"SHA-256 mismatch for {dest_path.name}: expected={expected_sha256}, got={got_sha}"
                )
            os.replace(tmp_path, dest_path)
            return n_bytes, got_sha
        except WeightVerificationError:
            raise
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            last_err = e
            if attempt < retries:
                time.sleep(min(10.0, 2.0 * attempt))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err


def download_weights(
    *,
    manifest_path: Path,
    dest_dir: Path,
    group: str = "v13_required",
    download_all: bool = False,
    names: Optional[Sequence[str]] = None,
    extra_manifests: Sequence[Path] = (),
    dry_run: bool = False,
    force: bool = False,
    verify_only: bool = False,
) -> Dict[str, Any]:
    entries = load_provenance_entries(manifest_path, extra_manifests=extra_manifests)
    selected = select_weight_entries(entries, group=group, download_all=download_all, names=names)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    results: List[Dict[str, Any]] = []
    for key, entry in selected:
        # When an upstream repo publishes a raw .pth whose lossless .safetensors mirror was staged locally,
        # prefer the exact upstream .pth filename + upstream_pth_sha256 so external users verify 100% cleanly!
        if entry.get("upstream_pth_sha256") and entry.get("upstream_pth_filename") and not entry.get("download_url"):
            fname = str(entry["upstream_pth_filename"]).strip()
            exp_sha = str(entry["upstream_pth_sha256"]).strip().lower()
        else:
            fname = str(entry["filename"]).strip()
            exp_sha = str(entry["sha256"]).strip().lower()
        if len(exp_sha) != 64:
            raise WeightVerificationError(f"Entry {key!r} has invalid 64-hex sha256: {exp_sha!r}")
        dest_path = dest_dir / fname

        existing_ok = False
        if dest_path.is_file() and not force:
            got = sha256_file(dest_path)
            if got in FORBIDDEN_SHA256S:
                raise WeightVerificationError(f"Local file {dest_path} matches FORBIDDEN SHA-256: {got}")
            if got == exp_sha:
                existing_ok = True
            elif verify_only:
                raise WeightVerificationError(
                    f"Existing local file {dest_path} failed SHA-256 check: expected={exp_sha}, got={got}"
                )

        if existing_ok:
            rec = {
                "key": key,
                "filename": fname,
                "path": str(dest_path),
                "sha256": exp_sha,
                "status": "verified_cached",
                "bytes": int(dest_path.stat().st_size),
            }
            print(f"  [OK cached]   {key:30s} -> {dest_path} (sha256={exp_sha[:12]}...)", flush=True)
            results.append(rec)
            continue

        if verify_only:
            raise FileNotFoundError(f"Missing required weight file for --verify-only: {dest_path}")

        url = str(entry.get("download_url") or entry.get("upstream_url") or "").strip()
        if dry_run:
            rec = {
                "key": key,
                "filename": fname,
                "path": str(dest_path),
                "sha256": exp_sha,
                "url": url,
                "license": entry.get("license", ""),
                "status": "would_download",
            }
            print(f"  [DRY-RUN]     {key:30s} -> {dest_path} <= {url}", flush=True)
            results.append(rec)
            continue

        dl_url = _resolve_download_url(entry)
        print(f"  [DOWNLOAD]    {key:30s} <= {dl_url}", flush=True)
        n_bytes, got_sha = _download_with_sha256(dl_url, dest_path, exp_sha, hf_token=hf_token)
        rec = {
            "key": key,
            "filename": fname,
            "path": str(dest_path),
            "sha256": got_sha,
            "url": dl_url,
            "status": "downloaded_verified",
            "bytes": n_bytes,
        }
        print(f"  [VERIFIED]    {key:30s} -> {dest_path} ({n_bytes/1e6:.1f} MB, sha256={got_sha[:12]}...)", flush=True)
        results.append(rec)

    return {
        "schema": "vesuvius3d.download_weights_report.v1",
        "manifest": str(manifest_path),
        "extra_manifests": [str(p) for p in extra_manifests],
        "dest_dir": str(dest_dir),
        "dry_run": dry_run,
        "count": len(results),
        "files": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verified SHA-256 weight downloader for Vesuvius 2027 3D Ink Detection.")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "config" / "weights_provenance.json")
    ap.add_argument("--extra-manifest", type=Path, action="append", default=[], help="Additional provenance JSON(s)")
    ap.add_argument("--dest", type=Path, default=Path("weights"))
    ap.add_argument("--group", choices=sorted(WEIGHT_GROUPS), default="v13_required")
    ap.add_argument("--all", dest="download_all", action="store_true", help="Download all entries in manifest(s)")
    ap.add_argument("--names", nargs="+", default=None, help="Explicit subset of manifest weight keys")
    ap.add_argument("--dry-run", action="store_true", help="Print verified download plan without network I/O")
    ap.add_argument("--verify-only", action="store_true", help="Fail if any selected weight is missing or hash mismatches")
    ap.add_argument("--force", action="store_true", help="Re-download even if local file matches SHA-256")
    args = ap.parse_args(argv)

    rep = download_weights(
        manifest_path=args.manifest,
        dest_dir=args.dest,
        group=args.group,
        download_all=args.download_all,
        names=args.names,
        extra_manifests=args.extra_manifest,
        dry_run=args.dry_run,
        force=args.force,
        verify_only=args.verify_only,
    )
    print(f"[download_weights] done: {rep['count']} weight(s) processed (dry_run={rep['dry_run']}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
