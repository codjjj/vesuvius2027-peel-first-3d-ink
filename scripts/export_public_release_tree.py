#!/usr/bin/env python3
"""Export a Clean, Leak-Free Public Release Tree for Vesuvius Challenge 2027 Open-Source Submission.

Copies tracked repository files into a clean destination directory while strictly excluding dev-only,
internal-cluster, and private-QA files listed in `docs/submission_checklist_20270110.md` Item #9:
  - Private/reserved QA & staging scripts (`scripts/stage_private*`, `scripts/run_private*`,
    `scripts/render_private*`, `scripts/compare_private*`, `scripts/stage_ext_baselines_cmac.sh`,
    `tests/test_compare_private_papyrology.py`)
  - Dev-only `reader-v5` reference implementation & visuals (`src/vesuvius3d/baselines/readers.py`,
    `results/baseline_v0/*reader_v5_REF_ONLY*`, `scripts/lpai_bakeoff_surface_v0.py`,
    `scripts/run_baseline_v0.py`, `scripts/colab_ext_wave2_bench.py`, `scripts/lpai_bakeoff_3d_v0.py`,
    `tests/test_eval_harness.py`)
  - Agent workspace instructions & untracked metadata (`AGENTS.md`, `docs/villa_ref/metadata.min.json`,
    `docs/live_state.md`)

After exporting, optionally runs:
  1. `audit_submission_compliance.py --strict-release` against the exported tree (proving `PASSED=True`,
     `0` repo hard issues, `0` warnings, `0` forbidden markers, `0` hardcoded cluster paths in `src/` & CLI).
  2. Clean-tree unit test verification (`pytest -q tests/test_reserved_guard.py tests/test_peel_first_3d.py ...`).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Exact glob patterns of dev-only / private / non-release paths stripped from the public GitHub tree
EXCLUDED_REL_PATTERNS: Tuple[str, ...] = (
    "AGENTS.md",
    "docs/compute_runbook.md",
    "docs/live_state.md",
    "docs/readability_census_v0.md",
    "docs/release/HF_MODEL_CARD_v9.md",
    "docs/release/HF_DATASET_CARD_v4_master_legal.md",
    "docs/sota_wave2_dissection.md",
    "docs/wave5_compliant_assets_census.md",
    "docs/reviews/**",
    "docs/internal/**",
    "docs/villa_ref/**",
    "configs/weights_manifest.json",
    "src/vesuvius3d/baselines/readers.py",
    "scripts/analyze_v10_dev_error_anatomy.py",
    "scripts/audit_coverage_parity_lpai.py",
    "scripts/build_dev936_pherc0358_human.py",
    "scripts/build_hf_shards_v1.py",
    "scripts/build_lpai_overlay.sh",
    "scripts/build_stress_nonreserved_suite.py",
    "scripts/fetch_*_cmac.py",
    "scripts/stage_*_cmac.py",
    "scripts/stream_*_cmac.py",
    "scripts/stage_ext_baselines_cmac.sh",
    "scripts/stage_lpai_pfs.py",
    "scripts/stage_private*",
    "scripts/run_private*",
    "scripts/render_private*",
    "scripts/render_tierb*",
    "scripts/render_*_lpai.py",
    "scripts/compare_private*",
    "scripts/diag_*_lpai.py",
    "scripts/diagnose_*_lpai.py",
    "scripts/bench_wave13_speed_lpai.py",
    "scripts/profile_wave13_speed_lpai.py",
    "scripts/eval_*_lpai.py",
    "scripts/eval_w4*.py",
    "scripts/lpai_bakeoff_surface_v0.py",
    "scripts/lpai_bakeoff_3d_v0.py",
    "scripts/lpai_train_v5.py",
    "scripts/run_baseline_v0.py",
    "scripts/run_reader_bakeoff_lpai.py",
    "scripts/verify_infer_volume_512_lpai.py",
    "scripts/wise_ft_nestor_gate_lpai.py",
    "scripts/colab_ext_wave2_bench.py",
    "tests/test_6scroll_readability_qa.py",
    "tests/test_blend_mode_parity.py",
    "tests/test_colab_harvesters.py",
    "tests/test_compare_private_papyrology.py",
    "tests/test_core_modules.py",
    "tests/test_dev936_pherc0358.py",
    "tests/test_diagnose_blackout_causes.py",
    "tests/test_dual_channel_reader.py",
    "tests/test_eval_harness.py",
    "tests/test_eval_lockbox.py",
    "tests/test_eval_stress_4scroll.py",
    "tests/test_infer_volume_smoke.py",
    "tests/test_nestor_af_and_locv5_recipes.py",
    "tests/test_paranke_resunet3d.py",
    "tests/test_peel_first_3d.py",
    "tests/test_render_tierb*",
    "tests/test_render_v9_vs_v10_visual_qa.py",
    "tests/test_roster_builder.py",
    "tests/test_track3a_scripts.py",
    "tests/test_train_and_pipeline.py",
    "tests/test_v12_stage2_gp_shards.py",
    "tests/test_v6_super_soups.py",
    "tests/test_w18e_fixes.py",
    "tests/test_w18j_integrator.py",
    "tests/test_weave_canonical.py",
    "results/**",
    "**/__pycache__/**",
    "**/*.pyc",
    ".git/**",
)

# Clean release replacement for src/vesuvius3d/baselines/__init__.py after stripping readers.py
_CLEAN_BASELINES_INIT = '''"""Compliant non-reserved geometry lift utilities."""

from vesuvius3d.baselines.lift import (
    LiftCropPredictor,
    eigh_3x3_symmetric,
    run_2d_oracle_on_window,
)

__all__ = [
    "LiftCropPredictor",
    "eigh_3x3_symmetric",
    "run_2d_oracle_on_window",
]
'''

# Hard-banned path fragments that must NEVER appear in any exported file path
FORBIDDEN_EXPORT_PATH_MARKERS: Tuple[str, ...] = (
    "reader_v5_ref_only",
    "stage_private",
    "run_private",
    "render_private",
    "render_tierb",
    "compare_private",
    "diag_w16_",
    "diag_oracle_",
    "diag_paranke_",
    "bench_wave13_",
    "profile_wave13_",
    "eval_w16_m7_",
    "eval_w17_integration_",
    "stage_ext_baselines_cmac",
    "stage_lpai_pfs.py",
    "build_lpai_overlay.sh",
    "_cmac.py",
    "compute_runbook.md",
    "readability_census_v0.md",
    "sota_wave2_dissection.md",
    "wave5_compliant_assets_census.md",
    "test_colab_harvesters.py",
    "agents.md",
    "metadata.min.json",
    "docs/reviews/",
    "docs/internal/",
    "docs/villa_ref/",
    "lpai_train_v5.py",
    "eval_lockbox_3scroll_lpai.py",
    "eval_external_wave2_lpai.py",
    "eval_stress_4scroll_lpai.py",
    "eval_w18_champ_integrator_lpai.py",
    "verify_infer_volume_512_lpai.py",
    "analyze_v10_dev_error_anatomy.py",
    "diagnose_blackout_causes_lpai.py",
    "pherc0846a",
    "weights_manifest.json",
)


def is_excluded_relpath(rel_posix: str) -> bool:
    rel_clean = rel_posix.lstrip("./")
    parts = Path(rel_clean).parts
    if parts and parts[0] == "results":
        return True
    if len(parts) >= 2 and parts[0] == "docs" and parts[1] in ("reviews", "internal", "villa_ref"):
        return True
    for pat in EXCLUDED_REL_PATTERNS:
        if fnmatch.fnmatch(rel_clean, pat):
            return True
    if "__pycache__" in parts or ".git" in parts:
        return True
    return False


# Known stripped or deleted legacy sibling script stems that must NEVER be imported by exported scripts
FORBIDDEN_EXPORT_SCRIPT_IMPORTS: Tuple[str, ...] = (
    "lpai_bakeoff_3d_v0",
    "lpai_bakeoff_surface_v0",
    "lpai_train_v5",
    "fit_v33_calibration_lpai",
    "compare_private_papyrology_lpai",
    "render_tierb_6scroll_qa_lpai",
    "stage_lpai_pfs",
    "stage_private_panoramic_cmac",
    "stage_private_reserved_rois_cmac",
    "run_baseline_v0",
    "colab_ext_wave2_bench",
    "eval_lockbox_3scroll_lpai",
    "eval_external_wave2_lpai",
    "eval_stress_4scroll_lpai",
    "eval_w18_champ_integrator_lpai",
    "verify_infer_volume_512_lpai",
    "analyze_v10_dev_error_anatomy",
    "diagnose_blackout_causes_lpai",
)


def _internal_module_exists(src_root: Path, mod_parts: Sequence[str]) -> bool:
    if not mod_parts:
        return True
    p = src_root.joinpath(*mod_parts)
    if p.with_suffix(".py").is_file() or (p / "__init__.py").is_file():
        return True
    return False


def verify_exported_script_imports(
    dest_dir: Path,
    excluded_relpaths: Sequence[str] = (),
) -> Dict[str, Any]:
    """AST-verify that every exported `.py` under `scripts/` and `src/` has zero dangling internal imports.

    Fails closed on:
      - Syntax errors in any exported `.py` file.
      - Any import referencing a stripped sibling script (in `excluded_relpaths` or `FORBIDDEN_EXPORT_SCRIPT_IMPORTS`).
      - Any `vesuvius3d.*` (or relative inside `src/vesuvius3d/`) import whose target module does not exist in `dest_dir/src`.
    """
    src_root = dest_dir / "src"
    scripts_root = dest_dir / "scripts"
    exported_scripts = {p.stem for p in scripts_root.glob("*.py")} if scripts_root.is_dir() else set()
    banned_script_stems = set(FORBIDDEN_EXPORT_SCRIPT_IMPORTS)
    for rel in excluded_relpaths:
        rp = Path(rel)
        if rp.parts and rp.parts[0] == "scripts" and rp.suffix == ".py":
            banned_script_stems.add(rp.stem)
    banned_script_stems -= exported_scripts

    scan_files: List[Path] = []
    if src_root.is_dir():
        scan_files.extend(sorted(src_root.rglob("*.py")))
    if scripts_root.is_dir():
        scan_files.extend(sorted(scripts_root.rglob("*.py")))
    tests_root = dest_dir / "tests"
    if tests_root.is_dir():
        scan_files.extend(sorted(tests_root.rglob("*.py")))

    issues: List[str] = []
    for py_path in scan_files:
        rel = py_path.relative_to(dest_dir).as_posix()
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            issues.append(f"{rel}: SyntaxError: {exc}")
            continue

        in_src = py_path.is_relative_to(src_root)
        pkg_parts = list(py_path.relative_to(src_root).parent.parts) if in_src else []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    root = mod.split(".")[0]
                    if root in banned_script_stems:
                        issues.append(f"{rel}:L{node.lineno}: imports stripped/deleted script {mod!r}")
                    elif root == "vesuvius3d":
                        if not _internal_module_exists(src_root, mod.split(".")):
                            issues.append(f"{rel}:L{node.lineno}: unresolved internal module {mod!r}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    mod = node.module or ""
                    root = mod.split(".")[0] if mod else ""
                    if root in banned_script_stems:
                        issues.append(f"{rel}:L{node.lineno}: imports from stripped/deleted script {mod!r}")
                    elif root == "vesuvius3d":
                        parts = mod.split(".")
                        if not _internal_module_exists(src_root, parts):
                            issues.append(f"{rel}:L{node.lineno}: unresolved internal module {mod!r}")
                        elif len(parts) == 1 or (src_root.joinpath(*parts) / "__init__.py").is_file():
                            for alias in node.names:
                                if alias.name == "*":
                                    continue
                                # If importing a stripped submodule by name (e.g. `from vesuvius3d.baselines import readers`)
                                sub_rel = Path("src", *parts, f"{alias.name}.py").as_posix()
                                if sub_rel in excluded_relpaths and not _internal_module_exists(src_root, [*parts, alias.name]):
                                    issues.append(f"{rel}:L{node.lineno}: imports stripped internal submodule {mod}.{alias.name}")
                elif in_src:
                    # Resolve relative import inside src/
                    up = node.level - 1
                    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
                    if node.module:
                        target_parts = base + node.module.split(".")
                        if not _internal_module_exists(src_root, target_parts):
                            issues.append(f"{rel}:L{node.lineno}: unresolved relative module {'.' * node.level}{node.module}")
                    else:
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            sub_rel = Path("src", *base, f"{alias.name}.py").as_posix()
                            if sub_rel in excluded_relpaths and not _internal_module_exists(src_root, [*base, alias.name]):
                                issues.append(f"{rel}:L{node.lineno}: imports stripped relative submodule {alias.name!r}")

    return {
        "files_checked": len(scan_files),
        "issues": issues,
        "passed": len(issues) == 0,
    }


def _list_repo_files(repo_root: Path) -> List[str]:
    """Return tracked git files when inside a git repo, else walk files cleanly."""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
        return sorted(p for p in res.stdout.decode("utf-8").split("\0") if p)
    except Exception:
        out: List[str] = []
        for p in sorted(repo_root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(repo_root).as_posix()
                if not rel.startswith(".git/"):
                    out.append(rel)
        return out


def export_public_release_tree(
    *,
    repo_root: Path,
    dest_dir: Path,
    overwrite: bool = False,
    run_compliance_audit: bool = True,
    run_pytest: bool = True,
    release_ready: bool = False,
) -> Dict[str, Any]:
    repo_root = repo_root.resolve()
    dest_dir = dest_dir.resolve()
    if dest_dir == repo_root or repo_root in dest_dir.parents:
        raise ValueError(f"Refusing to export inside source repository: {dest_dir}")
    if dest_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Destination {dest_dir} already exists; pass --overwrite to replace")
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rel_files = _list_repo_files(repo_root)
    copied: List[str] = []
    excluded: List[str] = []

    for rel in rel_files:
        src = repo_root / rel
        if not src.is_file():
            continue
        if is_excluded_relpath(rel):
            excluded.append(rel)
            continue
        low_rel = rel.lower()
        for bad in FORBIDDEN_EXPORT_PATH_MARKERS:
            if bad in low_rel:
                raise RuntimeError(f"FAIL-CLOSED: Forbidden path slipped exclusion filter: {rel}")
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)

    # Patch baselines/__init__.py if baselines/readers.py was stripped so package imports remain clean
    bl_init = dest_dir / "src" / "vesuvius3d" / "baselines" / "__init__.py"
    if bl_init.is_file() and not (dest_dir / "src" / "vesuvius3d" / "baselines" / "readers.py").is_file():
        bl_init.write_text(_CLEAN_BASELINES_INIT, encoding="utf-8")

    # Verify zero forbidden filenames or excluded top-level dirs exist anywhere in exported tree
    for p in dest_dir.rglob("*"):
        if not p.is_file():
            continue
        rel_p = p.relative_to(dest_dir)
        rlow = rel_p.as_posix().lower()
        if rel_p.parts and rel_p.parts[0].lower() == "results":
            raise RuntimeError(f"FAIL-CLOSED: Legacy results/ file slipped into export: {rlow}")
        for bad in FORBIDDEN_EXPORT_PATH_MARKERS:
            if bad in rlow:
                raise RuntimeError(f"FAIL-CLOSED: Forbidden exported file found: {rlow}")

    # AST-verify ZERO exported scripts or library modules import stripped sibling scripts / modules
    import_smoke = verify_exported_script_imports(dest_dir, excluded)
    if not import_smoke["passed"]:
        raise RuntimeError(
            "FAIL-CLOSED: Exported release tree has broken internal/script imports:\n  - "
            + "\n  - ".join(import_smoke["issues"])
        )

    audit_res: Optional[Dict[str, Any]] = None
    exported_tree_internal_path_hits: List[str] = []
    if run_compliance_audit:
        audit_script = dest_dir / "scripts" / "audit_submission_compliance.py"
        audit_tmp = dest_dir / ".release_audit_tmp"
        cmd = [
            sys.executable,
            str(audit_script),
            "--repo-root", str(dest_dir),
            "--provenance", str(dest_dir / "config" / "weights_provenance.json"),
            "--config", str(dest_dir / "configs" / "eligible_scrolls.json"),
            "--out-dir", str(audit_tmp),
            "--strict-release",
        ]
        if release_ready:
            cmd.append("--audit-exported-tree")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        summary_p = audit_tmp / "training_disclosure_summary.json"
        if summary_p.is_file():
            audit_res = json.loads(summary_p.read_text(encoding="utf-8"))
        shutil.rmtree(audit_tmp, ignore_errors=True)
        if proc.returncode != 0 or not (audit_res and audit_res.get("PASSED") is True):
            raise RuntimeError(
                f"Exported release tree FAILED --strict-release compliance audit!\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
        # Also validate v7_trained_weights_provenance.json (covering v10_champ + kd_teachers) if present!
        # Pre-upload dev CI passes --allow-pending-urls; --release-ready omits it and enforces whole-tree path hygiene!
        v7_prov = dest_dir / "config" / "v7_trained_weights_provenance.json"
        if v7_prov.is_file():
            audit_tmp2 = dest_dir / ".release_audit_tmp2"
            cmd2 = [
                sys.executable,
                str(audit_script),
                "--repo-root", str(dest_dir),
                "--provenance", str(v7_prov),
                "--config", str(dest_dir / "configs" / "eligible_scrolls.json"),
                "--out-dir", str(audit_tmp2),
                "--strict-release",
            ]
            up59 = dest_dir / "config" / "upstream_kalamos_s_a_gp_sheets_59.csv"
            if up59.is_file():
                cmd2.extend(["--unified-disclosure-csv", str(up59)])
            if release_ready:
                cmd2.append("--audit-exported-tree")
            else:
                cmd2.append("--allow-pending-urls")
            proc2 = subprocess.run(cmd2, capture_output=True, text=True)
            shutil.rmtree(audit_tmp2, ignore_errors=True)
            if proc2.returncode != 0:
                raise RuntimeError(
                    f"Exported v7_trained_weights_provenance.json FAILED compliance audit!\n"
                    f"stdout={proc2.stdout}\nstderr={proc2.stderr}"
                )
        # Always report whole-tree internal path scan status (hard-enforced above when release_ready=True)
        if str(dest_dir / "scripts") not in sys.path:
            sys.path.insert(0, str(dest_dir / "scripts"))
        import audit_submission_compliance as _asc

        exported_tree_internal_path_hits = list(_asc.audit_exported_tree_internal_paths(dest_dir)["hits"])

    pytest_passed = False
    pytest_summary = ""
    if run_pytest:
        tests_dir = dest_dir / "tests"
        test_files = (
            sorted(p.relative_to(dest_dir).as_posix() for p in tests_dir.glob("test_*.py"))
            if tests_dir.is_dir()
            else []
        )
        if test_files:
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{dest_dir / 'src'}:{dest_dir / 'scripts'}"
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *test_files],
                cwd=str(dest_dir),
                env=env,
                capture_output=True,
                text=True,
            )
            pytest_summary = (proc.stdout + "\n" + proc.stderr).strip()
            if proc.returncode != 0:
                raise RuntimeError(f"Exported release tree FAILED pytest!\n{pytest_summary}")
            pytest_passed = True

    report = {
        "schema": "vesuvius3d.public_release_export.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_repo": str(repo_root),
        "dest_dir": str(dest_dir),
        "release_ready": bool(release_ready),
        "files_exported": len(copied),
        "files_excluded": len(excluded),
        "excluded_paths": excluded,
        "exported_py_files_checked": import_smoke["files_checked"],
        "script_import_smoke_passed": import_smoke["passed"],
        "strict_release_audit_passed": bool(audit_res and audit_res.get("PASSED")) if run_compliance_audit else None,
        "exported_tree_internal_path_hits": exported_tree_internal_path_hits,
        "pytest_passed": pytest_passed if run_pytest else None,
        "pytest_summary": pytest_summary.splitlines()[-1] if pytest_summary else "",
    }
    print(
        f"[export_public_release_tree] PASSED=True | release_ready={release_ready} | exported={len(copied)} files | "
        f"excluded={len(excluded)} dev/private files | import_smoke={import_smoke['passed']} ({import_smoke['files_checked']} py) | "
        f"internal_path_hits={len(exported_tree_internal_path_hits)} | "
        f"strict_audit={report['strict_release_audit_passed']} | "
        f"pytest={report['pytest_passed']} -> {dest_dir}",
        flush=True,
    )
    return report


DEFAULT_GITHUB_REPO_URL = "https://github.com/codjjj/vesuvius2027-peel-first-3d-ink"
DEFAULT_HF_MODEL_REPO = "codjjj/vesuvius2027-peel-first-v13"
DEFAULT_HF_DATASET_REPO = "codjjj/vesuvius2027-peel-first-v13-datasets"

_MD_LINK_RE = re.compile(r"(\[[^\]]+\]\()([^)\s]+)([^)]*\))")
_YAML_FRONTMATTER_RE = re.compile(r"\A(---\r?\n.*?\r?\n---\r?\n?)", re.DOTALL)
_ABS_URL_SCHEMES = ("http://", "https://", "mailto:", "s3://", "data:", "#")


def render_hf_card_markdown(
    src_md: Path,
    *,
    github_repo_url: str = DEFAULT_GITHUB_REPO_URL,
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO,
    hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO,
    repo_root: Optional[Path] = None,
    github_branch: str = "main",
) -> str:
    """Render a repo-hosted HF model/dataset card into a root-standalone Hugging Face `README.md`.

    Preserves YAML frontmatter verbatim and rewrites all relative markdown links (`../../...`,
    `../...`, `./...`, or sibling relative paths) into absolute GitHub `blob/<branch>/...`
    (or `tree/<branch>/...` for directories) URLs so zero links 404 when uploaded to the root
    of a Hugging Face model or dataset repository.
    """
    src_p = Path(src_md).resolve()
    raw = src_p.read_text(encoding="utf-8")

    fm_match = _YAML_FRONTMATTER_RE.match(raw)
    if fm_match:
        frontmatter = fm_match.group(1)
        body = raw[fm_match.end() :]
    else:
        frontmatter = ""
        body = raw

    root = (Path(repo_root) if repo_root is not None else REPO_ROOT).resolve()
    base_url = github_repo_url.rstrip("/")
    branch = github_branch.strip("/") or "main"

    def _rewrite_link(match: re.Match[str]) -> str:
        prefix, target, suffix = match.group(1), match.group(2), match.group(3)
        low_target = target.lower()
        if any(low_target.startswith(scheme) for scheme in _ABS_URL_SCHEMES):
            if "pending_hf_release" in low_target:
                if "dataset" in low_target or "master_legal" in low_target:
                    rewritten = re.sub(
                        r"https?://huggingface\.co/(?:datasets/)?PENDING_HF_RELEASE/[^/\s)]+",
                        f"https://huggingface.co/datasets/{hf_dataset_repo.strip('/')}",
                        target,
                        flags=re.IGNORECASE,
                    )
                else:
                    rewritten = re.sub(
                        r"https?://huggingface\.co/PENDING_HF_RELEASE/[^/\s)]+",
                        f"https://huggingface.co/{hf_model_repo.strip('/')}",
                        target,
                        flags=re.IGNORECASE,
                    )
                return f"{prefix}{rewritten}{suffix}"
            return match.group(0)

        rel_part, hash_sep, frag = target.partition("#")
        if not rel_part:
            return match.group(0)

        resolved_target = (src_p.parent / rel_part).resolve()
        try:
            repo_rel = resolved_target.relative_to(root).as_posix()
        except ValueError:
            # Fallback for synthetic paths outside repo_root: normalize POSIX path & strip leading ../ or ./
            norm = posixpath.normpath(rel_part.replace("\\", "/"))
            while norm.startswith("../"):
                norm = norm[3:]
            if norm.startswith("./"):
                norm = norm[2:]
            repo_rel = norm.lstrip("/")

        kind = "tree" if resolved_target.is_dir() else "blob"
        abs_url = f"{base_url}/{kind}/{branch}/{repo_rel}"
        if hash_sep and frag:
            abs_url = f"{abs_url}#{frag}"
        return f"{prefix}{abs_url}{suffix}"

    rendered_body = _MD_LINK_RE.sub(_rewrite_link, body)
    return frontmatter + rendered_body


def render_hf_cards_to_dir(
    repo_root: Path,
    out_dir: Path,
    *,
    github_repo_url: str = DEFAULT_GITHUB_REPO_URL,
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO,
    hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO,
    github_branch: str = "main",
) -> Dict[str, str]:
    """Render standalone HF `HF_MODEL_README.md` & `HF_DATASET_README.md` into `out_dir`."""
    repo_root = Path(repo_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    card_specs = [
        ("HF_MODEL_README.md", repo_root / "docs" / "release" / "HF_MODEL_CARD_v10.md"),
        ("HF_DATASET_README.md", repo_root / "docs" / "release" / "HF_DATASET_CARD_v10_master_legal.md"),
    ]
    v11_card = repo_root / "docs" / "release" / "HF_MODEL_CARD_v11.md"
    if v11_card.is_file():
        card_specs.append(("HF_MODEL_README_v11.md", v11_card))
    v12_card = repo_root / "docs" / "release" / "HF_MODEL_CARD_v12.md"
    if v12_card.is_file():
        card_specs.append(("HF_MODEL_README_v12.md", v12_card))
    v12_ds_card = repo_root / "docs" / "release" / "HF_DATASET_CARD_v12_stage2.md"
    if v12_ds_card.is_file():
        card_specs.append(("HF_DATASET_README_v12.md", v12_ds_card))
    v13_card = repo_root / "docs" / "release" / "HF_MODEL_CARD_v13.md"
    if v13_card.is_file():
        card_specs.append(("HF_MODEL_README_v13.md", v13_card))
    v13_ds_card = repo_root / "docs" / "release" / "HF_DATASET_CARD_v13_peeled.md"
    if v13_ds_card.is_file():
        card_specs.append(("HF_DATASET_README_v13.md", v13_ds_card))
    written: Dict[str, str] = {}
    for out_name, src_md in card_specs:
        if not src_md.is_file():
            raise FileNotFoundError(f"Missing HF card source markdown: {src_md}")
        rendered = render_hf_card_markdown(
            src_md,
            github_repo_url=github_repo_url,
            hf_model_repo=hf_model_repo,
            hf_dataset_repo=hf_dataset_repo,
            repo_root=repo_root,
            github_branch=github_branch,
        )
        for bad_rel in ("](../../", "](../", "](./"):
            if bad_rel in rendered:
                raise RuntimeError(f"FAIL-CLOSED: Rendered HF card {out_name} still contains relative link {bad_rel!r}")
        dst = out_dir / out_name
        dst.write_text(rendered, encoding="utf-8")
        written[out_name] = str(dst)
    print(
        f"[export_public_release_tree] Rendered HF cards ({', '.join(sorted(written.keys()))}) -> {out_dir}",
        flush=True,
    )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export a clean leak-free public release tree for GitHub push.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--dest", type=Path, default=None, help="Target clean export directory (outside repo)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite destination directory if it exists")
    ap.add_argument(
        "--release-ready",
        action="store_true",
        help="Fail closed on PENDING_HF_RELEASE/PLACEHOLDER/TODO URLs AND any internal/personal paths across the exported tree",
    )
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument(
        "--render-hf-cards-dir",
        type=Path,
        default=None,
        help="Optional directory where standalone HF_MODEL_README.md & HF_DATASET_README.md (with absolute GitHub URLs) are written",
    )
    ap.add_argument("--github-repo-url", type=str, default=DEFAULT_GITHUB_REPO_URL)
    ap.add_argument("--hf-model-repo", type=str, default=DEFAULT_HF_MODEL_REPO)
    ap.add_argument("--hf-dataset-repo", type=str, default=DEFAULT_HF_DATASET_REPO)
    args = ap.parse_args(argv)

    if args.dest is None and args.render_hf_cards_dir is None:
        ap.error("Provide --dest and/or --render-hf-cards-dir")

    if args.dest is not None:
        export_public_release_tree(
            repo_root=args.repo_root,
            dest_dir=args.dest,
            overwrite=args.overwrite,
            run_compliance_audit=not args.skip_audit,
            run_pytest=not args.skip_pytest,
            release_ready=args.release_ready,
        )
    if args.render_hf_cards_dir is not None:
        render_hf_cards_to_dir(
            repo_root=args.repo_root,
            out_dir=args.render_hf_cards_dir,
            github_repo_url=args.github_repo_url,
            hf_model_repo=args.hf_model_repo,
            hf_dataset_repo=args.hf_dataset_repo,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
