"""AST-based architectural boundary enforcement & fail-fast module loading tests."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
import yaml

BACKEND_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = BACKEND_ROOT / "core"
MODULES_DIR = BACKEND_ROOT / "modules"
AIRLOCK_DIR = MODULES_DIR / "airlock"
PDF_WORKER_PATH = AIRLOCK_DIR / "pdf_worker.py"
AIRLOCK_INIT_PATH = AIRLOCK_DIR / "__init__.py"


def _iter_production_py_files(root: Path) -> list[Path]:
    excluded_parts = {".venv", "__pycache__", "tests", ".pytest_cache", ".ruff_cache"}
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel_parts = set(path.relative_to(root).parts)
        if rel_parts & excluded_parts:
            continue
        files.append(path)
    return files


def _extract_imported_modules(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                prefix = "." * node.level
                if node.module:
                    imported.append(f"{prefix}{node.module}")
                else:
                    for alias in node.names:
                        imported.append(f"{prefix}{alias.name}")
            elif node.module:
                imported.append(node.module)
    return imported


def _find_cross_module_violations_in_source(
    source: str,
    *,
    py_file: Path,
    own_module_name: str,
    modules_dir: Path,
) -> list[str]:
    """Detect both absolute (`modules.<other>`) and relative (`from ..<other>`) cross-module imports."""
    tree = ast.parse(source, filename=str(py_file))
    violations: list[str] = []
    own_root = (modules_dir / own_module_name).resolve()
    modules_root = modules_dir.resolve()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imp = alias.name
                if imp == "modules":
                    violations.append(f"{py_file}: imports bare 'modules'")
                elif imp.startswith("modules."):
                    parts = imp.split(".")
                    if len(parts) >= 2 and parts[1] != own_module_name:
                        violations.append(
                            f"{py_file}: cross-module import '{imp}' from module '{own_module_name}'"
                        )
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                imp = node.module or ""
                if imp == "modules":
                    for alias in node.names:
                        if alias.name != own_module_name:
                            violations.append(
                                f"{py_file}: cross-module import 'from modules import {alias.name}' "
                                f"from module '{own_module_name}'"
                            )
                elif imp.startswith("modules."):
                    parts = imp.split(".")
                    if len(parts) >= 2 and parts[1] != own_module_name:
                        violations.append(
                            f"{py_file}: cross-module import '{imp}' from module '{own_module_name}'"
                        )
            else:
                # Resolve relative import level against current file package directory.
                base_dir = py_file.resolve().parent
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent

                targets: list[str] = []
                if node.module:
                    targets.append(node.module)
                else:
                    targets.extend(alias.name for alias in node.names)

                for target in targets:
                    first_segment = target.split(".")[0]
                    resolved_target = (base_dir / Path(*target.split("."))).resolve()
                    # Case 1: Climbed out of own_module into modules_dir (e.g. `from ..cascade import register`).
                    if base_dir == modules_root and first_segment != own_module_name:
                        violations.append(
                            f"{py_file}: relative cross-module import (level={node.level}, "
                            f"target='{target}') from module '{own_module_name}'"
                        )
                    # Case 2: Climbed above modules_dir and reached back into modules/<other>.
                    elif (
                        modules_root in resolved_target.parents
                        and own_root != resolved_target
                        and own_root not in resolved_target.parents
                    ):
                        violations.append(
                            f"{py_file}: relative cross-module import reaching '{resolved_target}' "
                            f"from module '{own_module_name}'"
                        )
    return violations


def _matches_prefix(module_name: str, forbidden: set[str]) -> bool:
    for prefix in forbidden:
        if module_name == prefix or module_name.startswith(f"{prefix}."):
            return True
    return False


def test_zero_cross_imports_across_modules() -> None:
    """No module under backend/modules/<name> may import from another module (absolute OR relative)."""
    assert MODULES_DIR.is_dir(), f"Missing modules dir: {MODULES_DIR}"
    module_dirs = [p for p in sorted(MODULES_DIR.iterdir()) if p.is_dir() and p.name != "__pycache__"]
    assert module_dirs, "Expected at least one module directory under backend/modules/"

    violations: list[str] = []
    for mod_dir in module_dirs:
        own_name = mod_dir.name
        for py_file in sorted(mod_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            source = py_file.read_text(encoding="utf-8")
            violations.extend(
                _find_cross_module_violations_in_source(
                    source,
                    py_file=py_file,
                    own_module_name=own_name,
                    modules_dir=MODULES_DIR,
                )
            )

    assert not violations, "Cross-module import violations:\n" + "\n".join(violations)


def test_relative_cross_module_scanner_catches_relative_imports() -> None:
    """Self-test ensuring AST boundary scanner flags relative cross-module imports (L5)."""
    fake_file = AIRLOCK_DIR / "router.py"
    sample_cases = [
        "from ..cascade import register",
        "from .. import spanbridge",
        "from ...modules.replay import register",
        "from modules import cascade",
    ]
    for code in sample_cases:
        found = _find_cross_module_violations_in_source(
            code,
            py_file=fake_file,
            own_module_name="airlock",
            modules_dir=MODULES_DIR,
        )
        assert found, f"AST scanner failed to detect cross-module import: {code!r}"

    # Same-module relative import must remain allowed.
    same_mod = _find_cross_module_violations_in_source(
        "from . import pdf_worker",
        py_file=fake_file,
        own_module_name="airlock",
        modules_dir=MODULES_DIR,
    )
    assert same_mod == []


def test_core_forbids_modules_pymupdf_fitz_and_onnxruntime() -> None:
    """backend/core/ must never import modules/*, pymupdf, fitz, or onnxruntime."""
    forbidden = {"modules", "pymupdf", "fitz", "onnxruntime"}
    violations: list[str] = []

    for py_file in _iter_production_py_files(CORE_DIR):
        for imp in _extract_imported_modules(py_file):
            if _matches_prefix(imp, forbidden):
                violations.append(f"{py_file.relative_to(BACKEND_ROOT)}: forbidden import '{imp}'")

    assert not violations, "backend/core boundary violations:\n" + "\n".join(violations)


def test_packs_loader_is_stdlib_only() -> None:
    """backend/core/packs/__init__.py may import ONLY stdlib (json, pathlib, typing)."""
    packs_init = CORE_DIR / "packs" / "__init__.py"
    assert packs_init.is_file()
    allowed = {"__future__", "json", "pathlib", "typing"}
    imports = set(_extract_imported_modules(packs_init))
    unexpected = imports - allowed
    assert not unexpected, f"core/packs/__init__.py has disallowed imports: {sorted(unexpected)}"


def test_packs_default_policies_contain_no_foreign_tools() -> None:
    """Each pack's default_policy_yaml must list ONLY its own mcp_tools in taint rules (M10)."""
    from core.packs import load_all_packs

    for pack_id, pack in load_all_packs().items():
        tool_names = {str(t["name"]) for t in pack["mcp_tools"]}
        policy_data = yaml.safe_load(pack["default_policy_yaml"])
        for key in ("blocked_tools_on_taint", "staged_tools_on_taint"):
            foreign = set(policy_data.get(key) or []) - tool_names
            assert not foreign, f"Pack '{pack_id}' {key} contains foreign tools: {sorted(foreign)}"


def test_pymupdf_and_fitz_only_imported_in_pdf_worker() -> None:
    """Zero pymupdf or fitz imports anywhere in production code outside airlock/pdf_worker.py."""
    assert PDF_WORKER_PATH.is_file(), f"Missing leaf worker: {PDF_WORKER_PATH}"
    forbidden = {"pymupdf", "fitz"}
    violations: list[str] = []

    for py_file in _iter_production_py_files(BACKEND_ROOT):
        if py_file.resolve() == PDF_WORKER_PATH.resolve():
            continue
        for imp in _extract_imported_modules(py_file):
            if _matches_prefix(imp, forbidden):
                violations.append(f"{py_file.relative_to(BACKEND_ROOT)}: forbidden import '{imp}'")

    assert not violations, "pymupdf/fitz leaked outside pdf_worker.py:\n" + "\n".join(violations)


def test_pdf_worker_is_pure_leaf_module_strict_allowlist() -> None:
    """pdf_worker.py may ONLY import stdlib modules plus pymupdf/fitz (strict allowlist, L5)."""
    allowlist = set(sys.stdlib_module_names) | {"pymupdf", "fitz", "__future__"}
    imports = _extract_imported_modules(PDF_WORKER_PATH)
    violations: list[str] = []
    for imp in imports:
        if imp.startswith("."):
            violations.append(f"relative import '{imp}' forbidden in leaf worker")
            continue
        top_level = imp.split(".")[0]
        if top_level not in allowlist:
            violations.append(f"non-allowlisted import '{imp}' (root='{top_level}')")
    assert not violations, f"pdf_worker.py violated strict leaf allowlist: {violations}"


def test_airlock_init_is_empty_no_imports() -> None:
    """backend/modules/airlock/__init__.py must be empty (0 imports, 0 statements) for spawn safety."""
    assert AIRLOCK_INIT_PATH.is_file(), f"Missing {AIRLOCK_INIT_PATH}"
    source = AIRLOCK_INIT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(AIRLOCK_INIT_PATH))
    imports = _extract_imported_modules(AIRLOCK_INIT_PATH)
    assert imports == [], f"modules/airlock/__init__.py must have zero imports, found: {imports}"
    non_doc_stmts = [
        stmt
        for stmt in tree.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    assert non_doc_stmts == [], (
        f"modules/airlock/__init__.py must contain no executable statements, found: {non_doc_stmts}"
    )


def test_pyproject_forbids_torch_and_transformers() -> None:
    """Dependency list must never pull in heavy PyTorch/Transformers stacks."""
    pyproject_text = (BACKEND_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert '"torch' not in pyproject_text and "'torch" not in pyproject_text
    assert '"transformers' not in pyproject_text and "'transformers" not in pyproject_text


def test_fail_fast_on_unknown_enabled_module() -> None:
    """Unknown ENABLED_MODULES values must fail fast with ValueError."""
    from main import create_app

    with pytest.raises(ValueError, match="bogus"):
        create_app(enabled_modules="airlock,bogus")
