"""Guard conventional dynamic-import APIs that Import Linter cannot follow."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "src/evolucio"


def dynamic_import_lines(source: str) -> list[int]:
    """Detect the dynamic import APIs even when their names are imported with aliases."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if (isinstance(node, ast.Name) and node.id == "__import__")
        or (isinstance(node, ast.Attribute) and node.attr in {"__import__", "import_module"})
        or (
            isinstance(node, ast.ImportFrom)
            and node.module in {"builtins", "importlib"}
            and any(alias.name in {"__import__", "import_module", "*"} for alias in node.names)
        )
    ]


def test_project_uses_statically_visible_imports() -> None:
    violations = [
        f"{path.relative_to(PACKAGE)}:{line}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for line in dynamic_import_lines(path.read_text(encoding="utf-8"))
    ]
    assert not violations, violations


@pytest.mark.parametrize(
    "source",
    [
        '__import__("mlflow")',
        'import importlib as il\nil.import_module("mlflow")',
        'from importlib import import_module as load\nload("mlflow")',
        'from builtins import __import__ as load\nload("mlflow")',
    ],
)
def test_dynamic_import_guard_detects_common_spellings(source: str) -> None:
    assert dynamic_import_lines(source)
