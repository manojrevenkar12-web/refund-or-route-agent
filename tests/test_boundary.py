"""ror.core is the product; it must not know the simulation exists."""

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "ror" / "core"


def test_core_does_not_import_world_or_lab() -> None:
    for f in CORE.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert not n.startswith(("ror.world", "ror.lab")), f"{f.name} imports {n}"
