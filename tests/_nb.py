"""Loader that reuses jupytext (py:percent) notebook code in the tests without running or duplicating the notebooks.

The notebooks are plain ``.py`` files written with jupytext, so their top-level definitions can be parsed directly:

* ``load_defs`` extracts top-level function, class and assignment definitions by name (through ``ast``) and returns
  their source, ready to be executed.
* ``exec_defs`` executes that source inside an existing namespace, so a test can exercise the pure functions of a
  notebook without running it and without reading any data file.

Nothing here reads an ``.ipynb`` file, touches the network or prints secrets.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
MARKOV_PY = NOTEBOOKS_DIR / "py" / "02_markov_calibration.py"


def _read_py(py_path: str | Path) -> str:
    path = Path(py_path)
    if path.suffix == ".ipynb":
        raise ValueError("Notebooks (.ipynb) are never read: use the paired jupytext .py file.")
    return path.read_text(encoding="utf-8")


def _defined_names(node: ast.stmt) -> list[str]:
    """Names bound by a top-level function, class or assignment statement (empty for any other statement)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    names: list[str] = []
    stack = list(targets)
    while stack:
        target = stack.pop()
        while isinstance(target, (ast.Subscript, ast.Attribute)):  # ``X[idx] = ...`` and ``X.a = ...`` also define (modify) X
            target = target.value
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            stack.extend(target.elts)
    return names


def load_defs(py_path: str | Path, names: Sequence[str], occurrence: str = "first") -> str:
    """Source of the top-level definitions of ``names`` in a py:percent file, in file order, ready to ``exec``.

    A name is a function, a class or a variable assigned at the top level (plain, annotated or tuple targets; the whole
    statement is returned, so ``A, B = 1, 2`` comes with both names; ``X[i] = ...`` counts as a definition of ``X``, so pass
    ``occurrence="all"`` to get the creation and the in-place updates). If a name is defined more than once the
    ``occurrence`` decides: ``"first"`` (default), ``"last"`` or ``"all"``. A missing name raises ``KeyError``.
    """
    if occurrence not in ("first", "last", "all"):
        raise ValueError("occurrence must be 'first', 'last' or 'all'.")
    text = _read_py(py_path)
    tree = ast.parse(text)
    lines = text.splitlines()
    found: dict[str, list[ast.stmt]] = {name: [] for name in names}
    for node in tree.body:
        for name in _defined_names(node):
            if name in found:
                found[name].append(node)
    missing = [name for name, nodes in found.items() if not nodes]
    if missing:
        raise KeyError(f"Not defined at the top level of {Path(py_path).name}: {missing}")
    chosen: dict[int, ast.stmt] = {}  # keyed by the first line of the statement, so file order is kept and repeats collapse
    for nodes in found.values():
        picked = {"first": nodes[:1], "last": nodes[-1:], "all": nodes}[occurrence]
        for node in picked:
            first_line = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            chosen[first_line] = node
    pieces = []
    for first_line in sorted(chosen):
        node = chosen[first_line]
        pieces.append("\n".join(lines[first_line - 1 : node.end_lineno]))
    return "\n\n".join(pieces) + "\n"


def exec_defs(namespace: dict[str, Any], py_path: str | Path, names: Sequence[str], occurrence: str = "first") -> dict[str, Any]:
    """Execute ``load_defs(...)`` inside ``namespace`` and return it."""
    exec(compile(load_defs(py_path, names, occurrence), f"<defs of {Path(py_path).name}>", "exec"), namespace)
    return namespace
