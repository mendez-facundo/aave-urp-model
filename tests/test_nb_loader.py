"""Plain-assert checks for tests/_nb.py, the loader of notebook definitions (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_nb_loader.py

A tiny synthetic py:percent file written to a temp folder stands in for a notebook, so nothing of the real notebooks (or
of the data) is touched.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Tuple, Type

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _nb  # noqa: E402

SYNTHETIC = '''# ---
# jupyter:
#   jupytext:
#     text_representation:
#       format_name: percent
# ---

# %% [markdown]
# # Part A. Inputs

# %%
import os

LIMIT = int(os.environ.get("NB_TEST_LIMIT", "3"))
SQUARES = [i * i for i in range(LIMIT)]
print("noise that is never executed by load_defs")


def double(x: int) -> int:
    """Twice x."""
    return 2 * x


class Box:
    size = 4


A, B = 1, 2
TABLE = {}
TABLE["a"] = 1
TABLE["b"] = 2
LATER = "first"
LATER = "second"

# %% [markdown]
# # Part B. Later section

# %%
AFTER_MARKER = "present"
'''


def make_notebook(folder: Path) -> Path:
    path = folder / "nb.py"
    path.write_text(SYNTHETIC, encoding="utf-8")
    return path


def expect_raises(exception: Type[BaseException], func: Callable[[], object], what: str) -> None:
    try:
        func()
    except exception:
        return
    raise AssertionError(f"{what}: {exception.__name__} not raised")


def test_load_defs(tmp: Path) -> None:
    path = make_notebook(tmp)
    source = _nb.load_defs(path, ["double", "Box", "LIMIT"])
    assert source.index("LIMIT") < source.index("def double") < source.index("class Box"), "file order"
    assert "SQUARES" not in source and "AFTER_MARKER" not in source and "print(" not in source
    namespace: dict = {"os": __import__("os")}
    exec(source, namespace)
    assert namespace["double"](5) == 10 and namespace["Box"].size == 4 and namespace["LIMIT"] == 3
    assert "AFTER_MARKER" in _nb.load_defs(path, ["AFTER_MARKER"])
    pair: dict = {}  # tuple targets bring the whole statement
    exec(_nb.load_defs(path, ["B"]), pair)
    assert pair["A"] == 1 and pair["B"] == 2


def test_occurrence(tmp: Path) -> None:
    path = make_notebook(tmp)
    first = _nb.load_defs(path, ["LATER"])
    assert 'LATER = "first"' in first and "second" not in first
    assert 'LATER = "second"' in _nb.load_defs(path, ["LATER"], occurrence="last")
    both = _nb.load_defs(path, ["LATER"], occurrence="all")
    assert "first" in both and "second" in both
    table: dict = {}  # in-place updates of a container count as definitions of it
    exec(_nb.load_defs(path, ["TABLE"], occurrence="all"), table)
    assert table["TABLE"] == {"a": 1, "b": 2}


def test_errors(tmp: Path) -> None:
    path = make_notebook(tmp)
    expect_raises(KeyError, lambda: _nb.load_defs(path, ["double", "not_there"]), "missing name")
    expect_raises(ValueError, lambda: _nb.load_defs(path, ["double"], occurrence="middle"), "bad occurrence")
    fake = tmp / "nb.ipynb"
    fake.write_text("{}", encoding="utf-8")
    expect_raises(ValueError, lambda: _nb.load_defs(fake, ["x"]), "ipynb")


def test_exec_defs(tmp: Path) -> None:
    path = make_notebook(tmp)
    namespace: dict = {}
    returned = _nb.exec_defs(namespace, path, ["AFTER_MARKER", "double"])
    assert returned is namespace and namespace["AFTER_MARKER"] == "present" and namespace["double"](4) == 8


def test_real_notebook_names_are_loadable() -> None:
    assert _nb.MARKOV_PY.exists()
    source = _nb.load_defs(_nb.MARKOV_PY, ["TRANSIENT_IDX"])
    assert "TRANSIENT_IDX" in source


def run_all() -> int:
    for name, func in [("real notebook", test_real_notebook_names_are_loadable)]:
        func()
        print(f"ok  {name}")
    cases: List[Tuple[str, Callable[[Path], None]]] = [
        ("load_defs", test_load_defs),
        ("occurrence", test_occurrence),
        ("errors", test_errors),
        ("exec_defs", test_exec_defs),
    ]
    for name, func_tmp in cases:
        with tempfile.TemporaryDirectory() as tmp:
            func_tmp(Path(tmp))
        print(f"ok  {name}")
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
