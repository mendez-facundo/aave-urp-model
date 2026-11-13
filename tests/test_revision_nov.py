"""Plain-assert checks for scripts/revision_nov/_nb.py (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_revision_nov.py

A tiny synthetic py:percent file written to a temp folder stands in for a notebook, so nothing of the real notebooks (or
of the data) is touched.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Tuple, Type

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "revision_nov"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import display

LIMIT = int(os.environ.get("NB_TEST_LIMIT", "3"))
SQUARES = [i * i for i in range(LIMIT)]
CWD_NAME = Path.cwd().name
BACKEND = plt.get_backend().lower()
plt.show()
display("never shown")
print("noise that must be swallowed")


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
# # Part B. After the stop marker

# %%
AFTER_MARKER = "must not exist"
'''

MARKER = r"^# # Part B\."


def make_notebook(folder: Path) -> Path:
    """Write the synthetic notebook as ``<folder>/notebooks/py/nb.py`` (so that cwd defaults to ``<folder>/notebooks``)."""
    py_dir = folder / "notebooks" / "py"
    py_dir.mkdir(parents=True)
    path = py_dir / "nb.py"
    path.write_text(SYNTHETIC, encoding="utf-8")
    return path


def expect_raises(exception: Type[BaseException], func: Callable[[], object], what: str) -> None:
    try:
        func()
    except exception:
        return
    raise AssertionError(f"{what}: {exception.__name__} not raised")


def test_split_prefix_stops_at_first_match() -> None:
    prefix = _nb.split_prefix(SYNTHETIC, MARKER)
    assert "LIMIT" in prefix and "Part B" not in prefix and "AFTER_MARKER" not in prefix
    assert prefix.endswith("# %% [markdown]\n")  # the cell header before the marker is kept, the marker line itself is not
    expect_raises(ValueError, lambda: _nb.split_prefix(SYNTHETIC, r"^# # Part Z"), "missing marker")
    # first match wins even when a later line also matches: "# # Part " matches Part A first, so no code is kept
    assert "LIMIT" not in _nb.split_prefix(SYNTHETIC, r"^# # Part ")


def test_apply_substitutions_exactly_once() -> None:
    text = "a = 1\nb = 1\n"
    assert _nb.apply_substitutions(text, [("a = 1", "a = 5")]) == "a = 5\nb = 1\n"
    expect_raises(ValueError, lambda: _nb.apply_substitutions(text, [("= 1", "= 2")]), "two matches")
    expect_raises(ValueError, lambda: _nb.apply_substitutions(text, [("c = 1", "c = 2")]), "no match")
    assert _nb.apply_substitutions(text, [("a = 1", "a = 7"), ("a = 7", "a = 8")]) == "a = 8\nb = 1\n"  # applied in order


def test_run_prefix_namespace_and_environment(tmp: Path) -> None:
    path = make_notebook(tmp)
    cwd_before = Path.cwd()
    ns = _nb.run_prefix(path, MARKER, env={"NB_TEST_LIMIT": "4"})
    assert ns["LIMIT"] == 4 and ns["SQUARES"] == [0, 1, 4, 9]
    assert ns["double"](21) == 42 and ns["Box"].size == 4
    assert "AFTER_MARKER" not in ns, "code after the marker was executed"
    assert ns["CWD_NAME"] == "notebooks", "cwd is not the notebook folder"
    assert ns["BACKEND"] == "agg", ns["BACKEND"]
    assert ns["__from_cache__"] is False and ns["__prefix_seconds__"] >= 0.0
    assert Path.cwd() == cwd_before, "cwd not restored"
    assert "NB_TEST_LIMIT" not in os.environ, "env var not restored"
    ns_default = _nb.run_prefix(path, MARKER)
    assert ns_default["LIMIT"] == 3
    ns_cwd = _nb.run_prefix(path, MARKER, cwd=tmp)
    assert ns_cwd["CWD_NAME"] == tmp.name


def test_run_prefix_substitutions(tmp: Path) -> None:
    path = make_notebook(tmp)
    ns = _nb.run_prefix(path, MARKER, substitutions=[('"3"', '"6"'), ("return 2 * x", "return 3 * x")])
    assert ns["LIMIT"] == 6 and ns["double"](2) == 6
    assert "6" not in path.read_text(encoding="utf-8").split("NB_TEST_LIMIT")[1][:12], "the file on disk must not change"
    expect_raises(ValueError, lambda: _nb.run_prefix(path, MARKER, substitutions=[("this text is absent", "x")]), "absent target")
    expect_raises(ValueError, lambda: _nb.run_prefix(path, MARKER, substitutions=[("LIMIT", "N")]), "ambiguous target")
    # a target that only occurs after the marker is not in the prefix: it must raise too
    expect_raises(ValueError, lambda: _nb.run_prefix(path, MARKER, substitutions=[("must not exist", "x")]), "target after the marker")


def test_run_prefix_rejects_ipynb(tmp: Path) -> None:
    fake = tmp / "x.ipynb"
    fake.write_text("{}", encoding="utf-8")
    expect_raises(ValueError, lambda: _nb.run_prefix(fake, MARKER), "ipynb")
    expect_raises(ValueError, lambda: _nb.load_defs(fake, ["x"]), "ipynb")


def test_run_prefix_cache(tmp: Path) -> None:
    path = make_notebook(tmp)
    cache = tmp / "cache"
    first = _nb.run_prefix(path, MARKER, env={"NB_TEST_LIMIT": "5"}, cache_dir=cache, cache_tag="t")
    assert first["__from_cache__"] is False and len(list(cache.glob("*.pkl"))) == 1
    second = _nb.run_prefix(path, MARKER, env={"NB_TEST_LIMIT": "5"}, cache_dir=cache, cache_tag="t")
    assert second["__from_cache__"] is True
    assert second["SQUARES"] == first["SQUARES"] and second["TABLE"] == {"a": 1, "b": 2}
    assert second["double"](4) == 8 and second["Box"].size == 4, "functions and classes are rebuilt on a cache hit"
    third = _nb.run_prefix(path, MARKER, env={"NB_TEST_LIMIT": "5"}, substitutions=[("return 2 * x", "return 5 * x")], cache_dir=cache, cache_tag="t")
    assert third["__from_cache__"] is False and len(list(cache.glob("*.pkl"))) == 2, "other substitutions, other cache key"
    refreshed = _nb.run_prefix(path, MARKER, env={"NB_TEST_LIMIT": "5"}, cache_dir=cache, cache_tag="t", refresh=True)
    assert refreshed["__from_cache__"] is False


def test_load_defs(tmp: Path) -> None:
    path = make_notebook(tmp)
    source = _nb.load_defs(path, ["double", "Box", "LIMIT"])
    assert source.index("LIMIT") < source.index("def double") < source.index("class Box"), "file order"
    assert "SQUARES" not in source and "AFTER_MARKER" not in source
    namespace: dict = {"os": os}
    exec(source, namespace)
    assert namespace["double"](5) == 10 and namespace["Box"].size == 4 and namespace["LIMIT"] == 3
    # definitions after the stop marker of a prefix are reachable with load_defs
    after = _nb.load_defs(path, ["AFTER_MARKER"])
    assert "AFTER_MARKER" in after
    # tuple targets bring the whole statement
    pair: dict = {}
    exec(_nb.load_defs(path, ["B"]), pair)
    assert pair["A"] == 1 and pair["B"] == 2
    # repeated names: first, last, all
    assert 'LATER = "first"' in _nb.load_defs(path, ["LATER"]) and "second" not in _nb.load_defs(path, ["LATER"])
    assert 'LATER = "second"' in _nb.load_defs(path, ["LATER"], occurrence="last")
    both = _nb.load_defs(path, ["LATER"], occurrence="all")
    assert "first" in both and "second" in both
    # in-place updates of a container (X[key] = ...) count as definitions of X
    table: dict = {}
    exec(_nb.load_defs(path, ["TABLE"], occurrence="all"), table)
    assert table["TABLE"] == {"a": 1, "b": 2}
    expect_raises(KeyError, lambda: _nb.load_defs(path, ["double", "not_there"]), "missing name")
    expect_raises(ValueError, lambda: _nb.load_defs(path, ["double"], occurrence="middle"), "bad occurrence")


def test_exec_defs_into_namespace(tmp: Path) -> None:
    path = make_notebook(tmp)
    ns = _nb.run_prefix(path, MARKER)
    assert "AFTER_MARKER" not in ns
    _nb.exec_defs(ns, path, ["AFTER_MARKER"])
    assert ns["AFTER_MARKER"] == "must not exist"


def test_output_dir_follows_sample_rule() -> None:
    sample_env = {"MARKOV_RAW_DATA_DIR": "../data/sample"}
    full_env = {"MARKOV_RAW_DATA_DIR": "../data/01_raw"}
    assert _nb.is_sample_run(sample_env) and not _nb.is_sample_run(full_env)
    assert _nb.output_dir(sample_env, create=False) == REPO_ROOT / "data" / "sample" / "02_interim" / "revision_nov"
    assert _nb.output_dir(full_env, create=False) == REPO_ROOT / "data" / "02_interim" / "revision_nov"
    assert _nb.is_sample_run({"MARKOV_RAW_DATA_DIR": "../data/../data/sample"}), "the comparison resolves paths, like the notebook"


def test_real_notebook_marker_and_defs_are_present() -> None:
    """The markers and names the review scripts rely on exist in the real notebook (read as text, never run)."""
    text = _nb.MARKOV_PY.read_text(encoding="utf-8")
    prefix = _nb.split_prefix(text, r"^# # Part D\. Estimation")
    assert "def run_chain(" in prefix and "def auxiliary_class_panel(" in prefix and "def credibility_estimate(" not in prefix
    source = _nb.load_defs(_nb.MARKOV_PY, ["credibility_estimate", "row_variance_components", "TRANSIENT_IDX"])
    assert "def credibility_estimate(" in source and "TRANSIENT_IDX =" in source


def run_all() -> int:
    plain: List[Tuple[str, Callable[[], None]]] = [
        ("split_prefix", test_split_prefix_stops_at_first_match),
        ("apply_substitutions", test_apply_substitutions_exactly_once),
        ("output_dir", test_output_dir_follows_sample_rule),
        ("real notebook names", test_real_notebook_marker_and_defs_are_present),
    ]
    with_tmp: List[Tuple[str, Callable[[Path], None]]] = [
        ("run_prefix namespace", test_run_prefix_namespace_and_environment),
        ("run_prefix substitutions", test_run_prefix_substitutions),
        ("run_prefix rejects ipynb", test_run_prefix_rejects_ipynb),
        ("run_prefix cache", test_run_prefix_cache),
        ("load_defs", test_load_defs),
        ("exec_defs", test_exec_defs_into_namespace),
    ]
    for name, func in plain:
        func()
        print(f"ok  {name}")
    for name, func_tmp in with_tmp:
        with tempfile.TemporaryDirectory() as tmp:
            func_tmp(Path(tmp))
        print(f"ok  {name}")
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
