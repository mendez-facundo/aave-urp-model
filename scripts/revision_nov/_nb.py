"""Loader that reuses jupytext (py:percent) notebook code without editing or duplicating it.

Used by the November review scripts (``scripts/revision_nov``). The notebooks are plain ``.py`` files written with
jupytext, so their top-level code can be executed or parsed directly:

* ``run_prefix`` executes the notebook source up to (not including) the first line that matches a marker regex, with
  optional in-memory string substitutions (the notebook file is never touched), a headless matplotlib backend, no-op
  ``plt.show`` / ``display`` and the notebook folder as working directory. It returns the namespace of the run.
* ``load_defs`` extracts top-level function, class and assignment definitions by name (through ``ast``) and returns their
  source, to be executed inside an existing namespace: it is how the code of the cells after the prefix is reused.
* ``output_dir`` gives the folder of the review outputs (full run or sample run, following the notebook's own
  ``IS_SAMPLE_RUN`` rule) and ``run_prefix`` can cache the heavy objects of a prefix in ``<output_dir>/_cache``.

Nothing here reads an ``.ipynb`` file, touches the network or prints secrets.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import pickle
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
MARKOV_PY = NOTEBOOKS_DIR / "py" / "02_markov_calibration.py"
OUTPUT_SUBDIR = "revision_nov"

# The notebook's own defaults (Section 1): the raw folder comes from MARKOV_RAW_DATA_DIR, relative to the notebooks folder.
DEFAULT_RAW_DATA_DIR = "../data/01_raw"
SAMPLE_DATA_DIR = "../data/sample"


# ---------------------------------------------------------------------------------------------------------------------
# Source handling
# ---------------------------------------------------------------------------------------------------------------------


def split_prefix(text: str, stop_before: str) -> str:
    """Source text up to (not including) the first line that matches the regex ``stop_before``."""
    pattern = re.compile(stop_before)
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if pattern.search(line.rstrip("\r\n")):
            return "".join(lines[:index])
    raise ValueError(f"No line matches the stop marker {stop_before!r}.")


def apply_substitutions(text: str, substitutions: Iterable[tuple[str, str]]) -> str:
    """Replace each ``old`` by ``new`` in ``text``; every ``old`` must occur exactly once (else ``ValueError``)."""
    for old, new in substitutions:
        count = text.count(old)
        if count != 1:
            raise ValueError(f"Substitution target must match exactly once, found {count} times: {old!r}")
        text = text.replace(old, new)
    return text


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
    """Execute ``load_defs(...)`` inside ``namespace`` (the namespace returned by ``run_prefix``) and return it."""
    exec(compile(load_defs(py_path, names, occurrence), f"<defs of {Path(py_path).name}>", "exec"), namespace)
    return namespace


# ---------------------------------------------------------------------------------------------------------------------
# Output folder
# ---------------------------------------------------------------------------------------------------------------------


def _raw_dir(env: Mapping[str, str] | None) -> str:
    source = os.environ if env is None else {**os.environ, **env}
    return source.get("MARKOV_RAW_DATA_DIR", DEFAULT_RAW_DATA_DIR)


def is_sample_run(env: Mapping[str, str] | None = None) -> bool:
    """The notebook's ``IS_SAMPLE_RUN``: ``MARKOV_RAW_DATA_DIR`` (relative to ``notebooks/``) resolves to ``data/sample``."""
    raw = (NOTEBOOKS_DIR / _raw_dir(env)).resolve()
    return raw == (NOTEBOOKS_DIR / SAMPLE_DATA_DIR).resolve()


def output_dir(env: Mapping[str, str] | None = None, create: bool = True) -> Path:
    """``data/02_interim/revision_nov`` on full runs, ``data/sample/02_interim/revision_nov`` on sample runs."""
    base = REPO_ROOT / "data" / "sample" / "02_interim" if is_sample_run(env) else REPO_ROOT / "data" / "02_interim"
    path = base / OUTPUT_SUBDIR
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------------------------------------

_SKIP_TYPES = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, type, types.GeneratorType)


@contextlib.contextmanager
def _patched_environment(env: Mapping[str, str] | None, cwd: Path):
    """Set env vars and cwd, force Agg, make ``plt.show`` and ``IPython.display.display`` no-ops; restore everything on exit."""
    saved_env = {key: os.environ.get(key) for key in (env or {})}
    saved_cwd = Path.cwd()
    saved_path = list(sys.path)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    saved_show = plt.show
    plt.show = lambda *args, **kwargs: None  # type: ignore[assignment]
    saved_display = None
    try:
        import IPython.display as ipython_display

        saved_display = ipython_display.display
        ipython_display.display = lambda *args, **kwargs: None  # type: ignore[assignment]
    except ImportError:  # the notebooks need IPython; a synthetic test file may not
        ipython_display = None
    try:
        for key, value in (env or {}).items():
            os.environ[key] = str(value)
        os.chdir(cwd)
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        yield
    finally:
        os.chdir(saved_cwd)
        sys.path[:] = saved_path
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        plt.show = saved_show  # type: ignore[assignment]
        plt.close("all")
        if ipython_display is not None and saved_display is not None:
            ipython_display.display = saved_display  # type: ignore[assignment]


def _cache_path(cache_dir: Path, py_path: Path, stop_before: str, substitutions: Sequence[tuple[str, str]], env: Mapping[str, str] | None, tag: str) -> Path:
    """Cache file name: a hash of the data folder, the notebook file, the stop marker, the substitutions and a free tag."""
    raw = (NOTEBOOKS_DIR / _raw_dir(env)).resolve()
    payload = {
        "raw_dir": str(raw),
        "py": str(py_path.resolve()),
        "py_mtime_ns": py_path.stat().st_mtime_ns,
        "stop_before": stop_before,
        "substitutions": [list(pair) for pair in substitutions],
        "tag": tag,
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"prefix_{raw.parent.name}_{raw.name}_{tag or 'default'}_{digest}.pkl"


def _picklable_items(namespace: dict[str, Any]) -> dict[str, bytes]:
    """Serialise, one by one, the data objects of a namespace (functions, classes, modules and figures are skipped)."""
    out: dict[str, bytes] = {}
    for name, value in namespace.items():
        if name.startswith("__") or isinstance(value, _SKIP_TYPES):
            continue
        if type(value).__module__.startswith("matplotlib"):
            continue
        try:
            out[name] = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:  # noqa: BLE001 - anything that does not pickle is simply not cached
            continue
    return out


def _exec_statements(tree: ast.Module, namespace: dict[str, Any], kinds: tuple[type, ...], label: str) -> None:
    body = [node for node in tree.body if isinstance(node, kinds)]
    exec(compile(ast.Module(body=body, type_ignores=[]), label, "exec"), namespace)


def run_prefix(
    py_path: str | Path,
    stop_before: str,
    substitutions: Sequence[tuple[str, str]] = (),
    env: Mapping[str, str] | None = None,
    *,
    cwd: str | Path | None = None,
    echo: bool = False,
    cache_dir: str | Path | None = None,
    cache_tag: str = "",
    refresh: bool = False,
) -> dict[str, Any]:
    """Execute a py:percent notebook up to the first line matching ``stop_before`` and return its namespace.

    ``substitutions`` are ``(old, new)`` strings applied in memory to the kept source; each ``old`` must match exactly once.
    ``env`` is set (and restored) around the run; ``cwd`` defaults to the notebook folder (``py_path`` is
    ``<notebooks>/py/<nb>.py``, so ``<notebooks>``). ``plt.show`` and ``display`` do nothing and matplotlib uses Agg. The
    notebook's own prints are swallowed unless ``echo`` is true.

    With ``cache_dir`` the picklable data objects of the namespace are stored there after a run and reused by later calls
    with the same data folder, notebook file, marker, substitutions and ``cache_tag`` (or ``refresh=True`` to rebuild). A cache
    hit re-executes only the imports and the function / class definitions of the prefix and restores the data, so it is
    much faster but the namespace holds no objects other than data, functions and classes. The namespace carries
    ``__prefix_seconds__`` (the time of the executed run, or of the load on a cache hit) and ``__from_cache__``.
    """
    path = Path(py_path)
    run_cwd = Path(cwd) if cwd is not None else path.parent.parent
    source = apply_substitutions(split_prefix(_read_py(path), stop_before), substitutions)
    tree = ast.parse(source, filename=str(path))
    namespace: dict[str, Any] = {"__name__": "__nb_prefix__"}
    cache_file = _cache_path(Path(cache_dir), path, stop_before, substitutions, env, cache_tag) if cache_dir is not None else None
    started = time.perf_counter()

    with _patched_environment(env, run_cwd):
        if cache_file is not None and cache_file.exists() and not refresh:
            with cache_file.open("rb") as handle:
                stored: dict[str, bytes] = pickle.load(handle)
            with contextlib.redirect_stdout(io.StringIO()):
                _exec_statements(tree, namespace, (ast.Import, ast.ImportFrom), str(path))
            namespace.update({name: pickle.loads(blob) for name, blob in stored.items()})
            with contextlib.redirect_stdout(io.StringIO()):
                _exec_statements(tree, namespace, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef), str(path))
            namespace["__from_cache__"] = True
        else:
            sink = sys.stdout if echo else io.StringIO()
            with contextlib.redirect_stdout(sink):
                exec(compile(source, str(path), "exec"), namespace)
            namespace["__from_cache__"] = False
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                with cache_file.open("wb") as handle:
                    pickle.dump(_picklable_items(namespace), handle, protocol=pickle.HIGHEST_PROTOCOL)
    namespace["__prefix_seconds__"] = time.perf_counter() - started
    return namespace
