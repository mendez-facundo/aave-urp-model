"""Consistency check of the four tracked notebooks and their jupytext pairs.

For each ``notebooks/<name>.ipynb`` with its pair ``notebooks/py/<name>.py`` it checks:

  (a) the cell types and the (stripped) sources are identical between the pair;
  (b) every non-empty code cell has an execution count and the counts are 1..n in order;
  (c) no output of type ``error``;
  (d) no Python warning in the outputs (a stderr line matching ``\\w+Warning:``; the lines of the project logger,
      ``INFO | name | ...`` and ``WARNING | name | ...``, are allowed);
  (e) no absolute local path (``X:\\Users\\...`` with one or two backslashes, ``/Users/...``, ``/home/...``) in the cell
      sources or the text outputs;
  (f) none of the words tutor, supervisor, advisor (whole word, case-insensitive) in the cell sources or the text outputs;
  (g) no citation of the private working files (``docs/decisions.md``, ``docs/internal/``, ``docs/spikes/``), which are
      not part of the public repository, in the cell sources or the text outputs.

Text outputs are the stream text plus the ``text/plain`` and ``text/html`` data. ``--no-outputs`` skips (b), (c), (d)
and the output part of (e), (f) and (g), for a notebook whose code was just edited and not yet re-run.

Usage (from the repository root):
    venv/Scripts/python.exe scripts/check_notebooks.py
    venv/Scripts/python.exe scripts/check_notebooks.py --no-outputs
    venv/Scripts/python.exe scripts/check_notebooks.py --only 02_markov_calibration

Exit code 1 if any check fails, 0 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import jupytext

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
PY_DIR = NOTEBOOKS_DIR / "py"
NOTEBOOK_NAMES = ["01_eda_market_data", "02_markov_calibration", "03_evt_gpd_fitting", "04_ecl_urp_results"]

WARNING_LINE = re.compile(r"\w+Warning:")
LOGGER_LINE = re.compile(r"^\s*(INFO|WARNING|DEBUG|ERROR|CRITICAL)\s*\|")
ABSOLUTE_PATH = re.compile(r"[A-Za-z]:\\{1,2}Users\\|/Users/|/home/")
FORBIDDEN_WORDS = re.compile(r"\b(tutor|supervisor|advisor)\b", re.IGNORECASE)
PRIVATE_FILES = re.compile(r"docs/(decisions\.md|internal/|spikes/)")
MAX_REPORTED = 8  # problems reported per check and notebook


def as_text(source: Any) -> str:
    return "".join(source) if isinstance(source, list) else str(source)


def output_texts(cell: dict[str, Any]) -> list[tuple[str, str]]:
    """(kind, text) pairs of the text outputs of a code cell: stream text, ``text/plain`` and ``text/html``."""
    texts: list[tuple[str, str]] = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            texts.append((f"stream:{output.get('name', '?')}", as_text(output.get("text", ""))))
        data = output.get("data", {})
        for mime in ("text/plain", "text/html"):
            if mime in data:
                texts.append((mime, as_text(data[mime])))
    return texts


def snippet(line: str, width: int = 90) -> str:
    line = line.strip()
    return line if len(line) <= width else line[: width - 3] + "..."


def scan_lines(text: str, pattern: re.Pattern[str]) -> list[str]:
    return [snippet(line) for line in text.splitlines() if pattern.search(line)]


def check_notebook(name: str, check_outputs: bool) -> list[str]:
    """Problems found in one notebook (empty if everything passes)."""
    ipynb_path = NOTEBOOKS_DIR / f"{name}.ipynb"
    py_path = PY_DIR / f"{name}.py"
    for path in (ipynb_path, py_path):
        if not path.exists():
            return [f"missing file: {path.relative_to(REPO_ROOT)}"]
    problems: list[str] = []

    paired = jupytext.read(py_path)["cells"]
    cells = json.loads(ipynb_path.read_text(encoding="utf-8"))["cells"]

    # (a) the pair is in sync
    if len(paired) != len(cells):
        problems.append(f"(a) cell count differs: py {len(paired)}, ipynb {len(cells)}")
    else:
        for index, (left, right) in enumerate(zip(paired, cells), start=1):
            if left["cell_type"] != right["cell_type"]:
                problems.append(f"(a) cell {index}: type py={left['cell_type']} ipynb={right['cell_type']}")
            elif as_text(left["source"]).strip() != as_text(right["source"]).strip():
                problems.append(f"(a) cell {index} ({right['cell_type']}): source differs between the pair")

    def add(code: str, index: int, kind: str, lines: list[str]) -> None:
        for line in lines[:MAX_REPORTED]:
            problems.append(f"({code}) cell {index} [{kind}]: {line}")

    # (e), (f), (g) on the sources
    for index, cell in enumerate(cells, start=1):
        source = as_text(cell["source"])
        add("e", index, "source", scan_lines(source, ABSOLUTE_PATH))
        add("f", index, "source", scan_lines(source, FORBIDDEN_WORDS))
        add("g", index, "source", scan_lines(source, PRIVATE_FILES))

    if check_outputs:
        counts: list[tuple[int, Any]] = []
        for index, cell in enumerate(cells, start=1):
            if cell["cell_type"] != "code":
                continue
            if as_text(cell["source"]).strip():
                counts.append((index, cell.get("execution_count")))
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":  # (c)
                    problems.append(f"(c) cell {index}: error output {output.get('ename', '?')}: {snippet(str(output.get('evalue', '')))}")
            for kind, text in output_texts(cell):
                if kind == "stream:stderr":  # (d)
                    warnings = [snippet(line) for line in text.splitlines() if WARNING_LINE.search(line) and not LOGGER_LINE.match(line)]
                    add("d", index, kind, warnings)
                add("e", index, kind, scan_lines(text, ABSOLUTE_PATH))
                add("f", index, kind, scan_lines(text, FORBIDDEN_WORDS))
                add("g", index, kind, scan_lines(text, PRIVATE_FILES))
        # (b) execution counts 1..n in order
        missing = [index for index, count in counts if count is None]
        if missing:
            problems.append(f"(b) {len(missing)} non-empty code cells without execution count, first cells: {missing[:MAX_REPORTED]}")
        else:
            wrong = [(index, count) for position, (index, count) in enumerate(counts, start=1) if count != position]
            if wrong:
                shown = ", ".join(f"cell {index} has {count}" for index, count in wrong[:MAX_REPORTED])
                problems.append(f"(b) execution counts are not 1..{len(counts)} in order ({len(wrong)} off): {shown}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-outputs", action="store_true", help="skip checks (b), (c), (d) and the output part of (e), (f) and (g)")
    parser.add_argument("--only", nargs="*", metavar="NAME", help="check only these notebooks (default: the four tracked ones)")
    args = parser.parse_args()

    names = args.only if args.only else NOTEBOOK_NAMES
    failed = 0
    details: list[str] = []
    for name in names:
        problems = check_notebook(name, check_outputs=not args.no_outputs)
        status = "OK  " if not problems else "FAIL"
        print(f"{status} {name}: {len(problems)} problem(s)")
        if problems:
            failed += 1
            details.extend(f"  {name}: {problem}" for problem in problems)
    if details:
        print("\nProblems:")
        print("\n".join(details))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
