"""Regression check of the notebook exports against a baseline copy.

Compares every CSV of the baseline folder with the file of the same name in the
current folder, on the columns that both have. New files and new columns are
listed and allowed; a missing file, a missing column, a different number of
rows or a different value in a common column is a failure.

Usage (from the repository root):
    venv/Scripts/python.exe scripts/compare_exports.py
    venv/Scripts/python.exe scripts/compare_exports.py --only markov_ --atol 1e-9
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURRENT = REPO_ROOT / "data" / "02_interim"
DEFAULT_BASELINE = DEFAULT_CURRENT / "_baseline_fase3"


def compare_columns(base: pd.Series, new: pd.Series, atol: float, rtol: float) -> tuple[bool, str]:
    """Return (equal, detail) for one common column."""
    if pd.api.types.is_numeric_dtype(base) and pd.api.types.is_numeric_dtype(new):
        left, right = base.to_numpy(dtype=float), new.to_numpy(dtype=float)
        if np.allclose(left, right, atol=atol, rtol=rtol, equal_nan=True):
            return True, ""
        both = np.isfinite(left) & np.isfinite(right)
        max_diff = float(np.abs(left[both] - right[both]).max()) if both.any() else float("nan")
        n_diff = int((~np.isclose(left, right, atol=atol, rtol=rtol, equal_nan=True)).sum())
        return False, f"{n_diff} rows differ, max abs diff {max_diff:.3e}"
    left = base.astype("string").fillna("<NA>")
    right = new.astype("string").fillna("<NA>")
    n_diff = int((left.to_numpy() != right.to_numpy()).sum())
    return n_diff == 0, f"{n_diff} rows differ" if n_diff else ""


def compare_file(base_path: Path, new_path: Path, atol: float, rtol: float) -> tuple[bool, list[str]]:
    """Compare one export with its baseline; return (ok, messages)."""
    base = pd.read_csv(base_path, low_memory=False)
    new = pd.read_csv(new_path, low_memory=False)
    messages: list[str] = []
    ok = True
    missing = [column for column in base.columns if column not in new.columns]
    added = [column for column in new.columns if column not in base.columns]
    if missing:
        ok = False
        messages.append(f"columns removed: {missing}")
    if added:
        messages.append(f"columns added (allowed): {added}")
    if len(base) != len(new):
        return False, messages + [f"rows: baseline {len(base):,}, current {len(new):,}"]
    for column in base.columns:
        if column in missing:
            continue
        equal, detail = compare_columns(base[column], new[column], atol, rtol)
        if not equal:
            ok = False
            messages.append(f"column '{column}': {detail}")
    return ok, messages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--only", type=str, default="", help="Compare only the files whose name starts with this prefix.")
    parser.add_argument("--atol", type=float, default=1e-9)
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args()

    baseline_files = sorted(path for path in args.baseline.glob("*.csv") if path.name.startswith(args.only))
    if not baseline_files:
        print(f"No baseline CSV found in {args.baseline} (prefix '{args.only}').")
        return 2
    failures = 0
    for base_path in baseline_files:
        new_path = args.current / base_path.name
        if not new_path.exists():
            failures += 1
            print(f"FAIL  {base_path.name}: missing in {args.current}")
            continue
        ok, messages = compare_file(base_path, new_path, args.atol, args.rtol)
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'}  {base_path.name}" + ("" if not messages else ": " + "; ".join(messages)))
    baseline_names = {path.name for path in args.baseline.glob("*.csv")}
    new_files = sorted(path.name for path in args.current.glob("*.csv") if path.name not in baseline_names and path.name.startswith(args.only))
    if new_files:
        print(f"new files (allowed): {new_files}")
    print(f"{len(baseline_files) - failures}/{len(baseline_files)} baseline exports unchanged in their common columns.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
