"""Plain-assert checks of scripts/revision_nov/r5_credibility_parallel.py (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_revision_nov_ecl.py

They use synthetic frames and the notebook source text only (no notebook run, no data files, no out-of-time columns).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "revision_nov"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import r5_credibility_parallel as r5  # noqa: E402
from _nb import apply_substitutions, split_prefix  # noqa: E402


def test_substitutions_hit_the_notebook_once() -> None:
    text = split_prefix(r5.NOTEBOOK_04.read_text(encoding="utf-8"), r5.STOP_BEFORE)
    assert r5.substitutions_for("k3000") == []
    out = apply_substitutions(text, r5.substitutions_for("wallets"))
    assert 'CREDIBILITY_PATH = INTERIM_DATA_DIR / "markov_credibility_wallets_not_for_prod.csv"' in out
    assert '"bs_wallets"})' in out and out != text


def _synthetic_raw(k: float, z_flagged: float) -> pd.DataFrame:
    rows = []
    n_by_class = {"A": 100.0, "B": 0.0, "C": 300.0}
    for cls, n in n_by_class.items():
        p_emp = np.full(7, np.nan) if n == 0 else np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]) if cls == "A" else np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.05, 0.05])
        total = np.array([100 * np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]), 300 * np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.05, 0.05])]).sum(axis=0)
        p_col = total / total.sum()
        row = {"scenario": "s", "class": cls, "state": "S6", "n": n, "k": k, "z": z_flagged if n > 0 else 0.0, "vhm_nonpositive": True}
        row.update({f"p_emp_S{i + 1}": p_emp[i] for i in range(7)})
        row.update({f"p_col_S{i + 1}": p_col[i] for i in range(7)})
        rows.append(row)
    return pd.DataFrame(rows)


def test_check_vhm_rows_wallets_and_k3000() -> None:
    info = r5.check_vhm_rows(_synthetic_raw(float("inf"), 0.0), "wallets")
    assert info["n_flagged_rows"] == 3 and info["all_z_zero"] and info["pooled_gap"] < 1e-12
    info = r5.check_vhm_rows(_synthetic_raw(3000.0, 0.1), "k3000")
    assert info["z_positive_where_n_positive"] and not info["all_z_zero"]
    assert info["cells_without_transitions"] == []


def test_pd30_from_matrices() -> None:
    daily = np.eye(7)
    rng = np.random.default_rng(0)
    for i in range(1, 6):
        row = rng.random(7)
        daily[i] = row / row.sum()
    p30 = np.linalg.matrix_power(daily, 30)
    rows = []
    for name, m in (("P", daily), ("P30", p30)):
        for i, a in enumerate(r5.STATES_ALL):
            for j, b in enumerate(r5.STATES_ALL):
                rows.append({"scenario": "s", "profile": "A", "matrix": name, "from_state": a, "to_state": b, "value": m[i, j]})
    pd30 = pd.DataFrame({"scenario": "s", "profile": "A", "state": r5.STATES_TRANSIENT, "pd30": p30[1:6, 6]})
    assert r5.check_pd30_from_matrices(pd.DataFrame(rows), pd30) < 1e-14


def test_side_by_side_ratio() -> None:
    def frame(scale: float) -> pd.DataFrame:
        rows = [
            {"scenario": "s", "profile": "A", "lgd": "LGD1", "state": st, "pd30": 0.1 * scale, "ecl_over_ead_bp": 2.0 * scale if st != "S3" else 0.0}
            for st in r5.STATES_TRANSIENT + ["S2-S6", "S7", "ALL"]
        ]
        return pd.DataFrame(rows)

    side = r5.side_by_side({"k3000": frame(1.0), "wallets": frame(1.5)}, {})
    assert len(side) == 6 and set(side["state"]) == set(r5.STATES_TRANSIENT + ["S2-S6"])
    assert np.allclose(side.loc[side["state"] == "S2", "ratio"], 1.5)
    assert side.loc[side["state"] == "S3", "ratio"].isna().all()


def main() -> int:
    tests = {k: v for k, v in globals().items() if k.startswith("test_") and callable(v)}
    failures = 0
    for name, fn in tests.items():
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
