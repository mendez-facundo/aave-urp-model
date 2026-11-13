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


# ---------------------------------------------------------------------------------------------------------------------
# Task 7 (r7_small_fixes)
# ---------------------------------------------------------------------------------------------------------------------
import r7_small_fixes as r7  # noqa: E402


def test_r7_tau_weights_sum_to_one_and_zero_pd() -> None:
    f = np.array([0.0, 0.01, 0.02, 0.03] + [0.0] * 26)
    w, zero = r7.conditional_weights(f)
    assert not zero and abs(w.sum() - 1.0) < 1e-15 and np.allclose(w, f / f.sum())
    w0, zero0 = r7.conditional_weights(np.zeros(30))  # PD = 0: all the mass on tau = 1, as the notebook
    assert zero0 and w0[0] == 1.0 and w0.sum() == 1.0


def test_r7_right_order_is_not_the_wrong_order() -> None:
    sigma = np.linspace(2.0, 1.0, 30)  # decaying volatility path
    w, _ = r7.conditional_weights(np.linspace(1.0, 0.1, 30))

    def lgd(s: float) -> float:  # convex in sigma (kinked), like the LGD of a tail average
        return max(0.0, 0.5 * s - 0.8)

    right = float(r7.lgd_weighted_then_average(np.array([lgd(x) for x in sigma])[None, :], w)[0])
    wrong = r7.lgd_at_mean_sigma(lgd, sigma, w)
    assert right > wrong + 1e-6, "Jensen: average of LGD(sigma_tau) must exceed LGD(average sigma) for a convex LGD."


def test_r7_notebook_lgd7_tau_averages_lgd_not_sigma() -> None:
    text = r5.NOTEBOOK_04.read_text(encoding="utf-8")
    assert "lgd_by_tau[:, tau_idx] = lgd_tail_average(hf_entry_v1, lt_w, lb_w, collateral_retention_nodes(valuation, matrices))" in text
    assert "lgd7_tau[mask] = lgd_by_tau[mask] @ weights" in text
    assert "weights = f[STATE_INDEX[state]] / total if total > 0" in text
    assert "sigma_paths[(scenario, asset)].mean" not in text and "@ sigma_paths" not in text  # sigma is never averaged before the LGD


def test_r7_per_asset_bonus_reduces_to_current_when_bonuses_are_equal() -> None:
    shares = np.array([[0.6, 0.4, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    hf, lt = np.array([1.0, 1.0]), np.array([0.8, 0.8])
    shock = np.tile(np.array([0.4, 0.5, 0.0, 0.0, 0.0]), (2, 1))
    lb_w = np.array([0.07, 0.05])
    current = np.maximum(0.0, 1.0 - hf / lt * (shares * (1 - shock)).sum(axis=1) / (1.0 + lb_w))
    same = r7.lgd_plug_in(hf, lt, r7.recovery_factor(shares, np.repeat(lb_w[:, None], 5, axis=1)), shock)
    assert np.allclose(same, current, atol=1e-15)
    diff_bonus = np.array([[0.05, 0.10, 0, 0, 0], [0.05, 0, 0, 0, 0]])  # wallet 0: collateral-weighted mean 0.07, wallet 1: 0.05
    per_asset = r7.lgd_plug_in(hf, lt, r7.recovery_factor(shares, diff_bonus), shock)
    assert np.isclose(per_asset[1], current[1], atol=1e-15) and per_asset[0] != current[0]
    nodes = np.vstack([np.linspace(0.3, 0.6, 7), np.linspace(0.4, 0.7, 7), np.zeros((3, 7))])
    tail = r7.lgd_tail_per_asset(hf, lt, r7.recovery_factor(shares, np.repeat(lb_w[:, None], 5, axis=1)), nodes)
    expected = np.maximum(0.0, 1.0 - (hf / lt)[:, None] * ((shares @ (1 - nodes)) / (1.0 + lb_w)[:, None])).mean(axis=1)
    assert np.allclose(tail, expected, atol=1e-15)


def test_r7_group_bonus_substitutions_hit_the_notebook_once() -> None:
    text = split_prefix(r5.MARKOV_PY.read_text(encoding="utf-8") if hasattr(r5, "MARKOV_PY") else r7.MARKOV_PY.read_text(encoding="utf-8"), r7.STOP_BEFORE_02)
    out = apply_substitutions(text, r7.LB_GROUP_SUBSTITUTIONS)
    assert "stable_lbusd=" in out and "other_lbusd=" in out and out != text
    compile(out, "<02 prefix with group bonuses>", "exec")


def test_r7_integrated_identity_and_s7_summary() -> None:
    row = {"scenario": "s", "profile": "A", "state": "S2-S6", "ead": 100.0, "pd30_ead_weighted": 0.1}
    for label, lgd in (("LGD1", 0.2), ("LGD2", 0.3), ("LGD3", 0.0)):
        row[f"{label}_lgd_ead_pd_weighted"] = lgd if lgd > 0 else np.nan
        row[f"{label}_ecl"] = 100.0 * 0.1 * lgd
    assert r7.identity_error(pd.DataFrame([row])) < 1e-15
    day_t = pd.DataFrame(
        {"scenario": "s", "profile": "A", "user_id": ["a", "b", "c"], "health_factor": [0.9, 1.2, 0.5], "s7_trigger": ["S7_hf", "S7_liquidation_call", "S7_hf"],
         "total_debt_usd": [100.0, 50.0, 80.0], "total_collateral_usd": [90.0, 100.0, 40.0]}
    )  # fmt: skip
    out = r7.s7_summary(day_t).iloc[0]
    assert out["n"] == 3 and out["n_hf_le_1_on_snapshot_t"] == 2 and out["n_only_liquidation_call_tm1"] == 1
    assert out["n_collateral_lt_debt"] == 2 and np.isclose(out["uncovered_usd"], 10.0 + 40.0) and out["debt_remaining_after_liquidation_usd"] == 50.0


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
