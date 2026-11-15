"""Plain-assert checks of the Phase 3 additions to notebooks/py/02_markov_calibration.py (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_fase3_markov.py

The functions are loaded from the notebook source text with ``tests/_nb.py`` (no notebook run, no data files, no
out-of-time columns); the inputs are synthetic frames.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import MARKOV_PY, exec_defs  # noqa: E402

PARTIAL_LIQUIDATION_NAMES = [
    "DATE_FORMAT", "HISTORY_DAYS", "POSITION_CLOSED", "POSITION_OPEN_ABOVE_BONUS", "POSITION_OPEN_BELOW_BONUS", "POSITION_OPEN_UNDERWATER",
    "POSITION_NO_BEFORE", "POSITION_AFTER_CATEGORIES", "PARTIAL_LIQ_MIN_DEBT_USD", "COVERED_SHARE_QUANTILES", "PARTIAL_LIQ_COLUMNS",
    "classify_position_after", "build_partial_liquidation_table", "validate_partial_liquidation_table", "share_pct", "partial_liquidation_summary",
]  # fmt: skip


def _namespace() -> dict[str, Any]:
    namespace: dict[str, Any] = {"pd": pd, "np": np}
    return exec_defs(namespace, MARKOV_PY, PARTIAL_LIQUIDATION_NAMES)


NS = _namespace()
classify = NS["classify_position_after"]
CLOSED, ABOVE, BELOW, UNDERWATER = NS["POSITION_CLOSED"], NS["POSITION_OPEN_ABOVE_BONUS"], NS["POSITION_OPEN_BELOW_BONUS"], NS["POSITION_OPEN_UNDERWATER"]


def test_closed_positions() -> None:
    assert classify(False, np.nan, np.nan, np.nan) == CLOSED  # absent from the snapshot of d + 1
    assert classify(True, 1.0, 500.0, 0.05) == CLOSED  # debt of exactly USD 1 is dust (<= 1)
    assert classify(True, 0.0, 0.0, np.nan) == CLOSED
    assert classify(True, 0.5, 0.0, np.nan) == CLOSED  # no collateral but no debt worth counting


def test_open_positions_by_collateral_to_debt() -> None:
    assert classify(True, 100.0, 120.0, 0.05) == ABOVE
    assert classify(True, 100.0, 105.0, 0.05) == ABOVE  # C/D = 1 + LB exactly is in the upper class
    assert classify(True, 100.0, 104.99, 0.05) == BELOW
    assert classify(True, 100.0, 100.0, 0.05) == BELOW  # C/D = 1 exactly is not underwater
    assert classify(True, 100.0, 99.99, 0.05) == UNDERWATER
    assert classify(True, 100.0, 0.0, np.nan) == UNDERWATER  # no collateral left: the bonus is not needed
    assert classify(True, 1.01, 0.5, 0.1) == UNDERWATER  # just above the dust level


def test_classify_rejects_missing_inputs() -> None:
    for args in ((True, np.nan, 10.0, 0.05), (True, 10.0, np.nan, 0.05), (True, 10.0, 20.0, np.nan)):
        try:
            classify(*args)
        except ValueError:
            continue
        raise AssertionError(f"classify_position_after{args} should raise ValueError.")


def _obs() -> pd.DataFrame:
    """Section 9.4 style observations: wallet w1 has two groups on day 1 and a call on day 3; w2 and w3 one call each."""
    base = {"scenario": "s", "collateral_symbols": "X", "has_before": True, "has_after": True, "profile_ab_before": False}
    rows = [
        dict(base, date="2024-01-10", user_id="w1", group="eth_core", n_calls=2, seized_usd=50.0, covered_usd=40.0, debt_before=100.0, collateral_before=120.0,
             hf_before=0.95, debt_after=60.0, collateral_after=70.0, profile_ab_before=True),
        dict(base, date="2024-01-10", user_id="w1", group="wbtc", n_calls=1, seized_usd=10.0, covered_usd=8.0, debt_before=100.0, collateral_before=120.0,
             hf_before=0.95, debt_after=60.0, collateral_after=70.0, profile_ab_before=True),
        dict(base, date="2024-01-12", user_id="w1", group="eth_core", n_calls=1, seized_usd=70.0, covered_usd=60.0, debt_before=60.0, collateral_before=50.0,
             hf_before=0.8, debt_after=10.0, collateral_after=5.0, profile_ab_before=True),
        dict(base, date="2024-01-11", user_id="w2", group="uni", n_calls=1, seized_usd=105.0, covered_usd=100.0, debt_before=100.0, collateral_before=110.0,
             hf_before=0.9, debt_after=np.nan, collateral_after=np.nan, has_after=False),
        dict(base, date="2024-01-14", user_id="w3", group="link", n_calls=1, seized_usd=10.0, covered_usd=5.0, debt_before=np.nan, collateral_before=np.nan,
             hf_before=np.nan, debt_after=20.0, collateral_after=40.0, has_before=False),
    ]
    return pd.DataFrame(rows)


def _after_lookup() -> pd.DataFrame:
    """The d + 1 snapshot values of the wallets that are present on d + 1 (w2 is absent)."""
    rows = [
        {"user_id": "w1", "date": pd.Timestamp("2024-01-10"), "hf_after": 0.9, "lb_w_after": 0.05},
        {"user_id": "w1", "date": pd.Timestamp("2024-01-12"), "hf_after": 0.4, "lb_w_after": 0.05},
        {"user_id": "w3", "date": pd.Timestamp("2024-01-14"), "hf_after": 1.2, "lb_w_after": 0.05},
    ]
    return pd.DataFrame(rows)


def _table() -> pd.DataFrame:
    return NS["build_partial_liquidation_table"](_obs(), _after_lookup(), pd.Timestamp("2024-01-16"))


def test_build_adds_up_groups() -> None:
    table = _table().set_index(["user_id", "date"])
    assert len(table) == 4  # w1 on two days (groups added up), w2, w3
    first = table.loc[("w1", "2024-01-10")]
    assert first["n_calls"] == 3 and first["n_groups"] == 2 and first["covered_usd"] == 48.0 and first["seized_usd"] == 60.0
    assert abs(first["covered_share"] - 0.48) < 1e-12
    assert list(NS["PARTIAL_LIQ_COLUMNS"]) == list(_table().columns)


def test_build_positions_and_flags() -> None:
    table = _table().set_index(["user_id", "date"])
    day1, day3, w2, w3 = table.loc[("w1", "2024-01-10")], table.loc[("w1", "2024-01-12")], table.loc[("w2", "2024-01-11")], table.loc[("w3", "2024-01-14")]
    assert day1["position_after"] == ABOVE and not day1["uncovered_flag"] and day1["uncovered_usd"] == 0.0 and day1["still_eligible_after"]  # 70 / 60 >= 1.05, HF 0.9
    assert day3["position_after"] == UNDERWATER and day3["uncovered_flag"] and day3["uncovered_usd"] == 5.0 and day3["uncovered_before"]  # 5 / 10, was 50 / 60
    assert not day1["uncovered_before"]
    assert w2["position_after"] == CLOSED and not w2["still_eligible_after"] and w2["covered_share"] == 1.0 and not w2["has_after"]
    assert w3["position_after"] == NS["POSITION_NO_BEFORE"] and np.isnan(w3["covered_share"]) and not w3["uncovered_flag"]


def test_build_sequence_fields() -> None:
    table = _table().set_index(["user_id", "date"])
    day1, day3, w2 = table.loc[("w1", "2024-01-10")], table.loc[("w1", "2024-01-12")], table.loc[("w2", "2024-01-11")]
    assert day1["n_liq_dates_wallet"] == 2 and day1["liq_date_rank"] == 1 and day3["liq_date_rank"] == 2
    assert day1["followed_by_liq"] and day1["next_liq_date"] == "2024-01-12" and day1["days_to_next_liq"] == 2.0
    assert not day3["followed_by_liq"] and pd.isna(day3["next_liq_date"]) and np.isnan(day3["days_to_next_liq"])
    assert day1["days_to_window_end"] == 5 and w2["days_to_window_end"] == 4  # window ends the day before t = 2024-01-16


def test_build_rejects_dates_at_or_after_t() -> None:
    try:
        NS["build_partial_liquidation_table"](_obs(), _after_lookup(), pd.Timestamp("2024-01-14"))  # w3's call is dated on t - 0
    except AssertionError:
        return
    raise AssertionError("A liquidation date at or after t must be rejected.")


def test_validate_accepts_and_rejects() -> None:
    validate = NS["validate_partial_liquidation_table"]
    table = _table()
    valuation = {"s": pd.Timestamp("2024-01-16")}
    validate(table, valuation)
    broken = table.copy()
    broken.loc[0, "position_after"] = CLOSED if broken.loc[0, "position_after"] != CLOSED else ABOVE
    for bad, dates in ((broken, valuation), (table, {"s": pd.Timestamp("2024-01-12")}), (pd.concat([table, table.iloc[:1]]), valuation)):
        try:
            validate(bad, dates)
        except AssertionError:
            continue
        raise AssertionError("The validation should have failed.")


def test_summary_counts() -> None:
    summary = NS["partial_liquidation_summary"](_table())
    covered, calls, position, repeat, uncovered = (summary[k].loc[("s", "all wallets")] for k in ("covered", "calls", "position", "repeat", "uncovered"))
    assert covered["wallet-days"] == 4 and covered["with snapshot before"] == 3 and covered["with a covered share"] == 3
    assert covered["p50"] == 1.0 and abs(covered[">= 99% (%)"] - 200 / 3) < 1e-9 and abs(covered["25-50% (%)"] - 100 / 3) < 1e-9  # shares 0.48, 1.0, 1.0 (w3 has no snapshot before)
    assert calls["1 call (%)"] == 75.0 and calls["3 or more (%)"] == 25.0 and calls["max calls"] == 3
    assert position["closed"] == 1 and position["open, C/D >= 1+LB"] == 1 and position["open, C/D < 1"] == 1 and position["open with HF <= 1 on d+1"] == 2
    assert repeat["wallets"] == 3 and repeat["wallet-days followed (%)"] == 25.0 and repeat["gap median"] == 2.0
    assert uncovered["uncovered on d+1"] == 1 and uncovered["2nd date"] == 1 and uncovered["1st date of the wallet"] == 0 and uncovered["already uncovered on d"] == 1
    assert uncovered["uncovered USD"] == 5.0 and uncovered["wallet-days with both snapshots"] == 2
    ab = summary["covered"].loc[("s", "A/B wallets")]
    assert ab["wallet-days"] == 2  # only w1 was profile A or B


FOLLOWED_NAMES = [
    "MIN_DEBT_USD", "DUST_DEBT_USD", "LIQUIDATION_HF_THRESHOLD", "HF_STATE_BINS", "HF_STATE_LABELS", "STATE_ORDER", "TRANSIENT_STATES",
    "EXIT_CAUSES", "map_health_factor_to_state", "followed_outcome", "followed_state_label", "classify_exit_cause",
]  # fmt: skip
exec_defs(NS, MARKOV_PY, FOLLOWED_NAMES)
followed = NS["followed_outcome"]
EMPTY = np.array([], dtype="int64")
FIRST_ORIGIN, END_DAY = 10, 20  # last observation in the filter on day 10, t = day 20


def _snapshots(days: range, debt: float = 300.0, hf: float = 1.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    days_array = np.array(list(days), dtype="int64")
    return days_array, np.full(len(days_array), debt), np.full(len(days_array), hf)


def _follow(days, debt, hf, liq=EMPTY, repay=EMPTY, **kwargs) -> dict:
    return followed(days, debt, hf, np.asarray(liq, dtype="int64"), np.asarray(repay, dtype="int64"), FIRST_ORIGIN, END_DAY, **kwargs)


def test_followed_liquidation_first() -> None:
    result = _follow(*_snapshots(range(11, 21)), liq=[12, 17], repay=[15])
    assert result["outcome"] == "S7" and result["trigger"] == "liquidation_call" and result["followed_day"] == 13  # dated 12, arrives 13


def test_followed_hf_with_dust_is_not_s7() -> None:
    days, debt, hf = _snapshots(range(11, 21))
    debt[3], hf[3] = 50.0, 0.9  # day 14: HF <= 1 with a debt below USD 100
    result = _follow(days, debt, hf)
    assert result["outcome"] == "open" and result["dust_hf_le_1"] and result["followed_day"] == END_DAY
    assert NS["followed_state_label"](result["outcome"], result["debt_end"], result["hf_end"]) == "S4"  # HF 1.4 on t
    sensitivity = _follow(days, debt, hf, s7_min_debt_usd=0.0)  # every HF <= 1 counts
    assert sensitivity["outcome"] == "S7" and sensitivity["trigger"] == "hf" and sensitivity["followed_day"] == 14
    debt[3] = 100.0  # at the minimum the HF <= 1 is an S7
    assert _follow(days, debt, hf)["outcome"] == "S7"


def test_followed_repay_then_absent_is_s1() -> None:
    days, debt, hf = _snapshots(range(11, 16))  # present until day 15, absent from day 16
    result = _follow(days, debt, hf, repay=[15])
    assert result["outcome"] == "S1" and result["followed_day"] == 16 and result["trigger"] == ""
    assert _follow(days, debt, hf, repay=[])["outcome"] == "unobserved"  # absent without a repay
    days, debt, hf = _snapshots(range(11, 21))
    assert _follow(days, debt, hf, repay=[15])["outcome"] == "open"  # the debt after the repay is still above USD 1
    debt[5] = 1.0  # day 16: debt of exactly USD 1 after the repay
    assert _follow(days, debt, hf, repay=[15])["outcome"] == "S1"


def test_followed_same_interval_precedence() -> None:
    days, debt, hf = _snapshots(range(11, 21))
    debt[5], hf[5] = 200.0, 0.9  # day 16 snapshot: HF <= 1 with enough debt
    both = _follow(days, debt, hf, liq=[15])
    assert both["outcome"] == "S7" and both["trigger"] == "hf" and both["followed_day"] == 16  # the HF trigger, as in the chain
    days, debt, hf = _snapshots(range(11, 16))
    tie = _follow(days, debt, hf, liq=[15], repay=[15])  # liquidation and repay in the same interval, wallet absent on day 16
    assert tie["outcome"] == "S7" and tie["trigger"] == "liquidation_call" and tie["followed_day"] == 16


def test_followed_open_and_unobserved() -> None:
    days, debt, hf = _snapshots(range(11, 21))
    result = _follow(days, debt, hf)
    assert result["outcome"] == "open" and not result["dust_hf_le_1"] and result["followed_day"] == END_DAY
    days, debt, hf = _snapshots(range(11, 14))
    result = _follow(days, debt, hf)
    assert result["outcome"] == "unobserved" and result["followed_day"] == 13  # the last snapshot seen
    assert _follow(EMPTY, np.array([]), np.array([]))["followed_day"] == FIRST_ORIGIN
    gap = _follow(*_snapshots([13, 20]))  # absent in between without a repay, present on t
    assert gap["outcome"] == "open"


def test_followed_never_reads_t_or_later() -> None:
    days, debt, hf = _snapshots(range(11, 21))
    assert _follow(days, debt, hf, liq=[20, 25], repay=[20])["outcome"] == "open"  # events dated t or later are not read
    try:
        _follow(*_snapshots(range(11, 22)))
    except ValueError:
        return
    raise AssertionError("A snapshot after t must be rejected.")


def test_followed_state_labels() -> None:
    label = NS["followed_state_label"]
    assert label("S7", np.nan, np.nan) == "S7" and label("S1", np.nan, np.nan) == "S1" and label("unobserved", np.nan, np.nan) == "unobserved"
    assert label("open", 0.5, np.inf) == "open_debt_below_1"
    assert label("open", 1.0, 0.8) == "hf_le_1_dust"  # debt of exactly USD 1 has a state; HF <= 1 below the minimum is dust
    assert label("open", 500.0, 2.5) == "S2" and label("open", 500.0, 1.4) == "S4" and label("open", 500.0, 1.05) == "S6" and label("open", 500.0, 1.10) == "S5"
    try:
        label("closed", 1.0, 1.0)
    except ValueError:
        return
    raise AssertionError("An unknown outcome must be rejected.")


def test_exit_cause_order() -> None:
    classify = NS["classify_exit_cause"]
    present = np.array([False, True, True, True, True, True])
    debt = np.array([np.nan, 50.0, 500.0, 500.0, 500.0, 500.0])
    stable_ok = np.array([False, False, False, True, True, True])
    other = np.array([True, True, True, True, False, False])
    own = np.array([False, False, False, False, False, False])
    causes = classify(present, debt, stable_ok, other, own)
    assert list(causes) == ["out_of_snapshot", "debt_below_min", "debt_not_100pct_stable", "other_profile_label", "collateral_mix", "collateral_mix"]
    assert list(classify(np.array([True]), np.array([500.0]), np.array([True]), np.array([False]), np.array([True]))) == ["in_filter_UNEXPECTED"]
    assert list(classify(np.array([True]), np.array([100.0]), np.array([True]), np.array([True]), np.array([True]))) == ["in_filter_UNEXPECTED"]  # in its own filter: not a leaver


# --- Sections 17.6 and 17.7: binary event scores, Poisson-binomial interval, expected cumulative curve --------------------------------------
NS["T_IDX"], NS["OOS_WINDOW"] = 60, 30  # defaults read by assert_protected_stretch
exec_defs(
    NS, MARKOV_PY,
    ["binary_event_scores", "assert_protected_stretch", "poisson_binomial_pmf", "poisson_binomial_interval", "expected_cumulative_arrivals", "observed_cumulative_arrivals",
     "circular_block_indices", "identity_day_indices", "aggregate_drawn_days",
     "window_start_wallets", "drop_wallets", "removed_by_origin", "day1_states", "row_max_abs_difference", "is_material"],
)  # fmt: skip


def test_binary_event_scores() -> None:
    log_score, brier = NS["binary_event_scores"](np.array([0.2, 0.2, 0.9]), np.array([1, 0, 1]))
    assert np.allclose(log_score, [np.log(0.2), np.log(0.8), np.log(0.9)], rtol=0.0, atol=1e-15)
    assert np.allclose(brier, [0.64, 0.04, 0.01], rtol=0.0, atol=1e-15)
    assert (log_score <= 0.0).all()
    for bad_p, bad_y in ((np.array([0.0]), np.array([1])), (np.array([1.0]), np.array([0])), (np.array([0.5]), np.array([2])), (np.array([0.5, 0.5]), np.array([1]))):
        try:
            NS["binary_event_scores"](bad_p, bad_y)
        except ValueError:
            continue
        raise AssertionError("An invalid p or y must be rejected.")


def _brute_force_pmf(probabilities: np.ndarray) -> np.ndarray:
    """Distribution of the number of successes by enumerating the 2^n outcomes."""
    n = len(probabilities)
    pmf = np.zeros(n + 1)
    for outcome in range(2**n):
        bits = [(outcome >> i) & 1 for i in range(n)]
        pmf[sum(bits)] += np.prod([p if bit else 1.0 - p for p, bit in zip(probabilities, bits)])
    return pmf


def test_poisson_binomial_against_enumeration() -> None:
    probabilities = np.array([0.05, 0.3, 0.3, 0.7, 0.02, 0.5, 0.9, 0.11])
    pmf = NS["poisson_binomial_pmf"](probabilities)
    brute = _brute_force_pmf(probabilities)
    assert np.allclose(pmf, brute, rtol=0.0, atol=1e-14) and abs(pmf.sum() - 1.0) < 1e-12
    cdf = np.cumsum(brute)
    low, high = NS["poisson_binomial_interval"](probabilities)
    assert low == int(np.min(np.nonzero(cdf >= 0.05)[0])) and high == int(np.min(np.nonzero(cdf >= 0.95)[0]))
    assert cdf[low] >= 0.05 and (low == 0 or cdf[low - 1] < 0.05) and cdf[high] >= 0.95 and (high == 0 or cdf[high - 1] < 0.95)
    assert NS["poisson_binomial_interval"](np.array([])) == (0, 0)  # empty cohort
    assert NS["poisson_binomial_interval"](np.zeros(4)) == (0, 0)
    assert NS["poisson_binomial_interval"](np.ones(4)) == (4, 4)
    # identical probabilities: a binomial
    binomial = NS["poisson_binomial_pmf"](np.full(3, 0.5))
    assert np.allclose(binomial, [0.125, 0.375, 0.375, 0.125], rtol=0.0, atol=1e-15)


def test_expected_cumulative_arrivals_toy_chain() -> None:
    # states 0 (transient), 1 (absorbing event), 2 (absorbing other): P(0 -> 1) = 0.2, P(0 -> 2) = 0.1, stay 0.7
    daily = np.array([[0.7, 0.2, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    start = np.array([10.0, 0.0, 0.0])
    curve = NS["expected_cumulative_arrivals"](daily, start, 1, 5)
    survival = 0.7 ** np.arange(0, 5)  # probability of being in state 0 before day tau
    assert np.allclose(curve, 10.0 * np.cumsum(0.2 * survival), rtol=0.0, atol=1e-12)  # first arrivals only: S7 is absorbing
    assert (np.diff(curve) > 0).all() and curve[-1] < 10.0 * 2.0 / 3.0  # below the limit 0.2 / 0.3 of the wallets
    for tau in range(1, 6):
        assert np.isclose(curve[tau - 1], 10.0 * np.linalg.matrix_power(daily, tau)[0, 1], rtol=0.0, atol=1e-12)
    # a wallet that starts in the absorbing state has probability 1 from day 1 and never adds up to more than the cohort
    absorbed = NS["expected_cumulative_arrivals"](daily, np.array([0.0, 3.0, 0.0]), 1, 4)
    assert np.allclose(absorbed, 3.0, rtol=0.0, atol=1e-12)


def test_circular_block_indices() -> None:
    """Length 30, wrap-around, L = 1 is an i.i.d. draw, and every block is consecutive modulo 30."""
    draw = NS["circular_block_indices"]
    identity = NS["identity_day_indices"]
    n_days = 30
    rng = np.random.default_rng(20261118)
    for block_length in (1, 3, 5):
        indices = draw(n_days, block_length, 40, rng)
        assert indices.shape == (40, n_days)
        assert indices.min() >= 0 and indices.max() < n_days
        for row in indices:
            for start in range(0, n_days, block_length):
                block = row[start : start + block_length]
                if len(block) < 2:
                    continue
                assert np.all(np.diff(block.astype(int)) % n_days == 1), block
    # L = 1 consumes the same integers() calls as an i.i.d. draw of days
    rng_block, rng_iid = np.random.default_rng(7), np.random.default_rng(7)
    assert np.array_equal(draw(n_days, 1, 12, rng_block), rng_iid.integers(0, n_days, size=(12, n_days)))

    class _FixedStart:
        def integers(self, low: int, high: int, size: tuple[int, int]) -> np.ndarray:
            assert low == 0 and high == n_days
            return np.full(size, n_days - 2)  # a block that has to wrap

    wrapped = draw(n_days, 5, 1, _FixedStart())
    assert list(wrapped[0, :5]) == [28, 29, 0, 1, 2]
    assert list(identity(n_days)) == list(range(n_days))
    for bad in ((0, 1, 1), (30, 0, 1), (30, 1, 0)):
        try:
            draw(*bad, np.random.default_rng(0))
        except ValueError:
            continue
        raise AssertionError(f"A non-positive argument must be rejected: {bad}.")


def test_identity_draw_sums_each_day_once() -> None:
    """The identity indices reproduce the sum of the day tensor; a repeated day is added twice and the dropped day is not."""
    by_day = np.arange(30 * 5 * 7, dtype=float).reshape(30, 5, 7)
    identity = NS["identity_day_indices"](30)
    summed = NS["aggregate_drawn_days"](by_day, identity)
    assert summed.shape == (5, 7) and np.array_equal(summed, by_day.sum(axis=0))
    repeated = np.array([0, 0] + list(range(2, 30)))  # day 0 twice, day 1 dropped
    expected = by_day.sum(axis=0) + by_day[0] - by_day[1]
    assert np.array_equal(NS["aggregate_drawn_days"](by_day, repeated), expected)
    batch = np.vstack([identity, repeated])
    stacked = NS["aggregate_drawn_days"](by_day, batch)
    assert stacked.shape == (2, 5, 7)
    assert np.array_equal(stacked[0], by_day.sum(axis=0)) and np.array_equal(stacked[1], expected)


def test_observed_cumulative_arrivals_and_protected_stretch() -> None:
    observed = NS["observed_cumulative_arrivals"](np.array([1.0, 3.0, np.nan, 3.0, 5.0]), 5)
    assert list(observed) == [1, 1, 3, 3, 4]
    NS["assert_protected_stretch"](30, 30)  # t = 60: the horizon ends on t
    for origin, horizon in ((31, 30), (30, 31), (30, 0), (29, 5)):
        try:
            NS["assert_protected_stretch"](origin, horizon)
        except AssertionError:
            continue
        raise AssertionError(f"A horizon ending after t (or a window before the history) must be rejected: {origin}, {horizon}.")


def _window_start_toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liquidation calls (two scenarios, days 28-31 with the window starting on day 30) and transitions of three wallets."""
    liquidations = pd.DataFrame(
        {
            "scenario": ["s1", "s1", "s1", "s1", "s2"],
            "user_id": ["0xa", "0xb", "0xc", "0xa", "0xd"],
            "day": [29, 29, 28, 30, 29],  # 0xa: t-31 (day 29) and day 30; 0xb: day 29; 0xc: day 28 (earlier); 0xd: other scenario
        }
    )
    transitions = pd.DataFrame(
        {
            "user_id": ["0xa", "0xa", "0xb", "0xb", "0xb", "0xc"],
            "day": [30, 31, 30, 31, 32, 31],
            "state": ["S5", "S6", "S2", "S2", "S3", "S6"],
            "next_state": ["S6", "S7", "S2", "S3", "S1", "S7"],
        }
    )
    return liquidations, transitions


def test_window_start_wallets_only_the_day_before() -> None:
    liquidations, _ = _window_start_toy()
    pick = NS["window_start_wallets"]
    assert pick(liquidations, "s1", 30) == {"0xa", "0xb"}  # dated exactly 29; 0xc (28) and the call of day 30 do not count
    assert pick(liquidations, "s2", 30) == {"0xd"} and pick(liquidations, "s1", 29) == {"0xc"}
    assert pick(liquidations, "s1", 40) == set()


def test_drop_wallets_removes_exactly_their_transitions() -> None:
    _, transitions = _window_start_toy()
    drop = NS["drop_wallets"]
    assert drop(transitions, set()).equals(transitions)  # nothing removed with an empty set
    kept = drop(transitions, {"0xb"})
    assert len(kept) == len(transitions) - 3 and set(kept["user_id"]) == {"0xa", "0xc"}
    assert drop(transitions, {"0xzzz"}).equals(transitions)  # an unknown wallet changes nothing
    removed = transitions.loc[transitions["user_id"].isin(["0xa", "0xb"])]
    table = NS["removed_by_origin"](removed, ["S2", "S3", "S4", "S5", "S6"])
    assert list(table["transitions"]) == [2, 1, 0, 1, 1] and list(table["to_s7"]) == [0, 0, 0, 0, 1] and list(table["to_s1"]) == [0, 1, 0, 0, 0]
    assert NS["removed_by_origin"](removed.iloc[0:0], ["S2", "S3"])["transitions"].sum() == 0
    day_one = NS["day1_states"](transitions, {"0xa", "0xb", "0xc"}, 30, ["S2", "S3", "S4", "S5", "S6"])
    assert day_one == {"S2": 1, "S3": 0, "S4": 0, "S5": 1, "S6": 0, "none": 1}


def test_row_difference_and_material_flag() -> None:
    first = np.array([[1.0, 0.0], [0.5, 0.5]])
    second = np.array([[1.0, 0.0], [0.25, 0.75]])
    assert list(NS["row_max_abs_difference"](first, second)) == [0.0, 0.25]
    material = NS["is_material"]
    assert not material(0.25, 0.25, 0.75)  # the boundary is not material: |diff| equals half the width
    assert material(0.2500001, 0.25, 0.75) and material(-0.5, 0.25, 0.75)
    assert not material(-0.1, 0.25, 0.75)
    assert not material(0.9, np.nan, np.nan) and not material(0.9, 0.1, np.nan)  # no interval: not flagged
    assert not material(0.0, 0.5, 0.5) and material(1e-9, 0.5, 0.5)  # a zero-width interval flags any change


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
