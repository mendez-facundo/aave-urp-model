"""Plain-assert checks of the pure pieces of notebook 04: the GJR node swap (Appendix A.11), the HF rescaling and state reassignment (Appendix A.12), the followed comparison (Section 5), the partial liquidation summary (introduction of Part 2), the 30-day calibration table (Section 5) and the date-block ECL range (Section 8.5).

Run directly, no pytest needed.

Run from the repository root with: venv/Scripts/python.exe tests/test_fase3_ecl.py

The functions are loaded from notebooks/py/04_ecl_urp_results.py with scripts/revision_nov/_nb.py; the notebook is not run and no data file is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "revision_nov"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import exec_defs  # noqa: E402

NOTEBOOK_04 = ROOT / "notebooks" / "py" / "04_ecl_urp_results.py"
DEFS = [
    "HF_STATE_BINS", "HF_STATE_LABELS", "hf_to_state", "rescale_health_factor", "ead_weighted_mean", "swap_asset_nodes",
    "STATE_ORDER", "FOLLOWED_SPECIAL_LABELS", "FOLLOWED_CATEGORIES", "_FOLLOWED_SPECIAL_CATEGORY", "classify_followed", "followed_distribution_comparison",
    "POSITION_AFTER_LABELS", "PARTIAL_LIQ_REQUIRED_COLUMNS", "summarise_partial_liquidations",
    "CALIBRATION_30D_COLUMNS", "CALIBRATION_30D_ESTIMATORS", "CALIBRATION_30D_EVENTS", "CALIBRATION_30D_OUTCOMES",
    "CALIBRATION_30D_COHORT_RULES", "CALIBRATION_HORIZON", "CALIBRATION_30D_KEY", "validate_calibration_30d", "calibration_horizon_table",
    "DATE_BLOCK_CI_COLUMNS", "DATE_BLOCK_FILE_ESTIMATORS", "DATE_BLOCK_LENGTHS", "DATE_BLOCK_STATES", "DATE_BLOCK_PD_MAP",
    "DATE_BLOCK_PD_ESTIMATORS", "DATE_BLOCK_LGD_VARIANTS", "DATE_BLOCK_INTERVALS", "DATE_BLOCK_ECL_COLUMNS",
    "validate_date_block_ci", "assert_date_block_matches_notebook_pd", "attach_pd_bound_columns",
    "ecl_over_ead_bp", "ecl_width_ratio", "build_date_block_ecl_table", "validate_date_block_ecl_table", "date_block_ecl_display",
]
NS: dict = {"np": np, "pd": pd}
exec_defs(NS, NOTEBOOK_04, DEFS)
hf_to_state = NS["hf_to_state"]
rescale_health_factor = NS["rescale_health_factor"]
ead_weighted_mean = NS["ead_weighted_mean"]
swap_asset_nodes = NS["swap_asset_nodes"]
classify_followed = NS["classify_followed"]
followed_distribution_comparison = NS["followed_distribution_comparison"]
summarise_partial_liquidations = NS["summarise_partial_liquidations"]
validate_calibration_30d = NS["validate_calibration_30d"]
calibration_horizon_table = NS["calibration_horizon_table"]
validate_date_block_ci = NS["validate_date_block_ci"]
assert_date_block_matches_notebook_pd = NS["assert_date_block_matches_notebook_pd"]
attach_pd_bound_columns = NS["attach_pd_bound_columns"]
ecl_over_ead_bp = NS["ecl_over_ead_bp"]
ecl_width_ratio = NS["ecl_width_ratio"]
build_date_block_ecl_table = NS["build_date_block_ecl_table"]
validate_date_block_ecl_table = NS["validate_date_block_ecl_table"]
date_block_ecl_display = NS["date_block_ecl_display"]

STATE_RANK = {"S7": 0, "S6": 1, "S5": 2, "S4": 3, "S3": 4, "S2": 5}  # higher = safer


def _raises(function, *args) -> bool:
    try:
        function(*args)
    except AssertionError:
        return True
    return False


def test_hf_to_state_bands_and_boundaries() -> None:
    hf = np.array([0.20, 1.0, 1.0001, 1.05, 1.0999, 1.10, 1.1000000001, 1.20, 1.2501, 1.40, 1.5001, 1.90, 2.0001, 7.5])
    expected = ["S7", "S7", "S6", "S6", "S6", "S5", "S5", "S5", "S4", "S4", "S3", "S3", "S2", "S2"]
    assert list(hf_to_state(hf)) == expected
    # the right-closed bins of notebook 02: the edges 1.25, 1.5 and 2.0 belong to the band below; HF == 1.10 is remapped to S5
    assert list(hf_to_state(np.array([1.25, 1.5, 2.0]))) == ["S5", "S4", "S3"]
    assert hf_to_state(np.array([1.10]))[0] == "S5" and hf_to_state(np.array([1.10 + 1e-12]))[0] == "S5"
    assert _raises(hf_to_state, np.array([1.2, np.nan]))


def test_rescale_health_factor_is_proportional_to_the_lt() -> None:
    collateral, debt = np.array([150.0, 80.0, 1_000.0]), np.array([100.0, 100.0, 400.0])
    lt = np.array([0.69, 0.70, 0.68])
    hf = collateral * lt / debt
    lt_target = np.array([0.82, 0.82, 0.82])
    rescaled = rescale_health_factor(hf, lt, lt_target)
    assert np.allclose(rescaled, collateral * lt_target / debt, rtol=1e-14, atol=0.0)  # same collateral and debt under the other LT
    assert np.allclose(rescale_health_factor(hf, lt, lt), hf, rtol=1e-15, atol=0.0)  # identity when the LT does not change
    assert np.allclose(rescale_health_factor(rescaled, lt_target, lt), hf, rtol=1e-14, atol=0.0)  # round trip
    assert _raises(rescale_health_factor, hf, np.array([0.69, 0.0, 0.68]), lt_target)


def test_state_reassignment_after_a_higher_lt() -> None:
    rng = np.random.default_rng(20261114)
    lt = rng.uniform(0.68, 0.74, size=500)
    hf = rng.uniform(1.0001, 3.0, size=500)
    before = hf_to_state(hf)
    after = hf_to_state(rescale_health_factor(hf, lt, np.full(500, 0.82)))
    assert (after != "S7").all()  # a higher LT cannot push a wallet into S7
    assert all(STATE_RANK[a] >= STATE_RANK[b] for a, b in zip(after, before))  # no wallet ends in a worse state
    assert (after != before).any() and (hf_to_state(rescale_health_factor(hf, lt, lt)) == before).all()  # some move; none moves with the same LT
    # a lower LT can push a wallet near the trigger into S7
    assert hf_to_state(rescale_health_factor(np.array([1.02]), np.array([0.82]), np.array([0.70])))[0] == "S7"


def test_swap_asset_nodes_changes_only_one_row() -> None:
    rng = np.random.default_rng(1)
    matrix = np.sort(rng.uniform(0.0, 0.3, size=(5, 8)), axis=1)
    matrix[4] = 0.0  # stablecoins
    original = matrix.copy()
    new_row = np.linspace(0.05, 0.25, 8)
    swapped = swap_asset_nodes(matrix, 2, new_row)
    assert np.array_equal(matrix, original), "the input must not be modified"
    assert np.array_equal(swapped[2], new_row)
    assert np.array_equal(np.delete(swapped, 2, axis=0), np.delete(original, 2, axis=0))
    assert np.array_equal(swap_asset_nodes(matrix, 2, matrix[2]), matrix)  # swapping a row for itself is the identity
    assert _raises(swap_asset_nodes, matrix, 5, new_row) and _raises(swap_asset_nodes, matrix, -1, new_row)
    assert _raises(swap_asset_nodes, matrix, 2, new_row[:-1]) and _raises(swap_asset_nodes, matrix, 2, np.where(new_row > 0.1, np.nan, new_row))


def test_swap_changes_the_retention_of_the_wallets_that_hold_the_asset_only() -> None:
    shares = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]])  # ETH-only, UNI + LINK, LINK-only
    matrix = np.tile(np.array([[0.05], [0.08], [0.12], [0.15], [0.0]]), (1, 4))
    swapped = swap_asset_nodes(matrix, 2, np.full(4, 0.20))
    before, after = shares @ (1.0 - matrix), shares @ (1.0 - swapped)
    assert np.array_equal(before[[0, 2]], after[[0, 2]])  # no UNI: exactly unchanged
    assert np.allclose(before[1] - after[1], 0.5 * 0.08) and (after[1] < before[1]).all()


def test_classify_followed() -> None:
    labels = pd.Series(["S7", "S1", "S2", "S6", "hf_le_1_dust", "open_debt_below_1", "unobserved"])
    assert list(classify_followed(labels)) == ["S7", "S1", "open on t, in S2-S6", "open on t, in S2-S6", "open on t, HF <= 1 with debt < USD 100", "open on t, debt < USD 1", "unobserved"]
    assert _raises(classify_followed, pd.Series(["S2", "S9"])) and _raises(classify_followed, pd.Series(["S2", np.nan]))


def test_followed_distribution_comparison() -> None:
    states = NS["STATE_ORDER"]
    p30 = pd.DataFrame(np.eye(7), index=states, columns=states)
    p30.loc["S3"] = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]  # a wallet in S3 is absorbed in S7 with probability 0.5
    frame = pd.DataFrame({"state": ["S2", "S3", "S3", "S4"], "followed_final_state": ["S2", "S7", "hf_le_1_dust", "S1"]})
    out = followed_distribution_comparison(frame, p30)
    assert list(out.index) == states + ["hf_le_1_dust (not a state)", "open_debt_below_1 (not a state)", "unobserved (not a state)"]
    assert np.isclose(out["expected"].sum(), 4.0) and out["observed (followed)"].sum() == 4
    assert np.isclose(out.loc["S7", "expected"], 1.0) and out.loc["S7", "observed (followed)"] == 1 and out.loc["S1", "observed (followed)"] == 1
    assert (out.loc[[i for i in out.index if "not a state" in i], "expected"] == 0).all() and out.loc["hf_le_1_dust (not a state)", "observed (followed)"] == 1
    assert np.allclose(out["difference"], out["observed (followed)"] - out["expected"])
    broken = p30.copy()
    broken.loc["S3"] = [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]  # a row that does not sum to 1 breaks the totals
    assert _raises(followed_distribution_comparison, frame, broken)

def test_summarise_partial_liquidations() -> None:
    rows = [  # scenario, user, calls, has_before, covered_usd, covered_share, position_after, uncovered_flag, uncovered_before, uncovered_usd, profile_ab_before
        ("s", "a", 1, True, 100.0, 0.5, "open_cd_ge_1_plus_lb", False, False, 0.0, True),
        ("s", "b", 1, True, 200.0, 0.5, "closed", False, False, 0.0, False),
        ("s", "c", 2, True, 300.0, 0.3, "open_cd_lt_1", True, True, 50.0, True),
        ("s", "d", 1, True, 400.0, 0.5, "open_cd_lt_1", True, False, 10.0, False),
        ("s", "e", 1, False, 500.0, np.nan, "no_snapshot_before", False, False, 0.0, False),
    ]
    columns = ["scenario", "user_id", "n_calls", "has_before", "covered_usd", "covered_share", "position_after", "uncovered_flag", "uncovered_before", "uncovered_usd", "profile_ab_before"]
    table = pd.DataFrame(rows, columns=columns).assign(date="2024-03-01")
    out = summarise_partial_liquidations(table)
    all_wallets, profiles_ab = out.loc[("s", "all wallets")], out.loc[("s", "profiles A-B")]
    assert all_wallets["wallet-days"] == 5 and all_wallets["with the snapshot of d"] == 4 and profiles_ab["wallet-days"] == 2
    assert np.isclose(all_wallets["median covered share (%)"], 50.0) and np.isclose(all_wallets["single call (%)"], 80.0)
    shares = [all_wallets[f"d+1: {label} (%)"] for label in NS["POSITION_AFTER_LABELS"].values()]
    assert np.isclose(sum(shares), 100.0) and np.isclose(all_wallets["d+1: closed (%)"], 25.0) and np.isclose(all_wallets["d+1: open, C/D < 1 (%)"], 50.0)
    assert all_wallets["uncovered on d+1 (wallet-days)"] == 2 and np.isclose(all_wallets["uncovered on d+1 (USD)"], 60.0) and all_wallets["of them already uncovered on d (wallet-days)"] == 1
    assert np.isclose(all_wallets["share of it in the 3 largest wallet-days (%)"], 100.0) and np.isclose(all_wallets["uncovered / debt covered by the calls (%)"], 100 * 60.0 / 1000.0)
    assert profiles_ab["uncovered on d+1 (wallet-days)"] == 1 and np.isclose(profiles_ab["uncovered on d+1 (USD)"], 50.0)
    assert _raises(summarise_partial_liquidations, table.drop(columns=["covered_usd"]))

def test_ead_weighted_mean() -> None:
    assert np.isclose(ead_weighted_mean(np.array([0.8, 0.6]), np.array([3.0, 1.0])), 0.75, rtol=0.0, atol=1e-15)
    assert np.isclose(ead_weighted_mean(np.array([0.7, 0.7]), np.array([5.0, 9.0])), 0.7, rtol=0.0, atol=1e-15)
    assert np.isnan(ead_weighted_mean(np.array([0.5]), np.array([0.0])))


def _calibration_frame() -> pd.DataFrame:
    """One scenario and one profile, every estimator, event, outcome, cohort rule and day, with the interval only at day 30."""
    rows = []
    for estimator in NS["CALIBRATION_30D_ESTIMATORS"]:
        for event in NS["CALIBRATION_30D_EVENTS"]:
            for outcome in NS["CALIBRATION_30D_OUTCOMES"]:
                for rule in NS["CALIBRATION_30D_COHORT_RULES"]:
                    for tau in range(1, 31):
                        last = tau == 30
                        rows.append(
                            {
                                "scenario": "s", "profile": "A", "estimator": estimator, "event": event, "outcome": outcome, "cohort_rule": rule, "tau": tau,
                                "expected": 4.0, "observed": 1 if outcome == "chain" else 2, "n_cohort": 10,
                                "interval_low": 0.0 if last else np.nan, "interval_high": 5.0 if last else np.nan, "interval_status": "inside" if last else np.nan,
                            }
                        )
    return pd.DataFrame(rows, columns=NS["CALIBRATION_30D_COLUMNS"])


def test_validate_calibration_30d_accepts_a_complete_grid_and_rejects_a_broken_one() -> None:
    table = _calibration_frame()
    validate_calibration_30d(table)
    past_horizon = table.copy()
    past_horizon.loc[0, "tau"] = 31
    assert _raises(validate_calibration_30d, past_horizon)
    missing_column = table.drop(columns=["interval_status"])
    assert _raises(validate_calibration_30d, missing_column)
    wrong_status = table.copy()
    last = (wrong_status["tau"] == 30) & (wrong_status["outcome"] == "chain") & (wrong_status["estimator"] == "empirical")
    wrong_status.loc[last & (wrong_status["event"] == "S7") & (wrong_status["cohort_rule"] == "pre_registered"), "interval_status"] = "outside"
    assert _raises(validate_calibration_30d, wrong_status)
    early_interval = table.copy()
    early_interval.loc[early_interval["tau"] == 1, "interval_low"] = 0.0
    assert _raises(validate_calibration_30d, early_interval)
    split_expected = table.copy()
    followed = (split_expected["outcome"] == "followed") & (split_expected["tau"] == 2)
    split_expected.loc[followed, "expected"] = 9.0
    assert _raises(validate_calibration_30d, split_expected)


def test_calibration_horizon_table_puts_chain_and_followed_side_by_side() -> None:
    table = _calibration_frame()
    out = calibration_horizon_table(table)
    assert list(out.index.names) == ["event", "scenario", "profile", "estimator"]
    assert len(out) == 2 * 3  # two events, three estimators, one segment
    cell = out.loc[("S7", "s", "A", "k=3000")]
    assert cell["n_cohort"] == 10 and cell["expected"] == 4.0 and cell["observed_chain"] == 1 and cell["observed_followed"] == 2
    assert cell["interval_low"] == 0.0 and cell["interval_high"] == 5.0 and cell["chain"] == "inside" and cell["followed"] == "inside"
    assert list(out.index.get_level_values("estimator")[:3]) == ["empirical", "k=3000", "BS_wallets"]
    disagree = table.copy()
    mask = (disagree["tau"] == 30) & (disagree["outcome"] == "followed") & (disagree["event"] == "S1") & (disagree["estimator"] == "empirical") & (disagree["cohort_rule"] == "pre_registered")
    disagree.loc[mask, "expected"] = 8.0
    assert _raises(calibration_horizon_table, disagree)
    strict = calibration_horizon_table(table, cohort_rule="first_arrival_only")
    assert (strict["observed_chain"] == 1).all() and (strict["observed_followed"] == 2).all()


def _date_block_frame() -> pd.DataFrame:
    """One segment, every state, estimator and block length, with a width ratio of 1.5."""
    rows = []
    for estimator in NS["DATE_BLOCK_FILE_ESTIMATORS"]:
        for state in NS["DATE_BLOCK_STATES"]:
            for length in NS["DATE_BLOCK_LENGTHS"]:
                rows.append(
                    {
                        "scenario": "s", "profile": "A", "state": state, "estimator": estimator, "block_length": length,
                        "pd30_point": 0.10, "pd30_block_low": 0.05, "pd30_block_high": 0.20,
                        "pd30_wallet_low": 0.05, "pd30_wallet_high": 0.15, "width_ratio": 1.5, "n_replicates": 500,
                    }
                )
    return pd.DataFrame(rows, columns=NS["DATE_BLOCK_CI_COLUMNS"])


def _notebook_pd(point: float = 0.10, low: float = 0.05, high: float = 0.15) -> pd.DataFrame:
    rows = []
    for estimator in NS["DATE_BLOCK_PD_ESTIMATORS"]:
        for state in NS["DATE_BLOCK_STATES"]:
            rows.append({"scenario": "s", "profile": "A", "state": state, "pd_estimator": estimator, "pd_point": point, "pd_low": low, "pd_high": high})
    return pd.DataFrame(rows)


def test_date_block_pd_match_stops_on_a_disagreement_and_ignores_the_empirical_rows() -> None:
    table = _date_block_frame()
    validate_date_block_ci(table)
    assert_date_block_matches_notebook_pd(table, _notebook_pd())
    shifted = table.copy()
    shifted.loc[shifted["estimator"] == "k=3000", "pd30_point"] = 0.10 + 1e-8
    assert _raises(assert_date_block_matches_notebook_pd, shifted, _notebook_pd())
    within = table.copy()
    within.loc[within["estimator"] == "BS_wallets", "pd30_wallet_high"] = 0.15 + 1e-12
    assert_date_block_matches_notebook_pd(within, _notebook_pd())  # under the tolerance, still a match
    empirical_only = table.copy()
    empirical_only.loc[empirical_only["estimator"] == "empirical", "pd30_point"] = 0.9
    assert_date_block_matches_notebook_pd(empirical_only, _notebook_pd())  # the empirical rows are not compared
    missing_state = table.loc[~((table["estimator"] == "k=3000") & (table["state"] == "S6"))]
    assert _raises(assert_date_block_matches_notebook_pd, missing_state, _notebook_pd())
    empty_wallet = table.copy()
    empty_wallet.loc[empty_wallet["estimator"] == "BS_wallets", "pd30_wallet_low"] = np.nan
    assert _raises(assert_date_block_matches_notebook_pd, empty_wallet, _notebook_pd())
    unordered = table.copy()
    unordered.loc[0, "pd30_block_low"] = 0.5
    assert _raises(validate_date_block_ci, unordered)


def test_attach_pd_bound_columns_does_not_modify_the_frame() -> None:
    frame = pd.DataFrame({"scenario": ["s", "s", "s"], "profile": ["A", "A", "A"], "state": ["S2", "S2", "S7"], "pd_low": [0.01, 0.01, 1.0], "total_debt_usd": [10.0, 30.0, 5.0]})
    bounds = pd.DataFrame({"scenario": ["s"], "profile": ["A"], "state": ["S2"], "pd_low": [0.2], "pd_high": [0.4]})
    original = frame.copy()
    out = attach_pd_bound_columns(frame, bounds, "block_low", "block_high")
    pd.testing.assert_frame_equal(frame, original)
    assert list(out["block_low"]) == [0.2, 0.2, 1.0] and list(out["block_high"]) == [0.4, 0.4, 1.0]
    assert list(out["pd_low"]) == [0.01, 0.01, 1.0] and list(out["total_debt_usd"]) == [10.0, 30.0, 5.0]
    missing = frame.copy()
    missing.loc[0, "state"] = "S3"
    assert _raises(attach_pd_bound_columns, missing, bounds, "block_low", "block_high")
    assert _raises(attach_pd_bound_columns, frame, bounds, "pd_low", "block_high")  # the low column is already on the frame


def test_ecl_over_ead_bp_and_width_ratio() -> None:
    assert ecl_over_ead_bp(100.0, 200.0, 400.0, 10_000.0) == (100.0, 200.0, 400.0)
    assert ecl_over_ead_bp(0.0, 0.0, 0.0, 10_000.0) == (0.0, 0.0, 0.0)
    assert _raises(ecl_over_ead_bp, 1.0, 1.0, 1.0, 0.0)
    assert np.isclose(ecl_width_ratio(5.0, 25.0, 10.0, 20.0), 2.0, rtol=0.0, atol=0.0)  # width 20 over width 10
    assert np.isnan(ecl_width_ratio(0.0, 5.0, 1.0, 1.0))  # the wallet range has width 0
    assert np.isnan(ecl_width_ratio(0.0, 5.0, 0.0, 1e-12))


def test_date_block_ecl_export_is_long_and_the_width_ratio_is_on_the_display() -> None:
    columns = NS["DATE_BLOCK_ECL_COLUMNS"]
    rows = []
    for estimator in NS["DATE_BLOCK_PD_ESTIMATORS"]:
        for variant in NS["DATE_BLOCK_LGD_VARIANTS"]:
            rows.append({"scenario": "s", "profile": "A", "pd_estimator": estimator, "lgd_variant": variant, "interval": "date_block", "block_length": 5,
                         "ecl_over_ead_bp_low": 1.0, "ecl_over_ead_bp_point": 4.0, "ecl_over_ead_bp_high": 9.0})
            rows.append({"scenario": "s", "profile": "A", "pd_estimator": estimator, "lgd_variant": variant, "interval": "wallet", "block_length": 0,
                         "ecl_over_ead_bp_low": 2.0, "ecl_over_ead_bp_point": 4.0, "ecl_over_ead_bp_high": 6.0})
            for length, low, high in ((1, 0.0, 8.0), (3, 1.0, 7.0)):
                rows.append({"scenario": "s", "profile": "A", "pd_estimator": estimator, "lgd_variant": variant, "interval": "date_block", "block_length": length,
                             "ecl_over_ead_bp_low": low, "ecl_over_ead_bp_point": 4.0, "ecl_over_ead_bp_high": high})
    table = build_date_block_ecl_table(rows)
    validate_date_block_ecl_table(table)
    assert list(table.columns) == list(columns) and len(table) == 2 * 3 * 4
    first = table.iloc[0]
    assert first["interval"] == "wallet" and first["block_length"] == 0 and first["pd_estimator"] == "credibility" and first["lgd_variant"] == "V1"
    view = date_block_ecl_display(table)
    cell = view.loc[("s", "A", "credibility", "V7t")]
    assert cell["point (bp)"] == 4.0 and cell["wallet low (bp)"] == 2.0 and cell["wallet high (bp)"] == 6.0
    assert np.isclose(cell["L=1 width ratio"], 2.0, rtol=0.0, atol=0.0)  # (8 - 0) / (6 - 2)
    assert np.isclose(cell["L=3 width ratio"], 1.5, rtol=0.0, atol=0.0) and np.isclose(cell["L=5 width ratio"], 2.0, rtol=0.0, atol=0.0)
    broken = table.copy()
    broken.loc[0, "ecl_over_ead_bp_point"] = 5.0  # the point must be the same on every interval of a segment
    assert _raises(validate_date_block_ecl_table, broken)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
