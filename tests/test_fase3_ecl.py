"""Plain-assert checks of the pure pieces of notebook 04 added by tasks T6b and T3/T2: the GJR node swap (Appendix A.11), the HF rescaling and state reassignment (Appendix A.12), the followed comparison (Section 5) and the partial liquidation summary (introduction of Part 2).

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


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
