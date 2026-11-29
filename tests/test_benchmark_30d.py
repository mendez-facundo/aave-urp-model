"""Tests of the empirical benchmark of Section 17.11 of notebook 02 (plain asserts, run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_benchmark_30d.py

The pure functions are loaded from ``notebooks/py/02_markov_calibration.py`` by name (``tests/_nb.py``); no notebook is run and no
data file is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nb import MARKOV_PY, exec_defs  # noqa: E402

NAMESPACE: dict = {"np": np}
exec_defs(NAMESPACE, MARKOV_PY, ["first_arrival_frequency_by_state", "reference_probabilities", "binary_scores_per_wallet", "paired_score_difference"])
frequency_by_state = NAMESPACE["first_arrival_frequency_by_state"]
reference_probabilities = NAMESPACE["reference_probabilities"]
scores = NAMESPACE["binary_scores_per_wallet"]
paired = NAMESPACE["paired_score_difference"]

STATES = ["S2", "S3", "S4", "S5", "S6"]


def test_frequency_by_state() -> None:
    origin = ["S2"] * 10 + ["S3"] * 4 + ["S6"] * 2
    arrived = [False] * 9 + [True] + [False, False, True, True] + [True, False]
    result = frequency_by_state(origin, arrived, STATES)
    assert result["S2"] == {"n": 10, "n_events": 1, "frequency": 0.1, "smoothed": 0.0}
    assert result["S3"]["frequency"] == 0.5 and result["S6"]["frequency"] == 0.5
    # An empty state takes the Jeffreys value (0 + 0.5) / (0 + 1); S1 or a filter exit never counts as an event (arrived False).
    for state in ("S4", "S5"):
        assert result[state] == {"n": 0, "n_events": 0, "frequency": 0.5, "smoothed": 1.0}
    # A state with wallets and no event keeps its observed 0 (it is not smoothed).
    assert frequency_by_state(["S2", "S2"], [False, False], STATES)["S2"]["frequency"] == 0.0
    # With every wallet arriving the frequency is 1.
    assert frequency_by_state(["S5"] * 3, [True] * 3, STATES)["S5"]["frequency"] == 1.0
    # The pseudo-count only changes the empty states.
    assert frequency_by_state([], [], ["S2"], pseudo_count=1.0)["S2"]["frequency"] == 0.5
    assert frequency_by_state(["S2"] * 4, [True, False, False, False], ["S2"], pseudo_count=1.0)["S2"]["frequency"] == 0.25
    for bad_call in (lambda: frequency_by_state(["S2"], [True, False], STATES), lambda: frequency_by_state(["S7"], [True], STATES)):
        try:
            bad_call()
        except ValueError:
            continue
        raise AssertionError("A shape mismatch or a state outside the reference states must raise.")


def test_reference_probabilities() -> None:
    frequency = frequency_by_state(["S2"] * 4 + ["S3"] * 2, [True, False, False, False, True, True], STATES)
    probabilities = reference_probabilities(frequency, ["S3", "S2", "S4", "S2"])
    assert np.allclose(probabilities, [1.0, 0.25, 0.5, 0.25])
    assert reference_probabilities(frequency, []).shape == (0,)


def test_scores() -> None:
    p, y = np.array([0.1, 0.5, 0.9, 0.2]), np.array([0, 1, 1, 0])
    result = scores(p, y)
    expected_log = np.array([np.log(0.9), np.log(0.5), np.log(0.9), np.log(0.8)])
    expected_brier = np.array([0.01, 0.25, 0.01, 0.04])
    assert np.isclose(result["mean_log_score"], expected_log.mean()) and np.isclose(result["mean_brier"], expected_brier.mean())
    assert np.isclose(result["se_log_score"], expected_log.std(ddof=1) / 2.0) and np.isclose(result["se_brier"], expected_brier.std(ddof=1) / 2.0)
    assert result["n"] == 4 and result["n_events"] == 2.0 and np.isclose(result["expected"], 1.7) and result["n_floored"] == 0
    # A probability of 0 on an event is floored in the log score only; the Brier score keeps it.
    floored = scores(np.array([0.0, 0.3]), np.array([1, 0]), floor=1e-9)
    assert floored["n_floored"] == 1 and np.isclose(floored["mean_log_score"], (np.log(1e-9) + np.log(0.7)) / 2.0)
    assert np.isclose(floored["mean_brier"], (1.0 + 0.09) / 2.0)
    # A perfect, sharp forecast has a log score near 0 and a Brier score of 0.
    sharp = scores(np.array([1.0, 0.0]), np.array([1, 0]))
    assert sharp["mean_brier"] == 0.0 and sharp["mean_log_score"] > -1e-8 and sharp["n_floored"] == 2
    # A single wallet has no standard error; an empty cohort has no score.
    assert np.isnan(scores(np.array([0.3]), np.array([1]))["se_brier"])
    assert scores(np.array([]), np.array([]))["n"] == 0 and np.isnan(scores(np.array([]), np.array([]))["mean_brier"])
    for bad_call in (lambda: scores(np.array([1.2]), np.array([1])), lambda: scores(np.array([0.5]), np.array([2])), lambda: scores(np.array([0.5, 0.5]), np.array([1]))):
        try:
            bad_call()
        except ValueError:
            continue
        raise AssertionError("Invalid probabilities, outcomes or shapes must raise.")


def test_paired_difference() -> None:
    y = np.array([1, 0, 0, 1, 0])
    p_a = np.array([0.8, 0.1, 0.2, 0.6, 0.3])
    p_b = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    diff = paired(p_a, p_b, y)
    log_a, log_b = (y * np.log(p) + (1 - y) * np.log1p(-p) for p in (p_a, p_b))
    brier_a, brier_b = (p_a - y) ** 2, (p_b - y) ** 2
    assert np.isclose(diff["mean_log_score"], (log_a - log_b).mean()) and np.isclose(diff["mean_brier"], (brier_a - brier_b).mean())
    assert np.isclose(diff["se_log_score"], (log_a - log_b).std(ddof=1) / np.sqrt(5)) and np.isclose(diff["se_brier"], (brier_a - brier_b).std(ddof=1) / np.sqrt(5))
    assert np.isclose(diff["expected"], p_a.sum() - p_b.sum())
    assert diff["mean_log_score"] > 0.0 and diff["mean_brier"] < 0.0, "The sharper, better forecast must win on both scores."
    same = paired(p_a, p_a, y)
    assert same["mean_log_score"] == 0.0 and same["mean_brier"] == 0.0 and same["se_brier"] == 0.0


def test_no_forward_reading_in_the_section() -> None:
    """The functions and the reference cohort read no day after the pseudo-valuation (static guard on the source)."""
    text = MARKOV_PY.read_text(encoding="utf-8")
    start = text.index("# ### 17.11 Simple empirical benchmark")
    end = text.index("# # Part G. Export and summary")
    section = text[start:end]
    for token in ("oot_outcome", "oot_event_date"):
        assert token not in section, f"{token} must not appear in Section 17.11."
    assert "assert first_day >= 0 and last_day <= CAL30_ORIGIN" in section, "The reference cohort lost its guard on the last day."


if __name__ == "__main__":
    test_frequency_by_state()
    test_reference_probabilities()
    test_scores()
    test_paired_difference()
    test_no_forward_reading_in_the_section()
    print("test_benchmark_30d: all checks passed")
