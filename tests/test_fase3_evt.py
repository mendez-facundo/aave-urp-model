"""Plain-assert checks of the pure functions of the ES test of notebook 03, Section 19.8.1 (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_fase3_evt.py

The functions are loaded from notebooks/py/03_evt_gpd_fitting.py with scripts/revision_nov/_nb.py; the notebook is not run and no data file is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "revision_nov"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import exec_defs  # noqa: E402

NOTEBOOK_03 = ROOT / "notebooks" / "py" / "03_evt_gpd_fitting.py"
DEFS = [
    "CONFIDENCE_LEVEL", "BACKTEST_MODELS", "level_label", "studentised_mean", "es_exceedance_residuals",
    "ES_TEST_VIOLATION_COLUMNS", "es_test_violation_table", "es_exceedance_test",
]
NS: dict = {"np": np, "pd": pd}
exec_defs(NS, NOTEBOOK_03, DEFS)
studentised_mean = NS["studentised_mean"]
es_exceedance_residuals = NS["es_exceedance_residuals"]
es_test_violation_table = NS["es_test_violation_table"]
es_exceedance_test = NS["es_exceedance_test"]


def test_studentised_mean_known_value() -> None:
    # mean 2, sample sd 1 (ddof = 1), k = 3: T = 2 / (1 / sqrt(3))
    assert np.isclose(studentised_mean(np.array([1.0, 2.0, 3.0])), 2.0 * np.sqrt(3.0), rtol=0.0, atol=1e-12)
    # two values: mean 1, sd sqrt(2): T = 1 / (sqrt(2) / sqrt(2)) = 1
    assert np.isclose(studentised_mean(np.array([0.0, 2.0])), 1.0, rtol=0.0, atol=1e-12)
    assert studentised_mean(np.array([-1.0, -2.0, -3.0])) < 0.0


def test_studentised_mean_scale_and_order_invariance() -> None:
    residuals = np.array([0.4, -0.3, 1.2, 0.05, -0.7])
    base = studentised_mean(residuals)
    assert np.isclose(studentised_mean(residuals * 17.5), base, rtol=1e-12, atol=0.0)
    assert np.isclose(studentised_mean(residuals[::-1]), base, rtol=1e-12, atol=0.0)
    assert np.isclose(studentised_mean(-residuals), -base, rtol=1e-12, atol=0.0)


def test_studentised_mean_degenerate_inputs() -> None:
    assert np.isnan(studentised_mean(np.array([])))
    assert np.isnan(studentised_mean(np.array([1.0])))
    assert np.isnan(studentised_mean(np.array([0.5, 0.5, 0.5])))  # zero standard deviation
    assert np.isnan(studentised_mean(np.array([np.nan, 2.0])))  # one finite residual left
    # non-finite residuals are dropped, as es_exceedance_test does
    assert np.isclose(studentised_mean(np.array([np.nan, 1.0, 2.0, 3.0, np.inf])), 2.0 * np.sqrt(3.0), rtol=0.0, atol=1e-12)


def test_studentised_mean_is_the_statistic_of_the_notebook_test() -> None:
    # A shifted sample gives a large positive statistic and a small bootstrap p-value; the p-value of the mirrored sample is large.
    rng_values = np.random.default_rng(3)
    residuals = rng_values.normal(1.0, 0.5, size=12)
    assert studentised_mean(residuals) > 3.0
    p_high = es_exceedance_test(residuals, np.random.default_rng(1), 400)
    p_low = es_exceedance_test(-residuals, np.random.default_rng(1), 400)
    assert 0.0 < p_high < 0.05 and p_low > 0.95
    assert np.isnan(es_exceedance_test(np.array([0.3]), np.random.default_rng(1), 50))


def test_exceedance_residuals_scaling() -> None:
    loss, es, sigma = np.array([0.10, 0.20]), np.array([0.08, 0.30]), np.array([0.02, 0.05])
    assert np.allclose(es_exceedance_residuals(loss, es, sigma, conditional=True), [1.0, -2.0], rtol=0.0, atol=1e-12)
    assert np.allclose(es_exceedance_residuals(loss, es, sigma, conditional=False), [0.02, -0.10], rtol=0.0, atol=1e-12)


def _synthetic_frame() -> pd.DataFrame:
    days = pd.date_range("2023-01-01", periods=5, freq="D")
    frame = pd.DataFrame({"loss": [0.01, 0.12, 0.02, 0.09, 0.03], "sigma": [0.02, 0.03, 0.02, 0.03, 0.02]}, index=days)
    for model_key, var_99 in (("evt_unconditional", 0.10), ("garch_normal", 0.07), ("garch_evt", 0.20)):
        frame[f"var_{model_key}_99"] = var_99
        frame[f"var_{model_key}_95"] = 0.5 * var_99
        frame[f"es_{model_key}"] = var_99 + 0.03
    frame.loc[days[3], "es_garch_normal"] = np.nan  # a refit with xi >= 1 leaves no ES
    return frame


def test_violation_table_on_a_synthetic_frame() -> None:
    table = es_test_violation_table("ETH", _synthetic_frame())
    assert list(table.columns) == NS["ES_TEST_VIOLATION_COLUMNS"]
    counts = table.groupby("model").size().to_dict()
    assert counts == {"evt_unconditional": 1, "garch_normal": 2}  # the GARCH-EVT VaR (0.20) is never exceeded
    unconditional = table[table["model"] == "evt_unconditional"].iloc[0]
    assert unconditional["date"] == "2023-01-02" and np.isnan(unconditional["sigma"])
    assert np.isclose(unconditional["residual"], 0.12 - 0.13, rtol=0.0, atol=1e-12)  # unscaled
    normal = table[table["model"] == "garch_normal"].reset_index(drop=True)
    assert list(normal["date"]) == ["2023-01-02", "2023-01-04"]
    assert np.isclose(normal.loc[0, "residual"], (0.12 - 0.10) / 0.03, rtol=0.0, atol=1e-12)  # scaled by sigma
    assert np.isnan(normal.loc[1, "es_99"]) and np.isnan(normal.loc[1, "residual"])  # violation without an ES: no residual
    assert (table["loss"] > table["var_99"]).all()


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
