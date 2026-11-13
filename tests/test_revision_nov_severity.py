"""Tests of the R6 liquidation-conditional severity (plain asserts; run: ``venv/Scripts/python.exe tests/test_revision_nov_severity.py``).

Synthetic data only, except two optional checks that use the existing exports in ``data/02_interim`` when they are present
(the quantile function against the exported GARCH-EVT tail nodes, and the observation file against the valuation date). Nothing here
reads a notebook output, an ``.ipynb`` file or a raw event dated t or later.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "revision_nov"))

from _nb import exec_defs  # noqa: E402
from r6_severity_core import (  # noqa: E402
    ONE_DAY, SCENARIO_T, ResidualDistribution, assert_no_post_valuation, breakeven_quantile, breakeven_shock, day_block_weights, expected_lgd,
    filter_event_window, fit_binomial_logit, group_shock_matrix, gpd_quantile, lgd_matrix, load_liquidation_events, price_shock, snapshot_crossing,
    tail_nodes, value_events,
)  # fmt: skip

INTERIM = ROOT / "data" / "02_interim"
T = pd.Timestamp("2024-03-15")


def make_dist(seed: int = 1, xi: float = 0.1, zeta: float = 0.15, n: int = 730) -> ResidualDistribution:
    sample = np.random.default_rng(seed).standard_t(6, size=n)
    threshold = float(np.quantile(sample, 1.0 - zeta))
    return ResidualDistribution(sample, threshold, xi, 0.6, float((sample > threshold).mean()))


def test_quantile_function_monotone_and_consistent() -> None:
    for xi in (-0.15, 0.0, 0.1, 0.3):
        dist = make_dist(xi=xi)
        u = np.concatenate([np.linspace(1e-4, 0.999, 3000), 1.0 - np.logspace(-3, -9, 400)])
        u = np.unique(u)
        q = dist.ppf(u)
        assert (np.diff(q) >= -1e-12).all(), f"ppf not monotone (xi={xi})"
        tail = u > dist.p_threshold
        assert tail.any() and (~tail).any()
        assert np.allclose(q[tail], gpd_quantile(dist.threshold, dist.xi, dist.scale, dist.zeta, u[tail]), rtol=0, atol=1e-14)
        assert (q[~tail] <= dist.threshold + 1e-12).all() and (q[tail] >= dist.threshold - 1e-12).all()
        # cdf inverts the quantile function: exactly in the GPD tail, to within one empirical step in the body
        assert np.allclose(dist.cdf(q[tail]), u[tail], atol=1e-9)
        body = (u > 0.01) & ~tail
        assert (dist.cdf(q[body]) >= u[body] - 1e-9).all() and (dist.cdf(q[body]) - u[body] <= 1.0 / dist.sample.size + 1e-9).all()


def test_quantile_matches_exported_tail_nodes() -> None:
    params_path, nodes_path = INTERIM / "evt_garch_params_not_for_prod.csv", INTERIM / "evt_tail_shock_nodes_not_for_prod.csv"
    if not (params_path.exists() and nodes_path.exists()):
        print("  (skipped: exports absent)")
        return
    params = pd.read_csv(params_path).set_index(["scenario", "asset"])
    nodes = pd.read_csv(nodes_path)
    nodes = nodes.loc[nodes["method"] == "garch_evt"]
    u = tail_nodes(0.99, 1000)
    checked = 0
    for (scenario, asset), row in params.iterrows():
        assert row["zeta_z"] < 0.0 or 1.0 - row["zeta_z"] <= 0.99, "the 0.99 tail must lie in the GPD part"
        body = np.random.default_rng(0).standard_normal(730)  # the body is irrelevant above 1 - zeta
        dist = ResidualDistribution(body, row["u_z"], row["xi_z"], row["b_z"], row["zeta_z"])
        mine = price_shock(u, dist, row["mu_next"], row["sigma_next"])
        exported = nodes.loc[(nodes["scenario"] == scenario) & (nodes["asset"] == asset)].sort_values("node")["price_shock"].to_numpy()
        assert exported.size == 1000 and np.abs(mine - exported).max() < 1e-12, f"{scenario}/{asset}: nodes differ from the export"
        assert (np.diff(mine) >= 0).all()
        checked += 1
    assert checked == 8


def test_uniform_tail_g_reproduces_the_tail_average() -> None:
    """G = uniform(0.99, 1) on 1000 nodes gives LGD3: ``expected_lgd`` equals the notebook-04 ``lgd_tail_average`` on the same nodes."""
    rng = np.random.default_rng(7)
    n = 200
    frame = pd.DataFrame(rng.dirichlet(np.ones(5), size=n) * rng.uniform(1e3, 1e5, size=(n, 1)), columns=["eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd"])
    frame["total_collateral_usd"] = frame.sum(axis=1)
    frame["scenario"] = "s"
    lt, lb = rng.uniform(0.7, 0.85, n), rng.uniform(0.04, 0.10, n)
    models = {a: {"dist": make_dist(seed=i, xi=0.05 * i), "mu_next": -0.001, "sigma_next": 0.03 + 0.005 * i} for i, a in enumerate(["ETH", "BTC", "UNI", "LINK"])}
    nodes = group_shock_matrix(tail_nodes(0.99, 1000), models)
    ns: dict = {"np": np, "pd": pd}
    exec_defs(ns, ROOT / "notebooks" / "py" / "04_ecl_urp_results.py", ["COLLATERAL_GROUPS", "lgd_at_entry", "collateral_retention_nodes", "lgd_tail_average"])
    retention_nodes = ns["collateral_retention_nodes"](frame, {"s": nodes})
    reference = ns["lgd_tail_average"](np.ones(n), lt, lb, retention_nodes)
    shares = frame[ns["COLLATERAL_GROUPS"]].to_numpy() / frame[["total_collateral_usd"]].to_numpy()
    mine = expected_lgd(shares, lt, lb, nodes)
    assert np.abs(mine - reference).max() < 1e-13, f"max diff {np.abs(mine - reference).max():.2e}"
    assert (reference > 0).any() and (reference == 0).any() or (reference > 0).all()  # the example is not degenerate
    # a G concentrated below the break-even gives zero severity; a G beyond it gives the LGD at those shocks
    low = group_shock_matrix(np.array([0.5, 0.6]), models)
    assert expected_lgd(shares, lt, lb, low).max() == 0.0
    weights = np.array([0.25, 0.75])
    two = group_shock_matrix(np.array([0.999, 0.99999]), models)
    assert np.allclose(expected_lgd(shares, lt, lb, two, weights), lgd_matrix(shares, lt, lb, two) @ weights)


def test_day_bootstrap_resamples_whole_dates() -> None:
    rng = np.random.default_rng(3)
    date_codes = np.repeat(np.arange(12), rng.integers(1, 9, size=12))  # observations clustered by date
    n_dates = 12
    totals = np.zeros(n_dates)
    saw_zero = saw_many = False
    reps = 4000
    for _ in range(reps):
        multiplicity = day_block_weights(date_codes, n_dates, rng)
        per_date = np.array([np.unique(multiplicity[date_codes == d]) for d in range(n_dates)], dtype=object)
        assert all(len(v) == 1 for v in per_date), "observations of one date must share their multiplicity (whole dates are resampled)"
        per_date = np.array([v[0] for v in per_date])
        assert per_date.sum() == n_dates and (per_date == per_date.astype(int)).all()
        totals += per_date
        saw_zero |= bool((per_date == 0).any())
        saw_many |= bool((per_date > 1).any())
    assert saw_zero and saw_many, "a bootstrap resample must drop some dates and repeat others"
    assert np.allclose(totals / reps, 1.0, atol=0.06), "each date is drawn once on average"


def test_date_filter_rejects_events_dated_t_or_later() -> None:
    frame = pd.DataFrame({"date": ["2024-01-14", "2024-01-15", "2024-03-13", "2024-03-14", "2024-03-15", "2024-03-20"], "x": range(6)})
    kept = filter_event_window(frame, T)
    assert kept["date"].min() == T - 60 * ONE_DAY and kept["date"].max() == T - ONE_DAY and len(kept) == 3
    for bad in ("2024-03-15", "2024-03-16"):
        try:
            assert_no_post_valuation(pd.to_datetime(["2024-03-14", bad]), T)
        except ValueError:
            continue
        raise AssertionError(f"a date {bad} >= t was accepted")
    assert_no_post_valuation(pd.to_datetime(["2024-03-14"]), T)
    # the loader keeps nothing dated t or later
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "liquidation_calls.csv"
        rows = []
        for i, d in enumerate(["2024-03-13", "2024-03-14", "2024-03-15", "2024-03-18", "2024-01-10"]):
            rows.append(
                {"id": f"id{i}", "tx_hash": f"0x{i}", "timestamp": 0, "date": d, "user_id": "0xAB", "collateral_symbol": "WETH", "collateral_underlying_asset": "0xc0",
                 "collateral_decimals": 18, "principal_symbol": "USDC", "principal_underlying_asset": "0xa0", "principal_decimals": 6, "collateral_amount": "1000000000000000000",
                 "principal_amount": "1000000", "collateral_asset_price_usd": 0, "borrow_asset_price_usd": 0}
            )
        pd.DataFrame(rows).to_csv(path, index=False)
        loaded = load_liquidation_events(path, T, chunk_rows=2)
        assert sorted(loaded["date"].dt.strftime("%Y-%m-%d")) == ["2024-03-13", "2024-03-14"]
        assert (loaded["date"] < T).all()
        assert "collateral_asset_price_usd" not in loaded.columns and "borrow_asset_price_usd" not in loaded.columns


def test_snapshot_guard_and_crossing() -> None:
    t = pd.Timestamp("2024-03-15")
    day = lambda s: pd.Timestamp(s)  # noqa: E731
    rows = []
    for user, d, debt, coll in [("a", "2024-03-10", 1000.0, 900.0), ("a", "2024-03-11", 600.0, 500.0), ("b", "2024-03-10", 1000.0, 1100.0), ("b", "2024-03-11", 2.0, 5.0), ("c", "2024-03-10", 500.0, 600.0)]:
        rows.append({"user_id": user, "date": day(d), "total_debt_usd": debt, "total_collateral_usd": coll, "health_factor": 0.9, "is_profile_a": True, "is_profile_b": False})
    user_day = pd.DataFrame(rows)
    obs = pd.DataFrame({"user_id": ["a", "b", "c"], "date": [day("2024-03-10")] * 3})
    out = snapshot_crossing(obs, user_day, t).set_index("user_id")
    assert bool(out.loc["a", "uncovered_flag"]) and abs(out.loc["a", "uncovered_usd"] - 100.0) < 1e-9 and abs(out.loc["a", "loss_rate"] - 0.1) < 1e-12
    assert not out.loc["b", "uncovered_flag"] and out.loc["b", "uncovered_usd"] == 0.0  # remaining debt <= USD 1 or covered
    assert out.loc["c", "has_before"] and not out.loc["c", "has_after"] and not out.loc["c", "uncovered_flag"]
    late = pd.concat([user_day, user_day.iloc[:1].assign(date=day("2024-03-16"))], ignore_index=True)
    try:
        snapshot_crossing(obs, late, t)
    except ValueError:
        pass
    else:
        raise AssertionError("a snapshot dated after t was accepted")


def test_logit_irls_and_breakeven() -> None:
    rng = np.random.default_rng(5)
    z = rng.standard_normal(400)
    trials = rng.integers(2000, 5000, size=400)
    true = np.array([-7.0, 0.9])
    p = 1.0 / (1.0 + np.exp(-(true[0] + true[1] * z)))
    k = rng.binomial(trials, p)
    fit = fit_binomial_logit(np.column_stack([np.ones(400), z]), k, trials)
    assert fit["converged"] and np.abs(fit["coef"] - true).max() < 0.15, fit["coef"]
    flat = fit_binomial_logit(np.column_stack([np.ones(10), np.arange(10.0)]), np.array([0, 0, 0, 0, 0, 5, 5, 5, 5, 5]), np.full(10, 5))
    assert flat["separated"] and not flat["converged"]
    dist = make_dist()
    lt, lb = 0.83, 0.05
    s_star = breakeven_shock(lt, lb)
    u_star = breakeven_quantile(s_star, dist, -0.001, 0.03)
    assert abs(price_shock(np.array([u_star]), dist, -0.001, 0.03)[0] - s_star) < 5e-3 or u_star >= dist.p_threshold
    if u_star > dist.p_threshold:
        assert abs(price_shock(np.array([u_star]), dist, -0.001, 0.03)[0] - s_star) < 1e-9


def test_value_events_uses_oracle_prices() -> None:
    d = pd.Timestamp("2024-03-01")
    events = pd.DataFrame({"date": [d], "collateral_underlying_asset": ["0xAA"], "collateral_decimals": [18], "collateral_amount": [2e18],
                           "principal_underlying_asset": ["0xBB"], "principal_decimals": [6], "principal_amount": [3000e6]})  # fmt: skip
    prices = pd.DataFrame({"date": [d, d], "underlying_asset": ["0xaa", "0xbb"], "price_usd": [2000.0, 1.0]})
    out = value_events(events, prices)
    assert abs(out["seized_usd"].iloc[0] - 4000.0) < 1e-9 and abs(out["covered_usd"].iloc[0] - 3000.0) < 1e-9


def test_observation_file_has_no_event_after_valuation() -> None:
    path = INTERIM / "revision_nov" / "liq_observations_not_for_prod.csv"
    if not path.exists():
        print("  (skipped: output absent)")
        return
    obs = pd.read_csv(path, usecols=["scenario", "date"], parse_dates=["date"])
    for scenario, t in SCENARIO_T.items():
        block = obs.loc[obs["scenario"] == scenario]
        assert len(block) and block["date"].max() <= t - ONE_DAY and block["date"].min() >= t - 60 * ONE_DAY


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")
