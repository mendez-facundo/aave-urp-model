"""R6: severity conditional on liquidation, E[LGD_w | liquidation] = integral LGD_w(s_t(u)) dG(u), parallel to LGD3 (code V7t).

Binding specification: ``docs/decisions.md``, entry 2026-11-12 "Pre-registro: severidad condicionada a la liquidacion". This script
follows it literally; the readings taken where it is ambiguous are listed in ``AMBIGUITIES`` and printed at the end.

Protected final test. The valuation instant is 00:00 UTC of t. Liquidation events are filtered to dates in [t - 60, t - 1] at load
time and asserted; nothing dated t or later (events, oracle prices, snapshots after t, the Binance candle dated t, the ``oot_*``
columns of the cohort file) is loaded, counted or printed.

Steps (letters of the task card):
  a) data check of the events with oracle-valued seized / covered amounts and the crossing with the snapshots of d and d + 1;
  c) variant G (empirical) and the mandatory validation (LGD3 and the GARCH-EVT parameters reproduced);
  d) variant L (logistic), only where the pre-registered minimum is met;
  e) realized uncovered share before t against the variant's probability of positive loss;
  f) the five pre-registered selection steps and the ECL with both credibility estimators.

Run: ``venv/Scripts/python.exe scripts/revision_nov/r6_liquidation_severity.py [--sample] [--boot 1000] [--refresh-garch]``.
Outputs (``data/02_interim/revision_nov/``, or ``data/sample/02_interim/revision_nov/`` with ``--sample``): see ``OUTPUTS``.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import MARKOV_PY, NOTEBOOKS_DIR, REPO_ROOT, _cache_path, exec_defs, is_sample_run, output_dir, run_prefix  # noqa: E402
from r6_garch import extract_garch_models  # noqa: E402
from r6_severity_core import (  # noqa: E402
    G_GROUPS, GROUP_ASSET, GROUP_LABEL, MIN_G_DAYS, MIN_G_OBS, MIN_L_DAYS_WITH, MIN_L_DAYS_WITHOUT, ONE_DAY, SCENARIO_T,
    WALLET_GROUP_ASSET, WALLET_GROUP_COLUMNS, WINDOW_DAYS, ResidualDistribution, assert_no_post_valuation, breakeven_quantile,
    breakeven_shock, collateral_group_of, day_block_weights, expit, fit_binomial_logit, group_shock_matrix, lgd_matrix,
    load_liquidation_events, load_oracle_prices, quantiles_dict, snapshot_crossing, tail_nodes, value_events, wallet_shares,
)  # fmt: skip

SCENARIOS = ("baseline_mar2024", "stress_aug2024")
SCENARIO_SHORT = {"baseline_mar2024": "baseline", "stress_aug2024": "stress"}
PROFILES = ("A", "B")
STATES = ("S2", "S3", "S4", "S5", "S6")
ESTIMATORS = {"k3000": "markov_credibility_not_for_prod.csv", "wallets": "markov_credibility_wallets_not_for_prod.csv"}
LGD_NAMES = ("LGD3", "LGD_cond_G", "LGD_cond_L")
MIN_DEBT_USD = 100.0  # base panel of the notebooks (also the at-risk set of variant L)
MIN_GROUP_USD = 1.0  # a wallet "holds" a collateral group above this value (at-risk set of variant L)
N_TAIL = 1000
CI_PERCENTILES = (2.5, 97.5)
MARKOV_STOP_BEFORE = r"^# # Part D\. Estimation"  # same prefix as r1_aux_leakage (the notebook-02 cache holds the (user, day) table)
L_GRID_V_MAX, L_GRID_NODES = 20.0, 4000  # grid of variant L: v = -ln(1 - u) in (0, 20), midpoint cells with exact probabilities
OUTPUTS = [
    "liq_observations_not_for_prod.csv", "liq_G_summary_not_for_prod.csv", "lgd_conditional_wallets_not_for_prod.csv",
    "ecl_conditional_k3000_not_for_prod.csv", "ecl_conditional_wallets_not_for_prod.csv", "severity_conditional_selection_not_for_prod.csv",
]  # fmt: skip
AMBIGUITIES = [
    "Quantile function body: inverse of the empirical cdf of the 730 residuals (same cdf as the notebook's PIT), GPD above 1 - zeta_Z.",
    "Day-block bootstrap of G resamples the dates that have at least one observation (G is conditional on liquidation days); L resamples all 60 calendar dates.",
    "L minimum is read on calendar days (at least 20 with an eligible liquidation and 10 without any), the stricter reading; (day, group) cell counts are reported too.",
    "L at-risk set: wallets with debt >= USD 100 holding >= USD 1 of the group at the snapshot of d; common intercept and slope across groups; G_L(u) proportional to sum_g Nbar_g pi(z_g(u)).",
    "Collateral groups follow notebook 02 (WETH and LSTs, WBTC, UNI, LINK); cbBTC / tBTC (mapped to BTC in notebook 03 Section 19.10) count as other.",
    "Step 2: pass iff the point mass above u* is positive and the bootstrap interval is not [0, 0] in both scenarios (L is trivially positive: its weights are positive everywhere).",
    "Step 3: realized share = G observations with uncovered debt over those with both snapshots; compared with the bootstrap interval of the mass above u* (inclusive); if no crossing exists it is 'not assessable' and does not exclude.",
    "Step 4: relative width = (hi - lo) / point of the S2-S6 ECL/EAD, averaged over the 4 segments and over the two estimators (both reported); segments with a zero point are skipped.",
]  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


def load_user_day(env: dict[str, str], out_dir: Path, valuation: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """The (user, day) table of notebook 02 (valued positions, group USD, HF, profile flags), restricted to days <= t at once.

    Reads the notebook-02 prefix cache directly (only ``user_day`` is unpickled); without a cache the prefix is executed.
    """
    cache_file = _cache_path(out_dir / "_cache", MARKOV_PY, MARKOV_STOP_BEFORE, (), env, "P")
    if cache_file.exists():
        with cache_file.open("rb") as handle:
            blobs: dict[str, bytes] = pickle.load(handle)
        frame = pickle.loads(blobs["user_day"])
        del blobs
    else:
        ns = run_prefix(MARKOV_PY, MARKOV_STOP_BEFORE, (), env, cache_dir=out_dir / "_cache", cache_tag="P")
        frame = ns["user_day"]
        del ns
    frame = frame.assign(scenario=frame["scenario"].map({"baseline": "baseline_mar2024", "stress": "stress_aug2024"}))
    t = frame["scenario"].map(valuation)
    frame = frame.loc[frame["date"] <= t].copy()  # nothing after t is kept (the valuation snapshot at 00:00 UTC of t is allowed)
    frame["user_id"] = frame["user_id"].str.lower()
    return frame.reset_index(drop=True)


def load_cohort(interim: Path) -> pd.DataFrame:
    """Valuation cohort S2-S6 of profiles A and B with EAD, collateral shares, LT_w, LB_w. The ``oot_*`` columns are never read."""
    usecols = ["scenario", "profile", "user_id", "cohort", "date", "state", "health_factor", "total_debt_usd", "total_collateral_usd", *WALLET_GROUP_COLUMNS, "lt_w", "lb_w"]
    frame = pd.read_csv(interim / "markov_wallet_cohorts_not_for_prod.csv", usecols=usecols)
    frame = frame.loc[(frame["cohort"] == "valuation") & frame["state"].isin(STATES) & frame["profile"].isin(PROFILES)].reset_index(drop=True)
    for scenario in SCENARIOS:
        assert set(frame.loc[frame["scenario"] == scenario, "date"]) == {str(SCENARIO_T[scenario].date())}, "unexpected valuation date"
    assert (frame["total_debt_usd"] > 0).all() and (frame["total_collateral_usd"] > 0).all()
    assert np.allclose(frame[list(WALLET_GROUP_COLUMNS)].sum(axis=1), frame["total_collateral_usd"], rtol=1e-9, atol=1e-6)
    assert not frame.duplicated(["scenario", "user_id"]).any()
    frame["ead"] = frame["total_debt_usd"]
    return frame


def attach_pd(cohort: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Add ``pd_k3000`` and ``pd_wallets`` (``pd30_cred`` by scenario, class A/B, state) of the two credibility exports."""
    out = cohort.copy()
    for tag, file_name in ESTIMATORS.items():
        table = pd.read_csv(interim / file_name, usecols=["scenario", "class", "state", "pd30_cred", "k_source"])
        table = table.loc[table["class"].isin(PROFILES), ["scenario", "class", "state", "pd30_cred"]].rename(columns={"class": "profile", "pd30_cred": f"pd_{tag}"})
        out = out.merge(table, on=["scenario", "profile", "state"], how="left", validate="many_to_one")
        assert out[f"pd_{tag}"].notna().all(), f"{tag}: a wallet of S2-S6 has no PD"
    return out


def build_models(garch: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per scenario and asset: the residual distribution plus ``mu_next`` and ``sigma_next`` (the forecast for the candle dated t)."""
    models: dict[str, dict[str, dict[str, Any]]] = {}
    for scenario, by_asset in garch.items():
        models[scenario] = {}
        for asset, m in by_asset.items():
            assert pd.Timestamp(m["z_dates"][-1]) == SCENARIO_T[scenario] - ONE_DAY, "the residual series must end at t - 1"
            dist = ResidualDistribution(m["z"], m["u_z"], m["xi_z"], m["b_z"], m["zeta_z"])
            models[scenario][asset] = {"dist": dist, "mu_next": m["mu_next"], "sigma_next": m["sigma_next"], "z_dates": pd.DatetimeIndex(m["z_dates"]), "z": m["z"]}
    return models


# ---------------------------------------------------------------------------------------------------------------------
# Validation against the notebooks and their exports
# ---------------------------------------------------------------------------------------------------------------------


def validate_garch(garch: dict, models: dict, full_interim: Path) -> dict[str, float]:
    """Max abs diff of the refit parameters against ``evt_garch_params`` and of the tail nodes against the exported / notebook nodes."""
    export = pd.read_csv(full_interim / "evt_garch_params_not_for_prod.csv").set_index(["scenario", "asset"])
    nodes_export = pd.read_csv(full_interim / "evt_tail_shock_nodes_not_for_prod.csv")
    nodes_export = nodes_export.loc[nodes_export["method"] == "garch_evt"]
    keys = {"mu": "mu", "omega": "omega", "alpha": "alpha[1]", "beta": "beta[1]"}
    diffs: dict[str, float] = {name: 0.0 for name in ["mu", "omega", "alpha", "beta", "sigma_next", "mu_next", "u_z", "xi_z", "b_z", "zeta_z", "nodes_vs_export", "nodes_vs_notebook"]}
    u = tail_nodes(0.99, N_TAIL)
    for scenario, by_asset in garch.items():
        for asset, m in by_asset.items():
            row = export.loc[(scenario, asset)]
            for name, key in keys.items():
                diffs[name] = max(diffs[name], abs(m["params"][key] - float(row[name])))
            for name in ("sigma_next", "mu_next", "u_z", "xi_z", "b_z", "zeta_z"):
                diffs[name] = max(diffs[name], abs(m[name] - float(row[name])))
            model = models[scenario][asset]
            mine = -np.expm1(-(model["mu_next"] + model["sigma_next"] * model["dist"].ppf(u)))
            exported = nodes_export.loc[(nodes_export["scenario"] == scenario) & (nodes_export["asset"] == asset)].sort_values("node")["price_shock"].to_numpy()
            assert exported.size == N_TAIL
            diffs["nodes_vs_export"] = max(diffs["nodes_vs_export"], float(np.abs(mine - exported).max()))
            diffs["nodes_vs_notebook"] = max(diffs["nodes_vs_notebook"], float(np.abs(mine - m["nodes_notebook"]).max()))
    return diffs


def notebook_lgd3(cohort: pd.DataFrame, full_interim: Path) -> np.ndarray:
    """LGD3 (``V7t``) of every cohort wallet computed with the notebook-04 functions on the exported ``garch_evt`` nodes."""
    ns: dict[str, Any] = {"np": np, "pd": pd}
    exec_defs(ns, NOTEBOOKS_DIR / "py" / "04_ecl_urp_results.py", ["COLLATERAL_GROUPS", "lgd_at_entry", "collateral_retention_nodes", "lgd_tail_average"])
    nodes = pd.read_csv(full_interim / "evt_tail_shock_nodes_not_for_prod.csv")
    nodes = nodes.loc[(nodes["method"] == "garch_evt") & np.isclose(nodes["confidence_level"], 0.99) & (nodes["horizon_days"] == 1)]
    matrices = {}
    for scenario in SCENARIOS:
        by_asset = nodes.loc[nodes["scenario"] == scenario].pivot(index="node", columns="asset", values="price_shock").sort_index()
        matrices[scenario] = np.vstack([by_asset[a].to_numpy() if a else np.zeros(len(by_asset)) for a in WALLET_GROUP_ASSET])
    frame = cohort[["scenario", "total_collateral_usd", *WALLET_GROUP_COLUMNS]]
    retention_nodes = ns["collateral_retention_nodes"](frame, matrices)
    return ns["lgd_tail_average"](np.ones(len(cohort)), cohort["lt_w"].to_numpy(), cohort["lb_w"].to_numpy(), retention_nodes)


# ---------------------------------------------------------------------------------------------------------------------
# Step a) observations
# ---------------------------------------------------------------------------------------------------------------------


def build_observations(scenario: str, raw_dir: Path, user_day: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Wallet x day x group observations of one scenario with oracle-valued amounts, snapshot crossing and the market quantile ``u``."""
    t = SCENARIO_T[scenario]
    events = load_liquidation_events(raw_dir / scenario / "thegraph_events" / "liquidation_calls.csv", t)
    prices = load_oracle_prices(raw_dir / scenario / "prices" / "aave_oracle_daily.csv", t)
    events = value_events(events, prices)
    events["group"] = collateral_group_of(events["collateral_symbol"])
    assert_no_post_valuation(events["date"], t)
    check: dict[str, Any] = {"events": len(events), "wallets": events["user_id"].nunique(), "days": events["date"].nunique(), "unpriced_events": int(events[["seized_usd", "covered_usd"]].isna().any(axis=1).sum())}
    check["wallet_days"] = len(events.drop_duplicates(["user_id", "date"]))
    ratio = (events["seized_usd"] / events["covered_usd"]).replace([np.inf, -np.inf], np.nan).dropna()
    check["ratio"] = {**quantiles_dict(ratio.to_numpy()), "mean": float(ratio.mean()), "n": int(ratio.size)}
    by_group = {}
    for group in [*G_GROUPS, "other"]:
        block = events.loc[events["group"] == group]
        by_group[group] = {"events": len(block), "wallets": block["user_id"].nunique(), "wallet_days": len(block.drop_duplicates(["user_id", "date"])), "days": block["date"].nunique()}
    check["by_group"] = by_group
    obs = (
        events.groupby(["user_id", "date", "group"], sort=True)
        .agg(n_calls=("id", "size"), seized_usd=("seized_usd", "sum"), covered_usd=("covered_usd", "sum"), collateral_symbols=("collateral_symbol", lambda s: "|".join(sorted(set(s)))))
        .reset_index()
    )
    obs.insert(0, "scenario", scenario)
    obs = snapshot_crossing(obs, user_day.loc[user_day["scenario"] == scenario], t)
    obs["in_G"] = obs["group"].isin(G_GROUPS)
    obs["asset"] = obs["group"].map(GROUP_ASSET)
    obs["z"] = np.nan
    obs["u"] = np.nan
    for group in G_GROUPS:
        asset = GROUP_ASSET[group]
        mask = (obs["group"] == group).to_numpy()
        m = models[scenario][asset]
        z = pd.Series(m["z"], index=m["z_dates"]).reindex(obs.loc[mask, "date"])
        assert z.notna().all(), f"{scenario}/{asset}: an event day has no standardised residual"
        assert (z.index < t).all()
        obs.loc[mask, "z"] = z.to_numpy()
        obs.loc[mask, "u"] = m["dist"].cdf(z.to_numpy())
    obs["profile_ab_before"] = obs["profile_a_before"].eq(True) | obs["profile_b_before"].eq(True)
    assert_no_post_valuation(obs["date"], t, "observations")
    check["obs_by_group"] = {group: int((obs["group"] == group).sum()) for group in [*G_GROUPS, "other"]}
    return obs, check


def crossing_summary(obs: pd.DataFrame) -> dict[str, Any]:
    """Counts of the snapshot crossing at wallet-day level (all groups) and the realized loss measures."""
    wd = obs.drop_duplicates(["user_id", "date"])
    both = wd.loc[wd["has_before"] & wd["has_after"]]
    return {
        "wallet_days": len(wd), "with_before": int(wd["has_before"].sum()), "with_after": int(wd["has_after"].sum()), "with_both": len(both),
        "uncovered_wallet_days": int(both["uncovered_flag"].sum()), "uncovered_usd": float(both["uncovered_usd"].sum()),
        "debt_before_usd": float(both["debt_before"].sum()),
        "loss_rate_total": float(both["uncovered_usd"].sum() / both["debt_before"].sum()) if len(both) and both["debt_before"].sum() > 0 else np.nan,
        "loss_rate_mean_uncovered": float(both.loc[both["uncovered_flag"], "loss_rate"].mean()) if both["uncovered_flag"].any() else np.nan,
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Variant G
# ---------------------------------------------------------------------------------------------------------------------


class Segment:
    """Wallets of one scenario with the weight columns of the ECL aggregation (``H = LGD^T A``)."""

    def __init__(self, scenario: str, cohort: pd.DataFrame) -> None:
        self.scenario = scenario
        self.frame = cohort.loc[cohort["scenario"] == scenario].reset_index(drop=True)
        self.shares = wallet_shares(self.frame)
        self.lt, self.lb = self.frame["lt_w"].to_numpy(), self.frame["lb_w"].to_numpy()
        self.columns: list[tuple[str, str, str]] = []  # (kind, profile, state); kind = ead | ecl_k3000 | ecl_wallets
        weights = []
        for profile in PROFILES:
            for state in STATES:
                mask = ((self.frame["profile"] == profile) & (self.frame["state"] == state)).to_numpy()
                ead = self.frame["ead"].to_numpy() * mask
                weights.append(ead)
                self.columns.append(("ead", profile, state))
                for tag in ESTIMATORS:
                    weights.append(ead * self.frame[f"pd_{tag}"].to_numpy())
                    self.columns.append((f"ecl_{tag}", profile, state))
        self.weights = np.vstack(weights).T  # (wallets, columns)

    def lgd(self, shocks: np.ndarray) -> np.ndarray:
        return lgd_matrix(self.shares, self.lt, self.lb, shocks)

    def column_index(self, kind: str, profile: str, state: str) -> int:
        return self.columns.index((kind, profile, state))


def ecl_lines(totals: np.ndarray, segment: Segment) -> dict[tuple[str, str, str, str], float]:
    """``{(profile, state_or_total, kind): value}`` from a vector of column totals (sum of the wallet columns)."""
    out: dict[tuple[str, str, str, str], float] = {}
    for profile in PROFILES:
        for kind in ["ead", *[f"ecl_{tag}" for tag in ESTIMATORS]]:
            for state in STATES:
                out[(profile, state, kind, "")] = float(totals[segment.column_index(kind, profile, state)])
    return out


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    return (float(np.percentile(values, CI_PERCENTILES[0])), float(np.percentile(values, CI_PERCENTILES[1]))) if values.size else (np.nan, np.nan)


def ecl_over_ead_bp(ecl: np.ndarray, ead: np.ndarray) -> np.ndarray:
    return 1e4 * ecl / ead


def bootstrap_G(
    segment: Segment, shocks_obs: np.ndarray, obs_u: np.ndarray, date_codes: np.ndarray, n_dates: int, u_star: float, boot: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Day-block bootstrap (resample whole dates with observations) of G: mass above u*, ECL columns of every replicate.

    The LGD of every wallet at every observation is computed once (``lgd_obs``, wallets x observations); a replicate only changes the
    multiplicity of the observations, so ``totals_b = (c_b @ lgd_obs^T) @ weights``.
    """
    lgd_obs = segment.lgd(shocks_obs)  # (wallets, obs)
    h = lgd_obs.T @ segment.weights  # (obs, columns)
    above = (obs_u > u_star).astype(float)
    totals = np.empty((boot, segment.weights.shape[1]))
    mass = np.empty(boot)
    for b in range(boot):
        multiplicity = day_block_weights(date_codes, n_dates, rng)
        c = multiplicity / multiplicity.sum()
        totals[b] = c @ h
        mass[b] = float(c @ above)
    point = np.full(obs_u.size, 1.0 / obs_u.size) @ h
    return {"lgd_obs": lgd_obs, "point_totals": point, "boot_totals": totals, "boot_mass": mass, "mass_point": float(above.mean())}


# ---------------------------------------------------------------------------------------------------------------------
# Variant L
# ---------------------------------------------------------------------------------------------------------------------


def build_L_cells(scenario: str, obs: pd.DataFrame, user_day: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Cells (calendar day d, collateral group): at-risk wallets, liquidated wallets and the standardised residual of the day."""
    t = SCENARIO_T[scenario]
    days = pd.date_range(t - WINDOW_DAYS * ONE_DAY, t - ONE_DAY, freq="D")
    ud = user_day.loc[(user_day["scenario"] == scenario) & (user_day["date"] >= days[0]) & (user_day["date"] <= days[-1]) & (user_day["total_debt_usd"] >= MIN_DEBT_USD)]
    assert_no_post_valuation(ud["date"], t, "L snapshots")
    rows = []
    for group in G_GROUPS:
        asset = GROUP_ASSET[group]
        at_risk = ud.loc[ud[f"{group}_usd"] >= MIN_GROUP_USD].groupby("date").size().reindex(days, fill_value=0)
        block = obs.loc[obs["in_G"] & (obs["group"] == group) & obs["has_before"]]
        block = block.merge(ud[["user_id", "date", f"{group}_usd"]].rename(columns={f"{group}_usd": "group_usd_before"}), on=["user_id", "date"], how="inner")
        block = block.loc[block["group_usd_before"] >= MIN_GROUP_USD]
        liquidated = block.groupby("date").size().reindex(days, fill_value=0)
        m = models[scenario][asset]
        z = pd.Series(m["z"], index=m["z_dates"]).reindex(days)
        assert z.notna().all()
        rows.append(pd.DataFrame({"scenario": scenario, "date": days, "group": group, "asset": asset, "trials": at_risk.to_numpy(), "successes": liquidated.to_numpy(), "z": z.to_numpy()}))
    cells = pd.concat(rows, ignore_index=True)
    cells["date_code"] = cells["date"].map({d: i for i, d in enumerate(days)})
    return cells


def l_minimum(obs: pd.DataFrame, cells: pd.DataFrame, t: pd.Timestamp) -> dict[str, Any]:
    """Counts behind the pre-registered minimum of L (calendar days and (day, group) cells with and without eligible liquidations)."""
    days_with = obs.loc[obs["in_G"], "date"].nunique()
    cell_with = int((cells["successes"] > 0).sum())
    return {"days_with": int(days_with), "days_without": WINDOW_DAYS - int(days_with), "cells_with": cell_with, "cells_without": int((cells["successes"] == 0).sum())}


def l_design(cells: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(cells)), cells["z"].to_numpy()])


def fit_L(cells: pd.DataFrame, multiplicity: np.ndarray | None = None) -> dict[str, object]:
    m = np.ones(len(cells)) if multiplicity is None else multiplicity[cells["date_code"].to_numpy()]
    return fit_binomial_logit(l_design(cells), cells["successes"].to_numpy() * m, cells["trials"].to_numpy() * m)


def l_grid() -> tuple[np.ndarray, np.ndarray]:
    """Quantile grid u_j = 1 - exp(-v_j) with the exact probability of each cell of v (it includes the GPD tail down to 1 - u ~ 2e-9)."""
    edges = np.linspace(0.0, L_GRID_V_MAX, L_GRID_NODES + 1)
    probs = np.exp(-edges[:-1]) - np.exp(-edges[1:])
    mid = 0.5 * (edges[:-1] + edges[1:])
    return -np.expm1(-mid), probs


def L_weights(coef: np.ndarray, nbar: dict[str, float], z_by_group: dict[str, np.ndarray], probs: np.ndarray) -> np.ndarray:
    """G_L(u_j) proportional to P(u_j) * sum_g Nbar_g pi(z_g(u_j)): the market quantile on a liquidation day (Bayes on the day-t law of u)."""
    mixture = sum(nbar[g] * expit(coef[0] + coef[1] * z_by_group[g]) for g in G_GROUPS)
    w = probs * mixture
    return w / w.sum()


def run_L(scenario: str, cells: pd.DataFrame, segment: Segment, models: dict, u_star: float, boot: int, rng: np.random.Generator) -> dict[str, Any]:
    """Point fit, day-block bootstrap (all 60 calendar dates), G_L and its ECL columns."""
    u_grid, probs = l_grid()
    shocks = group_shock_matrix(u_grid, models[scenario])
    z_by_group = {g: models[scenario][GROUP_ASSET[g]]["dist"].ppf(u_grid) for g in G_GROUPS}
    h = segment.lgd(shocks).T @ segment.weights  # (nodes, columns)
    above = (u_grid > u_star).astype(float)
    pivot_n = cells.pivot(index="date_code", columns="group", values="trials")[list(G_GROUPS)].to_numpy()  # (days, groups)
    n_days = pivot_n.shape[0]
    point = fit_L(cells)
    out: dict[str, Any] = {"fit": point, "u_grid": u_grid, "probs": probs}
    if not (point["converged"] and point["coef"][1] > 0):
        out["usable"] = False
        return out
    nbar = dict(zip(G_GROUPS, pivot_n.mean(axis=0)))
    g_point = L_weights(point["coef"], nbar, z_by_group, probs)
    out.update(usable=True, g_point=g_point, mass_point=float(g_point @ above), point_totals=g_point @ h, lgd_nodes=None)
    slopes, mass, totals, failed = [], [], [], 0
    for _ in range(boot):
        drawn = rng.integers(0, n_days, size=n_days)
        multiplicity = np.bincount(drawn, minlength=n_days).astype(float)
        fit = fit_L(cells, multiplicity)
        if not fit["converged"]:
            failed += 1
            continue
        nbar_b = dict(zip(G_GROUPS, (multiplicity @ pivot_n) / multiplicity.sum()))
        g_b = L_weights(fit["coef"], nbar_b, z_by_group, probs)
        slopes.append(float(fit["coef"][1]))
        mass.append(float(g_b @ above))
        totals.append(g_b @ h)
    out.update(boot_slopes=np.array(slopes), boot_mass=np.array(mass), boot_totals=np.vstack(totals) if totals else np.empty((0, segment.weights.shape[1])), boot_failed=failed, shocks=shocks, g=g_point)
    out["slope_ci"] = percentile_interval(out["boot_slopes"])
    out["l_valid"] = bool(point["coef"][1] > 0 and np.isfinite(out["slope_ci"][0]) and out["slope_ci"][0] > 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def ecl_table(segments: dict[str, Segment], lgd_wallet: dict[str, dict[str, np.ndarray]], boot: dict[str, dict[str, Any]], estimator: str) -> pd.DataFrame:
    """Rows scenario x profile x lgd x state (S2-S6 and the subtotal): n, EAD, PD, EAD-weighted LGD, ECL, ECL/EAD in bp and the bootstrap interval."""
    rows = []
    for scenario, segment in segments.items():
        frame = segment.frame
        for lgd_name, values in lgd_wallet[scenario].items():
            if values is None:
                continue
            for profile in PROFILES:
                lines: list[tuple[str, np.ndarray]] = [(state, ((frame["profile"] == profile) & (frame["state"] == state)).to_numpy()) for state in STATES]
                lines.append(("S2-S6", (frame["profile"] == profile).to_numpy()))
                for line, mask in lines:
                    ead, pdv = frame["ead"].to_numpy()[mask], frame[f"pd_{estimator}"].to_numpy()[mask]
                    n, ead_sum = int(mask.sum()), float(ead.sum())
                    ecl = float((ead * pdv * values[mask]).sum())
                    lo = hi = np.nan
                    b = boot.get(scenario, {}).get(lgd_name)
                    if b is not None and n > 0:
                        states = STATES if line == "S2-S6" else (line,)
                        cols_ecl = [segment.column_index(f"ecl_{estimator}", profile, s) for s in states]
                        cols_ead = [segment.column_index("ead", profile, s) for s in states]
                        ratio = ecl_over_ead_bp(b["boot_totals"][:, cols_ecl].sum(axis=1), b["point_ead"][cols_ead].sum())
                        lo, hi = percentile_interval(ratio)
                    rows.append(
                        {"scenario": scenario, "profile": profile, "lgd": lgd_name, "state": line, "n": n, "ead": ead_sum,
                         "pd30": float((ead * pdv).sum() / ead_sum) if ead_sum > 0 else np.nan,
                         "lgd_weighted_ead": float((ead * values[mask]).sum() / ead_sum) if ead_sum > 0 else np.nan,
                         "ecl": ecl, "ecl_over_ead_bp": float(1e4 * ecl / ead_sum) if ead_sum > 0 else np.nan, "ci_lo_bp": lo, "ci_hi_bp": hi}
                    )  # fmt: skip
    return pd.DataFrame(rows)


def mean_relative_width(table: pd.DataFrame, lgd_name: str) -> tuple[float, int]:
    """Average over the segments (scenario x profile) of (hi - lo) / point of the S2-S6 ECL/EAD, skipping zero points."""
    block = table.loc[(table["lgd"] == lgd_name) & (table["state"] == "S2-S6")]
    widths = [(r.ci_hi_bp - r.ci_lo_bp) / r.ecl_over_ead_bp for r in block.itertuples() if r.ecl_over_ead_bp > 0 and np.isfinite(r.ci_hi_bp)]
    return (float(np.mean(widths)) if widths else np.nan), len(widths)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", action="store_true", help="events, cohorts and snapshots from data/sample (GARCH prices and exports stay the full ones)")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap replicates (pre-registered: 1000)")
    parser.add_argument("--refresh-garch", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    raw_rel = "../data/sample" if args.sample else os.environ.get("MARKOV_RAW_DATA_DIR", "../data/01_raw")
    env = {"MARKOV_RAW_DATA_DIR": raw_rel}
    sample = is_sample_run(env)
    raw_dir = (NOTEBOOKS_DIR / raw_rel).resolve()
    interim = REPO_ROOT / ("data/sample/02_interim" if sample else "data/02_interim")
    full_interim = REPO_ROOT / "data/02_interim"
    out_dir = output_dir(env)
    print(f"R6 liquidation-conditional severity on {'SAMPLE' if sample else 'FULL'} data; raw {raw_dir}; output {out_dir.relative_to(REPO_ROOT)}; B = {args.boot}")
    timings: dict[str, float] = {}

    # --- GARCH-EVT (notebook 03 prefix, no candle dated t or later enters the fit) ---------------------------------
    garch, info = extract_garch_models((REPO_ROOT / "data/02_interim/revision_nov") / "_cache", refresh=args.refresh_garch)
    timings["garch_refit"] = info["seconds"]
    models = build_models(garch)
    diffs = validate_garch(garch, models, full_interim)
    print("\nVALIDATION 1: refit GARCH-EVT against the exports (max abs diff; mu and omega in the 100x estimation scale)")
    print("  " + ", ".join(f"{k}={v:.2e}" for k, v in diffs.items()))

    # --- cohort and PD ----------------------------------------------------------------------------------------------
    cohort = attach_pd(load_cohort(interim), interim)
    segments = {s: Segment(s, cohort) for s in SCENARIOS}
    print("\nValuation cohort S2-S6 (profiles A and B):", {s: len(seg.frame) for s, seg in segments.items()})

    # --- LGD3 reproduction (V7t) ------------------------------------------------------------------------------------
    u_tail = tail_nodes(0.99, N_TAIL)
    lgd3 = {s: seg.lgd(group_shock_matrix(u_tail, models[s])).mean(axis=1) for s, seg in segments.items()}
    lgd3_all = np.concatenate([lgd3[s] for s in SCENARIOS])
    reference = notebook_lgd3(pd.concat([segments[s].frame for s in SCENARIOS], ignore_index=True), full_interim)
    lgd3_diff = float(np.abs(lgd3_all - reference).max())
    print(f"VALIDATION 2: G = uniform(0.99, 1) with {N_TAIL} nodes vs notebook-04 LGD3 (V7t) wallet by wallet: max abs diff {lgd3_diff:.2e} over {lgd3_all.size} wallets")
    ecl_main = pd.read_csv(full_interim / "ecl_main_not_for_prod.csv")
    main_diffs = []
    for scenario in SCENARIOS:
        seg = segments[scenario]
        for profile in PROFILES:
            m = (seg.frame["profile"] == profile).to_numpy()
            mine = float((seg.frame["ead"] * seg.frame["pd_k3000"] * lgd3[scenario])[m].sum() / seg.frame["ead"][m].sum())
            row = ecl_main.loc[(ecl_main["scenario"] == scenario) & (ecl_main["profile"] == profile) & (ecl_main["pd_estimator"] == "credibility") & (ecl_main["lgd_variant"] == "V7t") & (ecl_main["state"] == "S2-S6")]
            main_diffs.append(abs(mine - float(row["ecl_over_ead"].iloc[0])))
    print(f"  ECL/EAD (k3000, S2-S6) of my LGD3 vs ecl_main V7t credibility: max abs diff {max(main_diffs):.2e}")

    # --- step a) -------------------------------------------------------------------------------------------------
    tick = time.perf_counter()
    user_day = load_user_day(env, REPO_ROOT / "data/02_interim/revision_nov" if not sample else out_dir, SCENARIO_T)
    timings["load_user_day"] = time.perf_counter() - tick
    assert (user_day["date"] <= user_day["scenario"].map(SCENARIO_T)).all()
    obs_by, checks, crossings = {}, {}, {}
    for scenario in SCENARIOS:
        obs_by[scenario], checks[scenario] = build_observations(scenario, raw_dir, user_day, models)
        crossings[scenario] = crossing_summary(obs_by[scenario])
        c, x = checks[scenario], crossings[scenario]
        print(f"\nSTEP a) {scenario}: liquidationCalls dated in [t-60, t-1]: events {c['events']}, wallets {c['wallets']}, wallet-days {c['wallet_days']}, distinct days {c['days']}; events without oracle price {c['unpriced_events']}")
        for group, v in c["by_group"].items():
            print(f"    {GROUP_LABEL[group]:12s} events {v['events']:5d} wallets {v['wallets']:5d} wallet-days {v['wallet_days']:5d} days {v['days']:3d}")
        r = c["ratio"]
        print(f"    seized/covered USD (n={r['n']}): q05 {r['q05']:.3f} q25 {r['q25']:.3f} q50 {r['q50']:.3f} q75 {r['q75']:.3f} q95 {r['q95']:.3f} max {r['max']:.3f} mean {r['mean']:.3f}")
        print(f"    crossing with snapshots d and d+1: {x}")
    all_obs = pd.concat(obs_by.values(), ignore_index=True)

    # --- step c) variant G ---------------------------------------------------------------------------------------
    breakeven = pd.read_csv(full_interim / "evt_breakeven_not_for_prod.csv")
    summary: list[dict[str, Any]] = []

    def add(scenario: str, variant: str, population: str, metric: str, value: float | str, lo: float = np.nan, hi: float = np.nan, note: str = "") -> None:
        summary.append({"scenario": scenario, "variant": variant, "population": population, "metric": metric, "value": value, "ci_lo": lo, "ci_hi": hi, "note": note})

    for scenario in SCENARIOS:
        c, x = checks[scenario], crossings[scenario]
        add(scenario, "data_check", "all_calls", "events", c["events"])
        add(scenario, "data_check", "all_calls", "wallets", c["wallets"])
        add(scenario, "data_check", "all_calls", "wallet_days", c["wallet_days"])
        add(scenario, "data_check", "all_calls", "distinct_days", c["days"])
        for group, v in c["by_group"].items():
            for key, val in v.items():
                add(scenario, "data_check", group, key, val)
        for key, val in c["ratio"].items():
            add(scenario, "data_check", "seized_over_covered", key, val)
        for key, val in x.items():
            add(scenario, "data_check", "crossing", key, val)

    g_res: dict[str, dict[str, Any]] = {}
    ustar_by: dict[str, float] = {}
    tick = time.perf_counter()
    for s_idx, scenario in enumerate(SCENARIOS):
        seg, t = segments[scenario], SCENARIO_T[scenario]
        g_obs = obs_by[scenario].loc[obs_by[scenario]["in_G"]].reset_index(drop=True)
        assert g_obs["date"].max() < t
        u = g_obs["u"].to_numpy()
        codes, uniques = pd.factorize(g_obs["date"], sort=True)
        row = breakeven.loc[(breakeven["scenario"] == scenario) & (breakeven["aave_symbol"] == "WETH")].iloc[0]
        s_star = breakeven_shock(float(row["lt"]), float(row["lb"]))
        assert abs(s_star - float(row["breakeven_with_bonus"])) < 1e-12
        eth = models[scenario]["ETH"]
        u_star = breakeven_quantile(s_star, eth["dist"], eth["mu_next"], eth["sigma_next"])
        ustar_by[scenario] = u_star
        shocks_obs = group_shock_matrix(u, models[scenario])
        rng = np.random.default_rng([20241112, s_idx, 1])
        res = bootstrap_G(seg, shocks_obs, u, codes, len(uniques), u_star, args.boot, rng)
        res["point_ead"] = seg.weights.sum(axis=0)
        res["n_obs"], res["n_days"], res["u"] = len(g_obs), len(uniques), u
        res["min_met"] = bool(len(g_obs) >= MIN_G_OBS and len(uniques) >= MIN_G_DAYS)
        res["mass_ci"] = percentile_interval(res["boot_mass"])
        res["lgd_wallet"] = res["lgd_obs"].mean(axis=1)
        assert np.allclose(res["lgd_wallet"] @ seg.weights, res["point_totals"], rtol=1e-9, atol=1e-6)
        g_res[scenario] = res
        q = quantiles_dict(u)
        print(f"\nSTEP c) variant G, {scenario}: observations {len(g_obs)} (wallet x day x group) on {len(uniques)} distinct days; minimum (>=30 obs, >=10 days) met: {res['min_met']}")
        print(f"    u quantiles: {', '.join(f'{k} {v:.4f}' for k, v in q.items())}; share above 0.95: {(u > 0.95).mean():.3f}, above 0.99: {(u > 0.99).mean():.3f}")
        print(f"    WETH-only wallet at HF=1: break-even shock {s_star:.4f}, u* = {u_star:.4f}; G-mass above u* = {res['mass_point']:.4f} [{res['mass_ci'][0]:.4f}, {res['mass_ci'][1]:.4f}] ({int((u > u_star).sum())} observations)")
        for metric, value in {"n_obs": len(g_obs), "n_days": len(uniques), **q}.items():
            add(scenario, "G", "all_protocol", metric, value)
        add(scenario, "G", "all_protocol", "share_u_gt_0.95", float((u > 0.95).mean()))
        add(scenario, "G", "all_protocol", "share_u_gt_0.99", float((u > 0.99).mean()))
        add(scenario, "G", "all_protocol", "breakeven_shock_WETH", s_star)
        add(scenario, "G", "all_protocol", "u_star", u_star)
        add(scenario, "G", "all_protocol", "mass_above_u_star", res["mass_point"], *res["mass_ci"])
        add(scenario, "G", "all_protocol", "n_obs_above_u_star", int((u > u_star).sum()))
        add(scenario, "G", "all_protocol", "minimum_met", str(res["min_met"]))
        for group in G_GROUPS:
            add(scenario, "G", f"group_{group}", "n_obs", int((g_obs["group"] == group).sum()))
        # A and B wallets alone (check, only if the minimum is met)
        ab = g_obs.loc[g_obs["profile_ab_before"]]
        ab_days = ab["date"].nunique()
        add(scenario, "G", "profiles_A_B_only", "n_obs", len(ab))
        add(scenario, "G", "profiles_A_B_only", "n_days", ab_days)
        if len(ab) >= MIN_G_OBS and ab_days >= MIN_G_DAYS:
            ab_codes, ab_uniques = pd.factorize(ab["date"], sort=True)
            ab_rng, ab_above = np.random.default_rng([20241112, s_idx, 3]), (ab["u"].to_numpy() > u_star).astype(float)
            ab_mass = np.array([(lambda m: float((m / m.sum()) @ ab_above))(day_block_weights(ab_codes, len(ab_uniques), ab_rng)) for _ in range(args.boot)])
            add(scenario, "G", "profiles_A_B_only", "mass_above_u_star", float(ab_above.mean()), *percentile_interval(ab_mass))
            add(scenario, "G", "profiles_A_B_only", "u_q50", float(ab["u"].median()))
            add(scenario, "G", "profiles_A_B_only", "minimum_met", "True")
            print(f"    A and B wallets alone: {len(ab)} obs on {ab_days} days; mass above u* {ab_above.mean():.4f} [{percentile_interval(ab_mass)[0]:.4f}, {percentile_interval(ab_mass)[1]:.4f}]")
        else:
            add(scenario, "G", "profiles_A_B_only", "minimum_met", "False")
            print(f"    A and B wallets alone: {len(ab)} obs on {ab_days} days (minimum not met: not estimated)")
        # realized loss (step e input)
        crossed = g_obs.loc[g_obs["has_before"] & g_obs["has_after"]]
        res["realized_n"], res["realized_share"] = len(crossed), (float(crossed["uncovered_flag"].mean()) if len(crossed) else np.nan)
        res["realized_k"] = int(crossed["uncovered_flag"].sum())
        add(scenario, "realized", "G_observations", "obs_with_both_snapshots", len(crossed))
        add(scenario, "realized", "G_observations", "obs_uncovered", res["realized_k"])
        add(scenario, "realized", "G_observations", "uncovered_share", res["realized_share"])
        add(scenario, "realized", "G_observations", "uncovered_usd", float(crossed["uncovered_usd"].sum()))
        add(scenario, "realized", "G_observations", "loss_rate_vs_debt_before", float(crossed["uncovered_usd"].sum() / crossed["debt_before"].sum()) if len(crossed) else np.nan)
        print(f"    realized (G observations with both snapshots): {len(crossed)}; uncovered (debt > USD 1 and collateral < debt): {res['realized_k']} = {res['realized_share']:.4f}; uncovered USD {crossed['uncovered_usd'].sum():,.0f}")
    timings["variant_G"] = time.perf_counter() - tick

    # --- step d) variant L ---------------------------------------------------------------------------------------
    l_res: dict[str, dict[str, Any]] = {}
    l_ok: dict[str, bool] = {}
    tick = time.perf_counter()
    for s_idx, scenario in enumerate(SCENARIOS):
        t = SCENARIO_T[scenario]
        cells = build_L_cells(scenario, obs_by[scenario], user_day, models)
        counts = l_minimum(obs_by[scenario], cells, t)
        meets_counts = counts["days_with"] >= MIN_L_DAYS_WITH and counts["days_without"] >= MIN_L_DAYS_WITHOUT
        for key, val in counts.items():
            add(scenario, "L", "all_protocol", key, val)
        add(scenario, "L", "all_protocol", "n_obs_in_risk_set", int(cells["successes"].sum()))
        print(f"\nSTEP d) variant L, {scenario}: calendar days with eligible liquidations {counts['days_with']} / without {counts['days_without']} (minimum 20 / 10); (day, group) cells with {counts['cells_with']} / without {counts['cells_without']}; liquidated wallets in the risk set {int(cells['successes'].sum())}")
        l_ok[scenario] = False
        if not meets_counts:
            add(scenario, "L", "all_protocol", "estimable", "False", note=f"calendar days with / without liquidations = {counts['days_with']} / {counts['days_without']} (minimum {MIN_L_DAYS_WITH} / {MIN_L_DAYS_WITHOUT})")
            print("    NOT ESTIMABLE (pre-registered minimum not met)")
            continue
        res = run_L(scenario, cells, segments[scenario], models, ustar_by[scenario], args.boot, np.random.default_rng([20241112, s_idx, 2]))
        fit = res["fit"]
        add(scenario, "L", "all_protocol", "converged", str(bool(fit["converged"])))
        add(scenario, "L", "all_protocol", "intercept", float(fit["coef"][0]))
        add(scenario, "L", "all_protocol", "slope", float(fit["coef"][1]), *(res.get("slope_ci", (np.nan, np.nan))))
        if not res["usable"]:
            add(scenario, "L", "all_protocol", "estimable", "False", note="fit did not converge or slope not positive")
            print(f"    NOT ESTIMABLE: converged {fit['converged']}, slope {fit['coef'][1]:.4f}")
            continue
        l_ok[scenario] = res["l_valid"]
        add(scenario, "L", "all_protocol", "boot_failed_fits", res["boot_failed"])
        add(scenario, "L", "all_protocol", "estimable", str(res["l_valid"]), note="slope > 0 and bootstrap interval excludes 0" if res["l_valid"] else "bootstrap interval of the slope includes 0")
        res["mass_ci"] = percentile_interval(res["boot_mass"])
        res["point_ead"] = segments[scenario].weights.sum(axis=0)
        add(scenario, "L", "all_protocol", "u_star", ustar_by[scenario])
        add(scenario, "L", "all_protocol", "mass_above_u_star", res["mass_point"], *res["mass_ci"])
        print(f"    slope {fit['coef'][1]:.4f} (bootstrap {res['slope_ci'][0]:.4f}, {res['slope_ci'][1]:.4f}); failed refits {res['boot_failed']}; mass above u* {res['mass_point']:.4f} [{res['mass_ci'][0]:.4f}, {res['mass_ci'][1]:.4f}]; estimable: {res['l_valid']}")
        res["lgd_wallet"] = segments[scenario].lgd(res["shocks"]) @ res["g"]
        l_res[scenario] = res
    timings["variant_L"] = time.perf_counter() - tick
    del user_day

    # --- tables, step e) and selection f) ------------------------------------------------------------------------
    l_both = all(l_ok.get(s, False) for s in SCENARIOS)
    lgd_wallet = {
        s: {"LGD3": lgd3[s], "LGD_cond_G": g_res[s]["lgd_wallet"], "LGD_cond_L": (l_res[s]["lgd_wallet"] if l_ok.get(s, False) else None)} for s in SCENARIOS
    }
    lgd_for_ecl = {s: {**lgd_wallet[s], "LGD_cond_L": lgd_wallet[s]["LGD_cond_L"] if l_both else None} for s in SCENARIOS}
    boot_inputs = {s: {"LGD_cond_G": g_res[s], **({"LGD_cond_L": l_res[s]} if l_both else {})} for s in SCENARIOS}
    ecl_tables = {tag: ecl_table(segments, lgd_for_ecl, boot_inputs, tag) for tag in ESTIMATORS}
    for tag, table in ecl_tables.items():
        table.to_csv(out_dir / f"ecl_conditional_{tag}_not_for_prod.csv", index=False)

    selection: list[dict[str, Any]] = []

    def record(variant: str, step: int, passed: bool | None, evidence: str) -> None:
        selection.append({"variant": variant, "step": step, "passed": passed, "evidence": evidence})
        print(f"    [{variant}] step {step}: {'PASS' if passed else ('n/a' if passed is None else 'FAIL')} - {evidence}")

    print("\nSTEP e/f) pre-registered selection")
    alive = {"G": True, "L": True}
    for variant in ("G", "L"):
        if variant == "G":
            met = {s: g_res[s]["min_met"] for s in SCENARIOS}
            ev = "; ".join(f"{s}: {g_res[s]['n_obs']} obs on {g_res[s]['n_days']} days" for s in SCENARIOS)
        else:
            met = {s: l_ok.get(s, False) for s in SCENARIOS}
            ev = "; ".join(f"{s}: " + ("estimable" if met[s] else "not estimable (see summary counts)") for s in SCENARIOS)
        alive[variant] = all(met.values())
        record(variant, 1, alive[variant], ev)
    mass_ci = {"G": {s: g_res[s]["mass_ci"] for s in SCENARIOS}, "G_pt": {s: g_res[s]["mass_point"] for s in SCENARIOS}}
    if l_both:
        mass_ci["L"] = {s: l_res[s]["mass_ci"] for s in SCENARIOS}
        mass_ci["L_pt"] = {s: l_res[s]["mass_point"] for s in SCENARIOS}
    for variant in ("G", "L"):
        if not alive[variant]:
            record(variant, 2, False, "excluded at step 1")
            continue
        ok = all(mass_ci[f"{variant}_pt"][s] > 0 and mass_ci[variant][s][1] > 0 for s in SCENARIOS)
        record(variant, 2, ok, "; ".join(f"{s}: mass above u* {mass_ci[f'{variant}_pt'][s]:.4f} [{mass_ci[variant][s][0]:.4f}, {mass_ci[variant][s][1]:.4f}]" for s in SCENARIOS))
        alive[variant] = ok
    def realized_text(variant: str) -> str:
        """Realized uncovered share against the variant's bootstrap interval of the mass above u* (also shown for excluded variants)."""
        if f"{variant}_pt" not in mass_ci:
            return "variant not estimated in both scenarios"
        parts = []
        for s in SCENARIOS:
            n, share = g_res[s]["realized_n"], g_res[s]["realized_share"]
            lo, hi = mass_ci[variant][s]
            verdict = "no observation with both snapshots" if n == 0 else ("inside" if lo <= share <= hi else "outside")
            parts.append(f"{s}: realized uncovered share {share:.4f} ({g_res[s]['realized_k']}/{n}) vs interval [{lo:.4f}, {hi:.4f}] -> {verdict}")
        return "; ".join(parts)

    for variant in ("G", "L"):
        if not alive[variant]:
            record(variant, 3, False, "excluded at an earlier step; informative: " + realized_text(variant))
            continue
        assessable = all(g_res[s]["realized_n"] > 0 for s in SCENARIOS)
        ok = all(mass_ci[variant][s][0] <= g_res[s]["realized_share"] <= mass_ci[variant][s][1] for s in SCENARIOS if g_res[s]["realized_n"] > 0)
        record(variant, 3, ok if assessable else None, realized_text(variant))
        alive[variant] = ok
    widths: dict[str, dict[str, tuple[float, int]]] = {}
    for variant, lgd_name in (("G", "LGD_cond_G"), ("L", "LGD_cond_L")):
        if not (variant == "G" or l_both):
            continue
        widths[variant] = {tag: mean_relative_width(ecl_tables[tag], lgd_name) for tag in ESTIMATORS}
    width_text = {v: ", ".join(f"{tag} {w:.3f} (n={n} segments)" for tag, (w, n) in by_tag.items()) for v, by_tag in widths.items()}
    for variant in ("G", "L"):
        if not alive[variant]:
            record(variant, 4, False, "excluded at an earlier step; informative mean relative width of the S2-S6 ECL/EAD interval: " + width_text.get(variant, "not computed"))
            continue
        record(variant, 4, True, "mean relative width of the S2-S6 ECL/EAD interval over the 4 segments: " + width_text[variant])
    widths = {v: w for v, w in widths.items() if alive[v]}
    chosen = None
    if widths:
        score = {v: float(np.nanmean([w for w, _ in by_tag.values()])) for v, by_tag in widths.items()}
        best = min(score.values())
        tied = [v for v, sc in score.items() if abs(sc - best) <= 1e-12 or sc == best]
        chosen = "G" if "G" in tied else tied[0]
        record(chosen, 4, True, "smallest mean relative width among the survivors (" + ", ".join(f"{v} {sc:.3f}" for v, sc in score.items()) + "); ties go to the empirical variant")
    if chosen is None:
        record("none", 5, True, "no variant passes steps 1-3: none is adopted; the variants are exploratory and LGD3 remains the severity specification")
    else:
        record(chosen, 5, True, f"variant {chosen} is adopted as the conditional-severity specification (parallel to LGD3)")
    print(f"\nCHOSEN VARIANT: {chosen if chosen else 'none (LGD3 stays)'}")
    pd.DataFrame(selection).to_csv(out_dir / "severity_conditional_selection_not_for_prod.csv", index=False)

    # --- outputs --------------------------------------------------------------------------------------------------
    obs_cols = ["scenario", "date", "user_id", "group", "asset", "in_G", "n_calls", "collateral_symbols", "seized_usd", "covered_usd", "z", "u", "has_before", "has_after", "debt_before", "collateral_before", "hf_before", "debt_after", "collateral_after", "uncovered_flag", "uncovered_usd", "loss_rate", "profile_ab_before"]
    all_obs[obs_cols].to_csv(out_dir / "liq_observations_not_for_prod.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "liq_G_summary_not_for_prod.csv", index=False)
    wallet_rows = []
    for scenario in SCENARIOS:
        frame = segments[scenario].frame
        wallet_rows.append(
            pd.DataFrame(
                {"scenario": scenario, "profile": frame["profile"], "user_id": frame["user_id"], "state": frame["state"], "ead": frame["ead"], "lgd3": lgd_wallet[scenario]["LGD3"],
                 "lgd_cond_G": lgd_wallet[scenario]["LGD_cond_G"], "lgd_cond_L": lgd_wallet[scenario]["LGD_cond_L"] if lgd_wallet[scenario]["LGD_cond_L"] is not None else np.nan}
            )  # fmt: skip
        )
    pd.concat(wallet_rows, ignore_index=True).to_csv(out_dir / "lgd_conditional_wallets_not_for_prod.csv", index=False)

    print("\nECL/EAD (bp), S2-S6 by scenario x profile (interval = day-block bootstrap of G; PD fixed):")
    for tag, table in ecl_tables.items():
        block = table.loc[table["state"] == "S2-S6", ["scenario", "profile", "lgd", "ecl_over_ead_bp", "ci_lo_bp", "ci_hi_bp", "lgd_weighted_ead", "pd30"]]
        print(f"  estimator {tag}:")
        print(block.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    timings["total"] = time.perf_counter() - started
    print("\nTimings (s):", {k: round(v, 1) for k, v in timings.items()})
    print("Written:", ", ".join(OUTPUTS))
    print("Ambiguities and readings:")
    for item in AMBIGUITIES:
        print("  -", item)


if __name__ == "__main__":
    main()
