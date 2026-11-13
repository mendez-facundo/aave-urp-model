"""R7: four small corrections asked by the tutor, for both credibility estimators (tags ``k3000`` and ``wallets``).

Naming in every new file: LGD1 = ``V1``, LGD2 = ``V1t``, LGD3 = ``V7t`` of notebook 04 (its LGD6 / LGD7). The chain of notebook
04 is run in memory through ``r5_credibility_parallel.run_chain`` (Sections 1-8, no disk write); nothing under ``notebooks/``
is edited. Only the valuation-date (t) snapshot and events dated up to t-1 are used; no ``oot_*`` column is read.

1. LGD3-tau (04 Section 8.4, local ``lgd7_tau``). The notebook computes the LGD of each day tau = 1..30 with sigma(t+tau) and only
   then weights it by the first-passage pmf to S7 conditional on arrival within 30 days (``lgd_by_tau[mask] @ weights``);
   it does NOT average volatilities first. Here: the weights (sum 1 per state; if the 30-day PD of a state is 0 the
   notebook puts all the weight on tau = 1, flagged in the export), the sigma path per asset, the LGD3-tau ECL, and the WRONG
   order (one LGD3 at the weight-averaged volatility) as a contrast. Files: ``ecl_lgd3_tau_<tag>`` and ``lgd3_tau_weights_<tag>``.
2. Per-asset liquidation bonus: recovery = (HF_entry / LT_w) sum_k s_k (1 - shock_k) / (1 + LB_k) instead of / (1 + LB_w). The
   bonus of each collateral group comes from the notebook-02 prefix re-run in memory with two substitutions that carry the
   collateral-weighted bonus of each group (computed from the reserve-level table exactly like ``lb_w``) into the (user, day) table;
   only the rows of day t are used. Files: ``ecl_per_asset_bonus_<tag>`` and ``per_asset_bonus_summary``.
3. ``integrated_table_v2_<tag>``: LGD weighted by EAD and by EAD x PD (identity ECL = EAD x PD_ead-wtd x LGD_ead-pd-wtd asserted).
4. ``s7_at_valuation``: wallets already in S7 at t, apart from the prospective S2-S6 ECL, from the in-sample day states at t.

Run: ``venv/Scripts/python.exe scripts/revision_nov/r7_small_fixes.py`` (full data only: the sample lacks the GARCH exports).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import MARKOV_PY, output_dir, run_prefix  # noqa: E402
from r5_credibility_parallel import LGD_OF_VARIANT, STATES_TRANSIENT, TAGS, run_chain  # noqa: E402

STOP_BEFORE_02 = r"^# # Part D\. Estimation"
GROUP_NAMES = ["eth_core", "wbtc", "uni", "link", "stable"]  # composition groups of the LGD (COLLATERAL_GROUPS without the suffix)
GROUP_COLS = [f"{g}_usd" for g in GROUP_NAMES]
LB_COLS = [f"{g}_lbusd" for g in GROUP_NAMES]
ASSETS = ["ETH", "BTC", "UNI", "LINK"]
HORIZON = 30

# In-memory substitutions of the notebook-02 prefix: the bonus-weighted collateral of every group, per (user, day).
LB_GROUP_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    (
        'work["coll_lb_usd"] = work["collateral_usd"] * work["lb"]\n',
        'work["coll_lb_usd"] = work["collateral_usd"] * work["lb"]\n'
        "    for group in GROUPS:\n"
        '        work[f"{group}_lbusd"] = work["coll_lb_usd"].where(work["symbol_group"] == group, 0.0)  # R7: bonus x collateral of the group\n',
    ),
    (
        '        lb_weighted_collateral_usd=("coll_lb_usd", "sum"),\n',
        '        lb_weighted_collateral_usd=("coll_lb_usd", "sum"),\n'
        + "".join(f'        {g}_lbusd=("{g}_lbusd", "sum"),\n' for g in ("eth_core", "wbtc", "uni", "link", "stable", "aave", "gov", "other")),
    ),
)


def bp(x: Any) -> Any:
    return 1e4 * x


# ---------------------------------------------------------------------------------------------------------------------
# Item 1: LGD3-tau
# ---------------------------------------------------------------------------------------------------------------------


def conditional_weights(first_passage_row: np.ndarray) -> tuple[np.ndarray, bool]:
    """f(tau) / sum f (pmf of the day of the event given arrival within the horizon); all mass on tau = 1 if the PD is 0 (as the notebook)."""
    total = float(first_passage_row.sum())
    if total > 0:
        return first_passage_row / total, False
    return np.eye(1, len(first_passage_row), 0)[0], True


def lgd_weighted_then_average(lgd_by_tau: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Right order: LGD of each day tau first (columns), then the weighted mean over tau."""
    return lgd_by_tau @ weights


def lgd_at_mean_sigma(lgd_of_sigma: Any, sigma_path: np.ndarray, weights: np.ndarray) -> Any:
    """WRONG order: one LGD evaluated at the weight-averaged volatility sum_tau w_tau sigma_tau."""
    return lgd_of_sigma(float(weights @ sigma_path))


def tau_tables(ns: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Weights file, and the ECL table of LGD3 / LGD3-tau / LGD3 at the averaged volatility, per scenario x profile x state."""
    valuation, aggregate, segments = ns["valuation"], ns["aggregate_variant"], ns["SEGMENTS"]
    first_passage, sigma_paths = ns["first_passage"], ns["sigma_paths"]
    garch_params, garch_nodes = ns["garch_params"], ns["garch_nodes"]
    groups, group_asset = ns["COLLATERAL_GROUPS"], ns["GROUP_ASSET"]
    hf, lt_w, lb_w = ns["hf_entry_v1"], ns["lt_w"], ns["lb_w"]
    state_index = ns["STATE_INDEX"]
    n_nodes = next(iter(garch_nodes.values())).shape[1]

    lgd_wrong = ns["lgd"]["V7t"].copy()
    weight_rows, max_dev, zero_pd_states = [], 0.0, []
    for segment in segments:
        f = first_passage[segment]
        scenario = segment[0]
        for state in STATES_TRANSIENT:
            w, zero = conditional_weights(f[state_index[state]])
            max_dev = max(max_dev, abs(float(w.sum()) - 1.0))
            if zero:
                zero_pd_states.append((segment, state))
            sigma_cols = {f"sigma_{a}": sigma_paths[(scenario, a)] for a in ASSETS}
            weight_rows.append(
                pd.DataFrame({"scenario": scenario, "profile": segment[1], "state": state, "tau": np.arange(1, HORIZON + 1), "weight": w,
                              "first_passage_prob": f[state_index[state]], "pd30_is_zero": zero, **sigma_cols})
            )  # fmt: skip
            mask = ((valuation["scenario"] == scenario) & (valuation["profile"] == segment[1]) & (valuation["state"] == state)).to_numpy()
            if not mask.any():
                continue
            matrix = np.zeros((len(groups), n_nodes))
            for g_idx, group in enumerate(groups):
                asset = group_asset[group]
                if not asset:
                    continue
                prow = garch_params.loc[(garch_params["scenario"] == scenario) & (garch_params["asset"] == asset)].iloc[0]
                nodes = garch_nodes[scenario][g_idx]
                z = (-np.log1p(-nodes) - prow["mu_next"]) / prow["sigma_next"]
                sigma_bar = float(w @ sigma_paths[(scenario, asset)])
                matrix[g_idx] = -np.expm1(-(prow["mu_next"] + sigma_bar * z))
            sub = valuation.loc[mask]
            retention = ns["collateral_retention_nodes"](sub, {scenario: matrix})
            lgd_wrong[mask] = ns["lgd_tail_average"](hf[mask], lt_w[mask], lb_w[mask], retention)
    assert max_dev <= 1e-12, f"weights do not sum to 1 (max deviation {max_dev:.2e})."

    right, lgd3 = aggregate(valuation, ns["lgd7_tau"], "pd_cred"), aggregate(valuation, ns["lgd"]["V7t"], "pd_cred")
    wrong = aggregate(valuation, lgd_wrong, "pd_cred")
    out = lgd3.reset_index()[["scenario", "profile", "state", "n", "ead", "pd30"]].copy()
    out["lgd3"], out["ecl_lgd3"] = lgd3["lgd_mean"].to_numpy(), lgd3["ecl"].to_numpy()
    out["lgd3_tau"], out["ecl_lgd3_tau"] = right["lgd_mean"].to_numpy(), right["ecl"].to_numpy()
    out["lgd3_mean_sigma"], out["ecl_lgd3_mean_sigma"] = wrong["lgd_mean"].to_numpy(), wrong["ecl"].to_numpy()
    for col in ("lgd3", "lgd3_tau", "lgd3_mean_sigma"):
        out[f"ecl_over_ead_bp_{col}"] = bp(out[f"ecl_{col}"] / out["ead"].where(out["ead"] > 0))
    out = out[out["state"].isin(STATES_TRANSIENT + ["S2-S6"])].reset_index(drop=True)
    return {"ecl": out, "weights": pd.concat(weight_rows, ignore_index=True),
            "info": pd.DataFrame([{"max_abs_sum_minus_1": max_dev, "zero_pd_states": len(zero_pd_states)}])}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Item 2: per-asset bonus
# ---------------------------------------------------------------------------------------------------------------------


def recovery_factor(shares: np.ndarray, lb_groups: np.ndarray) -> np.ndarray:
    """s_k / (1 + LB_k), shape (n, 5). A group with no collateral has share 0, so its (undefined) bonus is irrelevant."""
    return shares / (1.0 + lb_groups)


def lgd_plug_in(hf: np.ndarray, lt: np.ndarray, factor: np.ndarray, shock: np.ndarray) -> np.ndarray:
    """max(0, 1 - HF/LT sum_k [s_k/(1+LB_k)] (1 - shock_k)); ``shock`` has one row per wallet (n, 5)."""
    return np.maximum(0.0, 1.0 - hf / lt * (factor * (1.0 - shock)).sum(axis=1))


def lgd_tail_per_asset(hf: np.ndarray, lt: np.ndarray, factor: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Average over the tail nodes of the per-asset LGD; ``nodes`` is (5, n_nodes), same for every wallet."""
    recovery = factor @ (1.0 - nodes)  # (n, n_nodes)
    return np.maximum(0.0, 1.0 - (hf / lt)[:, None] * recovery).mean(axis=1)


def load_group_bonuses(env: dict[str, str] | None, cache_dir: Path | None) -> dict[str, Any]:
    """Notebook-02 prefix with the group-bonus substitutions; returns its namespace (data only is guaranteed under the cache)."""
    return run_prefix(MARKOV_PY, STOP_BEFORE_02, LB_GROUP_SUBSTITUTIONS, env, cache_dir=cache_dir, cache_tag="R7_lbgroup")


def valuation_group_bonuses(ns02: dict[str, Any], valuation: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
    """Per-wallet group bonuses (n, 5) aligned to the valuation frame, from the (user, day) rows of day t only, with their checks."""
    t_idx, labels = ns02["T_IDX"], ns02["SCENARIO_LABEL"]
    ud = ns02["user_day"]
    ud = ud.loc[ud["day"] == t_idx, ["scenario", "user_id", "lb_w"] + GROUP_COLS + LB_COLS].copy()
    ud["scenario"] = ud["scenario"].map(labels)
    merged = valuation[["scenario", "user_id", "total_collateral_usd", "lb_w"] + GROUP_COLS].merge(
        ud, on=["scenario", "user_id"], how="left", suffixes=("", "_ud"), validate="one_to_one"
    )
    assert len(merged) == len(valuation) and merged["lb_w_ud"].notna().all(), "A valuation wallet is missing from the day-t user-day table."
    gap_coll = float(np.abs(merged[GROUP_COLS].to_numpy() - merged[[c + "_ud" for c in GROUP_COLS]].to_numpy()).max())
    assert gap_coll <= 1e-6, f"group collateral differs between cohort and user-day table ({gap_coll:.2e})."
    coll = merged[[c + "_ud" for c in GROUP_COLS]].to_numpy(dtype=float)
    lbusd = merged[LB_COLS].to_numpy(dtype=float)
    lb_groups = np.divide(lbusd, coll, out=np.zeros_like(coll), where=coll > 0)
    rebuilt = (coll * lb_groups).sum(axis=1) / merged["total_collateral_usd"].to_numpy()
    gap_cohort = float(np.abs(rebuilt - merged["lb_w"].to_numpy()).max())
    gap_ud = float(np.abs(rebuilt - merged["lb_w_ud"].to_numpy()).max())
    assert gap_cohort <= 1e-9 and gap_ud <= 1e-9, f"group bonuses do not reproduce lb_w ({gap_cohort:.2e}, {gap_ud:.2e})."
    return lb_groups, {"max_abs_lb_w_rebuilt_vs_cohort": gap_cohort, "max_abs_lb_w_rebuilt_vs_userday": gap_ud, "max_abs_group_collateral": gap_coll}


def per_asset_lgds(ns: dict[str, Any], lb_groups: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """LGD1 / LGD2 / LGD3 per wallet with the current (``lb_w``) and the per-asset bonus; the first reproduces the notebook."""
    valuation = ns["valuation"]
    groups = ns["COLLATERAL_GROUPS"]
    shares = valuation[groups].to_numpy(dtype=float) / valuation[["total_collateral_usd"]].to_numpy(dtype=float)
    hf, lt = ns["hf_entry_v1"], ns["lt_w"]
    lb_w = ns["lb_w"]
    scen = valuation["scenario"].to_numpy()
    plug = ns["shock_by_spec"]["ES99_h1"]
    nodes = {"V1t": ns["tail_nodes_by_spec"]["ES99_h1"], "V7t": ns["garch_nodes"]}
    out: dict[str, dict[str, np.ndarray]] = {"current": {}, "per_asset": {}}
    for label, bonus in (("current", np.repeat(lb_w[:, None], len(groups), axis=1)), ("per_asset", lb_groups)):
        factor = recovery_factor(shares, bonus)
        shock = np.vstack([plug[s] for s in scen])
        out[label]["V1"] = lgd_plug_in(hf, lt, factor, shock)
        for variant, by_scenario in nodes.items():
            values = np.empty(len(valuation))
            for scenario, matrix in by_scenario.items():
                mask = scen == scenario
                values[mask] = lgd_tail_per_asset(hf[mask], lt[mask], factor[mask], matrix)
            out[label][variant] = values
    for variant in ("V1", "V1t", "V7t"):  # the "current" formula, rewritten per group, is the notebook's LGD
        assert np.abs(out["current"][variant] - ns["lgd"][variant]).max() <= 1e-12, f"{variant}: rewritten formula differs from the notebook."
    return out


def bonus_tables(ns: dict[str, Any], lgds: dict[str, dict[str, np.ndarray]], lb_groups: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    valuation, aggregate = ns["valuation"], ns["aggregate_variant"]
    rows = []
    for variant, label in LGD_OF_VARIANT.items():
        cur = aggregate(valuation, lgds["current"][variant], "pd_cred")
        new = aggregate(valuation, lgds["per_asset"][variant], "pd_cred")
        for key in cur.index:
            if key[2] not in STATES_TRANSIENT + ["S2-S6"]:
                continue
            c, n = cur.loc[key, "ecl_over_ead"], new.loc[key, "ecl_over_ead"]
            rows.append({"scenario": key[0], "profile": key[1], "lgd": label, "state": key[2], "n": int(cur.loc[key, "n"]), "ead": cur.loc[key, "ead"],
                         "ecl_current": cur.loc[key, "ecl"], "ecl_per_asset": new.loc[key, "ecl"],
                         "ecl_over_ead_bp_current": bp(c), "ecl_over_ead_bp_per_asset": bp(n),
                         "abs_change_bp": bp(n - c), "rel_change": (n - c) / c if c and c > 0 else np.nan})  # fmt: skip
    table = pd.DataFrame(rows)

    present = valuation[GROUP_COLS].to_numpy(dtype=float) > 0
    spread = np.where(present, lb_groups, -np.inf).max(axis=1) - np.where(present, lb_groups, np.inf).min(axis=1)
    multi = (present.sum(axis=1) > 1) & (spread > 1e-9)
    ead = valuation["total_debt_usd"].to_numpy()
    summary = []
    for (scenario, profile), g in valuation.groupby(["scenario", "profile"]):
        idx = g.index.to_numpy()
        rec = {"scenario": scenario, "profile": profile, "n_wallets": len(idx), "n_multi_group_different_bonus": int(multi[idx].sum()),
               "share_wallets": multi[idx].mean(), "ead_share": ead[idx][multi[idx]].sum() / ead[idx].sum()}
        for variant, label in LGD_OF_VARIANT.items():
            delta = lgds["per_asset"][variant][idx] - lgds["current"][variant][idx]
            rec[f"max_abs_lgd_change_{label}"] = float(np.abs(delta).max())
            rec[f"max_lgd_increase_{label}"] = float(delta.max())
            rec[f"max_lgd_decrease_{label}"] = float(delta.min())
        summary.append(rec)
    return table, pd.DataFrame(summary)


# ---------------------------------------------------------------------------------------------------------------------
# Item 3: integrated table v2
# ---------------------------------------------------------------------------------------------------------------------


def integrated_v2(ns: dict[str, Any]) -> pd.DataFrame:
    """n, EAD, PD30 (EAD-wtd) and, for each LGD, the LGD weighted by EAD and by EAD x PD, ECL and ECL/EAD (S2..S6 and S2-S6)."""
    valuation, lgd = ns["valuation"], ns["lgd"]
    ead, pdv = valuation["total_debt_usd"].to_numpy(), valuation["pd_cred"].to_numpy()
    rows = []
    for segment in ns["SEGMENTS"]:
        seg = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy()
        for line in STATES_TRANSIENT + ["S2-S6"]:
            in_line = (valuation["state"] == line).to_numpy() if line in STATES_TRANSIENT else valuation["state"].isin(STATES_TRANSIENT).to_numpy()
            mask = seg & in_line
            e, p = ead[mask], pdv[mask]
            rec: dict[str, Any] = {"scenario": segment[0], "profile": segment[1], "state": line, "n": int(mask.sum()), "ead": e.sum(),
                                   "pd30_ead_weighted": (e * p).sum() / e.sum() if e.sum() > 0 else np.nan}
            for variant, label in LGD_OF_VARIANT.items():
                v = lgd[variant][mask]
                w_ep = (e * p).sum()
                ecl = (e * p * v).sum()
                rec[f"{label}_lgd_ead_weighted"] = (e * v).sum() / e.sum() if e.sum() > 0 else np.nan
                rec[f"{label}_lgd_ead_pd_weighted"] = ecl / w_ep if w_ep > 0 else np.nan
                rec[f"{label}_ecl"] = ecl
                rec[f"{label}_ecl_over_ead_bp"] = bp(ecl / e.sum()) if e.sum() > 0 else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def identity_error(table: pd.DataFrame) -> float:
    """Max relative error of ead x pd30_ead_weighted x lgd_ead_pd_weighted against ecl (rows with EAD x PD > 0; the others need ecl = 0)."""
    worst = 0.0
    for label in LGD_OF_VARIANT.values():
        defined = table[f"{label}_lgd_ead_pd_weighted"].notna()
        positive = defined & (table[f"{label}_ecl"] > 0)
        rebuilt = table["ead"] * table["pd30_ead_weighted"] * table[f"{label}_lgd_ead_pd_weighted"]
        rel = ((rebuilt - table[f"{label}_ecl"]).abs() / table[f"{label}_ecl"].where(positive)).dropna()
        worst = max(worst, float(rel.max()) if len(rel) else 0.0)
        assert (table.loc[~defined, f"{label}_ecl"] == 0).all()
    assert worst <= 1e-12, f"ECL != EAD x PD x LGD_ead_pd_weighted (max relative error {worst:.2e})."
    return worst


# ---------------------------------------------------------------------------------------------------------------------
# Item 4: S7 at valuation
# ---------------------------------------------------------------------------------------------------------------------


def s7_summary(day_t: pd.DataFrame) -> pd.DataFrame:
    """Per scenario x profile summary of the wallets in S7 on the snapshot of t (``day_t`` = rows of day t with state S7)."""
    rows = []
    for (scenario, profile), g in day_t.groupby(["scenario", "profile"]):
        hf_le_1 = g["health_factor"] <= 1.0
        liq_only = (g["s7_trigger"] == "S7_liquidation_call") & ~hf_le_1
        assert (hf_le_1 | liq_only).all(), "An S7 wallet is neither HF <= 1 nor a liquidationCall entry."
        gap = (g["total_debt_usd"] - g["total_collateral_usd"]).clip(lower=0.0)
        under = g["total_collateral_usd"] < g["total_debt_usd"]
        rows.append(
            {"scenario": scenario, "profile": profile, "n": len(g), "debt_at_t_usd": g["total_debt_usd"].sum(),
             "collateral_at_t_usd": g["total_collateral_usd"].sum(),
             "n_hf_le_1_on_snapshot_t": int(hf_le_1.sum()), "debt_hf_le_1_usd": g.loc[hf_le_1, "total_debt_usd"].sum(),
             "n_only_liquidation_call_tm1": int(liq_only.sum()), "debt_remaining_after_liquidation_usd": g.loc[liq_only, "total_debt_usd"].sum(),
             "n_collateral_lt_debt": int(under.sum()), "uncovered_usd": gap.sum(),
             "n_collateral_lt_debt_hf_le_1": int((under & hf_le_1).sum()), "uncovered_hf_le_1_usd": gap[hf_le_1].sum(),
             "n_collateral_lt_debt_liq_only": int((under & liq_only).sum()), "uncovered_liq_only_usd": gap[liq_only].sum(),
             "median_hf_hf_le_1": g.loc[hf_le_1, "health_factor"].median() if hf_le_1.any() else np.nan,
             "median_hf_liq_only": g.loc[liq_only, "health_factor"].median() if liq_only.any() else np.nan,
             "notebook_pd": 1.0, "notebook_hf_entry": "min(1, HF observed on the snapshot of t)"}
        )  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    out_dir = output_dir()
    ns02 = load_group_bonuses(None, out_dir / "_cache")
    s7_all = None
    for tag in TAGS:
        ns = run_chain(tag, sample=False)
        valuation = ns["valuation"]
        t1 = tau_tables(ns)
        t1["ecl"].to_csv(out_dir / f"ecl_lgd3_tau_{tag}_not_for_prod.csv", index=False)
        t1["weights"].to_csv(out_dir / f"lgd3_tau_weights_{tag}_not_for_prod.csv", index=False)

        lb_groups, gaps = valuation_group_bonuses(ns02, valuation)
        lgds = per_asset_lgds(ns, lb_groups)
        t2, summary = bonus_tables(ns, lgds, lb_groups)
        t2.to_csv(out_dir / f"ecl_per_asset_bonus_{tag}_not_for_prod.csv", index=False)
        summary.assign(**gaps).to_csv(out_dir / "per_asset_bonus_summary_not_for_prod.csv", index=False)

        t3 = integrated_v2(ns)
        err = identity_error(t3)
        t3.to_csv(out_dir / f"integrated_table_v2_{tag}_not_for_prod.csv", index=False)

        if s7_all is None:  # item 4 does not depend on the estimator
            labels, t_idx = ns02["SCENARIO_LABEL"], ns02["T_IDX"]
            ds = ns02["day_states"]
            day_t = ds.loc[(ds["day"] == t_idx) & (ds["state"] == "S7")].copy()
            day_t["scenario"] = day_t["scenario"].map(labels)
            s7_all = s7_summary(day_t)
            check = valuation[valuation["state"] == "S7"].groupby(["scenario", "profile"]).agg(n=("user_id", "size"), d=("total_debt_usd", "sum")).reset_index()
            cmp = s7_all.merge(check, on=["scenario", "profile"], how="outer").fillna(0)
            assert (cmp["n_x"] == cmp["n_y"]).all() and np.allclose(cmp["debt_at_t_usd"], cmp["d"]), "S7 at t differs from the valuation frame of notebook 04."
            s7_all.to_csv(out_dir / "s7_at_valuation_not_for_prod.csv", index=False)

        print(f"\n===== {tag} =====")
        print("(1) weights: max|sum-1| =", t1["info"].iloc[0, 0], "; states with 30-day PD = 0:", int(t1["info"].iloc[0, 1]))
        cols = ["scenario", "profile", "lgd3", "lgd3_tau", "lgd3_mean_sigma", "ecl_over_ead_bp_lgd3", "ecl_over_ead_bp_lgd3_tau", "ecl_over_ead_bp_lgd3_mean_sigma"]
        print(t1["ecl"].query("state == 'S2-S6'")[cols].round(5).to_string(index=False))
        print("(2) bonus gaps:", gaps)
        print(t2.query("state == 'S2-S6'")[["scenario", "profile", "lgd", "ecl_over_ead_bp_current", "ecl_over_ead_bp_per_asset", "abs_change_bp", "rel_change"]].round(5).to_string(index=False))
        print(summary.round(5).to_string(index=False))
        print("(3) identity max rel error:", err)
        d = t3.copy()
        for label in LGD_OF_VARIANT.values():
            d[f"d_{label}"] = d[f"{label}_lgd_ead_pd_weighted"] - d[f"{label}_lgd_ead_weighted"]
        order = d[[f"d_{label}" for label in LGD_OF_VARIANT.values()]].abs().max(axis=1).sort_values(ascending=False).index
        print(d.loc[order].head(5)[["scenario", "profile", "state", "d_LGD1", "d_LGD2", "d_LGD3"]].to_string(index=False))
        print(t3.query("state == 'S2-S6'")[["scenario", "profile"] + [f"{lb}_lgd_ead_weighted" for lb in LGD_OF_VARIANT.values()] + [f"{lb}_lgd_ead_pd_weighted" for lb in LGD_OF_VARIANT.values()]].round(5).to_string(index=False))
    print("\n(4)\n", s7_all.T.to_string())
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
