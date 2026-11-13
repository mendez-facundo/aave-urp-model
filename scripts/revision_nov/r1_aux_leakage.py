"""R1: does the exclusion of auxiliary-class wallets (or the purity filter) use days after the valuation date t?

The tutor asked whether the exclusion of auxiliary wallets that "were ever A or B" looks at days after t. Static reading of
``notebooks/py/02_markov_calibration.py``: ``auxiliary_class_panel`` defaults to ``label_first_day = CAL_START_IDX`` and
``label_last_day = T_IDX``, i.e. the window [t - 30, t]. This script proves it by computation:

* (P) the production objects, exactly as the notebook builds them (Parts A-C, ``run_prefix`` with no substitution);
* (T) the same pipeline with every user-day dated after t removed BEFORE the profile / class labelling and the chain
  building (substitution right after the (user, day) table is built), and the events dated t or later removed too.

P and T are compared per scenario and class (A, B, WBTC, AAVE, GOV): kept wallets, exclusion counts, wallets on t, the
calibration transition-count matrix N, the collective rows and the 30-day PD of A and B for the two candidate estimators
(common k = 3000 and Buhlmann-Straub with wallets as periods). P is also checked against the two existing credibility
exports. Only calibration quantities (days <= t) are compared or printed; nothing from the out-of-time columns.

The prefix stops before Part D, so the code after it (Part D matrices, Part F credibility) is loaded with ``load_defs`` and
run on the namespace; the point estimates need no bootstrap, so no bootstrap constant is executed at all.

Run (cwd anywhere): ``venv/Scripts/python.exe scripts/revision_nov/r1_aux_leakage.py [--sample] [--refresh] [--no-cache]``;
``--sample`` (or ``MARKOV_RAW_DATA_DIR=../data/sample``) runs on ``data/sample``. Output:
``<data/02_interim or data/sample/02_interim>/revision_nov/aux_leakage_check_not_for_prod.csv``.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import MARKOV_PY, REPO_ROOT, exec_defs, is_sample_run, load_defs, output_dir, run_prefix  # noqa: E402

STOP_BEFORE = r"^# # Part D\. Estimation"
OUTPUT_NAME = "aux_leakage_check_not_for_prod.csv"
K_COMMON = 3000.0  # K_CANDIDATE of the notebook (Section 17.5); the existing "oos" export is checked with its own k

# Substitutions of the truncated variant (T). Each target occurs exactly once in the prefix.
TRUNCATION_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    (
        "user_day = pd.concat(user_day_parts, ignore_index=True)\n",
        "user_day = pd.concat(user_day_parts, ignore_index=True)\n"
        "user_day = user_day.loc[user_day['date'] <= user_day['scenario'].map(VALUATION_DATE)].reset_index(drop=True)  # R1: no user-day after t\n",
    ),
    (
        "liquidation_calls = pd.concat(liquidation_parts, ignore_index=True)\n",
        "liquidation_calls = pd.concat(liquidation_parts, ignore_index=True)\n"
        "liquidation_calls = liquidation_calls.loc[liquidation_calls['date'] < liquidation_calls['scenario'].map(VALUATION_DATE)].reset_index(drop=True)  # R1: no event dated t or later\n",
    ),
    (
        "repays = pd.concat(repay_parts, ignore_index=True)\n",
        "repays = pd.concat(repay_parts, ignore_index=True)\n"
        "repays = repays.loc[repays['date'] < repays['scenario'].map(VALUATION_DATE)].reset_index(drop=True)  # R1: no event dated t or later\n",
    ),
)

# Variant L (only if P and T differ): the auxiliary exclusions look at [t - 60, t] instead of [t - 30, t].
LABEL_WINDOW_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    (
        "auxiliary_class_panel(user_day)  # every loaded day",
        "auxiliary_class_panel(user_day, label_first_day=0, label_last_day=T_IDX)  # R1 variant L: labels on [t - 60, t]; every loaded day",
    ),
)

# Negative control (``--control``): labels on [t - 30, t + 30]. It must DIFFER from P, which shows the comparison can detect a leak.
CONTROL_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    (
        "auxiliary_class_panel(user_day)  # every loaded day",
        "auxiliary_class_panel(user_day, label_last_day=LAST_IDX)  # R1 control: labels up to t + 30; every loaded day",
    ),
)

DOWNSTREAM_NAMES = [
    "row_normalize", "set_absorbing_rows", "fill_empty_rows", "build_empirical_transition_matrices", "subset_transitions",
    "wallet_count_matrix", "project_horizon", "empirical_pd30", "TRANSIENT_IDX", "N_CAL_DAYS", "N_TRANSIENT",
    "wallet_day_arrays", "scenario_class_arrays", "row_variance_components", "credibility_estimate", "wallet_period_arrays",
]  # fmt: skip

Key = tuple[str, str, str, str]  # (scenario, class, metric, state)


# ---------------------------------------------------------------------------------------------------------------------
# Objects of one variant
# ---------------------------------------------------------------------------------------------------------------------


def attach_credibility_objects(ns: dict[str, Any]) -> dict[str, Any]:
    """Load the Part D / F code after the prefix and rebuild CLASS_* and the two point estimates (no bootstrap).

    The loop mirrors the cell "Per-class transitions and per-wallet counts" of Section 11.2 (a few lines; it is checked
    against the existing exports, so any drift would show). Returns the estimates by scenario label.
    """
    exec_defs(ns, MARKOV_PY, DOWNSTREAM_NAMES)
    exec(load_defs(MARKOV_PY, ["ROW_OF_STATE"], occurrence="all"), ns)
    class_wallet_counts: dict[tuple[str, str], np.ndarray] = {}
    class_daily: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for scenario_key, scenario_label in ns["SCENARIO_KEYS"]:
        for credibility_class in ns["ACTIVE_CLASSES"]:
            source = ns["markov_transitions_df"] if credibility_class in ns["PROFILE_KEYS"] else ns["aux_class_transitions_df"]
            subset = ns["subset_transitions"](source, scenario_key, credibility_class)
            n_cells = ns["N_STATES"] ** 2
            class_wallet_counts[(scenario_label, credibility_class)] = (
                ns["wallet_count_matrix"](subset) if not subset.empty else np.zeros((0, n_cells))
            )
            class_daily[(scenario_label, credibility_class)] = ns["wallet_day_arrays"](subset)
    ns["CLASS_WALLET_COUNTS"], ns["CLASS_DAILY"] = class_wallet_counts, class_daily
    return ns


def point_estimates(ns: dict[str, Any], k_common: float) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``{estimator: {scenario_label: estimate}}`` for ``k_common`` (every row) and Buhlmann-Straub with wallets as periods."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {"k_common": {}, "bs_wallets": {}}
    for _, scenario_label in ns["SCENARIO_KEYS"]:
        counts_c, daily_w, daily_worse = ns["scenario_class_arrays"](scenario_label)
        estimate = ns["credibility_estimate"](counts_c, daily_w, daily_worse, k_override=np.full(ns["N_TRANSIENT"], k_common))
        estimate["counts"] = counts_c
        out["k_common"][scenario_label] = estimate
        wallet_w, wallet_worse = ns["wallet_period_arrays"](scenario_label)
        estimate = ns["credibility_estimate"](counts_c, wallet_w, wallet_worse)
        estimate["counts"] = counts_c
        out["bs_wallets"][scenario_label] = estimate
    return out


def collect_metrics(ns: dict[str, Any], estimates: dict) -> tuple[dict[Key, float], dict[tuple[str, str], frozenset]]:
    """All the compared quantities of a variant (calibration window only) and the set of kept wallets per (scenario, class)."""
    values: dict[Key, float] = {}
    kept: dict[tuple[str, str], frozenset] = {}
    transient, order = list(ns["TRANSIENT_STATES"]), list(ns["STATE_ORDER"])
    t_idx = ns["T_IDX"]
    pure, aux_full = ns["pure_panel"], ns["aux_panel_full"]
    class_sizes, exclusions = ns["class_sizes"], ns["aux_exclusions"]

    for scenario_key, scenario_label in ns["SCENARIO_KEYS"]:
        for credibility_class in ns["CREDIBILITY_CLASSES"]:
            is_profile = credibility_class in ns["PROFILE_KEYS"]
            panel = pure if is_profile else aux_full
            label_column = "profile" if is_profile else "credibility_class"
            mask = panel["scenario"].eq(scenario_key) & panel[label_column].eq(credibility_class) & (panel["day"] <= t_idx)
            kept[(scenario_key, credibility_class)] = frozenset(panel.loc[mask, "user_id"])
            values[(scenario_key, credibility_class, "kept_wallets", "")] = float(len(kept[(scenario_key, credibility_class)]))

            for column in ("wallets_on_t", "wallets_in_window", "transitions", "s7_arrivals"):
                values[(scenario_key, credibility_class, column, "")] = float(class_sizes.loc[(scenario_label, credibility_class), column])
            if not is_profile:
                for column in ("candidate_wallets", "excluded_ever_A_or_B", "excluded_several_classes", "kept"):
                    values[(scenario_key, credibility_class, f"exclusion_{column}", "")] = float(exclusions.loc[(scenario_key, credibility_class), column])

            source = ns["markov_transitions_df"] if is_profile else ns["aux_transitions_df"]  # before any AAVE -> GOV relabelling
            counts = ns["build_empirical_transition_matrices"](ns["subset_transitions"](source, scenario_key, credibility_class))[0]
            for origin in transient:
                for target in order:
                    values[(scenario_key, credibility_class, "N", f"{origin}->{target}")] = float(counts.loc[origin, target])

        wallet_profile = ns["wallet_profile"]
        scenario_wallets = ns["wallet_scenario"]
        hybrids = wallet_profile.index[(wallet_profile == "A,B").to_numpy()]
        values[(scenario_key, "A_B", "hybrid_wallets", "")] = float(scenario_wallets.reindex(hybrids).eq(scenario_key).sum())

        for tag, by_scenario in estimates.items():
            estimate = by_scenario[scenario_label]
            pd30 = ns["project_horizon"](estimate["p_cred"], ns["HORIZON_DAYS"])[..., ns["S7_STATE_IDX"]]
            pd30_emp = ns["empirical_pd30"](estimate["counts"])
            for r_idx, origin in enumerate(transient):
                i = int(ns["TRANSIENT_IDX"][r_idx])
                for target_idx, target in enumerate(order):
                    values[(scenario_key, "ALL", f"collective_{tag}", f"{origin}->{target}")] = float(estimate["collective"][r_idx, target_idx])
                values[(scenario_key, "ALL", f"k_{tag}", origin)] = float(estimate["k"][r_idx])
                for c_idx, credibility_class in enumerate(ns["ACTIVE_CLASSES"]):
                    values[(scenario_key, credibility_class, f"z_{tag}", origin)] = float(estimate["z"][c_idx, r_idx])
                    values[(scenario_key, credibility_class, f"pd30_cred_{tag}", origin)] = float(pd30[c_idx, i])
                    if tag == "k_common":
                        values[(scenario_key, credibility_class, "pd30_emp", origin)] = float(pd30_emp[c_idx, i])
    return values, kept


def build_variant(name: str, substitutions: tuple[tuple[str, str], ...], env: dict[str, str], use_cache: bool, refresh: bool) -> dict[str, Any]:
    """Run the prefix of one variant and return its metrics, kept-wallet sets, estimates and timing."""
    cache_dir = output_dir(env) / "_cache" if use_cache else None
    ns = run_prefix(MARKOV_PY, STOP_BEFORE, substitutions, env, cache_dir=cache_dir, cache_tag=name, refresh=refresh)
    started = time.perf_counter()
    attach_credibility_objects(ns)
    estimates = point_estimates(ns, K_COMMON)
    values, kept = collect_metrics(ns, estimates)
    return {
        "name": name, "ns": ns, "estimates": estimates, "values": values, "kept": kept,
        "prefix_seconds": ns["__prefix_seconds__"], "from_cache": ns["__from_cache__"], "downstream_seconds": time.perf_counter() - started,
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Comparison, existing exports, static checks
# ---------------------------------------------------------------------------------------------------------------------


def _abs_diff(a: float, b: float) -> float:
    if (np.isnan(a) and np.isnan(b)) or a == b:  # equal infinities and joint NaN count as no difference
        return 0.0
    return float(abs(a - b))


def compare(production: dict[str, Any], truncated: dict[str, Any], scenario_keys: list[str]) -> pd.DataFrame:
    """Long table ``scenario, class, metric, state, value_production, value_truncated, abs_diff``."""
    rows = []
    for key in sorted(set(production["values"]) | set(truncated["values"])):
        a, b = production["values"].get(key, np.nan), truncated["values"].get(key, np.nan)
        rows.append((*key, a, b, _abs_diff(a, b)))
    for (scenario, credibility_class), set_p in production["kept"].items():
        set_t = truncated["kept"][(scenario, credibility_class)]
        only_p, only_t = len(set_p - set_t), len(set_t - set_p)
        rows.append((scenario, credibility_class, "kept_wallets_only_in_one_variant", "P_minus_T|T_minus_P", float(only_p), float(only_t), float(only_p + only_t)))
    table = pd.DataFrame(rows, columns=["scenario", "class", "metric", "state", "value_production", "value_truncated", "abs_diff"])
    order = {name: idx for idx, name in enumerate(scenario_keys)}
    return table.sort_values(["scenario", "class", "metric", "state"], key=lambda col: col.map(order) if col.name == "scenario" else col, kind="mergesort").reset_index(drop=True)


def metric_family(metric: str) -> str:
    if metric.startswith(("pd30_cred", "pd30_emp")):
        return "PD30"
    if metric.startswith("collective_"):
        return "collective rows"
    for prefix, family in (("kept_wallets", "kept wallets"), ("exclusion_", "exclusion counts"), ("N", "N matrix")):
        if metric == prefix or metric.startswith(prefix):
            return family
    return "other (sizes, k, Z, hybrids)"


def export_estimates(ns: dict[str, Any], k_source: str, k_values: pd.Series) -> dict[str, dict[str, np.ndarray]]:
    """Point estimates that an export with this ``k_source`` was built from: "oos" (one common k), "bs" (days as periods), "bs_wallets"."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for _, scenario_label in ns["SCENARIO_KEYS"]:
        counts_c, daily_w, daily_worse = ns["scenario_class_arrays"](scenario_label)
        if k_source == "oos":
            assert k_values.nunique() == 1, "An 'oos' export must carry a single k."
            out[scenario_label] = ns["credibility_estimate"](counts_c, daily_w, daily_worse, k_override=np.full(ns["N_TRANSIENT"], float(k_values.iloc[0])))
        elif k_source == "bs":
            out[scenario_label] = ns["credibility_estimate"](counts_c, daily_w, daily_worse)
        elif k_source == "bs_wallets":
            out[scenario_label] = ns["credibility_estimate"](counts_c, *ns["wallet_period_arrays"](scenario_label))
        else:
            raise ValueError(f"Unknown k_source {k_source!r}.")
    return out


def compare_with_exports(ns: dict[str, Any], export_dir: Path) -> list[dict[str, Any]]:
    """Max abs diff of P against ``pd30_cred`` and ``p_col_*`` of the two existing credibility exports (estimator chosen by ``k_source``)."""
    results = []
    for file_name in ("markov_credibility_not_for_prod.csv", "markov_credibility_wallets_not_for_prod.csv"):
        path = export_dir / file_name
        if not path.exists():
            results.append({"file": file_name, "status": "missing"})
            continue
        export = pd.read_csv(path)
        k_source = str(export["k_source"].iloc[0])
        by_scenario = export_estimates(ns, k_source, export["k"])
        states, order = list(ns["TRANSIENT_STATES"]), list(ns["STATE_ORDER"])
        classes = list(ns["ACTIVE_CLASSES"])
        diffs = {"pd30_cred": 0.0, "p_col": 0.0}
        for _, row in export.iterrows():
            estimate = by_scenario[row["scenario"]]
            c_idx, r_idx = classes.index(row["class"]), states.index(row["state"])
            i = int(ns["TRANSIENT_IDX"][r_idx])
            pd30 = ns["project_horizon"](estimate["p_cred"], ns["HORIZON_DAYS"])[c_idx, i, ns["S7_STATE_IDX"]]
            diffs["pd30_cred"] = max(diffs["pd30_cred"], _abs_diff(float(pd30), float(row["pd30_cred"])))
            for j, target in enumerate(order):
                diffs["p_col"] = max(diffs["p_col"], _abs_diff(float(estimate["collective"][r_idx, j]), float(row[f"p_col_{target}"])))
        k_text = f"{float(export['k'].iloc[0]):g}" if k_source == "oos" else "per row"
        results.append({"file": file_name, "status": "ok", "rows": len(export), "k_source": k_source, "k": k_text, **{f"max_abs_diff_{k}": v for k, v in diffs.items()}})
    return results


def static_checks() -> list[str]:
    """Line-numbered reading of how each label window is built (parsed from the notebook source with ``ast``)."""
    text = MARKOV_PY.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines: list[str] = []
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    def signature_defaults(name: str) -> str:
        node = functions[name]
        args = node.args.args
        defaults = [None] * (len(args) - len(node.args.defaults)) + list(node.args.defaults)
        shown = [f"{a.arg}={ast.unparse(d)}" for a, d in zip(args, defaults) if d is not None]
        return f"def {name}(...) l.{node.lineno}: defaults {', '.join(shown)}"

    lines.append("Section 6 (purity filter, A/B): " + signature_defaults("drop_hybrid_wallets"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "drop_hybrid_wallets" and node.lineno < 1000:
            lines.append(f"  l.{node.lineno}: {ast.unparse(node)}  (default window [CAL_START_IDX, T_IDX] = [t-30, t])")
    lines.append("Section 6.1 (auxiliary exclusions): " + signature_defaults("auxiliary_class_panel"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "auxiliary_class_panel" and node.lineno < 1000:
            lines.append(f"  l.{node.lineno}: {ast.unparse(node)}  (production call, default label window [t-30, t])")

    def calls(name: str) -> list[ast.Call]:
        return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == name]

    for owner in ("aux_window_panel", "class_window_transitions", "window_transitions"):
        for call in calls(owner):
            lines.append(f"  call of {owner} l.{call.lineno}: {owner}({', '.join(ast.unparse(a) for a in call.args)}{', ' if call.keywords else ''}{', '.join(f'{k.arg}={ast.unparse(k.value)}' for k in call.keywords)})")
    for name in ("aux_window_panel", "window_transitions"):
        for call in calls("auxiliary_class_panel") + calls("drop_hybrid_wallets"):
            for scope in (functions[name],):
                if scope.lineno <= call.lineno <= scope.end_lineno:
                    lines.append(f"  inside {name} l.{call.lineno}: {ast.unparse(call)}  (label window ends at its label_last_day argument)")
    lines.append(
        "Reading: Section 17.2 (l.3765, l.4097) passes label_last_day = origin_day = s to class_window_transitions, which forwards it to "
        "window_transitions (A/B: l.2551) and aux_window_panel (l.3685); the window selection of Section 12.2 (l.2582) does the same with s, "
        "and its production-window call (l.2780) uses T_IDX. The labels at origin s therefore never go beyond s."
    )
    return lines


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", action="store_true", help="run on data/sample (same as MARKOV_RAW_DATA_DIR=../data/sample)")
    parser.add_argument("--refresh", action="store_true", help="rebuild the cache of the production prefix")
    parser.add_argument("--control", action="store_true", help="also run the negative control (exclusion labels on [t-30, t+30]), which must differ from P")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the pickle cache of the production prefix")
    args = parser.parse_args()
    raw = "../data/sample" if args.sample else os.environ.get("MARKOV_RAW_DATA_DIR", "../data/01_raw")
    env = {"MARKOV_RAW_DATA_DIR": raw}
    sample = is_sample_run(env)
    out_dir = output_dir(env)
    started = time.perf_counter()
    print(f"R1 auxiliary-leakage check on {'SAMPLE' if sample else 'FULL'} data (raw dir {raw}); output folder {out_dir.relative_to(REPO_ROOT)}")

    production = build_variant("P", (), env, use_cache=not args.no_cache, refresh=args.refresh)
    print(f"  P built: prefix {production['prefix_seconds']:.1f} s ({'cache' if production['from_cache'] else 'executed'}), downstream {production['downstream_seconds']:.1f} s")
    truncated = build_variant("T", TRUNCATION_SUBSTITUTIONS, env, use_cache=False, refresh=False)
    print(f"  T built: prefix {truncated['prefix_seconds']:.1f} s (executed), downstream {truncated['downstream_seconds']:.1f} s")

    t_idx, last_idx = production["ns"]["T_IDX"], production["ns"]["LAST_IDX"]
    max_day_p, max_day_t = int(production["ns"]["user_day"]["day"].max()), int(truncated["ns"]["user_day"]["day"].max())
    assert max_day_p == last_idx and max_day_t == t_idx, "The truncation did not take effect (or the production panel is not complete)."
    print(f"  user_day last day index: P {max_day_p} (= t + 30), T {max_day_t} (= t)")

    scenario_keys = [key for key, _ in production["ns"]["SCENARIO_KEYS"]]
    table = compare(production, truncated, scenario_keys)
    table_path = out_dir / OUTPUT_NAME
    table.to_csv(table_path, index=False)

    table["family"] = table["metric"].map(metric_family)
    print("\nP versus T, max abs diff by family (0 = identical):")
    summary = table.groupby(["scenario", "family"])["abs_diff"].max().unstack("family")
    print(summary.to_string(float_format=lambda v: f"{v:.3g}"))
    n_differences = int((table["abs_diff"] > 1e-12).sum())
    overall = float(table["abs_diff"].max())
    print(f"\nMetrics compared: {len(table):,}; metrics with abs diff > 1e-12: {n_differences}; overall max abs diff: {overall:.3g}")

    print("\nKept wallets per class (P | T) and wallets on t:")
    for scenario in scenario_keys:
        parts = []
        for credibility_class in production["ns"]["CREDIBILITY_CLASSES"]:
            p = int(production["values"][(scenario, credibility_class, "kept_wallets", "")])
            t = int(truncated["values"][(scenario, credibility_class, "kept_wallets", "")])
            on_t = int(production["values"][(scenario, credibility_class, "wallets_on_t", "")])
            parts.append(f"{credibility_class} {p}|{t} (on t {on_t})")
        print(f"  {scenario}: " + "; ".join(parts))

    print("\nExisting exports versus P (point estimates):")
    export_dir = REPO_ROOT / ("data/sample/02_interim" if sample else "data/02_interim")
    export_results = compare_with_exports(production["ns"], export_dir)
    for result in export_results:
        print("  " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))

    print("\nStatic check (label windows, with line numbers):")
    for line in static_checks():
        print("  " + line)

    if n_differences == 0:
        print("\nVerdict: NO LEAK. P and T are identical in every compared quantity, so no day after t enters the exclusions, the labels or the chains.")
    else:
        print("\nVerdict: DIFFERENCES between P and T; running variant L (labels on [t-60, t]) to quantify.")
        variant = build_variant("L", LABEL_WINDOW_SUBSTITUTIONS, env, use_cache=False, refresh=False)
        extra = compare(production, variant, scenario_keys).rename(columns={"value_truncated": "value_label60"})
        extra.to_csv(out_dir / "aux_leakage_label60_not_for_prod.csv", index=False)
        print(f"  variant L written; max abs diff vs P: {float(extra['abs_diff'].max()):.3g}")
    if args.control:
        control = build_variant("C", CONTROL_SUBSTITUTIONS, env, use_cache=False, refresh=False)
        ctrl = compare(production, control, scenario_keys)
        ctrl["family"] = ctrl["metric"].map(metric_family)
        print("\nNegative control (labels up to t + 30) versus P, max abs diff by family:")
        print(ctrl.groupby(["scenario", "family"])["abs_diff"].max().unstack("family").to_string(float_format=lambda v: f"{v:.3g}"))
    print(f"\nWrote {table_path.relative_to(REPO_ROOT)}; total wall-clock {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
