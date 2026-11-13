"""R5: the whole ECL chain of notebook 04 under each of the two credibility estimators, reported in parallel.

The two candidates are exported by notebook 02 and neither is "the" production choice:

* ``k3000``   -- ``markov_credibility_not_for_prod.csv`` (common k = 3000, ``k_source = "oos"``),
* ``wallets`` -- ``markov_credibility_wallets_not_for_prod.csv`` (Buhlmann-Straub with wallets as periods, ``k_source = "bs_wallets"``).

How the chain is run (no notebook is edited): ``run_prefix`` executes ``notebooks/py/04_ecl_urp_results.py`` in memory up to
(not including) Section 9, i.e. through Sections 1-8 (valuation cohort, credibility PD, LGD1/LGD6/LGD7, integrated table,
main tables), which contains no write to disk. For ``wallets`` two string substitutions point ``CREDIBILITY_PATH`` to the
wallets file and add ``bs_wallets`` to the accepted ``k_source`` set of ``load_credibility_segments``; the rest of the notebook
(validation, LGD, aggregation) is the notebook's own code. This is more robust than extracting functions: nothing is
re-implemented, so every notebook assertion also guards the second run. In the namespace the headline estimator
(``MAIN_ESTIMATOR = "credibility"``) is then the chosen file.

Naming of the outputs: LGD1 = ``V1``, LGD2 = ``V1t`` (LGD6 in the notebook), LGD3 = ``V7t`` (LGD7 in the notebook).

Outputs (``<data/02_interim or data/sample/02_interim>/revision_nov/``), for each tag in {k3000, wallets}:
``credibility_matrices_<tag>``, ``pd30_<tag>``, ``ecl_<tag>``, ``integrated_table_<tag>`` (all ``_not_for_prod.csv``) and the
combined ``credibility_side_by_side_not_for_prod.csv``. Nothing from the out-of-time columns is read.

Run: ``venv/Scripts/python.exe scripts/revision_nov/r5_credibility_parallel.py [--sample]``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import REPO_ROOT, output_dir, run_prefix  # noqa: E402

NOTEBOOK_04 = REPO_ROOT / "notebooks" / "py" / "04_ecl_urp_results.py"
STOP_BEFORE = r"^# ## 9\. Economic-sense checklist"
TAGS = ("k3000", "wallets")
FILE_OF_TAG = {"k3000": "markov_credibility_not_for_prod.csv", "wallets": "markov_credibility_wallets_not_for_prod.csv"}
MAIN_EXPORT_ESTIMATOR = {"k3000": "credibility", "wallets": "credibility_wallets"}  # pd_estimator label in ecl_main_not_for_prod.csv
LGD_OF_VARIANT = {"V1": "LGD1", "V1t": "LGD2", "V7t": "LGD3"}  # notebook code -> naming of the review (LGD3 = LGD7 of the notebook)
STATES_TRANSIENT = ["S2", "S3", "S4", "S5", "S6"]
LINES = STATES_TRANSIENT + ["S2-S6", "S7", "ALL"]
STATES_ALL = ["S1"] + STATES_TRANSIENT + ["S7"]
SAMPLE_ENV = {"MARKOV_RAW_DATA_DIR": "../data/sample", "ECL_INTERIM_DATA_DIR": "../data/sample/02_interim"}
K_COMMON = 3000.0


def interim_dir(sample: bool) -> Path:
    return REPO_ROOT / "data" / ("sample/02_interim" if sample else "02_interim")


def substitutions_for(tag: str) -> list[tuple[str, str]]:
    """In-memory substitutions that make the credibility file of ``tag`` the headline estimator of notebook 04."""
    if tag == "k3000":
        return []
    return [
        (
            'CREDIBILITY_PATH = INTERIM_DATA_DIR / "markov_credibility_not_for_prod.csv"',
            f'CREDIBILITY_PATH = INTERIM_DATA_DIR / "{FILE_OF_TAG[tag]}"',
        ),
        (
            'k_sources: frozenset[str] = frozenset({"bs", "oos"})',
            'k_sources: frozenset[str] = frozenset({"bs", "oos", "bs_wallets"})',
        ),
    ]


def run_chain(tag: str, sample: bool) -> dict[str, Any]:
    """Execute notebook 04 (Sections 1-8) with the credibility file of ``tag`` as the headline estimator."""
    env = dict(SAMPLE_ENV) if sample else None
    ns = run_prefix(NOTEBOOK_04, STOP_BEFORE, substitutions_for(tag), env)
    assert ns["MAIN_ESTIMATOR"] == "credibility"
    assert Path(ns["CREDIBILITY_PATH"]).name == FILE_OF_TAG[tag], "The headline estimator is not the requested file."
    return ns


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def matrices_table(ns: dict[str, Any]) -> pd.DataFrame:
    """Long table of the daily matrix P and of P^30 per scenario x profile, with n, k, z, vhm_nonpositive of each from-state."""
    rows = []
    for (scenario, profile), entry in ns["credibility"].items():
        info = entry["table"][["n", "k", "z", "vhm_nonpositive"]]
        for name in ("P", "P30"):
            frame = entry[name]
            for from_state in STATES_ALL:
                meta = info.loc[from_state] if from_state in info.index else None
                for to_state in STATES_ALL:
                    rows.append(
                        {
                            "scenario": scenario, "profile": profile, "matrix": name, "from_state": from_state, "to_state": to_state,
                            "value": float(frame.loc[from_state, to_state]),
                            "n": np.nan if meta is None else float(meta["n"]),
                            "k": np.nan if meta is None else float(meta["k"]),
                            "z": np.nan if meta is None else float(meta["z"]),
                            "vhm_nonpositive": pd.NA if meta is None else bool(meta["vhm_nonpositive"]),
                        }
                    )  # fmt: skip
    return pd.DataFrame(rows)


def pd30_table(ns: dict[str, Any]) -> pd.DataFrame:
    """PD30 by scenario x profile x state with the export's own bootstrap interval (not re-bootstrapped)."""
    frames = []
    for (scenario, profile), entry in ns["credibility"].items():
        t = entry["table"].reset_index().rename(columns={"index": "state"})
        if "state" not in t.columns:
            t = t.rename(columns={t.columns[0]: "state"})
        frames.append(
            pd.DataFrame(
                {
                    "scenario": scenario, "profile": profile, "state": t["state"], "n": t["n"], "k": t["k"], "z": t["z"],
                    "vhm_nonpositive": t["vhm_nonpositive"].astype(bool), "pd30_emp": t["pd30_emp"], "pd30": t["pd30_cred"],
                    "pd30_lo": t["pd30_cred_lo"], "pd30_hi": t["pd30_cred_hi"],
                }
            )  # fmt: skip
        )
    return pd.concat(frames, ignore_index=True)


def ecl_table(ns: dict[str, Any]) -> pd.DataFrame:
    """ECL by scenario x profile x LGD x state for the headline (= requested) credibility estimator."""
    frames = []
    for variant, label in LGD_OF_VARIANT.items():
        frame = ns["main_tables"][(ns["MAIN_ESTIMATOR"], variant)].reset_index().assign(lgd=label)
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    long["ecl_over_ead_bp"] = 1e4 * long["ecl_over_ead"]
    long["state"] = pd.Categorical(long["state"], categories=LINES, ordered=True)
    long["lgd"] = pd.Categorical(long["lgd"], categories=list(LGD_OF_VARIANT.values()), ordered=True)
    long = long.sort_values(["scenario", "profile", "lgd", "state"], kind="mergesort").reset_index(drop=True)
    long["state"], long["lgd"] = long["state"].astype(str), long["lgd"].astype(str)
    return long[["scenario", "profile", "lgd", "state", "n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead_bp"]]


def integrated_table(ns: dict[str, Any]) -> pd.DataFrame:
    """Section 7 integrated table (same columns as the displayed one) of every segment, stacked in long-by-line format."""
    main_tables, markov, credibility = ns["main_tables"], ns["markov"], ns["credibility"]
    estimator, variants, labels = ns["MAIN_ESTIMATOR"], ns["MAIN_VARIANTS"], ns["VARIANT_LABELS"]
    out = []
    for segment in ns["SEGMENTS"]:
        blocks = {v: main_tables[(estimator, v)].loc[segment[0]].loc[segment[1]] for v in variants}
        reference = blocks[variants[0]]
        emp_reference = main_tables[("empirical", variants[0])].loc[segment[0]].loc[segment[1]]
        ci, cred_table = markov[segment]["pd"], credibility[segment]["table"]

        def pd_text(line: str, which: str) -> str:
            if line in STATES_TRANSIENT and which == "empirical":
                text = f"{ci.loc[line, 'pd30']:.4f} [{ci.loc[line, 'ci_low']:.4f}, {ci.loc[line, 'ci_high']:.4f}]"
                return text + ("" if bool(ci.loc[line, "estimated"]) else " (not estimated)")
            if line in STATES_TRANSIENT:
                return f"{cred_table.loc[line, 'pd30_cred']:.4f} [{cred_table.loc[line, 'pd30_cred_lo']:.4f}, {cred_table.loc[line, 'pd30_cred_hi']:.4f}]"
            if line == "S7":
                return "1 (event realised)"
            source = emp_reference if which == "empirical" else reference
            return f"{source.loc[line, 'pd30']:.4f} (EAD-wtd)" if source.loc[line, "ead"] > 0 else "-"

        columns: dict[str, Any] = {
            "n": reference["n"],
            "% wallets": 100 * reference["n"] / reference.loc["ALL", "n"],
            "EAD (USD)": reference["ead"],
            "PD30 empirical [95% CI]": [pd_text(s, "empirical") for s in LINES],
            "Z": [float(cred_table.loc[s, "z"]) if s in STATES_TRANSIENT else np.nan for s in LINES],
            "PD30 credibility [95% CI]": [pd_text(s, "credibility") for s in LINES],
        }
        for variant in variants:
            name = labels[variant]
            columns[f"{name}: LGD (EAD-wtd)"] = blocks[variant]["lgd_mean"]
            columns[f"{name}: ECL (USD)"] = blocks[variant]["ecl"]
            columns[f"{name}: ECL/EAD (bp)"] = 1e4 * blocks[variant]["ecl_over_ead"]
        block = pd.DataFrame(columns, index=LINES)
        block.index.name = "line"
        block = block.rename(index={"S7": "S7 at valuation", "S2-S6": "S2-S6 (at risk)"}).reset_index()
        block.insert(0, "profile", segment[1])
        block.insert(0, "scenario", segment[0])
        out.append(block)
    return pd.concat(out, ignore_index=True)


def side_by_side(ecl: dict[str, pd.DataFrame], pd30: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Both estimators next to each other for S2-S6 and S2-S6 (subtotal), per LGD; ratio = wallets / k3000 (ECL/EAD)."""
    keys = ["scenario", "profile", "state", "lgd"]
    pd_sub = {}
    for tag in TAGS:
        e = ecl[tag]
        # PD30 of the subtotal is the EAD-weighted one, as in the ECL table; state rows are the estimator's PD
        pd_sub[tag] = e[e["state"].isin(STATES_TRANSIENT + ["S2-S6"])][keys + ["pd30", "ecl_over_ead_bp"]]
    merged = pd_sub["k3000"].merge(pd_sub["wallets"], on=keys, suffixes=("_k3000", "_wallets"), validate="one_to_one")
    merged["ratio"] = merged["ecl_over_ead_bp_wallets"] / merged["ecl_over_ead_bp_k3000"].where(merged["ecl_over_ead_bp_k3000"] > 0)
    return merged[keys + ["pd30_k3000", "pd30_wallets", "ecl_over_ead_bp_k3000", "ecl_over_ead_bp_wallets", "ratio"]]


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------


def check_pd30_from_matrices(matrices: pd.DataFrame, pd30: pd.DataFrame) -> float:
    """(a) Rebuild P from the written long table, recompute P^30[i, S7] and compare with pd30_cred. Returns the max abs diff."""
    worst = 0.0
    for (scenario, profile), block in matrices[matrices["matrix"] == "P"].groupby(["scenario", "profile"]):
        daily = block.pivot(index="from_state", columns="to_state", values="value").loc[STATES_ALL, STATES_ALL].to_numpy()
        assert np.allclose(daily.sum(axis=1), 1.0, atol=1e-12) and daily[0, 0] == 1.0 and daily[6, 6] == 1.0
        horizon = np.linalg.matrix_power(daily, 30)
        p30_written = (
            matrices[(matrices["matrix"] == "P30") & (matrices["scenario"] == scenario) & (matrices["profile"] == profile)]
            .pivot(index="from_state", columns="to_state", values="value").loc[STATES_ALL, STATES_ALL].to_numpy()
        )  # fmt: skip
        assert np.abs(horizon - p30_written).max() < 1e-12, "P30 in the file is not P^30."
        seg = pd30[(pd30["scenario"] == scenario) & (pd30["profile"] == profile)].set_index("state").loc[STATES_TRANSIENT]
        worst = max(worst, float(np.abs(horizon[1:6, 6] - seg["pd30"].to_numpy()).max()))
    assert worst <= 1e-10, f"PD30 from P^30 differs from pd30_cred by {worst:.2e}."
    return worst


def check_against_ecl_main(ecl: pd.DataFrame, tag: str, main_path: Path) -> dict[str, float] | None:
    """(b) Compare with the rows of ecl_main_not_for_prod.csv of the matching estimator, per LGD. None if file/rows are absent."""
    if not main_path.exists():
        return None
    main = pd.read_csv(main_path)
    rows = main[main["pd_estimator"] == MAIN_EXPORT_ESTIMATOR[tag]]
    if rows.empty:
        return None
    rows = rows.assign(lgd=rows["lgd_variant"].map(LGD_OF_VARIANT)).dropna(subset=["lgd"])
    keys = ["scenario", "profile", "lgd", "state"]
    both = ecl.merge(rows, on=keys, suffixes=("", "_main"), validate="one_to_one")
    assert len(both) == len(ecl) == len(rows), "Row sets differ between the rebuilt ECL and ecl_main."
    result = {}
    for lgd_label, g in both.groupby("lgd"):
        diffs = [
            float(np.nanmax(np.abs(g[c].to_numpy(dtype=float) - g[f"{c}_main"].to_numpy(dtype=float)))) for c in ("pd30", "lgd_mean", "ecl", "ead")
        ]
        diffs.append(float(np.nanmax(np.abs(g["ecl_over_ead_bp"].to_numpy() - 1e4 * g["ecl_over_ead"].to_numpy()))))
        result[str(lgd_label)] = max(diffs)
    return result


def check_vhm_rows(raw: pd.DataFrame, tag: str) -> dict[str, Any]:
    """(c) vhm_nonpositive rows, their z and p_col versus the count-pooled row, z > 0 where n > 0, empty (scenario, state) cells."""
    raw = raw.copy()
    p_emp = raw[[f"p_emp_S{i}" for i in range(1, 8)]].to_numpy(dtype=float)
    counts = np.nan_to_num(p_emp) * raw[["n"]].to_numpy(dtype=float)  # N_c = n x p_emp (0 where n = 0)
    count_frame = pd.DataFrame(counts, columns=[f"S{i}" for i in range(1, 8)], index=raw.index)
    flagged = raw["vhm_nonpositive"].astype(bool)
    info: dict[str, Any] = {"n_flagged_rows": int(flagged.sum()), "flagged": [], "all_z_zero": True, "pooled_gap": 0.0}
    for (scenario, state), group in raw[flagged].groupby(["scenario", "state"]):
        full = raw[(raw["scenario"] == scenario) & (raw["state"] == state)]
        assert full["vhm_nonpositive"].astype(bool).all(), f"vhm_nonpositive differs across classes in {scenario}/{state}"
        total = count_frame.loc[full.index].sum()
        pooled = (total / total.sum()).to_numpy() if total.sum() > 0 else None
        gap = np.nan
        if pooled is not None:
            gap = float(np.abs(full[[f"p_col_S{i}" for i in range(1, 8)]].to_numpy(dtype=float) - pooled).max())
            info["pooled_gap"] = max(info["pooled_gap"], gap)
        z_zero = bool((full["z"] == 0).all())
        info["all_z_zero"] &= z_zero
        info["flagged"].append(
            {"scenario": scenario, "state": state, "classes": int(len(full)), "k": float(full["k"].iloc[0]), "z_max": float(full["z"].max()),
             "all_z_zero": z_zero, "pooled_total_n": float(total.sum()), "max_abs_p_col_minus_pooled": gap}
        )  # fmt: skip
    positive_n = raw["n"] > 0
    info["z_positive_where_n_positive"] = bool((raw.loc[positive_n, "z"] > 0).all())
    info["n_rows_n_pos_z_zero"] = int((raw.loc[positive_n, "z"] <= 0).sum())
    empty = raw.groupby(["scenario", "state"])["n"].sum()
    info["cells_without_transitions"] = [f"{s}/{st}" for (s, st), v in empty.items() if v == 0]
    if tag == "k3000":
        assert info["z_positive_where_n_positive"], "k = 3000 must give z > 0 whenever n > 0."
    else:
        assert info["all_z_zero"] and np.isfinite(info["pooled_gap"]) and info["pooled_gap"] < 1e-9, "wallets: flagged rows must have z = 0 and p_col = pooled."
    return info


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="run on data/sample (ECL_INTERIM_DATA_DIR=../data/sample/02_interim)")
    args = parser.parse_args()
    sample = args.sample
    out_dir = output_dir({"MARKOV_RAW_DATA_DIR": "../data/sample"} if sample else None)
    interim = interim_dir(sample)

    tables: dict[str, dict[str, pd.DataFrame]] = {}
    report: dict[str, Any] = {}
    for tag in TAGS:
        ns = run_chain(tag, sample)
        matrices, pd30, ecl, integrated = matrices_table(ns), pd30_table(ns), ecl_table(ns), integrated_table(ns)
        for name, frame in (("credibility_matrices", matrices), ("pd30", pd30), ("ecl", ecl), ("integrated_table", integrated)):
            frame.to_csv(out_dir / f"{name}_{tag}_not_for_prod.csv", index=False)
        tables[tag] = {"matrices": matrices, "pd30": pd30, "ecl": ecl, "integrated": integrated}
        raw = pd.read_csv(interim / FILE_OF_TAG[tag])
        report[tag] = {
            "a_pd30_vs_P30": check_pd30_from_matrices(matrices, pd30),
            "b_vs_ecl_main": check_against_ecl_main(ecl, tag, interim / "ecl_main_not_for_prod.csv"),
            "c_vhm": check_vhm_rows(raw, tag),
        }
        print(f"[{tag}] chain {ns['__prefix_seconds__']:.1f}s; (a) max|PD30 from P^30 - pd30_cred| = {report[tag]['a_pd30_vs_P30']:.2e}")
        print(f"[{tag}] (b) vs ecl_main:", report[tag]["b_vs_ecl_main"])
        print(f"[{tag}] (c)", {k: v for k, v in report[tag]["c_vhm"].items() if k != "flagged"})
        for item in report[tag]["c_vhm"]["flagged"]:
            print(f"[{tag}]     vhm_nonpositive:", item)

    side = side_by_side({t: tables[t]["ecl"] for t in TAGS}, {t: tables[t]["pd30"] for t in TAGS})
    side.to_csv(out_dir / "credibility_side_by_side_not_for_prod.csv", index=False)

    view = side[side["state"] == "S2-S6"].pivot_table(index=["scenario", "profile"], columns="lgd", values=["ecl_over_ead_bp_k3000", "ecl_over_ead_bp_wallets"])
    print("\nECL/EAD (bp), S2-S6:\n", view.round(3).to_string())
    print("\nLargest ratio deviations from 1 (state rows and S2-S6):")
    top = side.assign(dev=(side["ratio"] - 1).abs()).sort_values("dev", ascending=False).head(8)
    print(top.drop(columns="dev").round(4).to_string(index=False))
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
