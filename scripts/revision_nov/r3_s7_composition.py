"""R3: composition of the S7 event inside the calibration window [t - 30, t].

The notebook's ``s7_trigger`` (02, ``assign_day_states``) gives priority to ``S7_hf``, so a wallet that is HF <= 1 on the landing
snapshot AND has a liquidationCall on the origin day is labelled ``S7_hf``. This script rebuilds the three groups from the
underlying flags: HF <= 1 on the landing snapshot, and a liquidationCall dated on the origin day (the interval that ends on
the landing snapshot, ``LIQUIDATION_DAY_OFFSET = 0``):

* ``only_hf``: HF <= 1 on the landing snapshot, no liquidationCall on the origin day;
* ``only_liq``: liquidationCall on the origin day, HF > 1 on the landing snapshot;
* ``both``: HF <= 1 on the landing snapshot and a liquidationCall on the origin day.

Arrivals are the transitions into S7 counted in N (``kind = transition_in_N``) and, separately, the spells whose first
observation is already S7 (``kind = first_observation_is_S7``, no entry transition). Classes: A and B, and the three auxiliary
classes (before any AAVE -> GOV merge). The debt is the total debt (USD) of the origin observation (of the observation itself
for a first observation). Only days <= t are used.

Output: ``<output folder>/s7_composition_not_for_prod.csv`` with columns scenario, class, kind, group, n, share, median_debt_usd,
total_debt_usd. Run: ``venv/Scripts/python.exe scripts/revision_nov/r3_s7_composition.py [--sample]``.
"""

from __future__ import annotations

import time

from _common import load_calibration, make_env, np, output_dir, parse_args, pd, s7_arrivals

OUTPUT_NAME = "s7_composition_not_for_prod.csv"
GROUPS = ["only_hf", "only_liq", "both"]


def composition_table(ns) -> pd.DataFrame:
    rows = []
    for scenario, _ in ns["SCENARIO_KEYS"]:
        for credibility_class in ns["CREDIBILITY_CLASSES"]:
            arrivals = s7_arrivals(ns, scenario, credibility_class)
            for kind in ("transition_in_N", "first_observation_is_S7"):
                block = arrivals.loc[arrivals["kind"] == kind]
                for group in GROUPS + ["total"]:
                    part = block if group == "total" else block.loc[block["group"] == group]
                    rows.append(
                        {
                            "scenario": scenario, "class": credibility_class, "kind": kind, "group": group, "n": len(part),
                            "share": len(part) / len(block) if len(block) else np.nan,
                            "median_debt_usd": float(part["debt_usd"].median()) if len(part) else np.nan,
                            "total_debt_usd": float(part["debt_usd"].sum()),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args(__doc__.split("\n")[0])
    env = make_env(args.sample)
    started = time.perf_counter()
    ns = load_calibration(env, use_cache=not args.no_cache)
    table = composition_table(ns)
    path = output_dir(env) / OUTPUT_NAME
    table.to_csv(path, index=False)
    for kind in ("transition_in_N", "first_observation_is_S7"):
        wide = table.loc[table["kind"] == kind].pivot_table(index=["scenario", "class"], columns="group", values="n", sort=False)[GROUPS + ["total"]]
        print(f"\nS7 arrivals, {kind} (counts):")
        print(wide.astype(int).to_string())
    med = table.loc[(table["kind"] == "transition_in_N") & table["group"].isin(GROUPS)].pivot_table(index=["scenario", "class"], columns="group", values="median_debt_usd", sort=False)
    print("\nMedian origin debt (USD), transitions in N:")
    print(med.round(0).to_string())
    print(f"\nWrote {path}; {time.perf_counter() - started:.1f} s (prefix {ns['__prefix_seconds__']:.1f} s, cache {ns['__from_cache__']})")


if __name__ == "__main__":
    main()
