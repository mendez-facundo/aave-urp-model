"""R2: temporal consistency of the pipeline around the valuation date t (tutor's question on Correo_3_v3).

Four deliverables, all written to ``<output folder>`` (``data/02_interim/revision_nov`` or the sample twin):

a) ``timeline_consistency_not_for_prod.csv`` (scenario, item, value, source): the instants, blocks and candles that each exercise
   uses around t (valuation block, last calibration interval, last Binance candle of the EVT window and of the GARCH fit, last
   oracle price of the HF panel, first validation interval, the window of 03 Section 19.10 and the in-sample backtest of 04
   Section 5). Blocks and dates come from ``protocol/daily_blocks.csv``, the oracle and Binance files (rows dated <= t only) and
   the notebook source (line numbers).
b) ``timeline_event_placement_not_for_prod.csv``: for the events dated t (stress: 2024-08-05), in or out of each exercise and
   the code line that decides it. It is a statement about rules: those events are neither read nor counted.
c) ``s7_reconciliation_not_for_prod.csv`` (scenario, profile, quantity, value, definition): 154 versus 171 and the same
   breakdown for the four segments, using only [t - 30, t].
d) ``s7_landing_distribution_not_for_prod.csv``: landing day (and date) of the S7 events of the day-1 cohort, by scenario and
   profile, and the three shares of the timing table of 04 Section 5 ("landing on t", last 3 days, first 15 days).

Only days <= t are used; ``oot_*`` columns, panel days after t and events dated t or later are never read.
Run: ``venv/Scripts/python.exe scripts/revision_nov/r2_timeline.py [--sample]``.
"""

from __future__ import annotations

import time
from typing import Any

from _common import S7_TYPES, day_date, load_calibration, make_env, np, output_dir, parse_args, pd, raw_dir, s7_arrivals
from _nb import MARKOV_PY, exec_defs

EVT_PY = MARKOV_PY.with_name("03_evt_gpd_fitting.py")
SCENARIO_FOLDER = {"baseline": "baseline_mar2024", "stress": "stress_aug2024"}
ONE_DAY = pd.Timedelta(1, unit="D")

# Source references (file:line) of the rules, checked against the notebooks by ``check_source_lines``.
L = {
    "offset": "02_markov_calibration.py:184 (LIQUIDATION_DAY_OFFSET = 0)",
    "origin_keys": "02_markov_calibration.py:1048-1053 (event_origin_keys: event dated d -> origin day d)",
    "counted": "02_markov_calibration.py:1305 (counted_transitions: day + 1 <= window_last)",
    "summary": "02_markov_calibration.py:1251-1252 (summarise_wallets: absorbing events with landing <= window_last = T_IDX)",
    "oot": "02_markov_calibration.py:4775 (oot_outcomes: first_absorption over landing days T_IDX+1..LAST_IDX)",
    "evt_window": "03_evt_gpd_fitting.py:316-325 (select_evt_window: candle dates [t-730, t-1])",
    "garch": "03_evt_gpd_fitting.py:2052 (fit_garch on the same losses window)",
    "liq_days": "03_evt_gpd_fitting.py:3455 (load_liquidation_days: events.between(t-30d, t) inclusive)",
    "in_sample_flag": "03_evt_gpd_fitting.py:3483 (in_sample = date < valuation; the candle dated t is scored out of sample)",
    "day1": "04_ecl_urp_results.py:795-950 (Section 5: day-1 cohort, final_state at t)",
    "timing": "04_ecl_urp_results.py:913-924 (timing table: landing on t = event_date == t)",
}


def check_source_lines() -> None:
    """Each cited line must contain the cited construct (guards the references against edits of the notebooks)."""
    expectations = [
        (MARKOV_PY, 184, "LIQUIDATION_DAY_OFFSET = 0"), (MARKOV_PY, 1048, "def event_origin_keys"), (MARKOV_PY, 1305, "obs[\"day\"] + 1 <= window_last"),
        (MARKOV_PY, 1252, "first_absorption(trajectories[\"events\"], window_first, window_last)"), (MARKOV_PY, 4775, "first_absorption(trajectories[\"events\"], T_IDX + 1, LAST_IDX)"),
        (EVT_PY, 316, "last = pd.Timestamp(valuation_date) - ONE_DAY"), (EVT_PY, 2052, "fit_garch(losses[scenario_key][asset]"),
        (EVT_PY, 3455, "between(valuation - LIQUIDATION_WINDOW_DAYS * ONE_DAY, valuation)"), (EVT_PY, 3483, "in_sample = (block[\"date\"] < valuation)"),
        (EVT_PY.with_name("04_ecl_urp_results.py"), 795, "day1 = cohorts_all"), (EVT_PY.with_name("04_ecl_urp_results.py"), 916, "days_before_t"),
    ]
    for path, line, text in expectations:
        content = path.read_text(encoding="utf-8").splitlines()[line - 1]
        assert text in content, f"{path.name}:{line} no longer contains {text!r}: update the line references."


# ---------------------------------------------------------------------------------------------------------------------
# a) timeline
# ---------------------------------------------------------------------------------------------------------------------


def evt_window_end(raw: Any, scenario: str, valuation: pd.Timestamp) -> dict[str, Any]:
    """Last Binance candle of the EVT window / GARCH fit, computed with the notebook's own ``select_evt_window``.

    Only the candles dated before t are read, so the candle dated t is never loaded; the window must still hold the 730 losses.
    """
    ns: dict[str, Any] = {"pd": pd, "np": np}
    exec_defs(ns, EVT_PY, ["ONE_DAY", "EVT_WINDOW_RETURNS", "compute_log_losses", "select_evt_window"])
    prices = pd.read_csv(raw / SCENARIO_FOLDER[scenario] / "prices" / "binance_daily.csv")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.loc[prices["date"] < valuation]  # candles dated <= t - 1
    out: dict[str, Any] = {}
    for ticker in ("ETHUSDT", "BTCUSDT", "UNIUSDT", "LINKUSDT"):
        rows = prices.loc[prices["ticker"] == ticker].set_index("date")
        window = ns["select_evt_window"](ns["compute_log_losses"](rows["close"].rename(ticker)), str(valuation.date()))
        last_candle = window.index.max()
        open_ms = int(rows.loc[last_candle, "timestamp"])
        out[ticker] = {
            "n_losses": int(window.size), "first_loss_date": window.index.min(), "last_candle_date": last_candle,
            "open_utc": pd.Timestamp(open_ms, unit="ms"), "close_utc": pd.Timestamp(open_ms + 86_400_000 - 1, unit="ms"),
        }
    return out


def timeline_rows(ns: dict[str, Any], raw: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario, _ in ns["SCENARIO_KEYS"]:
        t = ns["VALUATION_DATE"][scenario]
        blocks = pd.read_csv(raw / SCENARIO_FOLDER[scenario] / "protocol" / "daily_blocks.csv", parse_dates=["date"]).set_index("date")

        def block_text(date: pd.Timestamp) -> str:
            row = blocks.loc[date]
            return f"{date.date()} block {int(row['block']):,} ({pd.Timestamp(int(row['timestamp']), unit='s')} UTC)"

        def add(item: str, value: Any, source: str) -> None:
            rows.append({"scenario": scenario, "item": item, "value": value, "source": source})

        bsrc = f"data/01_raw/{SCENARIO_FOLDER[scenario]}/protocol/daily_blocks.csv"
        add("valuation_instant", f"{t.date()} 00:00 UTC = {pd.Timestamp(t).isoformat()} (snapshot day index {ns['T_IDX']})", "02_markov_calibration.py:VALUATION_DATE / T_IDX")
        add("valuation_snapshot_block", block_text(t), bsrc)
        add("last_block_used_by_calibration", block_text(t) + " (day index T_IDX; no later snapshot enters N, P or PD30)", f"{bsrc}; {L['counted']}")
        origin, landing = t - ONE_DAY, t
        add("last_calibration_transition_interval", f"origin snapshot {block_text(origin)} -> landing snapshot {block_text(landing)}", f"{L['counted']}; {bsrc}")
        add(
            "last_calibration_interval_event_dates",
            f"events dated {origin.date()} (UTC) only: LIQUIDATION_DAY_OFFSET = {ns['LIQUIDATION_DAY_OFFSET']} attaches an event dated d to d -> d+1; "
            f"events dated {t.date()} belong to t -> t+1 and are not in N",
            f"{L['offset']}; {L['origin_keys']}",
        )
        add("last_calibration_interval_nuance", "an event dated t-1 but timestamped before the t-1 snapshot block (first ~11 s of the day) precedes the origin snapshot; the date-based rule still attaches it to this interval", bsrc)
        evt = evt_window_end(raw, scenario, t)
        eth = evt["ETHUSDT"]
        add(
            "last_binance_candle_evt_window",
            f"candle dated {eth['last_candle_date'].date()}, opens {eth['open_utc']} UTC, closes {eth['close_utc']} UTC (= 00:00 UTC of t minus 1 ms); {eth['n_losses']} losses from {eth['first_loss_date'].date()}; all four tickers end on the same candle: "
            + str(all(v["last_candle_date"] == eth["last_candle_date"] for v in evt.values())),
            f"{L['evt_window']}; data/01_raw/{SCENARIO_FOLDER[scenario]}/prices/binance_daily.csv",
        )
        add("last_binance_candle_garch_fit", f"same window as the EVT: candle dated {eth['last_candle_date'].date()} (close {eth['close_utc']} UTC); mu_next / sigma_next are the forecast for the candle dated t", L["garch"])
        oracle = pd.read_csv(raw / SCENARIO_FOLDER[scenario] / "prices" / "aave_oracle_daily.csv", usecols=["date", "block"], parse_dates=["date"])
        oracle_t = oracle.loc[oracle["date"] == t, "block"].unique()
        assert list(oracle_t) == [int(blocks.loc[t, "block"])], "The oracle block of t differs from the snapshot block."
        add("last_oracle_price_hf_panel_calibration", f"oracle row dated {t.date()}, block {int(oracle_t[0]):,} (same block as the t snapshot); the HF of day d uses the oracle row of day d", f"data/01_raw/{SCENARIO_FOLDER[scenario]}/prices/aave_oracle_daily.csv; 02_markov_calibration.py:value_scenario_positions")
        nxt = t + ONE_DAY
        add("first_validation_interval", f"origin snapshot {block_text(t)} -> landing snapshot {block_text(nxt)}", f"{L['oot']}; {bsrc}")
        add("first_validation_interval_event_dates", f"events dated {t.date()} (UTC), which LIQUIDATION_DAY_OFFSET = 0 attaches to t -> t+1 (first interval of the out-of-time window)", f"{L['oot']}; {L['origin_keys']}")
        add(
            "evt_section_19_10_window",
            f"POST-VALUATION INFORMATION: liquidation events dated [{(t - 30 * ONE_DAY).date()}, {t.date()}] inclusive and the Binance candle dated {t.date()} (scored with mu_next / sigma_next, out of sample for the model but not for the document's reading of t)",
            f"{L['liq_days']}; {L['in_sample_flag']}",
        )
        add("insample_backtest_day1_window", f"day-1 cohort observed on {day_date(ns, scenario, ns['CAL_START_IDX']).date()} (t-30), outcomes by landing snapshot <= {t.date()}: events dated [{(t - 30 * ONE_DAY).date()}, {(t - ONE_DAY).date()}]; no information after the snapshot of t", f"{L['day1']}; {L['summary']}")
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# b) event placement (rules only)
# ---------------------------------------------------------------------------------------------------------------------


def placement_rows(ns: dict[str, Any]) -> list[dict[str, Any]]:
    t = ns["VALUATION_DATE"]["stress"].date()
    spec = [
        ("Markov calibration N", "out", f"{L['origin_keys']}; {L['counted']}", f"an event dated {t} has origin day T_IDX; counted transitions need origin + 1 <= T_IDX"),
        ("PD30 (empirical and credibility)", "out", f"{L['counted']}", "built from N, so the same rule"),
        ("EVT / GARCH window (03 Sections 1-19.9)", "out", f"{L['evt_window']}; {L['garch']}", f"only candles dated <= {t - ONE_DAY} (the loss of the candle dated {t} is dropped); liquidation events do not enter the fit at all"),
        ("03 Section 19.10 liquidation-days analysis", "IN", f"{L['liq_days']}; {L['in_sample_flag']}", f"events dated [{t - 30 * ONE_DAY}, {t}] inclusive and the candle dated {t} are used; the loss of the candle dated {t} is scored with the t+1 forecast"),
        ("In-sample day-1 backtest (04 Section 5)", "out", f"{L['summary']}; {L['day1']}", f"final_state comes from absorbing events with landing <= T_IDX, i.e. events dated <= {t - ONE_DAY}"),
        ("Out-of-time validation (t, t+30]", "IN", f"{L['oot']}; {L['origin_keys']}", f"the event dated {t} lands on t+1, the first out-of-time snapshot"),
    ]
    return [{"scenario": "stress", "event_date": str(t), "exercise": e, "status": s, "deciding_code": c, "rule": r} for e, s, c, r in spec]


# ---------------------------------------------------------------------------------------------------------------------
# c) 154 versus 171
# ---------------------------------------------------------------------------------------------------------------------


def reconciliation_rows(ns: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    obs, t_idx, cal = ns["obs"], ns["T_IDX"], ns["CAL_START_IDX"]
    summary, spells, transitions = ns["wallet_summary"], ns["s7_spells"], ns["markov_transitions_df"]
    for scenario, _ in ns["SCENARIO_KEYS"]:
        for profile in ns["PROFILE_KEYS"]:
            def add(quantity: str, value: Any, definition: str) -> None:
                rows.append({"scenario": scenario, "profile": profile, "quantity": quantity, "value": value, "definition": definition})

            arrivals = s7_arrivals(ns, scenario, profile)
            entry = arrivals.loc[arrivals["kind"] == "transition_in_N"]
            seg_obs = obs.loc[obs["scenario"].eq(scenario) & obs["profile"].eq(profile)]
            seg_sum = summary.loc[summary["scenario"].eq(scenario) & summary["profile"].eq(profile)]
            seg_spells = spells.loc[spells["scenario"].eq(scenario) & spells["profile"].eq(profile)]
            seg_trans = transitions.loc[transitions["scenario"].eq(scenario) & transitions["profile"].eq(profile)]

            add("transitions_total_in_N", len(seg_trans), "rows of markov_transitions_df (Tabla 2 'Transiciones')")
            add("transitions_into_S7_in_N", len(entry), "counted transitions with next_state = S7 (Tabla 2 'Llegadas a S7'; at most one per spell)")
            add("transitions_into_S7_from_S6", int((seg_trans["next_state"].eq("S7") & seg_trans["state"].eq("S6")).sum()), "Tabla 2 '... de ellas, desde S6'")
            for group in ("only_hf", "only_liq", "both"):
                add(f"transitions_into_S7_{group}", int((entry["group"] == group).sum()), "HF <= 1 on the landing snapshot / liquidationCall on the origin day, from the underlying flags")
            add("transitions_into_S7_by_s7_trigger_S7_hf", int((entry["hf_le1"]).sum()), "notebook s7_trigger = S7_hf (priority to HF): only_hf + both")
            add("transitions_into_S7_by_s7_trigger_S7_liquidation_call", int((~entry["hf_le1"]).sum()), "notebook s7_trigger = S7_liquidation_call: only_liq")
            add("transitions_into_S7_distinct_wallets", int(entry["user_id"].nunique()), "distinct user_id among the S7 transitions (= transitions: one per spell and wallet)")
            add("spells_ending_in_S7", len(seg_spells), "spells observed in [t-30, t] whose first absorption is S7 (s7_spells, Section 9.1)")
            for name, count in seg_spells["type"].value_counts().items():
                add(f"spells_ending_in_S7_type_{name}", int(count), "wallet_summary type")
            for name, count in seg_spells["entry_class"].value_counts().items():
                add(f"spells_ending_in_S7_entry_class_{name}", int(count), "Section 9.1 entry_class: entry_transition_in_N counts in N; the others have no entry transition")
            add("spells_ending_in_S7_distinct_wallets", int(seg_spells["user_id"].nunique()), "distinct user_id")
            day1 = seg_sum.loc[seg_sum["first_day"] == cal]
            day1_state = seg_obs.loc[seg_obs["day"] == cal].set_index("sid")["state"].reindex(day1.index)
            day1_s7 = day1.loc[day1["final_state"] == "S7"]
            add("day1_cohort_wallets", len(day1), "spells with first observation on t-30 (04 Section 5 cohort, incl. already-S7)")
            add("day1_cohort_ending_in_S7", len(day1_s7), "final_state = S7 at t (incl. wallets already in S7 on day 1)")
            add("day1_cohort_already_S7_on_day1", int((day1_state == "S7").sum()), "state on t-30 is S7: not at risk in 04 Section 5")
            add("day1_cohort_at_risk_ending_in_S7", int(((day1["final_state"] == "S7") & (day1_state != "S7")).sum()), "04 Section 5 'observed' S7 events (A stress: 132)")
            day1_liq = set(day1_s7.loc[day1_s7["type"] == "S7_liquidation_call", "user_id"])
            at_t = seg_obs.loc[(seg_obs["day"] == t_idx) & (seg_obs["state"] == "S7")]
            valuation_s7 = set(at_t["user_id"])
            valuation_liq = set(at_t.loc[at_t["s7_trigger"] == "S7_liquidation_call", "user_id"])
            add("day1_cohort_S7_by_liquidationCall_wallets", len(day1_liq), "day-1 cohort, final S7 with s7_trigger = S7_liquidation_call")
            add("valuation_cohort_in_S7_on_t_wallets", len(valuation_s7), "wallets observed in state S7 on the snapshot of t (in-sample)")
            add("valuation_cohort_S7_by_liquidationCall_on_t_wallets", len(valuation_liq), "of those, s7_trigger = S7_liquidation_call")
            union = day1_liq | valuation_liq
            add("UNION_day1_and_valuation_cohorts_S7_by_liquidationCall_wallets", len(union), "distinct wallets in the union of the two lists: the definition that gives 154 in stress A (correo_tutor_v2: 'en las cohortes de t-30 y de t')")
            add("overlap_of_the_two_cohort_lists", len(day1_liq & valuation_liq), "wallets in both lists")
            liq_entries = set(entry.loc[~entry["hf_le1"], "user_id"])
            add("N_liq_entries_in_union", len(liq_entries & union), "S7_liquidation_call transitions in N whose wallet is in the union")
            add("N_liq_entries_not_in_union", len(liq_entries - union), "S7_liquidation_call transitions in N that are in neither cohort list (late entrants that were liquidated and are not in S7 on t)")
            late = seg_spells.loc[seg_spells["user_id"].isin(liq_entries - union)]
            add("N_liq_entries_not_in_union_late_entrants", int((late["first_day"] > cal).sum()), "of those, spells whose first observation is after t-30")
            add("union_not_in_N_liq_entries", len(union - liq_entries), "wallets of the union without an entry transition in N (first observation already S7)")
            add("N_into_S7_hf_only_entries", int((entry["group"] == "only_hf").sum()), "S7 transitions in N not caused by a liquidationCall (HF <= 1 only)")
            add(
                "reconciliation_identity", f"{len(entry)} = {len(liq_entries & union)} + {len(liq_entries - union)} + {len(entry) - len(liq_entries)}",
                "transitions into S7 = (liq entries in union) + (liq entries outside union) + (HF-only entries); union = (liq entries in union) + (union without entry transition)",
            )
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# d) landing distribution of the day-1 cohort
# ---------------------------------------------------------------------------------------------------------------------


def landing_rows(ns: dict[str, Any], raw: Any) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    obs, summary, t_idx, cal = ns["obs"], ns["wallet_summary"], ns["T_IDX"], ns["CAL_START_IDX"]
    cross: list[dict[str, Any]] = []
    cohort_path = output_dir({"MARKOV_RAW_DATA_DIR": str(raw)}).parent / "markov_wallet_cohorts_not_for_prod.csv"
    cohorts = pd.read_csv(  # never the oot_* columns
        cohort_path, usecols=["scenario", "profile", "user_id", "cohort", "state", "final_state", "event_date"]
    ) if cohort_path.exists() else None
    for scenario, label in ns["SCENARIO_KEYS"]:
        for profile in ns["PROFILE_KEYS"]:
            seg_sum = summary.loc[summary["scenario"].eq(scenario) & summary["profile"].eq(profile) & (summary["first_day"] == cal)]
            state0 = obs.loc[obs["scenario"].eq(scenario) & obs["profile"].eq(profile) & (obs["day"] == cal)].set_index("sid")["state"].reindex(seg_sum.index)
            s7 = seg_sum.loc[seg_sum["final_state"] == "S7"].copy()
            s7["at_risk"] = (state0.reindex(s7.index) != "S7").to_numpy()
            for population, part in (("day1_at_risk_S7", s7.loc[s7["at_risk"]]), ("day1_all_S7_incl_already_S7", s7)):
                counts = part["landing"].astype(int).value_counts().sort_index()
                for landing, n in counts.items():
                    d = day_date(ns, scenario, landing)
                    rows.append(
                        {
                            "scenario": scenario, "profile": profile, "population": population, "landing_day_index": landing,
                            "days_before_t": t_idx - landing, "landing_snapshot_date": str(d.date()),
                            "liquidation_event_date_if_liquidationCall": str((d - ONE_DAY).date()), "n": int(n), "share": n / len(part),
                        }
                    )
            at_risk = s7.loc[s7["at_risk"]]
            before = t_idx - at_risk["landing"].astype(int)
            summary_row = {
                "scenario": scenario, "profile": profile, "population": "day1_at_risk_S7_summary", "landing_day_index": np.nan, "days_before_t": np.nan,
                "landing_snapshot_date": "", "liquidation_event_date_if_liquidationCall": "", "n": len(at_risk), "share": np.nan,
            }
            rows.append({**summary_row, "population": "day1_at_risk_S7_summary:landing_on_t_pct", "share": float((before == 0).mean()) if len(at_risk) else np.nan})
            rows.append({**summary_row, "population": "day1_at_risk_S7_summary:last_3_days_pct", "share": float((before <= 2).mean()) if len(at_risk) else np.nan})
            rows.append({**summary_row, "population": "day1_at_risk_S7_summary:first_15_days_pct", "share": float((before >= 15).mean()) if len(at_risk) else np.nan})
            if cohorts is not None:  # cross-check with the exported cohort table that 04 Section 5 reads
                exp = cohorts.loc[(cohorts["scenario"] == label) & (cohorts["profile"] == profile) & (cohorts["cohort"] == "day1") & (cohorts["state"] != "S7") & (cohorts["final_state"] == "S7")]
                exp_before = (pd.Timestamp(ns["VALUATION_DATE"][scenario]) - pd.to_datetime(exp["event_date"])).dt.days
                cross.append({"scenario": scenario, "profile": profile, "n_script": len(at_risk), "n_export": len(exp), "landing_on_t_script": float((before == 0).mean()), "landing_on_t_export": float((exp_before == 0).mean())})
    return rows, pd.DataFrame(cross)


def main() -> None:
    args = parse_args(__doc__.split("\n")[0])
    env = make_env(args.sample)
    started = time.perf_counter()
    check_source_lines()
    raw = raw_dir(env)
    ns = load_calibration(env, use_cache=not args.no_cache)
    out = output_dir(env)

    timeline = pd.DataFrame(timeline_rows(ns, raw))
    timeline.to_csv(out / "timeline_consistency_not_for_prod.csv", index=False)
    placement = pd.DataFrame(placement_rows(ns))
    placement.to_csv(out / "timeline_event_placement_not_for_prod.csv", index=False)
    recon = pd.DataFrame(reconciliation_rows(ns))
    recon.to_csv(out / "s7_reconciliation_not_for_prod.csv", index=False)
    landing, cross = landing_rows(ns, raw)
    landing_df = pd.DataFrame(landing)
    landing_df.to_csv(out / "s7_landing_distribution_not_for_prod.csv", index=False)

    print("TIMELINE (compact):")
    for scenario in timeline["scenario"].unique():
        block = timeline.loc[timeline["scenario"] == scenario].set_index("item")["value"]
        print(f"  [{scenario}] t block: {block['valuation_snapshot_block']}")
        print(f"     last calibration interval: {block['last_calibration_transition_interval']}")
        print(f"     last Binance candle (EVT/GARCH): {block['last_binance_candle_evt_window'][:140]}")
        print(f"     first validation interval: {block['first_validation_interval']}")
    print("\nEVENTS DATED t (stress), by rule:")
    print(placement[["exercise", "status"]].to_string(index=False))
    print("\nRECONCILIATION (stress A):")
    key = recon.loc[(recon["scenario"] == "stress") & (recon["profile"] == "A") & recon["quantity"].str.contains(r"into_S7_in_N|spells_ending_in_S7$|UNION|N_liq|union_not|identity|day1_cohort_at_risk|day1_cohort_ending|valuation_cohort|overlap|only_hf|only_liq|both", regex=True), ["quantity", "value"]]
    print(key.to_string(index=False))
    print("\nLANDING SHARES (day-1 at-risk S7 events; landing on snapshot of t, last 3 days, first 15 days):")
    summ = landing_df.loc[landing_df["population"].str.contains("summary:")].pivot_table(index=["scenario", "profile"], columns="population", values="share", sort=False)
    summ["n"] = landing_df.loc[landing_df["population"].str.endswith("landing_on_t_pct")].set_index(["scenario", "profile"])["n"]
    print((summ * 1).round(3).to_string())
    if len(cross):
        print("\nCross-check against the exported cohort table (04 Section 5 input):")
        print(cross.round(3).to_string(index=False))
    print(f"\nWrote 4 files to {out}; {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
