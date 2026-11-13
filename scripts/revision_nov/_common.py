"""Shared helpers of the November review scripts that read the calibration of notebook 02 (days <= t only).

``load_calibration`` returns the cached production prefix of ``02_markov_calibration.py`` (Parts A-C, the same cache entry that
``r1_aux_leakage.py`` writes) plus calibration-window views of the trajectory tables. Every table returned here is cut at
``day <= T_IDX``: the days after the valuation date, the ``oot_*`` outcomes and the events dated t or later are never exposed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _nb import MARKOV_PY, NOTEBOOKS_DIR, REPO_ROOT, is_sample_run, output_dir, run_prefix  # noqa: E402

STOP_BEFORE = r"^# # Part D\. Estimation"
S7_TYPES = ("S7_hf", "S7_liquidation_call")


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--sample", action="store_true", help="run on data/sample (same as MARKOV_RAW_DATA_DIR=../data/sample)")
    parser.add_argument("--no-cache", action="store_true", help="do not use the pickle cache of the production prefix")
    return parser.parse_args()


def make_env(sample: bool) -> dict[str, str]:
    return {"MARKOV_RAW_DATA_DIR": "../data/sample" if sample else os.environ.get("MARKOV_RAW_DATA_DIR", "../data/01_raw")}


def raw_dir(env: dict[str, str]) -> Path:
    return (NOTEBOOKS_DIR / env["MARKOV_RAW_DATA_DIR"]).resolve()


def load_calibration(env: dict[str, str], use_cache: bool = True) -> dict[str, Any]:
    """Production prefix namespace (cached) with calibration-only copies: ``obs`` / ``aux_obs`` (day <= t) and the S7 spell table."""
    cache_dir = output_dir(env) / "_cache" if use_cache else None
    ns = run_prefix(MARKOV_PY, STOP_BEFORE, (), env, cache_dir=cache_dir, cache_tag="P")
    t_idx = ns["T_IDX"]
    ns["obs"] = ns["chain"]["traj"]["obs"].loc[lambda f: f["day"] <= t_idx].reset_index(drop=True)
    ns["aux_obs"] = ns["aux_chain"]["traj"]["obs"].loc[lambda f: f["day"] <= t_idx].reset_index(drop=True)
    return ns


def day_date(ns: dict[str, Any], scenario: str, day: int) -> pd.Timestamp:
    return ns["DAY0_DATE"][scenario] + pd.Timedelta(int(day), unit="D")


def _group(hf_le1: np.ndarray, liq: np.ndarray) -> np.ndarray:
    """Composition of an S7 arrival from the underlying flags (the notebook's ``s7_trigger`` gives priority to HF)."""
    return np.select([hf_le1 & liq, hf_le1 & ~liq, ~hf_le1 & liq], ["both", "only_hf", "only_liq"], default="neither")


def s7_arrivals(ns: dict[str, Any], scenario: str, credibility_class: str) -> pd.DataFrame:
    """S7 arrivals of a class inside [t - 30, t]: the transitions counted in N and the spells whose first observation is S7.

    One row per arrival with ``kind`` ("transition_in_N" or "first_observation_is_S7"), ``user_id``, ``sid``, the ``day`` of the
    origin (transition) or of the observation (first observation), ``landing`` day, ``debt_usd`` (total debt of that
    observation: the origin day for a transition), ``hf_le1`` (HF <= 1 on the landing snapshot), ``liq`` (a liquidationCall
    dated on the origin day, i.e. in the interval that ends on the landing snapshot) and ``group`` (only_hf / only_liq / both).
    The flags come from the Health Factor and the event keys, not from ``s7_trigger``.
    """
    is_profile = credibility_class in ns["PROFILE_KEYS"]
    transitions = ns["markov_transitions_df"] if is_profile else ns["aux_transitions_df"]  # aux: before any AAVE -> GOV relabelling
    obs = ns["obs"] if is_profile else ns["aux_obs"]
    summary = ns["wallet_summary"] if is_profile else ns["aux_wallet_summary"]
    liq_keys, cal_start = ns["LIQ_ORIGIN_KEYS"], ns["CAL_START_IDX"]
    obs_class = obs.loc[obs["scenario"].eq(scenario) & obs["profile"].eq(credibility_class)]
    health = obs_class.set_index("key")["health_factor"]
    assert health.index.is_unique

    chosen = transitions.loc[transitions["scenario"].eq(scenario) & transitions["profile"].eq(credibility_class) & transitions["next_state"].eq("S7")]
    origin = chosen[["user_id", "sid", "day"]].merge(
        obs_class[["sid", "day", "key", "liq_in_interval", "outcome", "total_debt_usd"]], on=["sid", "day"], how="left", validate="one_to_one"
    )
    assert origin["key"].notna().all(), "A counted transition without its origin observation."
    keys = origin["key"].to_numpy().astype("int64")
    hf_le1 = health.reindex(keys + 1).to_numpy() <= 1.0  # NaN (wallet not in the panel next day) -> False
    liq = np.isin(keys, liq_keys)
    assert (liq == origin["liq_in_interval"].to_numpy()).all()
    group = _group(hf_le1, liq)
    assert (group != "neither").all(), "An S7 arrival with neither HF <= 1 nor a liquidationCall."
    assert (np.where(hf_le1, "S7_hf", "S7_liquidation_call") == origin["outcome"].to_numpy()).all(), "Flags and notebook outcome disagree."
    arrivals = [
        pd.DataFrame(
            {"kind": "transition_in_N", "user_id": origin["user_id"], "sid": origin["sid"], "day": origin["day"], "landing": origin["day"] + 1,
             "debt_usd": origin["total_debt_usd"], "hf_le1": hf_le1, "liq": liq, "group": group}
        )
    ]

    spells = summary.loc[summary["scenario"].eq(scenario) & summary["profile"].eq(credibility_class) & summary["type"].isin(S7_TYPES)]
    first = spells.loc[spells["first_day"] == spells["landing"], ["user_id", "first_day"]].rename_axis("sid").reset_index()
    if len(first):
        rows = first.merge(
            obs_class[["sid", "day", "key", "total_debt_usd", "health_factor", "s7_trigger"]],
            left_on=["sid", "first_day"], right_on=["sid", "day"], how="left", validate="one_to_one",
        )
        keys = rows["key"].to_numpy().astype("int64")
        hf_first = rows["health_factor"].to_numpy() <= 1.0
        liq_first = np.isin(keys - 1, liq_keys) & (rows["day"].to_numpy() > cal_start)  # the rule of ``assign_day_states``
        group_first = _group(hf_first, liq_first)
        assert (group_first != "neither").all()
        assert (np.where(hf_first, "S7_hf", "S7_liquidation_call") == rows["s7_trigger"].to_numpy()).all()
        arrivals.append(
            pd.DataFrame(
                {"kind": "first_observation_is_S7", "user_id": rows["user_id"], "sid": rows["sid"], "day": rows["day"], "landing": rows["day"],
                 "debt_usd": rows["total_debt_usd"], "hf_le1": hf_first, "liq": liq_first, "group": group_first}
            )
        )
    return pd.concat(arrivals, ignore_index=True)


__all__ = ["MARKOV_PY", "REPO_ROOT", "S7_TYPES", "day_date", "is_sample_run", "load_calibration", "make_env", "np", "output_dir", "parse_args", "pd", "raw_dir", "s7_arrivals"]
