# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Markov Calibration of Health Factor States on Aave v3 Daily Snapshots
#
# ## 0. Purpose, conventions and outputs
#
# **Purpose.** Rebuild the empirical **Health Factor (HF)** panel of Aave v3 from the **daily time-travel snapshots** (The Graph, one positions file per UTC day, every position valued with the **Aave oracle** price of the day), apply the actuarial purity filters, and calibrate for each market regime and collateral profile a discrete-time **Markov chain over the states S1-S7**. The chain gives the probability that a wallet that starts in a given HF state **arrives for the first time at `S7`, liquidation or eligibility for liquidation, within 30 days**: the PD of $\text{ECL} = \text{EAD} \times \text{PD} \times \text{LGD}$. It is the probability of the *first arrival* at that event, not the probability that the protocol ends with bad debt: how much is lost once the event happens is the subject of the LGD (notebooks 03 and 04).
#
# **Scenarios and windows.** Both scenarios are processed in parallel: baseline, $t$ = 15 March 2024 (`data/01_raw/baseline_mar2024/`), and stress, $t$ = 5 August 2024 (`data/01_raw/stress_aug2024/`). Every raw input is filtered at load time to $[t-\text{HISTORY\_DAYS},\, t+\text{OOT\_DAYS}]$ = $[t-60, t+30]$ (91 snapshots); the raw folders may hold a longer range, which is ignored. **Calibration uses $[t-30, t]$ only** (`CALIBRATION_DAYS = 30`): the transition counts $\mathbf{N}$ and the matrices $\mathbf{P}$ come from the 30 daily transitions inside that window, and every production table (states, trajectories, $\mathbf{N}$, $\mathbf{P}$, $\mathbf{P}^{30}$, bootstrap, cohorts, sensitivities, exports) is built on the panel restricted to $[t-30, t+30]$, so its rules are the ones of a 61-snapshot run. The days $(t, t+30]$ are reserved for the out-of-time validation, the final test: they never enter $\mathbf{N}$ or $\mathbf{P}$, but the export records what that backtest needs (`oot_outcome`, `oot_event_date`). The valuation instant is the snapshot of $t$ (00:00 UTC): the last calibration interval is the one from the snapshot of $t-1$ to the snapshot of $t$ and absorbs the events dated $t-1$, while the events dated $t$ (in stress, those of 2024-08-05) belong to the first out-of-time interval (the timeline of Section 2.6). The 30 extra days of history $[t-60, t-31]$ never enter $\mathbf{N}$, $\mathbf{P}$ or the PD of production. They feed the out-of-sample exercises, which rebuild the chain on earlier windows (Section 12.2, the selection of the length of the calibration window; Sections 17.2 and 17.6, the scores of the credibility estimators on the same origins; Section 17.7, the calibration on $[t-60, t-30]$), and the description of the liquidation calls dated before $t$ (Sections 9.4 and 9.5). Section 12.2 selects the length of the calibration window out of sample: lengths $W \in \{5, 7, 10, 14, 21, 30\}$ (`WINDOW_GRID`), forecast origins $s \in [t-30, t-1]$ (each may look back up to 30 days), Jeffreys pseudo-count 0.5 and a 500-replicate wallet bootstrap for the standard error.
#
# **States and Health Factor cut-offs.**
#
# | State | Definition |
# |---|---|
# | S2 | $HF > 2.0$ |
# | S3 | $1.5 < HF \le 2.0$ |
# | S4 | $1.25 < HF \le 1.5$ |
# | S5 | $1.10 \le HF \le 1.25$ |
# | S6 | $1.0 < HF < 1.10$ |
# | **S7** | **liquidation or eligibility for liquidation**: $HF \le 1$ in the daily snapshot, or a `liquidationCall` on the wallet in the interval that ends on that day |
# | **S1** | **repayment observed on-chain**: a `repay` event after which the total debt is at most `DUST_DEBT_USD` (USD 1) in the next snapshot |
#
# $HF = \sum_i (\text{collateral USD}_i \times LT_i) / \text{total debt USD}$, with the liquidation thresholds of the day (`src.utils.protocol_params`, the single source of LT, LB and eMode; no fixed constants are used, and Binance prices are not used here).
#
# **Conventions (fixed methodological decisions of the project; none is re-litigated here).**
#
# 1. **Causal timing of events.** Snapshots are taken at 00:00 UTC, so an event dated $d$ happens between snapshot $d$ and snapshot $d+1$ and is attached to the transition $d \to d+1$ (`LIQUIDATION_DAY_OFFSET = 0`). The wallet is `S7` on $d+1$, where its HF is already restored. The calibration therefore uses information up to the snapshot of $t$ only: the liquidations dated $t$ itself (in stress, the crash of 2024-08-05) fall in the out-of-time period. Repayments are read the same way: `S1` is defined by the debt of the next snapshot.
# 2. **`S1` and `S7` are absorbing by definition, not censoring.** The trajectory ends at the first hit, nothing is forward-filled, the `S1` and `S7` rows of $\mathbf{P}$ are the identity and their rows of $\mathbf{N}$ are 0. After an `S7` the wallet is not followed again inside the window; a repayment closes a *spell* and a new borrowing opens a new one (a late entrant). Making `S7` absorbing is a **convention to study the first arrival** at the event: a partial liquidation may leave the position open, and the chain stops following it by design.
# 3. **Censoring** applies only to wallets whose outcome is not observed: still transient on $t$ (`censored_window_end`) or out of the profile filter with debt $> 0$ for good (`censored_filter_exit`). The trajectory is cut at the last observation, without `S1`. Transitions across days on which the wallet is not observed are never counted.
# 4. **Minimum debt.** A user-day enters the panel only with `total_debt_usd >= MIN_DEBT_USD` (USD 100); a USD 1,000 minimum is reported as a sensitivity (Section 14).
# 5. **Profiles.** A: at least 85% of the collateral in ETH and ETH liquid staking tokens. B: at least 85% in UNI + LINK. Debt 100% in USD stablecoins; the yield-bearing wrappers sDAI and sUSDe count as stable collateral. A wallet's profile is the set of daily labels it shows inside $[t-30, t]$; hybrid wallets (A on some days, B on others) are dropped.
# 6. **Auxiliary credibility classes.** The two profiles A and B are the segments of the thesis; three further classes of the same kind (`WBTC`, `AAVE` and `GOV`, the latter the tokens MKR, LDO, CRV, SNX, ENS, BAL, 1INCH, FXS, KNC, STG and RPL) exist only to estimate the structure shared across collateral classes in the Bühlmann-Straub credibility part (pre-registered on 2026-10-31 in the project's decision log). They follow the rules of A and B (at least 85% of the collateral in the class, stablecoin debt only, USD 100 minimum debt, the rest of the collateral only in stablecoins, ETH core or WBTC) and are built **apart** from the A and B panel: a wallet that is A or B on a day of the calibration window $[t-30, t]$, or that falls in more than one auxiliary class there, is left out (days after $t$ are never used to classify a wallet). Nothing of A and B changes: their panel, chains, matrices and exports are the same objects as before (Sections 6.1 and 9.2). Section 6.1 checks that removing every user-day after $t$ before labelling changes neither the A and B filter nor the exclusions.
# 7. **The event.** `S7` is a composite event, *liquidation or eligibility for liquidation*: $HF \le 1$ in the snapshot that ends the interval, or a `liquidationCall` in the interval. The 30-day PD is the probability of the first arrival at `S7`; it is not the probability that the protocol ends with bad debt. Section 9.3 splits the arrivals into only $HF \le 1$, only `liquidationCall` and both, and reconciles the different counts of `S7` that a reader meets.
# 8. **Credibility estimators.** Two estimators of the credibility matrices are reported side by side at the same level: the Bühlmann-Straub estimator with a common $k$ taken from the out-of-sample grid (the result of Section 17.3 is $k = 3000$) and the one with wallets as periods and a $k$ per row. Neither is selected here: the choice is deferred to evaluations at valuation dates before $t$, and $(t, t+30]$ stays as the final test (Sections 16-17).
#
# **Outputs (Section 18, written to `data/02_interim/`, or to `data/sample/02_interim/` in a sample run). Sixteen files:**
#
# - `markov_segment_params_not_for_prod.csv`: per scenario, profile and origin state, the counts $n_{S1..S7}$, the full row of $\mathbf{P}^{30}$, the 30-day PD with its wallet-bootstrap interval and the row depth. Consumed by notebook 04 (PD side of the ECL).
# - `markov_wallet_cohorts_not_for_prod.csv`: one row per wallet and cohort. The `valuation` cohort (wallets observed on $t$: state and EAD) feeds notebook 04; the `day1` cohort feeds its in-sample backtest; `s7_trigger`, `hf_at_s7_entry`, `lt_w` and `lb_w` are for the LGD module (the last five columns, `lb_eth_core`, `lb_wbtc`, `lb_uni`, `lb_link` and `lb_stable`, give the collateral-weighted liquidation bonus of each collateral group of the wallet-day, empty where the wallet holds none of it), and the `oot_*` columns for the later out-of-time backtest. Four columns at the end (`followed_final_state`, `followed_event_date`, `followed_s7_trigger`, `filter_exit_cause`, Section 9.6) give the outcome of the day-1 wallets that left the profile filter, followed up to $t$ with the snapshots of all borrowers.
# - `markov_credibility_not_for_prod.csv`: per scenario, collateral class (the profiles A and B and the auxiliary classes) and origin state S2-S6, the exposure $n$, the Bühlmann-Straub variance components, $k$ and its source, the credibility factor $Z$, the empirical, collective and credibility rows of the daily matrix, and the 30-day PD of the empirical and of the credibility matrix (with the wallet-bootstrap interval of the latter, which re-estimates $k$). Input of the final ECL tables of notebook 04.
# - `markov_credibility_wallets_not_for_prod.csv`: the same schema for the second estimator, Bühlmann-Straub with wallets as periods (`k_source = bs_wallets`).
# - `markov_liquidation_observations_not_for_prod.csv` and `markov_liquidation_daily_risk_not_for_prod.csv` (Section 9.4): the `liquidationCall` events dated in $[t-60, t-1]$ valued with the oracle price of the event date, one row per wallet, day and collateral group with the snapshots of $d$ and $d+1$, and the wallets at risk and liquidated by calendar day and group. Inputs of the severity modules of notebooks 03 and 04.
# - `markov_partial_liquidations_not_for_prod.csv` (Section 9.5): one row per scenario, wallet and day with a liquidation call before $t$: the share of the debt covered, the number of calls, the position on $d+1$ (closed, or open by $C/D$ against 1 and $1 + LB$), the later liquidation dates of the wallet inside the window and where the uncovered debt appears. Descriptive: it delimits the scope of the one-liquidation assumption of the LGD.
# - `markov_event_scores_not_for_prod.csv` (Section 17.6): for the arrivals at `S7` and `S1`, the expected and observed events, the mean binary log score and Brier score of the three estimators (empirical, $k = 3000$, wallets as periods) on the one-day evaluation of 17.2, by segment and aggregated, and their paired differences with wallet-bootstrap standard errors. Descriptive.
# - `markov_calibration_30d_not_for_prod.csv` (Section 17.7): expected and observed first arrivals at `S7` and `S1` by day 1-30 for each estimator calibrated on $[t-60, t-30]$, under the chain's and the followed outcome definitions and under both cohort rules (`pre_registered`, `first_arrival_only`), with the Poisson-binomial interval at day 30. Descriptive; it reads nothing after $t$.
# - `markov_date_block_ci_not_for_prod.csv` (Section 17.8): percentile intervals of the production PD30 from a circular date-block bootstrap ($L \in \{1, 3, 5\}$, $B = 500$), next to the existing wallet-bootstrap interval of each estimator, with the ratio of the two widths. A sensitivity of the intervals; it reads nothing after $t$.
# - `markov_window_start_sensitivity_not_for_prod.csv` (Section 17.9): by scenario, collateral class, origin state and estimator, the transitions that leave $\mathbf{N}$ if the wallets with a `liquidationCall` dated $t-31$ are treated as `S7` on the first day of the window, the PD30 under production and under that treatment, and the flag of the reading rule against the production wallet interval. A sensitivity; production is unchanged and it reads nothing after $t$.
# - `markov_pd30_replicates_not_for_prod.csv` (Sections 16, 17.4 and 17.8): the PD30 replicates of the wallet bootstrap (credibility estimators) and of the date-block bootstrap ($L \in \{1, 3, 5\}$) for profiles A and B, origin states S2-S6, in long format, with the check that their percentiles reproduce the bounds already exported. Input of an interval of the ECL computed replicate by replicate; it reads nothing after $t$.
# - `markov_shifted_window_pd_not_for_prod.csv` (Section 17.10): the PD30 of the three estimators for calibration windows $[s-30, s]$ with $s$ from $t-3$ to $t$ ($s = t$ is production), with the transitions into `S7` of each window and those of its last interval. A sensitivity of the window; production is unchanged and it reads nothing after $t$.
# - `markov_benchmark_30d_not_for_prod.csv` (Section 17.11): the frequency of the first arrival at `S7` in 30 days counted on the cohort of $t-60$ (by segment and origin state) against the PD30 of the three estimators at the pseudo-valuation $t-30$: expected and observed arrivals over $(t-30, t]$ and the Brier and log scores per wallet with standard errors, with the paired differences. Descriptive; it reads nothing after $t$.
# - `markov_pilot_counts_not_for_prod.csv` and `markov_s7_trigger_split_not_for_prod.csv` (Section 20): by scenario and profile, the funnel from the borrowers of the snapshot of $t$ to the A and B panel, the wallets and EAD on $t$, the arrivals at `S7` in $[t-30, t]$ split by trigger, and the liquidations dated in $[t-60, t-1]$ with the debt left uncovered on the next snapshot. Descriptive; they read nothing after $t$.
#
# **Layout.** Part A, inputs (Sections 1-2; 2.6 is the timeline of the valuation: blocks, last calibration interval, first validation interval and the events that each one absorbs). Part B, panel (3-6; 6.1 builds the auxiliary-class panel and checks that no day after $t$ enters the labels). Part C, states and trajectories (7-9; 9.1 classifies the `S7` outcomes without an entry transition, 9.2 runs the auxiliary-class chains and reports the class sizes, 9.3 splits the arrivals at `S7` into only $HF \le 1$, only `liquidationCall` and both and reconciles the counts, 9.4 describes the liquidation calls before $t$: collateral seized, debt covered and the snapshots around each event, 9.5 describes the partial liquidations: share of the debt covered, position left open on $d+1$, repeated liquidations and where the uncovered debt appears, and 9.6 follows the day-1 cohort outside the profile filter). Part D, estimation of $\mathbf{N}$, $\mathbf{P}$, $\mathbf{P}^{30}$ and the PD (10-11; the end of 11.2 exposes the per-class transitions and per-wallet counts for the credibility part, and 11.3 audits the data sufficiency of every origin state: events, rule of three, interval width, concentration and the sample size a $\pm 50\%$ interval would need). Part E, robustness and calibration window (12-14): sub-window comparison and out-of-sample selection of the window length (12), Health Factor cut points (13), minimum debt (14). Part F, credibility across collateral classes, Bühlmann-Straub (15-17): the daily worsening series and the variance components of every origin state (15), the credibility matrices, the PD, the rule when the variance of the hypothetical means is not positive and the bootstrap that re-estimates $k$ (16), and the out-of-sample validation of the credibility estimators and the evidence on $k$ (17; 17.5 shows the daily and 30-day credibility matrices of the two estimators that are reported, $k = 3000$ and wallets as periods; 17.6 scores the arrivals at `S7` and `S1` at one day, 17.7 compares expected and observed arrivals at 30 days from the origin $t-30$, and 17.8 is the date-block bootstrap of the production PD30 intervals; 17.9 is the sensitivity to the liquidation calls dated $t-31$; all four are descriptive). Part G, export, summary and pilot counts (18-20; 17.11 compares the PD30 with a simple empirical benchmark, and 20 counts the positions and events of each profile at $t$).
#
# **Development.** The raw folder is configurable through `RAW_DATA_DIR` (default `../data/01_raw`; set the environment variable `MARKOV_RAW_DATA_DIR=../data/sample` to develop on the small sample). A run on the sample writes its exports under `data/sample/02_interim/` so that it can never be mistaken for a full run.

# %% [markdown]
# # Part A. Inputs
#
# ## 1. Imports and parameters
#
# A single cell holds the imports and **every tunable parameter** of the notebook, grouped by the part that uses them, so that a sensitivity run edits one place. The values that are derived from them (day indices, window dates, state indices) are computed in the same cell.
#
# - **Window.** `HISTORY_DAYS` days before $t$ and `OOT_DAYS` days after $t$ are loaded; `CALIBRATION_DAYS` is the length of the production calibration window $[t-30, t]$. Days are indexed by `day` (`t-60 = 0`, `t-30 = CAL_START_IDX = 30`, `t = T_IDX = 60`, `t+30 = LAST_IDX = 90`) and wallets by `wid`; both are combined in the key `key = wid * DAY_STRIDE + day`, which turns "the same wallet on the next day" into `key + 1` and keeps the transition logic of Section 8 vectorised. The index of day 0 is the first loaded day (`DAY0_DATE`, $t-60$); the first day of the calibration window and of the "day-1" cohort is `CAL_START_DATE` ($t-30$). The notebook requires `HISTORY_DAYS >= CALIBRATION_DAYS`.
# - **Production versus history.** Everything the exports depend on runs on the panel restricted to $[t-\text{CALIBRATION\_DAYS},\, t+\text{OOT\_DAYS}]$ (`CAL_START_IDX` onwards, Section 5), with the chain functions called with `first_day = CAL_START_IDX`, so their rules (spells, late entrants, exclusion after `S7`, censoring) are those of a notebook that only loads 61 days. Wallet codes are assigned first to the wallets of that window, in order of appearance, so that adding history does not change the codes nor the wallet order of the seeded bootstrap. The earlier days enter only the window-selection experiment of Section 12.2.
# - **Credibility (Sections 15-17).** `N_BOOTSTRAP_CREDIBILITY` (replicates of the credibility bootstrap, which re-estimates $k$ in each one) and its own seed `CREDIBILITY_SEED`, one random stream per scenario and class; `K_GRID` (the pre-registered grid of a common $k$ of the out-of-sample comparison, Section 17.2) and `K_BLOCK_DAYS` (block lengths of the diagnostic of $k$, Section 17.1). The out-of-sample comparison reuses `SELECTION_ORIGINS`, `JEFFREYS_PSEUDOCOUNT`, `N_BOOTSTRAP_SELECTION` and `SELECTION_SEED` of Section 12.2.
# - **Window selection (Section 12).** `WINDOW_GRID` (candidate lengths $W$), `SELECTION_ORIGINS` (origins $t-30, \dots, t-1$), `JEFFREYS_PSEUDOCOUNT`, `N_BOOTSTRAP_SELECTION` and `SELECTION_SEED` for the out-of-sample selection; `HALF_WINDOW_DAYS`, `N_BOOTSTRAP_SUBWINDOW`, `ROLLING_WINDOW_DAYS` and `ROLLING_STEP_DAYS` for the sub-window comparison. The assertion on the parameter cell checks that the loaded history covers the longest candidate window.
# - **Why the date filter.** The raw folders may hold more than $[t-60, t+30]$. Without a filter the earlier days would get negative `day` indices and collide with other wallets in the key. Every loader of Section 2 therefore keeps only the dates in $[t-\text{HISTORY\_DAYS},\, t+\text{OOT\_DAYS}]$ and asserts it.

# %%
import json
import os
import sys
import time
import warnings
from functools import reduce
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy.special import gammaincc, kolmogorov

sys.path.append(os.path.abspath(".."))
from src.utils.credibility import (
    buhlmann_straub,
    collective_rows,
    credibility_factor,
    credibility_matrix,
)
from src.utils.protocol_params import (
    get_param,
    load_emode_categories,
    load_reserve_params,
)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (10, 5),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.frameon": True,
        "axes.spines.top": False,
    }
)

pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 80)

# --- Paths and development mode (Section 2 and Section 18) ----------------------------------------
REPO_ROOT = Path("..").resolve()  # the notebooks run from notebooks/


def repo_relative(path: Path) -> str:
    """Path relative to the repository root, for messages (the outputs carry no machine-specific prefix)."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else Path(path).as_posix()


RAW_DATA_DIR = Path(os.environ.get("MARKOV_RAW_DATA_DIR", "../data/01_raw"))
SAMPLE_DATA_DIR = Path("../data/sample")
IS_SAMPLE_RUN = RAW_DATA_DIR.resolve() == SAMPLE_DATA_DIR.resolve()
INTERIM_DATA_DIR = SAMPLE_DATA_DIR / "02_interim" if IS_SAMPLE_RUN else Path("../data/02_interim")
SEGMENT_EXPORT_PATH = INTERIM_DATA_DIR / "markov_segment_params_not_for_prod.csv"
COHORT_EXPORT_PATH = INTERIM_DATA_DIR / "markov_wallet_cohorts_not_for_prod.csv"
CREDIBILITY_EXPORT_PATH = INTERIM_DATA_DIR / "markov_credibility_not_for_prod.csv"
LIQUIDATION_OBS_EXPORT_PATH = INTERIM_DATA_DIR / "markov_liquidation_observations_not_for_prod.csv"
LIQUIDATION_RISK_EXPORT_PATH = INTERIM_DATA_DIR / "markov_liquidation_daily_risk_not_for_prod.csv"

# --- Scenarios and window (Section 2) -------------------------------------------------------------
SCENARIO_KEYS = [
    ("baseline", "baseline_mar2024"),
    ("stress", "stress_aug2024"),
]
SCENARIO_LABEL = dict(SCENARIO_KEYS)
VALUATION_DATE = {
    "baseline": pd.Timestamp("2024-03-15"),
    "stress": pd.Timestamp("2024-08-05"),
}

HISTORY_DAYS = 60  # days before t kept from the raw folders (the folders may hold more: it is ignored)
CALIBRATION_DAYS = 30  # production calibration window [t - 30, t] (stays 30 unless the window decision is revised, Section 12)
OOT_DAYS = 30  # out-of-time window (t, t + 30]
assert HISTORY_DAYS >= CALIBRATION_DAYS, "The history must cover at least the calibration window."
T_IDX = HISTORY_DAYS  # day index of the valuation date t (day 0 = t - HISTORY_DAYS = first loaded day)
CAL_START_IDX = HISTORY_DAYS - CALIBRATION_DAYS  # day index of t - CALIBRATION_DAYS: first day of the calibration window ("day-1" cohort)
LAST_IDX = T_IDX + OOT_DAYS  # day index of t + 30
N_DAYS = LAST_IDX + 1
DAY_STRIDE = 128  # key = wid * DAY_STRIDE + day; DAY_STRIDE > N_DAYS so keys never cross wallets
SPELL_STRIDE = 16  # at most 16 spells per wallet (repay, borrow again, ...); sid = wid * SPELL_STRIDE + spell
assert DAY_STRIDE > N_DAYS, "Keys would cross wallets."

DAY0_DATE = {key: date - pd.Timedelta(HISTORY_DAYS, unit="D") for key, date in VALUATION_DATE.items()}  # day 0 (first loaded day)
CAL_START_DATE = {key: date - pd.Timedelta(CALIBRATION_DAYS, unit="D") for key, date in VALUATION_DATE.items()}  # day CAL_START_IDX
OOT_END_DATE = {key: date + pd.Timedelta(OOT_DAYS, unit="D") for key, date in VALUATION_DATE.items()}  # day LAST_IDX

PARAM_SYMBOLS = ["WETH", "wstETH", "rETH", "cbETH", "WBTC", "UNI", "LINK", "USDC", "USDT", "DAI"]  # shown in Section 2.4

# --- Valuation and profile classification (Sections 3-4) ------------------------------------------
ETH_CORE = {"WETH", "wstETH", "rETH", "cbETH", "weETH", "osETH", "ETHx"}  # WETH and ETH liquid staking tokens
WBTC_SET = {"WBTC"}
PROFILE_B_CORE = {"UNI", "LINK"}
AAVE_SET = {"AAVE"}  # auxiliary credibility class AAVE (Section 4)
GOV_SET = {"MKR", "LDO", "CRV", "SNX", "ENS", "BAL", "1INCH", "FXS", "KNC", "STG", "RPL"}  # auxiliary credibility class GOV
STABLE_SYMBOLS = {"USDC", "USDT", "DAI", "FRAX", "LUSD", "GHO", "PYUSD", "crvUSD", "USDe"}  # USD stablecoins (debt rule)
STABLE_WRAPPERS = {"sDAI", "sUSDe"}  # yield-bearing wrappers of USD stablecoins: stable collateral, valued at the oracle price
STABLE_COLLATERAL = STABLE_SYMBOLS | STABLE_WRAPPERS
SYMBOL_GROUP = {
    **{symbol: "eth_core" for symbol in ETH_CORE},
    "WBTC": "wbtc",
    "UNI": "uni",
    "LINK": "link",
    **{symbol: "stable" for symbol in STABLE_COLLATERAL},
    **{symbol: "aave" for symbol in AAVE_SET},
    **{symbol: "gov" for symbol in GOV_SET},
}
GROUPS = ["eth_core", "wbtc", "uni", "link", "stable", "aave", "gov", "other"]  # "other": every reserve outside the named groups
DUST_USD = 1e-4  # numerical floor of the valuation (Section 3), unrelated to DUST_DEBT_USD
AUDIT_SAMPLE_ROWS = 5000
AUDIT_SEED = 20240315
DOMINANCE_THRESHOLD = 0.85  # share of the collateral that defines profile A / B and the auxiliary credibility classes
STABLE_DEBT_TOLERANCE = 1e-8  # relative tolerance of the "debt is 100% stablecoin" rule

# --- Panel (Sections 5-6) ---------------------------------------------------------------------------
MIN_DEBT_USD = 100.0  # minimum total debt of a user-day to enter the profile panel

# --- States and trajectories (Sections 7-9) ----------------------------------------------------------
DUST_DEBT_USD = 1.0  # S1: total debt after a repay event is <= this amount (USD)
# An event dated d belongs to the transition (d - offset) -> (d - offset + 1); see Section 7.
LIQUIDATION_DAY_OFFSET = 0  # 0: events dated d -> transition d -> d+1 (causal); 1: same-day variant
REPAY_DAY_OFFSET = 0  # keep at 0: S1 is read from the next snapshot
LIQUIDATION_HF_THRESHOLD = 1.0

HF_STATE_BINS = [-np.inf, 1.0, 1.10, 1.25, 1.50, 2.0, np.inf]
HF_STATE_LABELS = ["S7", "S6", "S5", "S4", "S3", "S2"]
STATE_ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
TRANSIENT_STATES = ["S2", "S3", "S4", "S5", "S6"]
ABSORBING_STATES = ["S1", "S7"]
EXIT_REASONS = ["S1_repay", "S7_hf", "S7_liquidation_call", "censored_filter_exit", "censored_window_end"]
ABSORBING_PRIORITY = {"S7_hf": 0, "S7_liquidation_call": 1, "S1_repay": 2}

STATE_INDEX = {state: idx for idx, state in enumerate(STATE_ORDER)}
N_STATES = len(STATE_ORDER)
ABSORBING_IDX = [STATE_INDEX[state] for state in ABSORBING_STATES]
S7_STATE_IDX = STATE_INDEX["S7"]

SCENARIO_PRINT_ORDER = [key for key, _ in SCENARIO_KEYS]
PROFILE_KEYS = ["A", "B"]
PROFILE_PRINT_ORDER = PROFILE_KEYS
AUX_CLASSES = ["WBTC", "AAVE", "GOV"]  # auxiliary credibility classes (Sections 4, 6.1 and 9.2)
CREDIBILITY_CLASSES = PROFILE_KEYS + AUX_CLASSES  # the five pre-registered classes, in this order
MIN_CLASS_WALLETS_ON_T = 50  # pre-registered minimum: wallets observed on t, per class and scenario (asserted on full runs only)
AAVE_GOV_MERGE_MODE = "auto"  # pre-registered rule "AAVE below the minimum -> merged into GOV": "auto" applies it on full runs; "always" / "never" override
assert AAVE_GOV_MERGE_MODE in ("auto", "always", "never")
PROFILE_TITLES = {
    "A": "Profile A (ETH dominance)",
    "B": "Profile B (UNI+LINK dominance)",
}

# --- Estimation (Sections 10-11) ----------------------------------------------------------------------
MIN_ROW_DEPTH = 30  # origin states with fewer transitions are flagged as thin
N_BOOTSTRAP = 500
BOOTSTRAP_SEED = 20240315
CI_PERCENTILES = (2.5, 97.5)
HORIZON_DAYS = 30

# --- Data sufficiency by origin state (Section 11.3) ----------------------------------------------------
RULE_OF_THREE = 3.0  # 95% upper bound of a probability with no event in n trials: 3 / n
SUFFICIENCY_TOP_WALLETS = 5  # concentration of the worsening / S7 transitions in the top wallets
SUFFICIENCY_REL_HALFWIDTH = 0.5  # target relative half-width of the 95% interval of p(i -> S7)
Z_95 = 1.96

# --- Calibration window: sub-windows and out-of-sample selection (Section 12) -----------------------------
HALF_WINDOW_DAYS = 15  # Section 12.1: days 1-15 versus days 16-30 of [t - 30, t]
FIRST_HALF, SECOND_HALF = "days_01_15", "days_16_30"
N_BOOTSTRAP_SUBWINDOW = 200  # wallet-bootstrap replicates of the sub-window intervals (Section 12.1)
ROLLING_WINDOW_DAYS = 10  # Section 12.1: rolling windows of 10 origin days ...
ROLLING_STEP_DAYS = 5  # ... ending every 5 days
HOMOGENEITY_ALPHA = 0.05
WINDOW_GRID = [5, 7, 10, 14, 21, 30]  # Section 12.2: candidate lengths W of the calibration window (days of transitions)
SELECTION_ORIGINS = list(range(CAL_START_IDX, T_IDX))  # forecast origins s = t-30, ..., t-1 (only information up to t)
JEFFREYS_PSEUDOCOUNT = 0.5  # added to every cell of each transient row of the estimation counts (same for every W)
N_BOOTSTRAP_SELECTION = 500  # wallet-bootstrap replicates of the score (same resampled wallets for every W)
SELECTION_SEED = 20240315
assert min(SELECTION_ORIGINS) - max(WINDOW_GRID) >= 0, "The loaded history is too short for the longest candidate window."

# --- Robustness (Sections 13-14) ----------------------------------------------------------------------
SENSITIVITY_SHIFT = 0.05  # shift of the intermediate HF cut points (Section 13)
INTERMEDIATE_BOUNDARIES = (1.10, 1.25, 1.50)
MIN_DEBT_SENSITIVITY_USD = 1000.0

# --- Credibility across collateral classes (Sections 15-17) ---------------------------------------------
N_BOOTSTRAP_CREDIBILITY = 500  # wallet-bootstrap replicates of the credibility matrices and PD (Section 16); k is re-estimated in each one
CREDIBILITY_SEED = 20241031  # own seed of the credibility bootstrap: one random stream per (scenario, class)
K_GRID = [0.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]  # Section 17.2: pre-registered grid of a common k for every row (0 = empirical row with the Jeffreys pseudo-count)
K_BLOCK_DAYS = (3, 5)  # Section 17.1 (diagnostic): the days of the calibration window grouped in consecutive blocks of this many days

# --- Export (Section 18) --------------------------------------------------------------------------------
STOCHASTIC_TOLERANCE = 1e-9
ROUND_TRIP_TOLERANCE = 1e-12
DATE_FORMAT = "%Y-%m-%d"

# %% [markdown]
# ## 2. Raw inputs: loading and validation
#
# `RAW_DATA_DIR` points to the raw folder; each scenario sub-folder is read through the layout written by the extraction agents:
#
# - `thegraph_daily/positions_<date>.csv.gz`: accrued balances per (user, reserve) at the first block at or after 00:00 UTC (`a_token_balance`, `variable_debt`, `stable_debt` in token units).
# - `thegraph_events/{liquidation_calls,repays}.csv`: the on-chain events of the window.
# - `protocol/{reserve_params_daily,emode_categories_daily,daily_blocks}.csv`: LT, LB, LTV, eMode and snapshot blocks.
# - `prices/aave_oracle_daily.csv`: USD price used by the protocol, one row per (date, reserve).
#
# **Date filter.** Each input is restricted to $[t-\text{HISTORY\_DAYS},\, t+\text{OOT\_DAYS}]$ when it is loaded: the position files by the date in their name (before they are read), the other tables by their `date` column. After loading, `assert_in_window` checks that every loaded date lies in the window. On a raw folder that holds exactly the 91 window days the filter changes nothing.

# %% [markdown]
# ### 2.1 Daily positions: loading, inspection and validation
#
# The extractor writes the long format (one row per user, reserve and day), so no nested history has to be unnested. The next three cells:
#
# 1. **Load** the position files of the window, using the file date to skip the days outside it.
# 2. **Inspect** what the extraction wrote: file groups and sizes, columns, metadata and one day of positions. The last check recomputes the token balances from the scaled balances and the Aave indices (`balance = scaled * index / 1e27 / 10**decimals`) on day $t$, to confirm that the float columns used below are the accrued balances and not the stale `current*` fields of the subgraph (the files store them rounded to 6 decimals).
# 3. **Validate** the panel: the 91 UTC days $[t-60, t+30]$ are present and consecutive, every day uses the snapshot block of `protocol/daily_blocks.csv`, and there is no duplicated (day, user, reserve) row.
#
# A wallet is **observed** on a day when it appears in that day's snapshot. The universe is not fixed: wallets enter when they borrow and leave when they repay or are liquidated.

# %%
POSITION_DTYPES = {
    "date": str,
    "block": "int64",
    "user_id": str,
    "emode_category_id": "int64",
    "reserve_symbol": str,
    "underlying_asset": str,
    "usage_as_collateral_enabled": bool,
    "a_token_balance": "float64",
    "variable_debt": "float64",
    "stable_debt": "float64",
}


def assert_in_window(dates: pd.Series, scenario_key: str, name: str) -> None:
    """Every loaded date must lie in [t - HISTORY_DAYS, t + OOT_DAYS]; otherwise day indices and keys are invalid."""
    first, last = DAY0_DATE[scenario_key], OOT_END_DATE[scenario_key]
    assert dates.empty or (dates.min() >= first and dates.max() <= last), (
        f"{scenario_key}: {name} has dates outside the window [{first.date()}, {last.date()}]."
    )


def restrict_to_window(table: pd.DataFrame, scenario_key: str, name: str) -> pd.DataFrame:
    """Keep the rows dated inside [t - HISTORY_DAYS, t + OOT_DAYS] (the raw folders may cover more days)."""
    in_window = table["date"].between(DAY0_DATE[scenario_key], OOT_END_DATE[scenario_key])
    if not in_window.all():
        print(f"[{scenario_key}] {name}: {int((~in_window).sum()):,} of {len(in_window):,} rows lie outside the window and are ignored")
    kept = table.loc[in_window].reset_index(drop=True)
    assert_in_window(kept["date"], scenario_key, name)
    return kept


def position_files(scenario_dir: Path, scenario_key: str) -> list[Path]:
    """Daily positions files whose file date lies in the window [t - HISTORY_DAYS, t + OOT_DAYS]."""
    files = sorted((scenario_dir / "thegraph_daily").glob("positions_*.csv.gz"))
    dated = [(pd.Timestamp(path.name.removeprefix("positions_").removesuffix(".csv.gz")), path) for path in files]
    return [path for date, path in dated if DAY0_DATE[scenario_key] <= date <= OOT_END_DATE[scenario_key]]


def load_positions(scenario_dir: Path, scenario_key: str) -> pd.DataFrame:
    """Read and stack the daily positions files of a scenario inside the window (one row per user, reserve and day)."""
    files = position_files(scenario_dir, scenario_key)
    if not files:
        raise FileNotFoundError(f"No positions_*.csv.gz files in the window under {scenario_dir.resolve()}")
    frames = [
        pd.read_csv(path, usecols=list(POSITION_DTYPES), dtype=POSITION_DTYPES, keep_default_na=False)
        for path in files
    ]
    positions = pd.concat(frames, ignore_index=True)
    positions["date"] = pd.to_datetime(positions["date"])
    assert_in_window(positions["date"], scenario_key, "positions")
    return positions


print(f"RAW_DATA_DIR = {repo_relative(RAW_DATA_DIR)}  (sample run: {IS_SAMPLE_RUN})")
print(f"INTERIM_DATA_DIR = {repo_relative(INTERIM_DATA_DIR)}")

positions_by_scenario: dict[str, pd.DataFrame] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    scenario_dir = RAW_DATA_DIR / scenario_label
    n_files_on_disk = len(list((scenario_dir / "thegraph_daily").glob("positions_*.csv.gz")))
    positions_by_scenario[scenario_key] = load_positions(scenario_dir, scenario_key)
    positions = positions_by_scenario[scenario_key]
    print(
        f"[{scenario_key}] {scenario_label}: {len(positions):,} position rows, "
        f"{positions['date'].nunique()} days, {positions['user_id'].nunique():,} distinct borrowers "
        f"(window {DAY0_DATE[scenario_key].date()} -> {OOT_END_DATE[scenario_key].date()}; "
        f"{len(position_files(scenario_dir, scenario_key))} of {n_files_on_disk} position files read)"
    )

# %%
FILE_GROUPS = {
    "thegraph_daily": "positions_*.csv.gz",
    "thegraph_events": "*.csv",
    "protocol": "*.csv",
    "prices": "*.csv",
}

file_records = []
columns_by_file: dict[str, list[str]] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    scenario_dir = RAW_DATA_DIR / scenario_label
    for sub_folder, pattern in FILE_GROUPS.items():
        paths = sorted((scenario_dir / sub_folder).glob(pattern))
        groups = {f"{sub_folder}/positions_<date>.csv.gz": paths} if sub_folder == "thegraph_daily" else {
            f"{sub_folder}/{path.name}": [path] for path in paths
        }
        for name, group in groups.items():
            file_records.append(
                {
                    "scenario": scenario_label,
                    "file": name,
                    "n_files": len(group),
                    "n_in_window": len(position_files(scenario_dir, scenario_key)) if sub_folder == "thegraph_daily" else np.nan,
                    "size_mb": round(sum(path.stat().st_size for path in group) / 1e6, 2),
                }
            )
            if scenario_key == "baseline" and group:
                columns_by_file[name] = list(pd.read_csv(group[0], nrows=0).columns)

display(pd.DataFrame(file_records).set_index(["scenario", "file"]))

print("Columns (baseline files):")
for name, columns in columns_by_file.items():
    print(f"  {name}: {columns}")

for scenario_key, scenario_label in SCENARIO_KEYS:
    meta_path = RAW_DATA_DIR / scenario_label / "thegraph_daily" / "metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        shown = {k: metadata[k] for k in ("sample", "scenario", "first_date", "last_date", "n_days") if k in metadata}
        print(f"\n[{scenario_key}] thegraph_daily/metadata.json: {shown}")

example_day = VALUATION_DATE["baseline"]
example = positions_by_scenario["baseline"].loc[positions_by_scenario["baseline"]["date"] == example_day]
print(f"\nBaseline positions on {example_day.date()} (first rows):")
display(example.head())

# Balance recomputation on day t, both scenarios.
for scenario_key, scenario_label in SCENARIO_KEYS:
    path = RAW_DATA_DIR / scenario_label / "thegraph_daily" / f"positions_{VALUATION_DATE[scenario_key].date()}.csv.gz"
    raw_day = pd.read_csv(path, dtype=str, keep_default_na=False)
    scale = 10.0 ** raw_day["decimals"].astype(float)
    liquidity_index = raw_day["liquidity_index"].astype(float)
    borrow_index = raw_day["variable_borrow_index"].astype(float)
    a_check = raw_day["scaled_a_token_balance"].astype(float) * liquidity_index / 1e27 / scale
    v_check = raw_day["scaled_variable_debt"].astype(float) * borrow_index / 1e27 / scale
    a_file = raw_day["a_token_balance"].astype(float)
    v_file = raw_day["variable_debt"].astype(float)
    # The file stores balances rounded to 6 decimals, so the tolerance is half a unit of that rounding
    # plus a relative term for the float arithmetic of the recomputation.
    err_a = ((a_check - a_file).abs() - 1e-9 * a_file.abs()).clip(lower=0).max()
    err_v = ((v_check - v_file).abs() - 1e-9 * v_file.abs()).clip(lower=0).max()
    print(f"[{scenario_key}] recomputed balances: max excess error beyond the 6-decimal rounding: aToken={err_a:.2e}, variable debt={err_v:.2e} tokens")
    assert err_a < 5.1e-7 and err_v < 5.1e-7, "File balances differ from scaled balance x index."

# %%
daily_blocks_by_scenario: dict[str, pd.DataFrame] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    positions = positions_by_scenario[scenario_key]
    expected_days = pd.date_range(DAY0_DATE[scenario_key], OOT_END_DATE[scenario_key], freq="D")
    observed_days = pd.DatetimeIndex(sorted(positions["date"].unique()))
    assert observed_days.equals(expected_days), f"{scenario_label}: positions days are not the 91 consecutive window days."

    blocks = pd.read_csv(RAW_DATA_DIR / scenario_label / "protocol" / "daily_blocks.csv", parse_dates=["date"])
    blocks = restrict_to_window(blocks, scenario_key, "daily_blocks")
    daily_blocks_by_scenario[scenario_key] = blocks
    block_by_day = positions.groupby("date")["block"].agg(["min", "max"])
    assert (block_by_day["min"] == block_by_day["max"]).all(), f"{scenario_label}: more than one block on a day."
    assert block_by_day["min"].equals(blocks.set_index("date")["block"].reindex(block_by_day.index)), (
        f"{scenario_label}: positions blocks differ from daily_blocks.csv."
    )
    assert not positions.duplicated(["date", "user_id", "reserve_symbol"]).any(), f"{scenario_label}: duplicated rows."
    print(
        f"[{scenario_key}] OK: {len(observed_days)} days {observed_days[0].date()} -> {observed_days[-1].date()}, "
        f"t block = {int(blocks.set_index('date').loc[VALUATION_DATE[scenario_key], 'block']):,}"
    )

# %% [markdown]
# ### 2.2 Daily universe
#
# Number of borrowers per day (all snapshot users, before any profile filter) and the number of reserves with debt per borrower on $t$. The universe changes from day to day, which is what the old extract could not show: the previous panel was built from a single set of users observed in 2026.

# %%
universe_by_day: dict[str, pd.Series] = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, (scenario_key, scenario_label) in zip(axes, SCENARIO_KEYS):
    positions = positions_by_scenario[scenario_key]
    universe = positions.groupby("date")["user_id"].nunique().rename("borrowers")
    universe_by_day[scenario_key] = universe
    assert universe.nunique() > 1, f"{scenario_label}: the universe does not change between days."
    print(
        f"[{scenario_key}] borrowers per day: min={universe.min():,} median={int(universe.median()):,} max={universe.max():,}"
    )
    display(universe.iloc[[0, 1, CAL_START_IDX, T_IDX - 1, T_IDX, T_IDX + 1, LAST_IDX]].to_frame().T)

    debt_reserves = (
        positions.loc[(positions["date"] == VALUATION_DATE[scenario_key]) & (positions["variable_debt"] > 0)]
        .groupby("user_id")
        .size()
    )
    debt_reserves.value_counts().sort_index().plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title(f"{scenario_label}: reserves with debt per borrower on t")
    ax.set_xlabel("Reserves with variable debt")
    ax.set_ylabel("Number of borrowers")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2.3 Liquidation and repayment events
#
# `liquidationCalls` define one of the two triggers of `S7`; `repays` define `S1`. Both are keyed by the **borrower** (`user_id`) and the UTC date of the event. A snapshot is taken at the first block at or after 00:00 UTC of its date, so an event dated $d$ happens **after** snapshot $d$ and **before** snapshot $d+1$. Section 7 uses this timing to attach each event to a transition.
#
# The cell reports event counts and how many of them belong to a user present in the snapshot of the event day or the day before. The USD price fields of the events are unreliable (0 in 19-27% of liquidations) and are never used.

# %%
def load_events(scenario_dir: Path, scenario_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the liquidationCall and repay events of a scenario."""
    events_dir = scenario_dir / "thegraph_events"
    read_options = {"dtype": str, "keep_default_na": False}
    liquidations = pd.read_csv(
        events_dir / "liquidation_calls.csv",
        usecols=["timestamp", "date", "user_id", "collateral_symbol", "principal_symbol"],
        **read_options,
    )
    repays = pd.read_csv(
        events_dir / "repays.csv",
        usecols=["timestamp", "date", "user_id", "reserve_symbol", "use_a_tokens"],
        **read_options,
    )
    liquidations["date"] = pd.to_datetime(liquidations["date"])
    repays["date"] = pd.to_datetime(repays["date"])
    liquidations = restrict_to_window(liquidations, scenario_key, "liquidation_calls")
    repays = restrict_to_window(repays, scenario_key, "repays")
    for frame in (liquidations, repays):
        frame.insert(0, "scenario", scenario_key)
    return liquidations, repays


liquidation_parts, repay_parts = [], []
for scenario_key, scenario_label in SCENARIO_KEYS:
    liquidations_s, repays_s = load_events(RAW_DATA_DIR / scenario_label, scenario_key)
    liquidation_parts.append(liquidations_s)
    repay_parts.append(repays_s)
liquidation_calls = pd.concat(liquidation_parts, ignore_index=True)
repays = pd.concat(repay_parts, ignore_index=True)


def share_with_snapshot(events: pd.DataFrame, positions: pd.DataFrame) -> float:
    """Share of events whose user appears in the snapshot of the event day or the day before."""
    presence = positions[["user_id", "date"]].drop_duplicates().assign(present=True)
    same_day = events[["user_id", "date"]].merge(presence, on=["user_id", "date"], how="left")["present"].notna()
    previous = events[["user_id", "date"]].assign(date=events["date"] - pd.Timedelta(1, unit="D"))
    day_before = previous.merge(presence, on=["user_id", "date"], how="left")["present"].notna()
    return float((same_day.to_numpy() | day_before.to_numpy()).mean()) if len(events) else float("nan")


event_records = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    liq_s = liquidation_calls.loc[liquidation_calls["scenario"] == scenario_key]
    rep_s = repays.loc[repays["scenario"] == scenario_key]
    positions = positions_by_scenario[scenario_key]
    event_records.append(
        {
            "scenario": scenario_label,
            "liquidation_calls": len(liq_s),
            "liquidated_users": liq_s["user_id"].nunique(),
            "liq_first_date": liq_s["date"].min().date(),
            "liq_last_date": liq_s["date"].max().date(),
            "liq_user_in_snapshot": share_with_snapshot(liq_s, positions),
            "repays": len(rep_s),
            "repaying_users": rep_s["user_id"].nunique(),
            "repay_user_in_snapshot": share_with_snapshot(rep_s, positions),
        }
    )
display(pd.DataFrame(event_records).set_index("scenario").T)

# %% [markdown]
# ### 2.4 Protocol parameters
#
# LT, LB, LTV and the reserve eMode category come from `load_reserve_params(scenario, date)`, and the eMode category parameters from `load_emode_categories(scenario, date)`: the single source of protocol parameters. They change over time (for example UNI and LINK), which is why they are merged **by day** in Section 3. The table shows the LT of the reserves that matter for the profiles on the first day, on $t$ and on the last day of the window.

# %%
reserve_params: dict[str, pd.DataFrame] = {}
emode_categories: dict[str, pd.DataFrame] = {}

for scenario_key, scenario_label in SCENARIO_KEYS:
    reserves = load_reserve_params(scenario_label, raw_dir=RAW_DATA_DIR)
    emodes = load_emode_categories(scenario_label, raw_dir=RAW_DATA_DIR)
    reserves["date"] = pd.to_datetime(reserves["date"])
    emodes["date"] = pd.to_datetime(emodes["date"])
    reserves = restrict_to_window(reserves, scenario_key, "reserve_params")
    emodes = restrict_to_window(emodes, scenario_key, "emode_categories")
    window = pd.date_range(DAY0_DATE[scenario_key], OOT_END_DATE[scenario_key], freq="D")
    assert set(window) <= set(reserves["date"]), f"{scenario_label}: reserve parameters miss window days."
    assert set(window) <= set(emodes["date"]), f"{scenario_label}: eMode parameters miss window days."
    reserve_params[scenario_key] = reserves
    emode_categories[scenario_key] = emodes

    rows = {}
    for label, date in (("day1", CAL_START_DATE[scenario_key]), ("t", VALUATION_DATE[scenario_key]), ("t+30", OOT_END_DATE[scenario_key])):
        params_day = load_reserve_params(scenario_label, date=str(date.date()), raw_dir=RAW_DATA_DIR)
        rows[f"LT {label}"] = {
            symbol: get_param(params_day, symbol, "liquidation_threshold")
            for symbol in PARAM_SYMBOLS
            if symbol in set(params_day["symbol"])
        }
        if label == "t":
            rows["LB t"] = {
                symbol: get_param(params_day, symbol, "liquidation_bonus")
                for symbol in PARAM_SYMBOLS
                if symbol in set(params_day["symbol"])
            }
    print(f"\n[{scenario_key}] reserve parameters: {reserves['symbol'].nunique()} reserves, {reserves['date'].nunique()} days")
    display(pd.DataFrame(rows))
    emodes_t = emodes.loc[emodes["date"] == VALUATION_DATE[scenario_key]]
    print("eMode categories on t:")
    display(emodes_t)

# %% [markdown]
# ### 2.5 Aave oracle prices
#
# `prices/aave_oracle_daily.csv` holds the price that the protocol itself uses to liquidate (`AaveOracle.getAssetsPrices` at the daily block), for every reserve and day. It values the ETH liquid staking tokens at their own price (wstETH trades above ETH) and the stablecoins at their oracle price instead of a fixed $1.00. The cell checks that the key (date, asset) is unique, that the prices are positive, and that every asset held in the positions has a price on the day it is held.

# %%
oracle_by_scenario: dict[str, pd.DataFrame] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    oracle = pd.read_csv(
        RAW_DATA_DIR / scenario_label / "prices" / "aave_oracle_daily.csv",
        usecols=["date", "symbol", "underlying_asset", "price_usd"],
        dtype={"date": str, "symbol": str, "underlying_asset": str},
    )
    oracle["date"] = pd.to_datetime(oracle["date"])
    oracle = restrict_to_window(oracle, scenario_key, "aave_oracle_daily")
    assert not oracle.duplicated(["date", "underlying_asset"]).any(), f"{scenario_label}: duplicated oracle rows."
    assert (oracle["price_usd"] > 0).all(), f"{scenario_label}: non-positive oracle prices."
    oracle_by_scenario[scenario_key] = oracle

    held = positions_by_scenario[scenario_key][["date", "underlying_asset"]].drop_duplicates()
    merged = held.merge(oracle[["date", "underlying_asset", "price_usd"]], on=["date", "underlying_asset"], how="left")
    n_missing = int(merged["price_usd"].isna().sum())
    print(f"[{scenario_key}] oracle rows: {len(oracle):,}, assets held without a price: {n_missing}")
    assert n_missing == 0, f"{scenario_label}: some held assets have no oracle price."

    stable_like = oracle.loc[oracle["symbol"].isin(["USDC", "USDT", "DAI"]), "price_usd"]
    wsteth = oracle.loc[oracle["symbol"] == "wstETH"].set_index("date")["price_usd"]
    weth = oracle.loc[oracle["symbol"] == "WETH"].set_index("date")["price_usd"]
    ratio = (wsteth / weth).dropna()
    print(
        f"  stablecoin oracle range: [{stable_like.min():.4f}, {stable_like.max():.4f}]; "
        f"wstETH/WETH range: [{ratio.min():.4f}, {ratio.max():.4f}]"
    )

# %% [markdown]
# ### 2.6 Timeline of the valuation
#
# Every snapshot is the first block at or after 00:00 UTC of its date, so the valuation instant is the snapshot of $t$ and the information of a day $d$ is cut at that block. The table fixes, for each scenario, which interval is the last one that the calibration absorbs and which is the first one of the out-of-time period. The rules that decide it are those of Sections 7-8: an event dated $d$ is attached to the transition $d \to d+1$ (`LIQUIDATION_DAY_OFFSET = 0`), and a transition counts only if it lands on a day $\le t$.
#
# - **Last calibration interval.** The transition from the snapshot of $t-1$ to the snapshot of $t$. It absorbs the events dated $t-1$ (UTC). An event timestamped before the snapshot block of its own date (the first seconds of the day) still belongs, by its date, to $d \to d+1$.
# - **Events dated $t$** happen after the valuation instant. They attach to the transition $t \to t+1$, the first interval of the out-of-time validation (in stress, the events of 2024-08-05, the crash day), so they are outside $\mathbf{N}$, $\mathbf{P}$, $\mathbf{P}^{30}$ and the PD. The in-sample backtest of Section 18 (day-1 cohort) ends with the snapshot of $t$ and absorbs the events dated up to $t-1$.
# - **Prices.** The HF of a day uses the oracle price of that day's snapshot block; the last price that the calibration uses is the one of $t$ (the cell checks that the oracle block of each date is the snapshot block). Binance prices enter only the EVT of notebook 03, whose window ends with the candle dated $t-1$ (it closes at 00:00 UTC of $t$).

# %%
ONE_DAY = pd.Timedelta(1, unit="D")
timeline = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    t = VALUATION_DATE[scenario_key]
    blocks = daily_blocks_by_scenario[scenario_key].set_index("date")
    oracle_blocks = pd.read_csv(RAW_DATA_DIR / scenario_label / "prices" / "aave_oracle_daily.csv", usecols=["date", "block"], dtype={"date": str})
    oracle_blocks["date"] = pd.to_datetime(oracle_blocks["date"])
    for date in (t - ONE_DAY, t, t + ONE_DAY):
        assert list(oracle_blocks.loc[oracle_blocks["date"] == date, "block"].unique()) == [int(blocks.loc[date, "block"])], (
            f"{scenario_label}: the oracle block of {date.date()} is not the snapshot block."
        )

    def snapshot_text(date: pd.Timestamp) -> str:
        row = blocks.loc[date]
        return f"{date.date()} block {int(row['block']):,} ({pd.Timestamp(int(row['timestamp']), unit='s'):%H:%M:%S} UTC)"

    offset = pd.Timedelta(LIQUIDATION_DAY_OFFSET, unit="D")
    last_events, first_events = t - ONE_DAY + offset, t + offset  # events dated o + offset attach to the interval o -> o + 1
    if last_events >= t:
        print(f"WARNING {scenario_label}: LIQUIDATION_DAY_OFFSET = {LIQUIDATION_DAY_OFFSET} puts the events dated t in the calibration.")
    timeline[scenario_key] = {
        "Valuation instant (t)": f"{t.date()} 00:00 UTC, snapshot {snapshot_text(t)}",
        "Last calibration interval": f"snapshot {snapshot_text(t - ONE_DAY)} -> snapshot {snapshot_text(t)}",
        "Events it absorbs": f"dated {last_events.date()} only",
        "Last oracle price used by the calibration": f"{t.date()} (block {int(blocks.loc[t, 'block']):,})",
        "First validation interval (out of time)": f"snapshot {snapshot_text(t)} -> snapshot {snapshot_text(t + ONE_DAY)}",
        "Events it absorbs (out of time)": f"dated {first_events.date()} (outside N, P and the PD)",
    }
display(pd.DataFrame(timeline))

# %% [markdown]
# # Part B. Panel
#
# The raw positions become the observation table of the chain: valuation in USD (Section 3), aggregation to one row per (wallet, day) with the profile flags and the Health Factor (Section 4), the minimum-debt panel (Section 5) and the purity filter (Section 6).
#
# ## 3. Daily USD valuation
#
# Each position row of a snapshot is valued with the oracle price **of its own day**:
#
# - `collateral_usd = a_token_balance * price`, counted only when the user enabled the reserve as collateral (`usage_as_collateral_enabled`) **and** the reserve is collateral-capable in the protocol parameters of that day.
# - `debt_usd = (variable_debt + stable_debt) * price`.
# - `lt` / `lb`: the reserve LT / LB of the day, or the **eMode category** LT / LB when the user's eMode id is $> 0$ and the reserve belongs to that category.
#
# The collateral weighted by the bonus is also kept **by group** (`<group>_lbusd`), so that the bonus of each collateral group of a wallet-day can be recovered (`lb_<group>` in the cohort export of Section 18); the group bonuses re-average to the wallet's `lb_w`.
#
# Sub-microdollar residuals (`DUST_USD`) are treated as zero so that leftover wei does not contaminate the purity tests; this is a numerical floor and is unrelated to the repayment threshold `DUST_DEBT_USD` of Section 7. A position with a balance but no oracle price would be unvalued; the cell asserts that there is none, and that each valued price equals the price of `aave_oracle_daily.csv` for the same day.

# %%
def value_scenario_positions(scenario_key: str) -> pd.DataFrame:
    """Value one scenario at row level and aggregate it to one row per (user, day)."""
    positions = positions_by_scenario[scenario_key]
    oracle = oracle_by_scenario[scenario_key]
    reserves = reserve_params[scenario_key]
    emodes = emode_categories[scenario_key]

    reserve_columns = reserves[
        ["date", "underlying_asset", "liquidation_threshold", "liquidation_bonus", "usage_as_collateral_enabled", "emode_id"]
    ].rename(
        columns={
            "liquidation_threshold": "reserve_lt",
            "liquidation_bonus": "reserve_lb",
            "usage_as_collateral_enabled": "reserve_collateral_enabled",
            "emode_id": "reserve_emode_id",
        }
    )
    emode_columns = emodes[["date", "emode_id", "liquidation_threshold", "liquidation_bonus"]].rename(
        columns={"emode_id": "emode_category_id", "liquidation_threshold": "emode_lt", "liquidation_bonus": "emode_lb"}
    )

    work = positions.merge(
        oracle[["date", "underlying_asset", "price_usd"]], on=["date", "underlying_asset"], how="left", validate="many_to_one"
    )
    work = work.merge(reserve_columns, on=["date", "underlying_asset"], how="left", validate="many_to_one")
    work = work.merge(emode_columns, on=["date", "emode_category_id"], how="left", validate="many_to_one")
    assert len(work) == len(positions), "A merge changed the number of position rows."

    has_balance = (work["a_token_balance"] > 0) | (work["variable_debt"] > 0) | (work["stable_debt"] > 0)
    n_unpriced = int((work["price_usd"].isna() & has_balance).sum())
    n_no_params = int(work["reserve_lt"].isna().sum())
    assert n_no_params == 0, f"{scenario_key}: {n_no_params} rows without reserve parameters."

    audit = work.sample(n=min(AUDIT_SAMPLE_ROWS, len(work)), random_state=AUDIT_SEED)
    oracle_lookup = oracle.set_index(["date", "underlying_asset"])["price_usd"]
    expected_price = oracle_lookup.reindex(pd.MultiIndex.from_frame(audit[["date", "underlying_asset"]])).to_numpy()
    price_gap = float(np.nanmax(np.abs(audit["price_usd"].to_numpy() - expected_price)))

    use_emode = (
        (work["emode_category_id"] > 0)
        & (work["reserve_emode_id"] == work["emode_category_id"])
        & work["emode_lt"].notna()
    )
    work["lt"] = np.where(use_emode, work["emode_lt"], work["reserve_lt"])
    work["lb"] = np.where(use_emode, work["emode_lb"], work["reserve_lb"])

    is_collateral = work["usage_as_collateral_enabled"] & work["reserve_collateral_enabled"].fillna(False).astype(bool)
    price = work["price_usd"].fillna(0.0)
    work["collateral_usd"] = (work["a_token_balance"] * price).where(is_collateral, 0.0)
    work["debt_usd"] = (work["variable_debt"] + work["stable_debt"]) * price
    work.loc[work["collateral_usd"] < DUST_USD, "collateral_usd"] = 0.0
    work.loc[work["debt_usd"] < DUST_USD, "debt_usd"] = 0.0

    work["unpriced"] = work["price_usd"].isna() & has_balance
    work["symbol_group"] = work["reserve_symbol"].map(SYMBOL_GROUP).fillna("other")
    for group in GROUPS:
        work[f"{group}_usd"] = work["collateral_usd"].where(work["symbol_group"] == group, 0.0)
    work["coll_lt_usd"] = work["collateral_usd"] * work["lt"]
    work["coll_lb_usd"] = work["collateral_usd"] * work["lb"]
    for group in GROUPS:
        work[f"{group}_lbusd"] = work["coll_lb_usd"].where(work["symbol_group"] == group, 0.0)  # bonus x collateral of the group
    work["stable_debt_usd"] = work["debt_usd"].where(work["reserve_symbol"].isin(STABLE_SYMBOLS), 0.0)

    users = work.groupby(["user_id", "date"], sort=False).agg(
        emode_category_id=("emode_category_id", "first"),
        total_collateral_usd=("collateral_usd", "sum"),
        total_debt_usd=("debt_usd", "sum"),
        stable_debt_usd=("stable_debt_usd", "sum"),
        thr_weighted_collateral_usd=("coll_lt_usd", "sum"),
        lb_weighted_collateral_usd=("coll_lb_usd", "sum"),
        eth_core_lbusd=("eth_core_lbusd", "sum"),
        wbtc_lbusd=("wbtc_lbusd", "sum"),
        uni_lbusd=("uni_lbusd", "sum"),
        link_lbusd=("link_lbusd", "sum"),
        stable_lbusd=("stable_lbusd", "sum"),
        aave_lbusd=("aave_lbusd", "sum"),
        gov_lbusd=("gov_lbusd", "sum"),
        other_lbusd=("other_lbusd", "sum"),
        eth_core_usd=("eth_core_usd", "sum"),
        wbtc_usd=("wbtc_usd", "sum"),
        uni_usd=("uni_usd", "sum"),
        link_usd=("link_usd", "sum"),
        stable_usd=("stable_usd", "sum"),
        aave_usd=("aave_usd", "sum"),
        gov_usd=("gov_usd", "sum"),
        other_usd=("other_usd", "sum"),
        has_unpriced=("unpriced", "any"),
    ).reset_index()
    users.insert(0, "scenario", scenario_key)

    n_emode_rows = int(use_emode.sum())
    print(f"[{scenario_key}] valued rows: {len(work):,} -> user-days: {len(users):,}")
    print(
        f"  unpriced rows with balance: {n_unpriced}; eMode LT/LB applied on {n_emode_rows:,} rows; "
        f"max |price - oracle| on {len(audit):,} sampled rows: {price_gap:.1e}"
    )
    assert n_unpriced == 0, f"{scenario_key}: unpriced positions."
    assert price_gap == 0.0, f"{scenario_key}: valued price differs from the oracle price."
    return users


user_day_parts = [value_scenario_positions(scenario_key) for scenario_key, _ in SCENARIO_KEYS]
user_day = pd.concat(user_day_parts, ignore_index=True)
del user_day_parts
positions_by_scenario.clear()  # the row-level positions are not needed after the (user, day) aggregation

# %% [markdown]
# ## 4. Aggregation, profile classification and Health Factor
#
# Positions are summed to the `(user_id, date)` level, keeping the collateral USD by asset group: ETH core (`eth_core_usd`: WETH and the ETH liquid staking tokens present in the data), `wbtc_usd`, `uni_usd`, `link_usd`, `stable_usd`, `aave_usd` (`AAVE_SET`), `gov_usd` (`GOV_SET`) and `other_usd` (any other reserve). `aave_usd` and `gov_usd` used to be part of `other_usd`: A and B treat `aave_usd + gov_usd + other_usd` exactly as they treated `other_usd`, so their flags do not change.
#
# **Debt rule:** 100% of `total_debt_usd` must be in USD stablecoins (`STABLE_SYMBOLS`: USDC, USDT, DAI, FRAX, LUSD, GHO, PYUSD, crvUSD, USDe).
#
# **Profile A (ETH dominance):** at least 85% of `total_collateral_usd` in `eth_core`. The residual (at most 15%) may only be stablecoins or WBTC.
#
# **Profile B (UNI+LINK high-risk dominance):** at least 85% of `total_collateral_usd` in `UNI` + `LINK`. The residual (at most 15%) may only be stablecoins, WETH, ETH liquid staking tokens or WBTC.
#
# Only reserves enabled as collateral count. For the remainder rule and for `stable_usd`, **stable collateral** includes the yield-bearing wrappers of USD stablecoins present in the data (`STABLE_WRAPPERS`: sDAI, sUSDe), valued at their own oracle price. A wrapper is collateral only: it is not in the debt list, so a wallet that borrowed it would fail the debt rule (Aave does not list them as borrowable). The minimum debt of the panel is applied in Section 5.
#
# **Auxiliary credibility classes (column `credibility_class`).** Next to the profile flags, which are untouched, every user-day gets one label out of `A`, `B`, `WBTC`, `AAVE`, `GOV` or empty, with the rules of the panel: debt 100% in USD stablecoins (and positive collateral, all positions priced); at least 85% of the collateral in the class; the rest of the collateral only in the allowed groups. `A` and `B` are the profile flags themselves; `WBTC` (`wbtc_usd`) may carry only stablecoins and ETH core besides WBTC; `AAVE` (`aave_usd`) and `GOV` (`gov_usd`) may carry stablecoins, ETH core and WBTC. With an 85% threshold at most one label applies to a user-day. The minimum debt is applied in Section 5 for A and B and in Section 6.1 for the auxiliary classes.
#
# **Health Factor.** For every user-day with debt:
#
# $$
# HF_t = \frac{\sum_i (\text{Collateral USD}_{i,t} \times LT_{i,t})}{\text{Total Debt USD}_t}
# $$
#
# $LT_{i,t}$ is the liquidation threshold of reserve $i$ **on day $t$**, taken from `load_reserve_params` (or the eMode category LT when the user is in eMode and the reserve belongs to the category). The same weights give the collateral-weighted liquidation threshold `lt_w` and bonus `lb_w` that the LGD module needs.

# %%
def classify_dominance(users: pd.DataFrame) -> pd.DataFrame:
    """Add shares, profile flags, credibility class, Health Factor and weighted LT / LB to the (user, day) table."""
    out = users.copy()
    total = out["total_collateral_usd"]
    has_collateral = total > 0
    collateral = total.where(has_collateral)

    out["eth_share"] = (out["eth_core_usd"] / collateral).fillna(0.0)
    out["high_risk_share"] = ((out["uni_usd"] + out["link_usd"]) / collateral).fillna(0.0)
    for group in ("wbtc", "aave", "gov"):
        out[f"{group}_share"] = (out[f"{group}_usd"] / collateral).fillna(0.0)
    # "uncovered" = every reserve outside the named groups, as `other_usd` was before AAVE and GOV were split out of it.
    uncovered_usd = out["aave_usd"] + out["gov_usd"] + out["other_usd"]
    a_disallowed = (uncovered_usd + out["uni_usd"] + out["link_usd"]) > 0
    b_disallowed = uncovered_usd > 0

    debt_ok = (out["total_debt_usd"] > 0) & (out["stable_debt_usd"] >= out["total_debt_usd"] * (1.0 - STABLE_DEBT_TOLERANCE))
    base = debt_ok & has_collateral & ~out["has_unpriced"]
    out["is_profile_a"] = base & ~a_disallowed & (out["eth_share"] >= DOMINANCE_THRESHOLD)
    out["is_profile_b"] = base & ~b_disallowed & (out["high_risk_share"] >= DOMINANCE_THRESHOLD)

    # Auxiliary credibility classes: same base rule, 85% of the collateral in the class, the rest only in the allowed groups.
    named_outside = out["uni_usd"] + out["link_usd"] + out["other_usd"]  # never allowed next to an auxiliary class
    is_wbtc = base & ~((uncovered_usd + out["uni_usd"] + out["link_usd"]) > 0) & (out["wbtc_share"] >= DOMINANCE_THRESHOLD)
    is_aave = base & ~((out["gov_usd"] + named_outside) > 0) & (out["aave_share"] >= DOMINANCE_THRESHOLD)
    is_gov = base & ~((out["aave_usd"] + named_outside) > 0) & (out["gov_share"] >= DOMINANCE_THRESHOLD)
    class_flags = np.column_stack([out["is_profile_a"], out["is_profile_b"], is_wbtc, is_aave, is_gov])
    assert class_flags.sum(axis=1).max() <= 1, "A user-day falls in more than one credibility class."
    out["credibility_class"] = np.select(class_flags.T, CREDIBILITY_CLASSES, default="")

    debt = out["total_debt_usd"]
    out["health_factor"] = np.where(debt > 0, out["thr_weighted_collateral_usd"] / debt.where(debt > 0), np.inf)
    out["lt_w"] = (out["thr_weighted_collateral_usd"] / collateral).astype("float64")
    out["lb_w"] = (out["lb_weighted_collateral_usd"] / collateral).astype("float64")
    return out


user_day = classify_dominance(user_day)

# Integer indices shared by every table below (see Section 1). The wallets seen in the production window
# [t - CALIBRATION_DAYS, t + OOT_DAYS] are coded first, in order of appearance; the wallets seen only in the earlier
# history get the following codes. This keeps the production codes (and the wallet order of the seeded bootstrap)
# identical to a run that only loads the production window.
user_day["day"] = (user_day["date"] - user_day["scenario"].map(DAY0_DATE)).dt.days.astype("int64")
wallet_labels = user_day["scenario"] + "|" + user_day["user_id"]
in_production_window = user_day["day"] >= CAL_START_IDX
WALLET_UNIQUES = pd.Index(pd.unique(pd.concat([wallet_labels[in_production_window], wallet_labels[~in_production_window]])))
WALLET_LOOKUP = pd.Series(np.arange(len(WALLET_UNIQUES), dtype="int64"), index=WALLET_UNIQUES)
user_day["wid"] = WALLET_UNIQUES.get_indexer(wallet_labels).astype("int64")
user_day["key"] = user_day["wid"].astype("int64") * DAY_STRIDE + user_day["day"]
user_day = user_day.sort_values("key", kind="mergesort").reset_index(drop=True)
assert user_day["key"].is_unique, "Duplicated (wallet, day) keys."

# Lookup arrays over ALL snapshot borrowers (not only profile wallets), used by Sections 8, 9 and 15.
UD_INDEX = pd.Index(user_day["key"].to_numpy())
UD_DEBT = user_day["total_debt_usd"].to_numpy()
UD_HF = user_day["health_factor"].to_numpy()

for scenario_key, scenario_label in SCENARIO_KEYS:
    block = user_day.loc[user_day["scenario"] == scenario_key]
    print(f"[{scenario_key}] user-days: {len(block):,}  wallets: {block['wid'].nunique():,}")
    print(f"  Profile A user-days: {int(block['is_profile_a'].sum()):,}   Profile B user-days: {int(block['is_profile_b'].sum()):,}")
    print(
        f"  wallets with a Profile A day: {block.loc[block['is_profile_a'], 'wid'].nunique():,}   "
        f"with a Profile B day: {block.loc[block['is_profile_b'], 'wid'].nunique():,}"
    )

# %% [markdown]
# ## 5. Minimum debt and the profile panel
#
# In both scenarios the panel keeps the user-days that satisfy Profile A and/or B (Section 4) **and** carry at least `MIN_DEBT_USD` of debt. `hf_panel_full` holds every loaded day ($[t-60, t+30]$) and is the input of the out-of-sample exercises (Section 12.2 builds `selection_panel` from it and Section 17.7 reuses that panel); **`hf_panel_df`, the panel of the production pipeline, is restricted to $[t-30, t+30]$** (`production_window`).
#
# **Minimum debt.** A user-day enters the profile panel only if `total_debt_usd >= MIN_DEBT_USD` (USD 100). Smaller positions are dust that liquidators ignore, and the previous diagnostic showed that the wallets stuck at $HF \le 1$ were almost all dust. A USD 1,000 minimum is reported as a sensitivity in Section 14.
#
# If a user-day matches both profiles (not possible with an 85% threshold), it is labelled `A+B`. Wallet counts below use `.value_counts()` on the distinct profile labels of the surviving wallets.

# %%
PANEL_COLUMNS = [
    "scenario", "user_id", "wid", "date", "day", "key", "profile", "is_profile_a", "is_profile_b",
    "total_collateral_usd", "total_debt_usd", "thr_weighted_collateral_usd", "health_factor", "lt_w", "lb_w",
    "eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd", "other_usd",
]  # fmt: skip


def assign_profile_label(is_profile_a: np.ndarray, is_profile_b: np.ndarray) -> np.ndarray:
    """Profile label of each user-day: A, B or A+B."""
    return np.select([is_profile_a & is_profile_b, is_profile_a, is_profile_b], ["A+B", "A", "B"], default="")


def qualifying_panel(users: pd.DataFrame, min_debt_usd: float) -> pd.DataFrame:
    """User-days that satisfy Profile A and/or B and carry at least ``min_debt_usd`` of debt."""
    mask = (users["is_profile_a"] | users["is_profile_b"]) & (users["total_debt_usd"] >= min_debt_usd)
    panel = users.loc[mask].copy()
    panel["profile"] = assign_profile_label(panel["is_profile_a"].to_numpy(), panel["is_profile_b"].to_numpy())
    return panel[PANEL_COLUMNS].reset_index(drop=True)


def production_window(panel: pd.DataFrame) -> pd.DataFrame:
    """Restrict a panel to the production days [t - CALIBRATION_DAYS, t + OOT_DAYS] (day >= CAL_START_IDX)."""
    return panel.loc[panel["day"] >= CAL_START_IDX].reset_index(drop=True)


hf_panel_full = qualifying_panel(user_day, MIN_DEBT_USD)  # every loaded day, history included (Section 12.2)
hf_panel_df = production_window(hf_panel_full)  # the production panel

assert np.isfinite(hf_panel_df["health_factor"]).all(), "HF is NaN or infinite for a qualifying user-day."
assert (hf_panel_df["total_collateral_usd"] > 0).all(), "Ghost wallet: debt without collateral."
assert (hf_panel_df["total_debt_usd"] >= MIN_DEBT_USD).all()
assert hf_panel_df["lt_w"].between(0, 1).all() and hf_panel_df["lb_w"].ge(0).all()

for scenario_key, scenario_label in SCENARIO_KEYS:
    block = hf_panel_df.loc[hf_panel_df["scenario"] == scenario_key]
    wallet_profiles = block.groupby("wid")["profile"].agg(lambda labels: ",".join(sorted(set(labels))))
    print(f"=== {scenario_key} ===")
    print(f"Qualifying user-days (debt >= USD {MIN_DEBT_USD:,.0f}): {len(block):,}  wallets: {block['wid'].nunique():,}")
    print("Wallets by profile label over the whole window (value_counts):")
    print(wallet_profiles.value_counts().to_string())
    per_day = block.groupby("day")["wid"].nunique()
    print(
        f"Profile wallets per day: min={per_day.min():,} median={int(per_day.median()):,} max={per_day.max():,} "
        f"(day1={per_day.get(CAL_START_IDX, 0):,}, t={per_day.get(T_IDX, 0):,}, t+30={per_day.get(LAST_IDX, 0):,})"
    )
    assert per_day.nunique() > 1, f"{scenario_key}: the profile universe does not change between days."
    print()

print("Combined HF panel (head):")
display(hf_panel_df.head())

# %% [markdown]
# ## 6. Purity filter
#
# This section starts from `hf_panel_df` and builds the pure wallet panel:
#
# 1. **Purity filter.** A wallet's profile is the set of daily labels it shows **inside the calibration window** $[t-30, t]$ (days after $t$ are never used to classify a wallet). Hybrid wallets, Profile A on some days and B on others, are dropped; only strictly **A** or **B** wallets remain.
# 2. **Filter membership.** A pure wallet is *in the filter* on a day when that day's label equals its profile. After $t$ the same rule applies, which lets the out-of-time follow-up use the same definition of "leaving the profile filter".
#
# The result, `pure_panel`, is the observation table of the chain: one row per pure wallet and day in the filter. `drop_hybrid_wallets` takes the window of the labels as parameters (by default the production window $[t-30, t]$); Section 12.2 reuses it on other windows.

# %%
def drop_hybrid_wallets(
    panel: pd.DataFrame, first_day: int = CAL_START_IDX, last_day: int = T_IDX
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep wallets whose labels on the days [first_day, last_day] are all A or all B; return the panel and wallet labels.

    The defaults are the production calibration window [t - CALIBRATION_DAYS, t]; Section 12.2 passes other windows.
    """
    calibration = panel.loc[panel["day"].between(first_day, last_day)]
    flags = calibration.groupby("wid").agg(has_a=("is_profile_a", "max"), has_b=("is_profile_b", "max"))
    wallet_profile = pd.Series(
        np.select([flags["has_a"] & ~flags["has_b"], flags["has_b"] & ~flags["has_a"]], ["A", "B"], default="A,B"),
        index=flags.index,
        name="wallet_profile",
    )
    pure = panel.merge(wallet_profile, left_on="wid", right_index=True, how="inner")
    pure = pure.loc[pure["profile"].eq(pure["wallet_profile"])].drop(columns="wallet_profile")
    return pure.reset_index(drop=True), wallet_profile


pure_panel, wallet_profile = drop_hybrid_wallets(hf_panel_df)
wallet_scenario = pd.Series(WALLET_UNIQUES.str.split("|").str[0], index=np.arange(len(WALLET_UNIQUES)))

for scenario_key, scenario_label in SCENARIO_KEYS:
    labels = wallet_profile.loc[wallet_profile.index.isin(wallet_scenario.index[wallet_scenario == scenario_key])]
    print(f"[{scenario_key}] wallet labels inside [t-30, t] (value_counts):")
    print(labels.value_counts().to_string())
    block = pure_panel.loc[pure_panel["scenario"] == scenario_key]
    print(
        f"  pure wallets: {block.loc[block['day'] <= T_IDX, 'wid'].nunique():,}   "
        f"pure rows (calibration): {int((block['day'] <= T_IDX).sum()):,}   rows after t: {int((block['day'] > T_IDX).sum()):,}"
    )
print()
print(
    "Pure wallets by profile:",
    pure_panel.loc[pure_panel["day"] <= T_IDX].drop_duplicates("wid").groupby(["scenario", "profile"]).size().to_dict(),
)

# %% [markdown]
# ### 6.1 Auxiliary credibility classes: panel
#
# The credibility part (pre-registered on 2026-10-31 in the project's decision log) needs three more classes of the same kind as A and B: `WBTC`, `AAVE` and `GOV` (`credibility_class`, Section 4). `auxiliary_class_panel` builds their panel **apart** from `hf_panel_df` and `pure_panel`, which are not touched:
#
# 1. **User-days.** Those of an auxiliary class with at least `MIN_DEBT_USD` of debt, on every loaded day $[t-60, t+30]$.
# 2. **Wallets left out**, counted in this order, **looking only at the calibration window $[t-30, t]$** (the information set of the calibration, as for the profile of an A or B wallet in Section 6: days after $t$ and the history before $t-30$ never decide an exclusion): wallets that are A or B on a day of the window (the A and B panel), so that A and B stay as they are and the classes are disjoint; and wallets that fall in **more than one auxiliary class** on a day of the window. The candidates are the wallets with an auxiliary label in the window, and the table reports, per scenario and class, the candidate wallets and how many are left out for each reason. `auxiliary_class_panel` takes the label window as parameters (`label_first_day`, `label_last_day`, by default the production window); Section 17.2 reuses it with the window of each forecast origin.
# 3. **Label.** `profile` carries the class, so that `run_chain` (Section 8) and the transition tables treat each class like a profile. A kept wallet has one class (the one of its labels in the window); the days on which it is in no class or in another one (including days outside the window) are not in the panel: such a wallet leaves the filter and is censored or re-enters, exactly as an A or B wallet does.
#
# `aux_panel_full` holds every loaded day of the kept wallets and `aux_panel_df` the production days $[t-30, t+30]$, like `hf_panel_full` and `hf_panel_df`.

# %%
def auxiliary_class_panel(
    users: pd.DataFrame, min_debt_usd: float = MIN_DEBT_USD, label_first_day: int = CAL_START_IDX, label_last_day: int = T_IDX
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """User-days of the auxiliary classes of wallets that are never A or B and in a single auxiliary class, within a label window.

    The exclusions look only at the days ``[label_first_day, label_last_day]`` (by default the calibration window [t - 30, t]): a
    wallet is left out when it is A or B on a day of the window (with the minimum debt) or has labels of several auxiliary classes
    there; a wallet without an auxiliary label in the window is not a candidate. A kept wallet has one class, and only the days
    of ``users`` on which it carries that label are returned. Returns the panel (``PANEL_COLUMNS`` plus ``credibility_class``;
    ``profile`` is the class) and the table of candidate and excluded wallets.
    """
    qualifying = users["total_debt_usd"] >= min_debt_usd
    label = users["credibility_class"]
    in_window = users["day"].between(label_first_day, label_last_day)
    ab_wallets = pd.Index(users.loc[qualifying & in_window & label.isin(PROFILE_KEYS), "wid"].unique())
    aux = users.loc[qualifying & label.isin(AUX_CLASSES)]
    aux_in_window = aux.loc[aux["day"].between(label_first_day, label_last_day)]

    classes_per_wallet = aux_in_window.groupby("wid")["credibility_class"].nunique()
    pairs = aux_in_window[["scenario", "wid", "credibility_class"]].drop_duplicates()
    ever_ab = pairs["wid"].isin(ab_wallets).to_numpy()
    several = (pairs["wid"].map(classes_per_wallet) > 1).to_numpy()
    pairs["status"] = np.select([ever_ab, several], ["excluded_ever_A_or_B", "excluded_several_classes"], default="kept")
    report = (
        pairs.groupby(["scenario", "credibility_class", "status"])
        .size()
        .unstack("status", fill_value=0)
        .reindex(columns=["excluded_ever_A_or_B", "excluded_several_classes", "kept"], fill_value=0)
    )
    report.insert(0, "candidate_wallets", report.sum(axis=1))
    report = report.reindex(
        pd.MultiIndex.from_product([SCENARIO_PRINT_ORDER, AUX_CLASSES], names=["scenario", "credibility_class"]), fill_value=0
    )

    kept_class = pairs.loc[pairs["status"] == "kept"].set_index("wid")["credibility_class"]  # one class per kept wallet
    panel = aux.loc[aux["wid"].map(kept_class) == aux["credibility_class"]].copy()
    panel["profile"] = panel["credibility_class"]
    return panel[PANEL_COLUMNS + ["credibility_class"]].reset_index(drop=True), report


assert set(hf_panel_full["wid"]) == set(user_day.loc[user_day["credibility_class"].isin(PROFILE_KEYS) & (user_day["total_debt_usd"] >= MIN_DEBT_USD), "wid"]), (
    "The A and B wallets of the class labels differ from the A and B panel."
)
aux_panel_full, aux_exclusions = auxiliary_class_panel(user_day)  # every loaded day of the kept wallets; exclusions from the labels of [t - 30, t]
aux_panel_df = production_window(aux_panel_full)  # the production days [t - 30, t + 30]

assert not set(aux_panel_full["wid"]) & set(hf_panel_full.loc[hf_panel_full["day"].between(CAL_START_IDX, T_IDX), "wid"]), "An auxiliary-class wallet is also A or B in the calibration window."
assert aux_panel_full.groupby("wid")["credibility_class"].nunique().max() == 1, "An auxiliary-class wallet is in several classes."
assert np.isfinite(aux_panel_df["health_factor"]).all() and (aux_panel_df["total_collateral_usd"] > 0).all()
assert (aux_panel_df["total_debt_usd"] >= MIN_DEBT_USD).all() and aux_panel_df["key"].is_unique

print("Auxiliary-class wallets (with an auxiliary label in [t-30, t]): candidates and exclusions by scenario and class")
display(aux_exclusions)
for scenario_key, scenario_label in SCENARIO_KEYS:
    block = aux_panel_df.loc[aux_panel_df["scenario"] == scenario_key]
    print(
        f"[{scenario_key}] auxiliary panel (production days): user-days {len(block):,}  wallets {block['wid'].nunique():,}  "
        f"by class: {block.drop_duplicates('wid')['credibility_class'].value_counts().reindex(AUX_CLASSES, fill_value=0).to_dict()}"
    )

# %% [markdown]
# **No look-ahead in the labels.** Both exclusion rules read only the days $[t-30, t]$ (the defaults of `drop_hybrid_wallets` and `auxiliary_class_panel`), and the profile and class flags of a user-day depend on that day alone (Section 4). Removing every user-day after $t$ before labelling therefore cannot change who is kept. The cell checks it: it repeats Sections 5-6.1 on the (user, day) table cut at $t$ and compares the wallet profile labels, the pure panel and the auxiliary panel up to $t$, and the exclusion counts with the production objects. The same holds at every forecast origin $s$ of Sections 12.2 and 17.2: their label window ends at $s$ (`label_last_day = origin_day`), never at $t$.

# %%
user_day_cut = user_day.loc[user_day["day"] <= T_IDX]  # no user-day after t
hf_panel_cut = production_window(qualifying_panel(user_day_cut, MIN_DEBT_USD))
pure_panel_cut, wallet_profile_cut = drop_hybrid_wallets(hf_panel_cut)
aux_panel_cut, aux_exclusions_cut = auxiliary_class_panel(user_day_cut)

assert wallet_profile.equals(wallet_profile_cut), "The wallet profile labels depend on days after t."
for name, production, cut in (("pure panel", pure_panel, pure_panel_cut), ("auxiliary panel", aux_panel_full, aux_panel_cut)):
    pd.testing.assert_frame_equal(
        production.loc[production["day"] <= T_IDX].reset_index(drop=True), cut.loc[cut["day"] <= T_IDX].reset_index(drop=True), check_dtype=False, rtol=0, atol=0
    )
assert aux_exclusions.equals(aux_exclusions_cut), "The auxiliary exclusions depend on days after t."

kept_rows = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for credibility_class in CREDIBILITY_CLASSES:
        is_profile = credibility_class in PROFILE_KEYS
        kept = []
        for panel in (pure_panel, pure_panel_cut) if is_profile else (aux_panel_full, aux_panel_cut):
            in_class = panel["scenario"].eq(scenario_key) & panel["profile"].eq(credibility_class) & (panel["day"] <= T_IDX)
            kept.append(int(panel.loc[in_class, "wid"].nunique()))
        kept_rows.append({"scenario": scenario_key, "class": credibility_class, "kept wallets (production)": kept[0], "kept wallets (cut at t)": kept[1], "identical": kept[0] == kept[1]})
kept_check = pd.DataFrame(kept_rows).set_index(["scenario", "class"])
assert kept_check["identical"].all()
print("Wallets kept per class with the full table and with the table cut at t (the panels, labels and exclusion counts are identical):")
display(kept_check.T)
del user_day_cut, hf_panel_cut, pure_panel_cut, aux_panel_cut

# %% [markdown]
# # Part C. States and trajectories
#
# Each observation of the pure panel receives a state (Section 7); the interval to the next snapshot ends in an absorbing state, a transient state or no transition (Section 8); the resulting sample sizes, exit reasons and the informative-censoring check are verified in Section 9.
#
# ## 7. Current-state mapping
#
# Every observation (pure wallet, day in the filter) receives a **state**:
#
# | State | Definition |
# |---|---|
# | S2 | $HF > 2.0$ |
# | S3 | $1.5 < HF \le 2.0$ |
# | S4 | $1.25 < HF \le 1.5$ |
# | S5 | $1.10 \le HF \le 1.25$ |
# | S6 | $1.0 < HF < 1.10$ |
# | **S7** | **liquidation or eligibility for liquidation**: $HF \le 1$ in the day's snapshot (`S7_hf`) **or** a `liquidationCall` on the wallet in the snapshot interval ending that day (`S7_liquidation_call`) |
# | **S1** | **observed repayment**: it is never the state of an observation, only the *next* state of a wallet that repaid (Section 8) |
#
# **What `S7` is.** `S7` is a composite event, *liquidation or eligibility for liquidation*: the wallet is liquidatable in the snapshot ($HF \le 1$) or a liquidation was executed on it in the interval. It is not the default of the protocol. The PD of Section 11 is the probability of the **first arrival** at this event within 30 days; whether the arrival leaves bad debt is the LGD's question. `S7` is absorbing by convention, to study that first arrival: a partial liquidation may leave the position open and the chain stops following it by design (the position is not followed again inside the window).
#
# `pd.cut` assigns bins with a closed right edge. The single boundary $HF == 1.10$ is remapped from `S6` to `S5` so that the target band is $1.10 \le HF \le 1.25$ and the critical band is $1.0 < HF < 1.10$. The other cut points (1.25, 1.5 and 2.0) belong to the band below them, the riskier one.
#
# **Timing of the liquidation trigger.** A snapshot is taken at 00:00 UTC. A real liquidation happens minutes after $HF$ crosses 1 and restores the $HF$ before the next snapshot, so the daily $HF$ alone would miss the event. An event dated $d$ happens between snapshot $d$ and snapshot $d+1$: with `LIQUIDATION_DAY_OFFSET = 0` it is attached to the transition $d \to d+1$, and the wallet is `S7` on day $d+1$ (the first snapshot that follows the event, where its $HF$ is already restored). This keeps the calibration causal: a liquidation that happens after the snapshot of $t$ is not used to calibrate the chain, it belongs to the out-of-time window. Setting `LIQUIDATION_DAY_OFFSET = 1` instead attaches the liquidations dated $d+1$ to the transition $d \to d+1$, so that the state of day $d+1$ is overwritten by the liquidations of day $d+1$ itself (the liquidations of day $t$, which follow the snapshot of $t$, then enter the calibration). **Consequence of the default:** the liquidations of the valuation day itself (in particular the crash day, 2024-08-05, in the stress scenario) fall in the out-of-time period, not in the stress calibration. Repayments are always read the first way (`REPAY_DAY_OFFSET = 0`), because `S1` is defined by the debt that the **next** snapshot shows after the repay.
#
# **Repayment threshold.** `DUST_DEBT_USD = 1.0`: a repay event followed by a total debt of at most USD 1 (or by the wallet disappearing from the next snapshot) is `S1`.
#
# **Window start.** `assign_day_states` receives the first day of the window the chain is built on (`CAL_START_IDX` for the production chain). A `liquidationCall` whose origin day is before that first day is not used, so the first observation of a window is `S7` only by its own HF and nothing before the window affects the states (the loaded history $[t-60, t-31]$ contains such events, and Section 12.2 builds chains on many other windows).

# %%
def map_health_factor_to_state(health_factor: pd.Series) -> pd.Series:
    """Map Health Factor to the HF-based states S2-S7 (the liquidationCall trigger is added below)."""
    state = pd.cut(
        health_factor,
        bins=HF_STATE_BINS,
        labels=HF_STATE_LABELS,
        right=True,
        include_lowest=True,
    ).astype("object")
    # pd.cut(right=True) puts HF == 1.10 in S6; the target band starts at 1.10 inclusive.
    state = state.mask(np.isclose(health_factor, 1.10), "S5")
    return pd.Series(state, index=health_factor.index, name="state_hf")


def attach_wallet_codes(events: pd.DataFrame) -> pd.DataFrame:
    """Add the wallet code ``wid`` (NaN for users that never appear in a snapshot) and the day index."""
    out = events.copy()
    out["wid"] = WALLET_LOOKUP.reindex(out["scenario"] + "|" + out["user_id"]).to_numpy()
    out["day"] = (out["date"] - out["scenario"].map(DAY0_DATE)).dt.days.astype("int64")
    return out


def event_origin_keys(events: pd.DataFrame, day_offset: int) -> np.ndarray:
    """Keys (wid, origin day) of the transition ``origin -> origin + 1`` in which each event happened."""
    origin = events["day"] - day_offset
    valid = events["wid"].notna() & origin.between(0, LAST_IDX - 1)
    keys = events.loc[valid, "wid"].astype("int64") * DAY_STRIDE + origin[valid].astype("int64")
    return np.unique(keys.to_numpy())


def event_day_keys(events: pd.DataFrame) -> np.ndarray:
    """Keys (wid, event day) of the events, sorted, used to find the first liquidationCall after a day."""
    valid = events["wid"].notna() & events["day"].between(0, LAST_IDX)
    keys = events.loc[valid, "wid"].astype("int64") * DAY_STRIDE + events.loc[valid, "day"].astype("int64")
    return np.unique(keys.to_numpy())


liquidation_calls = attach_wallet_codes(liquidation_calls)
repays = attach_wallet_codes(repays)
LIQ_ORIGIN_KEYS = event_origin_keys(liquidation_calls, LIQUIDATION_DAY_OFFSET)
REPAY_ORIGIN_KEYS = event_origin_keys(repays, REPAY_DAY_OFFSET)
LIQ_EVENT_KEYS = event_day_keys(liquidation_calls)
print(
    f"Events mapped to a snapshot wallet: liquidationCalls {int(liquidation_calls['wid'].notna().sum()):,}/{len(liquidation_calls):,}, "
    f"repays {int(repays['wid'].notna().sum()):,}/{len(repays):,}"
)


def assign_day_states(panel: pd.DataFrame, first_day: int = CAL_START_IDX) -> pd.DataFrame:
    """Observation table with the day-level state: S7 by HF <= 1 or by a liquidationCall, else the HF bin.

    ``first_day`` is the first day of the window the chain is built on. A liquidationCall that happened before it
    (origin day < first_day) is not used, so that nothing before the window affects the states: the first
    observation of the window can only be S7 by its own HF.
    """
    obs = panel.sort_values("key", kind="mergesort").reset_index(drop=True)
    if "state_hf" not in obs.columns:
        obs["state_hf"] = map_health_factor_to_state(obs["health_factor"])
    hf_at_or_below_1 = obs["health_factor"].le(LIQUIDATION_HF_THRESHOLD).to_numpy()
    assert ((obs["state_hf"] == "S7").to_numpy() == hf_at_or_below_1).all(), "S7 bin and HF <= 1 disagree."
    key = obs["key"].to_numpy()
    liq_landing = np.isin(key - 1, LIQ_ORIGIN_KEYS) & (obs["day"].to_numpy() > first_day)  # a liquidationCall in the interval that ends on this day
    obs["s7_trigger"] = np.where(hf_at_or_below_1, "S7_hf", np.where(liq_landing, "S7_liquidation_call", ""))
    obs["state"] = np.where(obs["s7_trigger"] != "", "S7", obs["state_hf"])
    return obs


day_states = assign_day_states(pure_panel)
calibration_states = day_states.loc[day_states["day"] <= T_IDX]

print("\nCurrent-state value counts by scenario and profile (calibration window, wallet-days):")
for (scenario_key, profile), block in calibration_states.groupby(["scenario", "profile"]):
    print(f"\n{scenario_key} | Profile {profile}")
    counts = block["state"].value_counts().reindex(STATE_ORDER[1:]).fillna(0).astype(int)
    triggers = block["s7_trigger"].value_counts()
    print(counts.to_string())
    print(
        f"  S7 by trigger: S7_hf={int(triggers.get('S7_hf', 0))}, "
        f"S7_liquidation_call={int(triggers.get('S7_liquidation_call', 0))}"
    )

# %% [markdown]
# ## 8. Absorbing states, censoring and transitions without gaps
#
# The old notebook inferred `S1` from a wallet disappearing and forward-filled the first absorbing state to the end of the window. Both are replaced by observed events.
#
# For each wallet-day observation $d$ in a **transient** state (S2-S6), the interval to the next snapshot, $d \to d+1$, ends in exactly one outcome (checked in this order):
#
# 1. **`S7_hf` / `S7_liquidation_call`**: a `liquidationCall` happened in the interval, or the wallet is observed on $d+1$ with $HF \le 1$. The label is `S7_hf` when the $d+1$ snapshot shows $HF \le 1$, `S7_liquidation_call` when the event is the only evidence. The wallet need not be in the filter on $d+1$: a liquidation changes its collateral mix and debt.
# 2. **`S1_repay`**: a `repay` event happened in the interval and the wallet's total debt on the $d+1$ snapshot is at most `DUST_DEBT_USD` (or the wallet is absent from that snapshot). Liquidation wins a tie with repayment.
# 3. **A transient state** $S_j$: the wallet is observed on $d+1$, in the filter and not absorbed.
# 4. **No transition**: the wallet is not observed on $d+1$ and nothing explains it (a gap, or a filter exit).
#
# **Absorbing, not censored.** `S1` and `S7` are absorbing by definition. The entry transition $S_i(d) \to S1/S7(d+1)$ is counted once and the trajectory **ends** at the first hit: nothing is forward-filled. A trajectory that is observed for the first time already in `S7` ($HF \le 1$) ends there without an entry transition. The first hit is the **first arrival** at the event; absorbing is a convention for studying it, not a statement that the position is closed after a liquidation. Section 10 sets the `S1` and `S7` rows of $\mathbf{P}$ to the identity by definition, and their rows of $\mathbf{N}$ stay at 0.
#
# **Spells.** A repayment closes a *spell*: if the wallet borrows again inside the window, its next observation opens a **new spell**, a new trajectory that counts as a late entrant from its re-entry day (`spell_id`, internal key `sid = wid * 16 + spell`). `exit_reason` is therefore reported per spell, and the number of spells is the number of wallets plus the re-entries after `S1`. After `S7` the wallet is **not followed again** inside the window (project rule): its later observations are ignored for $\mathbf{N}$ and the cell reports how many there are. The bootstrap of Section 11 still resamples wallets, so that all the spells of a wallet stay together.
#
# **Transitions only between consecutive observed days ($\Delta = 1$ day).** A transition that crosses a gap is not counted and no state is carried over, but the wallet resumes contributing from its next pair of consecutive days.
#
# **Censoring** applies only to wallets whose outcome is not observed, and cuts the trajectory at the last observation (no `S1`):
#
# - `censored_filter_exit`: the wallet leaves the profile filter (debt under the minimum, a different collateral mix, a different label) with debt $> 0$ and **never returns** inside the window.
# - `censored_window_end`: the wallet is still transient on $t$.
#
# `exit_reason` takes five values: `S1_repay`, `S7_hf`, `S7_liquidation_call`, `censored_filter_exit`, `censored_window_end`. Section 9 compares the Health Factor at censoring with the other wallets as a first look at informative censoring; that comparison cannot show that the exit is harmless, and Section 9.6 follows the day-1 wallets that leave the filter.
#
# The same function runs over the 61 days of the production panel $[t-30, t+30]$. Calibration only keeps landings on day $\le t$; the out-of-time outcome of Section 18 uses the landings in $(t, t+30]$.

# %%
def lookup_snapshot(values: np.ndarray, query_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value of the all-borrowers snapshot table at each (wid, day) key, and whether the key exists."""
    position = UD_INDEX.get_indexer(query_keys)
    found = position >= 0
    out = np.full(len(query_keys), np.nan)
    out[found] = values[position[found]]
    return out, found


def build_trajectories(obs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Apply the Section 8 rules: outcome of every interval ``d -> d+1`` and the absorbing events.

    Returns the observation table with the interval outcome of each row and the table of absorbing
    events ``(wid, landing day, type)``: the day on which a wallet enters S1 or S7.
    """
    obs = obs.sort_values("key", kind="mergesort").reset_index(drop=True)
    key = obs["key"].to_numpy()
    n_obs = len(obs)
    state = obs["state"].to_numpy(dtype=object)
    health_factor = obs["health_factor"].to_numpy()

    # The same wallet observed on the next day: key + 1 (keys never cross wallets).
    next_pos = np.minimum(np.searchsorted(key, key + 1), n_obs - 1)
    has_next = key[next_pos] == key + 1
    next_obs_state = np.where(has_next, state[next_pos], "")
    next_hf_at_or_below_1 = has_next & (health_factor[next_pos] <= LIQUIDATION_HF_THRESHOLD)

    liq_in_interval = np.isin(key, LIQ_ORIGIN_KEYS)
    repay_in_interval = np.isin(key, REPAY_ORIGIN_KEYS)
    debt_next, in_snapshot_next = lookup_snapshot(UD_DEBT, key + 1)

    origin_transient = state != "S7"
    to_s7 = origin_transient & (liq_in_interval | next_hf_at_or_below_1)
    to_s1 = (
        origin_transient
        & ~to_s7
        & repay_in_interval
        & (~in_snapshot_next | (np.nan_to_num(debt_next, nan=0.0) <= DUST_DEBT_USD))
    )
    to_transient = origin_transient & ~to_s7 & ~to_s1 & has_next
    assert not (to_transient & (next_obs_state == "S7")).any(), "A transient transition lands on S7."

    outcome = np.select(
        [to_s7 & next_hf_at_or_below_1, to_s7, to_s1, to_transient],
        ["S7_hf", "S7_liquidation_call", "S1_repay", "transient"],
        default="none",
    )
    outcome = np.where(origin_transient, outcome, "")  # rows already in S7 are absorbed: no outgoing interval
    next_state = np.select(
        [np.isin(outcome, ["S7_hf", "S7_liquidation_call"]), outcome == "S1_repay", outcome == "transient"],
        ["S7", "S1", next_obs_state],
        default="",
    )

    obs = obs.assign(
        has_next_obs=has_next,
        liq_in_interval=liq_in_interval,
        repay_in_interval=repay_in_interval,
        outcome=outcome,
        next_state=next_state,
    )

    # Absorbing events: (a) observations already in S7, (b) intervals that end in S7 or S1.
    entered_s7_obs = obs.loc[~origin_transient, ["wid", "day", "s7_trigger"]].rename(
        columns={"day": "landing", "s7_trigger": "type"}
    )
    ended_interval = obs.loc[np.isin(outcome, list(ABSORBING_PRIORITY)), ["wid", "day", "outcome"]].rename(
        columns={"day": "landing", "outcome": "type"}
    )
    ended_interval["landing"] += 1
    entered_s7_obs["origin_day"] = entered_s7_obs["landing"]
    ended_interval["origin_day"] = ended_interval["landing"] - 1
    events = pd.concat([entered_s7_obs, ended_interval], ignore_index=True)
    events["priority"] = events["type"].map(ABSORBING_PRIORITY)
    obs, events = assign_spells(obs, events)
    return {"obs": obs, "events": events}


def assign_spells(obs: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each wallet into spells: a repayment (S1) closes a spell and the next observation opens a new one.

    When the first absorbing event of a spell is an S1, the observations and events of the wallet that
    originate after its landing day move to the next spell. After an S7 nothing moves (the wallet is not
    followed again). Observations and events get ``spell`` and ``sid = wid * SPELL_STRIDE + spell``.
    """
    obs, events = obs.assign(spell=0), events.assign(spell=0)
    for _ in range(SPELL_STRIDE):
        first = events.sort_values(["wid", "spell", "landing", "priority"], kind="mergesort").drop_duplicates(["wid", "spell"])
        cut = first.loc[first["type"] == "S1_repay", ["wid", "spell", "landing"]].rename(columns={"landing": "cut_day"})
        obs_cut = obs[["wid", "spell"]].merge(cut, on=["wid", "spell"], how="left")["cut_day"].to_numpy()
        events_cut = events[["wid", "spell"]].merge(cut, on=["wid", "spell"], how="left")["cut_day"].to_numpy()
        move_obs = obs["day"].to_numpy() > obs_cut  # False where there is no cut (NaN)
        move_events = events["origin_day"].to_numpy() > events_cut
        if not (move_obs.any() or move_events.any()):
            break
        obs["spell"] += move_obs.astype("int64")
        events["spell"] += move_events.astype("int64")
    else:
        raise ValueError(f"A wallet has more than {SPELL_STRIDE} spells.")
    for frame in (obs, events):
        frame["sid"] = frame["wid"].astype("int64") * SPELL_STRIDE + frame["spell"]
    return obs, events


def first_absorption(events: pd.DataFrame, first_day: int, last_day: int) -> pd.DataFrame:
    """First absorbing event of each spell with landing day in ``[first_day, last_day]``, indexed by ``sid``."""
    window = events.loc[events["landing"].between(first_day, last_day)]
    first = window.sort_values(["sid", "landing", "priority"], kind="mergesort").drop_duplicates("sid")
    return first.set_index("sid")[["landing", "type"]]


def summarise_wallets(
    trajectories: dict[str, pd.DataFrame], window_first: int = CAL_START_IDX, window_last: int = T_IDX
) -> pd.DataFrame:
    """One row per spell observed in the calibration window [window_first, window_last]: outcome, exit_reason and last observation."""
    obs = trajectories["obs"]
    calibration = obs.loc[obs["day"].between(window_first, window_last)]
    first_hit = first_absorption(trajectories["events"], window_first, window_last)

    grouped = calibration.groupby("sid", sort=True)
    summary = grouped.agg(
        wid=("wid", "first"),
        spell=("spell", "first"),
        scenario=("scenario", "first"),
        user_id=("user_id", "first"),
        profile=("profile", "first"),
        first_day=("day", "min"),
        last_day=("day", "max"),
        n_obs=("day", "size"),
    )
    summary = summary.join(first_hit)
    absorbed = summary["type"].notna()

    # Last observation that belongs to the trajectory (strictly before the absorbing landing day).
    landing = summary["landing"].reindex(calibration["sid"]).to_numpy()
    in_trajectory = calibration.loc[np.isnan(landing) | (calibration["day"].to_numpy() < landing)]
    last_row = in_trajectory.groupby("sid").tail(1).set_index("sid")
    summary["last_traj_day"] = last_row["day"]
    summary["last_traj_hf"] = last_row["health_factor"]
    summary["last_traj_state"] = last_row["state"]
    summary["last_traj_debt_usd"] = last_row["total_debt_usd"]

    summary["exit_reason"] = np.where(
        absorbed,
        summary["type"],
        np.where(summary["last_day"] == window_last, "censored_window_end", "censored_filter_exit"),
    )
    summary["final_state"] = np.select(
        [summary["type"] == "S1_repay", summary["type"].isin(["S7_hf", "S7_liquidation_call"])],
        ["S1", "S7"],
        default=calibration.groupby("sid").tail(1).set_index("sid")["state"].reindex(summary.index),
    )
    summary["event_day"] = np.where(absorbed, summary["landing"], summary["last_day"]).astype("int64")
    summary["is_late_entrant"] = summary["first_day"] > window_first
    return summary


def counted_transitions(
    trajectories: dict[str, pd.DataFrame], summary: pd.DataFrame, window_last: int = T_IDX
) -> pd.DataFrame:
    """Calibration transitions: from transient observations, before the first absorption of their spell.

    ``summary`` only needs the ``landing`` day of the first absorption of each spell (indexed by ``sid``).
    A transition counts when its landing day is <= ``window_last``.
    """
    obs = trajectories["obs"]
    landing = summary["landing"].reindex(obs["sid"]).to_numpy()
    before_absorption = np.isnan(landing) | (obs["day"].to_numpy() < landing)
    counted = (
        obs["outcome"].isin(["S7_hf", "S7_liquidation_call", "S1_repay", "transient"])
        & (obs["day"] + 1 <= window_last)
        & before_absorption
    )
    transitions = obs.loc[counted, ["scenario", "user_id", "wid", "sid", "profile", "date", "day", "state", "next_state"]].copy()
    transitions["next_date"] = transitions["date"] + pd.Timedelta(1, unit="D")
    transitions["transition_pair"] = transitions["state"] + " -> " + transitions["next_state"]
    return transitions.reset_index(drop=True)


def run_chain(
    panel: pd.DataFrame, window_first: int = CAL_START_IDX, window_last: int = T_IDX, full_summary: bool = True
) -> dict:
    """Sections 7 and 8 end to end for any observation panel (used by the sensitivities and the window selection of Part E).

    The chain is calibrated on the days [window_first, window_last] of ``panel``: events before ``window_first``
    are ignored, and a transition counts when it lands on a day <= ``window_last``. The defaults are the production
    window [t - CALIBRATION_DAYS, t]. With ``full_summary = False`` the per-spell summary is replaced by the first
    absorption of each spell (the only part the transitions need), which is much faster.
    """
    trajectories = build_trajectories(assign_day_states(panel, window_first))
    if full_summary:
        summary = summarise_wallets(trajectories, window_first, window_last)
    else:
        summary = first_absorption(trajectories["events"], window_first, window_last)
    return {"traj": trajectories, "summary": summary, "transitions": counted_transitions(trajectories, summary, window_last)}


chain = run_chain(pure_panel)  # production window [t - 30, t]; the days (t, t + 30] stay in the trajectories for the OOT outcome

wallet_summary = chain["summary"]
markov_transitions_df = chain["transitions"]

# Observations that belong to a trajectory: calibration days up to (and including) the absorbing landing day.
obs_all = chain["traj"]["obs"]
hit_landing = wallet_summary["landing"].reindex(obs_all["sid"]).to_numpy()
hit_type = wallet_summary["type"].reindex(obs_all["sid"]).to_numpy(dtype=object)
in_calibration = obs_all["day"].to_numpy() <= T_IDX
after_hit = in_calibration & (obs_all["day"].to_numpy() > hit_landing)
assert not (after_hit & (hit_type == "S1_repay")).any(), "Observations left in a spell after its S1."
markov_states_df = obs_all.loc[in_calibration & ~after_hit].copy()
n_post_s7_days = int(after_hit.sum())  # S7 closes the wallet: later observations are ignored
n_post_s7_wallets = int(obs_all.loc[after_hit, "wid"].nunique())
n_new_spells = int((wallet_summary["spell"] > 0).sum())

events_cal = chain["traj"]["events"]
print("Absorbing events by type, calibration window (all events, before keeping the first per spell):")
print(events_cal.loc[events_cal["landing"] <= T_IDX, "type"].value_counts().to_string())
print()
print(
    f"Pure wallets observed in [t-30, t]: {wallet_summary['wid'].nunique():,}; spells (trajectories): {len(wallet_summary):,} "
    f"({n_new_spells:,} opened by a wallet that repaid and borrowed again)"
)
print(f"Valid daily transitions (N): {len(markov_transitions_df):,}")
print(f"Wallet-days after an S7, ignored (the wallet is not followed again): {n_post_s7_days:,} ({n_post_s7_wallets:,} wallets re-enter the filter after S7)")
print(
    "Spells whose first observation is already S7 (no entry transition): "
    f"{int(((wallet_summary['first_day'] == wallet_summary['landing']) & wallet_summary['type'].notna()).sum()):,}"
)
print()
for pair in ("S2 -> S1", "S5 -> S6", "S5 -> S7", "S6 -> S7"):
    n_pair = int((markov_transitions_df["transition_pair"] == pair).sum())
    print(f"  {pair}: {n_pair:,}")

zombie = markov_transitions_df["state"].isin(ABSORBING_STATES)
print(f"Transitions out of absorbing states (should be 0): {int(zombie.sum()):,}")

# %% [markdown]
# ## 9. Sample size and informative censoring
#
# Cross-sectional `state` counts (wallet-days that belong to a trajectory), the `exit_reason` of every spell, and the empirical $t \to t+1$ pair counts ($\mathbf{N}$) are reported **separately** for each market regime (`baseline_mar2024`, `stress_aug2024`) and collateral profile (A, B), before assembling the transition matrices. The cell also asserts the rules of Section 8 against the raw events:
#
# - `exit_reason` counts (one per spell) add up to the number of spells, and the spells belong to the pure wallets;
# - no transition spans more than one day, and no transition leaves an absorbing state or follows the first absorption;
# - no `censored_filter_exit` wallet ends in `S1`;
# - `S1` only after an observed repayment and `S7` only with $HF \le 1$ or a `liquidationCall` (no contaminated exits).
#
# **Informative-censoring check.** If wallets left the filter *because* they were close to liquidation, ignoring them would bias $\mathbf{P}$. The table compares the Health Factor of the last observation of `censored_filter_exit` wallets with the other exit reasons (for absorbed wallets: the last observation before the event) and tests it against `censored_window_end` with a Kolmogorov-Smirnov test. `exit_detail` shows what happened to a filter-exit wallet on the day after its last observation. **How to read it:** the Health Factor at the last observation describes the wallet *before* it left, so a high value (or a small KS statistic) does not show that the exit is uninformative: a wallet can change its collateral mix or fall below the minimum debt and be liquidated or repay afterwards. The check is a first look; the evidence on the censoring is Section 9.6, which follows the outcomes of the day-1 wallets after they leave the filter.

# %%
def ks_two_sample(first: pd.Series, second: pd.Series) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and its asymptotic p-value (``scipy.special`` only)."""
    a, b = np.sort(first.to_numpy(dtype=float)), np.sort(second.to_numpy(dtype=float))
    grid = np.concatenate([a, b])
    gap = np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))
    statistic = float(gap.max())
    effective_n = np.sqrt(len(a) * len(b) / (len(a) + len(b)))
    return statistic, float(kolmogorov(effective_n * statistic))


print("=== Current-state distribution by scenario and profile (wallet-days in a trajectory) ===")
for (scenario, profile), block in markov_states_df.groupby(["scenario", "profile"], sort=False):
    n_wallets = block["user_id"].nunique()
    print(f"\n{SCENARIO_LABEL.get(scenario, scenario)} | Profile {profile}  (n_rows={len(block):,}, n_wallets={n_wallets:,})")
    print(block["state"].value_counts().reindex(STATE_ORDER[1:]).fillna(0).astype(int).to_string())

# --- exit_reason counts ---------------------------------------------------------------------------
segment_index = pd.MultiIndex.from_product([SCENARIO_PRINT_ORDER, PROFILE_PRINT_ORDER], names=["scenario", "profile"])
exit_table = (
    wallet_summary.groupby(["scenario", "profile", "exit_reason"])
    .size()
    .unstack("exit_reason")
    .reindex(index=segment_index, columns=EXIT_REASONS)
    .fillna(0)
    .astype(int)
)
exit_table["total_spells"] = exit_table.sum(axis=1)
exit_table.insert(0, "wallets", wallet_summary.groupby(["scenario", "profile"])["wid"].nunique().reindex(segment_index, fill_value=0))
print("\n=== exit_reason counts (one row per spell observed in [t-30, t]; a spell is a wallet's trajectory) ===")
display(exit_table)

n_pure_wallets = pure_panel.loc[pure_panel["day"] <= T_IDX].groupby(["scenario", "profile"])["wid"].nunique()
n_pure_spells = chain["traj"]["obs"].loc[lambda frame: frame["day"] <= T_IDX].groupby(["scenario", "profile"])["sid"].nunique()
assert (exit_table["wallets"].to_numpy() == n_pure_wallets.reindex(segment_index, fill_value=0).to_numpy()).all(), (
    "The spells do not cover the pure wallets."
)
assert (exit_table["total_spells"].to_numpy() == n_pure_spells.reindex(segment_index, fill_value=0).to_numpy()).all(), (
    "exit_reason counts do not add up to the number of spells."
)

# --- audits against the raw events ----------------------------------------------------------------
assert ((markov_transitions_df["next_date"] - markov_transitions_df["date"]).dt.days == 1).all(), "Transition with delta > 1 day."
assert not markov_transitions_df["state"].isin(ABSORBING_STATES).any(), "Transition out of an absorbing state."
assert markov_transitions_df["state"].isin(TRANSIENT_STATES).all()
first_landing = wallet_summary["landing"].reindex(markov_transitions_df["sid"]).to_numpy()
assert (np.isnan(first_landing) | (markov_transitions_df["day"].to_numpy() < first_landing)).all(), "Transition after the first absorption."

# Independent check of consecutive days: every transient -> transient pair is two rows one calendar day apart.
transient_pairs = markov_transitions_df.loc[~markov_transitions_df["next_state"].isin(ABSORBING_STATES)]
check = transient_pairs.merge(
    day_states[["scenario", "user_id", "date", "state"]].rename(columns={"date": "next_date", "state": "state_on_next_date"}),
    on=["scenario", "user_id", "next_date"],
    how="left",
)
assert (check["state_on_next_date"] == check["next_state"]).all(), "A transient transition does not match the next-day observation."
assert not wallet_summary.loc[wallet_summary["exit_reason"] == "censored_filter_exit", "final_state"].eq("S1").any()
assert wallet_summary.loc[wallet_summary["exit_reason"].str.startswith("censored"), "final_state"].isin(TRANSIENT_STATES).all()

absorbed_wallets = wallet_summary.loc[wallet_summary["type"].notna()].copy()
absorbed_wallets["event_date"] = absorbed_wallets["scenario"].map(DAY0_DATE) + pd.to_timedelta(absorbed_wallets["event_day"], unit="D")
origin_date = absorbed_wallets["event_date"] - pd.Timedelta(1, unit="D")


def has_event(frame: pd.DataFrame, wallets: pd.DataFrame, origin_dates: pd.Series, day_offset: int) -> pd.Series:
    """Whether each wallet has a raw event dated ``origin_date + day_offset`` (checked on the raw event table)."""
    keys = set(zip(frame["scenario"], frame["user_id"], frame["date"]))
    wanted = zip(wallets["scenario"], wallets["user_id"], origin_dates + pd.Timedelta(day_offset, unit="D"))
    return pd.Series([item in keys for item in wanted], index=wallets.index)


landing_keys = absorbed_wallets["wid"].to_numpy().astype("int64") * DAY_STRIDE + absorbed_wallets["landing"].to_numpy().astype("int64")
snapshot_debt, in_snapshot = lookup_snapshot(UD_DEBT, landing_keys)
snapshot_hf, _ = lookup_snapshot(UD_HF, landing_keys)
s1_rows = absorbed_wallets["type"] == "S1_repay"
s7_hf_rows = absorbed_wallets["type"] == "S7_hf"
s7_liq_rows = absorbed_wallets["type"] == "S7_liquidation_call"

s1_ok = has_event(repays, absorbed_wallets, origin_date, REPAY_DAY_OFFSET) & (
    ~in_snapshot | (np.nan_to_num(snapshot_debt, nan=0.0) <= DUST_DEBT_USD)
)
assert s1_ok[s1_rows].all(), "S1 without an observed repayment that leaves the debt at dust."
assert (snapshot_hf[s7_hf_rows.to_numpy()] <= LIQUIDATION_HF_THRESHOLD).all(), "S7_hf with HF > 1."
assert has_event(liquidation_calls, absorbed_wallets, origin_date, LIQUIDATION_DAY_OFFSET)[s7_liq_rows].all(), (
    "S7_liquidation_call without a liquidationCall."
)
print(
    f"\nAudits passed: {int(s1_rows.sum()):,} S1 spells with an observed repay, {int(s7_hf_rows.sum()):,} S7_hf with HF <= 1, "
    f"{int(s7_liq_rows.sum()):,} S7_liquidation_call with a liquidationCall; 0 contaminated exits."
)

# --- informative censoring ------------------------------------------------------------------------
exit_rows = wallet_summary.loc[wallet_summary["exit_reason"] == "censored_filter_exit"]
next_key = exit_rows["wid"].to_numpy().astype("int64") * DAY_STRIDE + exit_rows["last_day"].to_numpy().astype("int64") + 1
debt_after, present_after = lookup_snapshot(UD_DEBT, next_key)
exit_detail = pd.Series(
    np.select(
        [~present_after, debt_after <= DUST_DEBT_USD, debt_after < MIN_DEBT_USD],
        ["vanished_no_event", "dust_debt_no_repay_event", "below_min_debt"],
        default="profile_or_label_change",
    ),
    index=exit_rows.index,
    name="exit_detail",
)
print("\n=== What happens to a censored_filter_exit wallet on the day after its last observation ===")
display(exit_detail.groupby([exit_rows["scenario"], exit_rows["profile"], exit_detail]).size().unstack(fill_value=0))

hf_quantiles = (
    wallet_summary.groupby(["scenario", "profile", "exit_reason"])["last_traj_hf"]
    .describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]]
    .round(3)
)
print("\n=== Health Factor of the last observation in the trajectory, by exit_reason ===")
display(hf_quantiles)

ks_records = []
for scenario_key, _ in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        block = wallet_summary.loc[(wallet_summary["scenario"] == scenario_key) & (wallet_summary["profile"] == profile)]
        exits = block.loc[block["exit_reason"] == "censored_filter_exit", "last_traj_hf"].dropna()
        stays = block.loc[block["exit_reason"] == "censored_window_end", "last_traj_hf"].dropna()
        record = {"scenario": scenario_key, "profile": profile, "n_filter_exit": len(exits), "n_window_end": len(stays)}
        if len(exits) >= 5 and len(stays) >= 5:
            ks_statistic, ks_p_value = ks_two_sample(exits, stays)
            record.update(
                median_filter_exit=exits.median(), median_window_end=stays.median(), ks_statistic=ks_statistic, ks_p_value=ks_p_value
            )
        ks_records.append(record)
print("\nKolmogorov-Smirnov: HF at filter exit versus HF of wallets still transient on t")
display(pd.DataFrame(ks_records).set_index(["scenario", "profile"]).round(4))

# --- transition pair counts -----------------------------------------------------------------------
transition_counts = (
    markov_transitions_df.groupby(["scenario", "profile", "transition_pair"], sort=False).size().rename("n").reset_index()
)

print("\n=== Daily transition pairs by scenario and profile (empirical N) ===")
for scenario in SCENARIO_PRINT_ORDER:
    scenario_label = SCENARIO_LABEL[scenario]
    print(f"\n-------- {scenario_label} --------")
    for profile in PROFILE_PRINT_ORDER:
        block = transition_counts.loc[
            (transition_counts["scenario"] == scenario) & (transition_counts["profile"] == profile)
        ].sort_values("n", ascending=False)
        n_total = int(block["n"].sum())
        print(f"\n{scenario_label} | Profile {profile}  (N={n_total:,})")
        if block.empty:
            print("  (no transitions)")
            continue
        pair_counts = block.set_index("transition_pair")["n"]
        print(pair_counts.to_string())
        for critical_pair in ("S5 -> S6", "S6 -> S7", "S5 -> S7", "S2 -> S1"):
            print(f"  focus {critical_pair}: {int(pair_counts.get(critical_pair, 0)):,}")

print("\n=== Transition-pair counts grouped by scenario, profile, and pair ===")
transition_counts_display = transition_counts.sort_values(["scenario", "profile", "n"], ascending=[True, True, False]).reset_index(drop=True)
display(transition_counts_display)
print("\nTotal empirical transitions N by scenario and profile:")
print(
    markov_transitions_df.groupby(["scenario", "profile"])
    .size()
    .rename("N")
    .reindex(pd.MultiIndex.from_product([SCENARIO_PRINT_ORDER, PROFILE_PRINT_ORDER], names=["scenario", "profile"]))
    .fillna(0)
    .astype(int)
    .to_string()
)

# %% [markdown]
# ### 9.1 Diagnostic: S7 outcomes without an entry transition in N
#
# The in-sample backtest of Section 18 reads the calibration outcome of the day-1 cohort (`final_state`), whereas $\mathbf{N}$ counts only transitions between two consecutive observed days. The two can disagree. In the full baseline run the profile-B day-1 cohort has wallets with `final_state = S7`, yet the profile-B matrix has no transition into `S7`. The cell classifies every spell that ends in `S7` by whether $\mathbf{N}$ sees its entry and, if not, by what the wallet looked like on the **origin day** (the day before the landing day). Two mechanisms produce an `S7` without an entry transition:
#
# 1. **The spell starts already in `S7`** (HF $\le 1$ on its first observed day, or a liquidation that precedes its first observation): there is no origin observation (Section 8).
# 2. **The origin day is not an observation of the wallet.** The `liquidationCall` trigger is attached to the landing observation through the wallet's events whether or not the wallet was in the profile filter on the origin day (Section 7), while $\mathbf{N}$ needs two consecutive observed days (Section 8). A wallet that is outside the filter on the origin day (no position, debt under the minimum or not in stablecoins, the other profile label, a collateral mix that matches neither profile) and is back in the filter on the landing day closes its spell in `S7` without a transition. In the full baseline run (checked on the raw positions) the one profile-B day-1 wallet that ends in `S7` through a `liquidationCall` is of this type: it held LINK against USDT on day 1, added WETH until it was about half of the collateral, so it was neither A nor B when it was liquidated on 2024-03-05; the liquidation seized WETH and the wallet was a profile-B wallet again, already in `S7`, on 2024-03-06. The other two profile-B wallets are of the first type (HF $\le 1$ on day 1, debts under USD 1,000).
#
# This is a consequence of the rules, not an implementation error: such outcomes count in the day-1 cohort and never enter $\mathbf{N}$ or the PD (Section 9.3 reconciles these counts with the arrivals counted in $\mathbf{N}$ and with the wallets observed in `S7` on $t$). The in-sample backtest should therefore report them separately or leave them out of the observed `S7` count.

# %%
S7_TYPES = ["S7_hf", "S7_liquidation_call"]
S7_REASON_TEXT = {
    "entry_transition_in_N": "counted in N: the wallet was observed in a transient state on the origin day",
    "first_observation_is_S7": "the spell starts already in S7 (no origin observation)",
    "origin_day_not_in_snapshot": "the wallet has no position in the snapshot of the origin day",
    "origin_debt_below_min": "the debt on the origin day is under MIN_DEBT_USD",
    "origin_debt_not_stablecoin": "the debt on the origin day is not 100% in stablecoins",
    "origin_other_profile_label": "on the origin day the wallet shows the other profile label",
    "origin_collateral_mix_outside_profile": "on the origin day the collateral mix matches neither profile (dominance under 85% or a disallowed asset)",
    "origin_in_panel_UNEXPECTED": "the origin day is in the panel but no transition was counted (should not happen)",
}

s7_spells = wallet_summary.loc[wallet_summary["type"].isin(S7_TYPES)].copy()
s7_spells["landing"] = s7_spells["landing"].astype("int64")  # landing day of a spell that ends in S7
entry_sids = markov_transitions_df.loc[markov_transitions_df["next_state"] == "S7", "sid"].unique()
entry_in_n = s7_spells.index.isin(entry_sids)

# State of the wallet in the all-borrowers snapshot on the origin day (the day before the landing day).
origin_keys = s7_spells["wid"].to_numpy().astype("int64") * DAY_STRIDE + s7_spells["landing"].to_numpy().astype("int64") - 1
snapshot_columns = ["total_debt_usd", "stable_debt_usd", "is_profile_a", "is_profile_b", "eth_share", "high_risk_share"]
origin = user_day.set_index("key")[snapshot_columns].reindex(origin_keys)
origin.index = s7_spells.index

in_snapshot = origin["total_debt_usd"].notna().to_numpy()
origin_debt = origin["total_debt_usd"].to_numpy(dtype=float)
origin_stable_debt = origin["stable_debt_usd"].to_numpy(dtype=float)
is_wallet_a = s7_spells["profile"].to_numpy() == "A"
own_label = np.where(is_wallet_a, origin["is_profile_a"].eq(True), origin["is_profile_b"].eq(True))
other_label = np.where(is_wallet_a, origin["is_profile_b"].eq(True), origin["is_profile_a"].eq(True))
first_observation_is_s7 = (s7_spells["first_day"] == s7_spells["landing"]).to_numpy()

s7_spells["entry_class"] = np.select(
    [
        entry_in_n,
        first_observation_is_s7,
        ~in_snapshot,
        origin_debt < MIN_DEBT_USD,
        origin_stable_debt < origin_debt * (1.0 - STABLE_DEBT_TOLERANCE),
        other_label & ~own_label,
        ~own_label,
    ],
    [
        "entry_transition_in_N",
        "first_observation_is_S7",
        "origin_day_not_in_snapshot",
        "origin_debt_below_min",
        "origin_debt_not_stablecoin",
        "origin_other_profile_label",
        "origin_collateral_mix_outside_profile",
    ],
    default="origin_in_panel_UNEXPECTED",
)
s7_spells["origin_debt_usd"] = origin["total_debt_usd"]
s7_spells["origin_eth_share"] = origin["eth_share"]
s7_spells["origin_uni_link_share"] = origin["high_risk_share"]

print("Spells that end in S7 (calibration window), by segment and by what N sees:")
display(pd.crosstab([s7_spells["scenario"], s7_spells["profile"]], s7_spells["entry_class"]))

detail_columns = [
    "scenario", "profile", "user_id", "first_day", "landing", "type", "entry_class",
    "origin_debt_usd", "origin_eth_share", "origin_uni_link_share",
]  # fmt: skip
no_entry_day1 = s7_spells.loc[(s7_spells["first_day"] == CAL_START_IDX) & (s7_spells["entry_class"] != "entry_transition_in_N"), detail_columns]
print(f"\nDay-1 cohort wallets that end in S7 without an entry transition in N: {len(no_entry_day1):,}")
if len(no_entry_day1):
    display(no_entry_day1.round(3).reset_index(drop=True))

n_into_s7 = markov_transitions_df.loc[markov_transitions_df["next_state"] == "S7"].groupby(["scenario", "profile"]).size()
print("\nExplanation by segment (S7 outcomes that N does not see):")
for (scenario_key, profile), block in s7_spells.groupby(["scenario", "profile"]):
    unseen = block.loc[block["entry_class"] != "entry_transition_in_N"]
    if unseen.empty:
        continue
    print(
        f"  {SCENARIO_LABEL[scenario_key]} | Profile {profile}: {len(block)} spell(s) end in S7, N has "
        f"{int(n_into_s7.get((scenario_key, profile), 0))} transition(s) into S7; {len(unseen)} S7 outcome(s) without an entry transition:"
    )
    for reason_name, count in unseen["entry_class"].value_counts().items():
        print(f"      {count} x {reason_name}: {S7_REASON_TEXT[reason_name]}")
n_unexpected = int((s7_spells["entry_class"] == "origin_in_panel_UNEXPECTED").sum())
print(f"\nS7 spells whose origin day is in the panel but have no counted transition (should be 0): {n_unexpected}")
print(
    "Why: a liquidationCall marks S7 on the landing observation whether or not the wallet was in the profile filter on the origin day, "
    "while N needs two consecutive observed days. These outcomes count in the day-1 cohort (Section 18) but never in N or the PD."
)

# %% [markdown]
# ### 9.2 Auxiliary credibility classes: chains and class sizes
#
# The auxiliary panel of Section 6.1 goes through the **same machinery** as the pure A and B panel: `run_chain` with the production window $[t-30, t]$ (Sections 7-8: the same `S7` and `S1` rules, the same spells, the same censoring, the same rule of transitions between consecutive observed days). A chain acts wallet by wallet, so the three classes run together in one call and `profile` tells them apart. The A and B chain of Section 8 (`chain`, `markov_transitions_df`) is not recomputed.
#
# **Class sizes (pre-registered minimum).** For every class and scenario the table reports the wallets observed on $t$ (`wallets_on_t`), the wallets observed in $[t-30, t]$, the calibration transitions and the arrivals in `S7`. The pre-registered minimum is `MIN_CLASS_WALLETS_ON_T` = 50 wallets on $t$ per class and scenario: it is **asserted on full runs only**; the development sample has about 30 wallets per auxiliary class, so a sample run prints a warning instead.
#
# **AAVE into GOV.** The pre-registered rule says that AAVE is merged into GOV if it does not reach the minimum. `AAVE_GOV_MERGE_MODE = "auto"` applies it on a full run when AAVE is under the minimum in either scenario (one class structure for both scenarios); on a sample run `"auto"` keeps the five classes so that they can be exercised, and `"always"` / `"never"` override it. The merge only relabels the AAVE transitions as `GOV` (the chains do not depend on the label), and `ACTIVE_CLASSES` lists the classes left. The size table is always shown before the merge.

# %%
aux_chain = run_chain(aux_panel_df)  # production window [t - 30, t], as the A and B chain
aux_wallet_summary = aux_chain["summary"]
aux_transitions_df = aux_chain["transitions"]
assert set(aux_transitions_df["profile"]) <= set(AUX_CLASSES)
assert not aux_transitions_df["state"].isin(ABSORBING_STATES).any(), "Transition out of an absorbing state."
assert ((aux_transitions_df["next_date"] - aux_transitions_df["date"]).dt.days == 1).all(), "Transition with delta > 1 day."
aux_first_landing = aux_wallet_summary["landing"].reindex(aux_transitions_df["sid"]).to_numpy()
assert (np.isnan(aux_first_landing) | (aux_transitions_df["day"].to_numpy() < aux_first_landing)).all(), "Transition after the first absorption."


def class_size_table() -> pd.DataFrame:
    """Wallets on t, wallets in the window, transitions and S7 arrivals of every class and scenario (A and B included)."""
    rows = []
    for scenario_key, scenario_label in SCENARIO_KEYS:
        for credibility_class in CREDIBILITY_CLASSES:
            if credibility_class in PROFILE_KEYS:
                panel, transitions = pure_panel, markov_transitions_df
            else:
                panel, transitions = aux_panel_df, aux_transitions_df
            in_class = panel["scenario"].eq(scenario_key) & panel["profile"].eq(credibility_class)
            own = transitions.loc[transitions["scenario"].eq(scenario_key) & transitions["profile"].eq(credibility_class)]
            rows.append(
                {
                    "scenario": scenario_label,
                    "credibility_class": credibility_class,
                    "wallets_on_t": int(panel.loc[in_class & (panel["day"] == T_IDX), "wid"].nunique()),
                    "wallets_in_window": int(panel.loc[in_class & (panel["day"] <= T_IDX), "wid"].nunique()),
                    "transitions": len(own),
                    "s7_arrivals": int((own["next_state"] == "S7").sum()),
                }
            )
    return pd.DataFrame(rows).set_index(["scenario", "credibility_class"])


class_sizes = class_size_table()
print("Class sizes in the calibration window [t-30, t] (before any merge):")
display(class_sizes)

# A and B: the table agrees with the spells of Section 9.
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        assert class_sizes.loc[(scenario_label, profile), "wallets_in_window"] == exit_table.loc[(scenario_key, profile), "wallets"]
        assert class_sizes.loc[(scenario_label, profile), "transitions"] == int(
            (markov_transitions_df["scenario"].eq(scenario_key) & markov_transitions_df["profile"].eq(profile)).sum()
        )

# Pre-registered minimum and AAVE -> GOV rule.
wallets_on_t = class_sizes["wallets_on_t"].unstack("scenario").reindex(index=CREDIBILITY_CLASSES, columns=list(SCENARIO_LABEL.values()))
aave_below_minimum = bool((wallets_on_t.loc["AAVE"] < MIN_CLASS_WALLETS_ON_T).any())
AAVE_MERGED_INTO_GOV = {"always": True, "never": False, "auto": aave_below_minimum and not IS_SAMPLE_RUN}[AAVE_GOV_MERGE_MODE]
ACTIVE_CLASSES = [name for name in CREDIBILITY_CLASSES if not (AAVE_MERGED_INTO_GOV and name == "AAVE")]
CLASS_RELABEL = {"AAVE": "GOV"} if AAVE_MERGED_INTO_GOV else {}
aux_class_transitions_df = aux_transitions_df.assign(profile=aux_transitions_df["profile"].replace(CLASS_RELABEL))

effective_on_t = wallets_on_t.copy()
if AAVE_MERGED_INTO_GOV:
    effective_on_t.loc["GOV"] = effective_on_t.loc["GOV"] + effective_on_t.loc["AAVE"]  # disjoint wallets
    effective_on_t = effective_on_t.drop(index="AAVE")
too_small = {
    (credibility_class, scenario_label): int(effective_on_t.loc[credibility_class, scenario_label])
    for credibility_class in effective_on_t.index
    for scenario_label in effective_on_t.columns
    if effective_on_t.loc[credibility_class, scenario_label] < MIN_CLASS_WALLETS_ON_T
}
print(
    f"Minimum {MIN_CLASS_WALLETS_ON_T} wallets on t per class and scenario; AAVE below it in some scenario: {aave_below_minimum}; "
    f"AAVE merged into GOV: {AAVE_MERGED_INTO_GOV} (mode '{AAVE_GOV_MERGE_MODE}'); active classes: {ACTIVE_CLASSES}"
)
if too_small:
    for (credibility_class, scenario_label), size in too_small.items():
        print(f"  WARNING: {credibility_class} has {size} wallets on t in {scenario_label} (< {MIN_CLASS_WALLETS_ON_T}).")
    if IS_SAMPLE_RUN:
        print("  Sample run: the minimum is not asserted (the sample has about 30 wallets per auxiliary class).")
if not IS_SAMPLE_RUN:
    assert not too_small, f"Pre-registered minimum of {MIN_CLASS_WALLETS_ON_T} wallets on t not met: {too_small}"

# %% [markdown]
# ### 9.3 Composition and reconciliation of the S7 event
#
# **What S7 is.** `S7` is a composite event, *liquidation or eligibility for liquidation*: the wallet shows $HF \le 1$ in the snapshot that ends the interval, or a `liquidationCall` was executed on it in that interval (Section 7). The two pieces of evidence are different: a position that crosses $HF = 1$ is liquidated within minutes and the snapshot of the next day may already show the restored $HF$, so the `liquidationCall` is often the only trace; the other way round, a snapshot with $HF \le 1$ and no event is a position that was eligible and left open. `s7_trigger` (Section 7) gives priority to $HF$, so a wallet that has both pieces of evidence is labelled `S7_hf`. The table below rebuilds the three groups from the underlying flags (not from `s7_trigger`):
#
# - `only_hf`: $HF \le 1$ on the landing snapshot and no `liquidationCall` dated on the origin day;
# - `only_liq`: a `liquidationCall` dated on the origin day and $HF > 1$ on the landing snapshot;
# - `both`: $HF \le 1$ on the landing snapshot and a `liquidationCall` on the origin day.
#
# The arrivals are the transitions into `S7` counted in $\mathbf{N}$ (`transition_in_N`) and, apart, the spells whose first observation is already `S7` (`first_observation_is_S7`, which have no entry transition). The debt is the total debt of the origin observation (of the observation itself for a first observation). The 30-day PD of the chain is the probability of the **first arrival** at this event: it is not the probability that the protocol ends with bad debt. Making `S7` absorbing is a convention to study that first arrival: a partial liquidation may leave the position open, and the chain stops following it by design (the loss given the event is the subject of the LGD, notebooks 03 and 04).
#
# **Reconciliation of the counts.** A reader meets several numbers that look alike and are different objects. For each A and B segment the second table lists them: the transitions into `S7` counted in $\mathbf{N}$ (one per spell at most); the spells that end in `S7`, and among them those without an entry transition (the classes of Section 9.1); the day-1 cohort wallets that end in `S7` (those already in `S7` on $t-30$ are not at risk and are reported apart); the wallets observed in `S7` on the snapshot of $t$; and the distinct wallets that are in `S7` by `liquidationCall` in the day-1 cohort or on $t$ (the union of the two lists). The last columns give the identity that links the first count with the union: the entries counted in $\mathbf{N}$ by `liquidationCall` are those whose wallet is in the union plus the late entrants that were liquidated inside the window and are not in `S7` on $t$; the union holds, in addition, the wallets whose first observation is already `S7`. The third table gives the day on which the `S7` of the at-risk day-1 cohort lands, in days before $t$: landing on the snapshot of $t$ (0 days) means that the liquidation event is dated $t-1$.

# %%
cal_obs = chain["traj"]["obs"].loc[lambda frame: frame["day"] <= T_IDX]  # calibration days only
aux_cal_obs = aux_chain["traj"]["obs"].loc[lambda frame: frame["day"] <= T_IDX]
S7_ARRIVAL_GROUPS = ["only_hf", "only_liq", "both"]


def s7_flag_group(hf_at_or_below_1: np.ndarray, liquidation_call: np.ndarray) -> np.ndarray:
    """Group of an S7 arrival from the two underlying flags (``s7_trigger`` would give priority to HF)."""
    return np.select(
        [hf_at_or_below_1 & liquidation_call, hf_at_or_below_1 & ~liquidation_call, ~hf_at_or_below_1 & liquidation_call],
        ["both", "only_hf", "only_liq"],
        default="neither",
    )


def s7_arrival_table(scenario_key: str, credibility_class: str) -> pd.DataFrame:
    """S7 arrivals of one class in [t-30, t]: the transitions counted in N and the spells whose first observation is S7.

    One row per arrival: ``kind``, ``user_id``, ``sid``, ``day`` (origin of a transition; the observation for a first observation),
    ``debt_usd`` (total debt of that observation), ``hf_le1`` (HF <= 1 on the landing snapshot), ``liq`` (a liquidationCall dated on
    the origin day) and ``group``. The flags come from the Health Factor and the event keys, and are checked against the outcome of
    Section 8 and the trigger of Section 7.
    """
    is_profile = credibility_class in PROFILE_KEYS
    transitions = markov_transitions_df if is_profile else aux_transitions_df  # auxiliary: before any AAVE -> GOV relabelling
    obs_class = (cal_obs if is_profile else aux_cal_obs).loc[lambda frame: frame["scenario"].eq(scenario_key) & frame["profile"].eq(credibility_class)]
    summary = wallet_summary if is_profile else aux_wallet_summary
    health = obs_class.set_index("key")["health_factor"]

    entries = transitions.loc[transitions["scenario"].eq(scenario_key) & transitions["profile"].eq(credibility_class) & transitions["next_state"].eq("S7")]
    origin = entries[["user_id", "sid", "day"]].merge(
        obs_class[["sid", "day", "key", "liq_in_interval", "outcome", "total_debt_usd"]], on=["sid", "day"], how="left", validate="one_to_one"
    )
    assert origin["key"].notna().all(), "A counted transition without its origin observation."
    keys = origin["key"].to_numpy().astype("int64")
    hf_le1 = health.reindex(keys + 1).to_numpy() <= 1.0  # NaN (not in the panel the next day) -> False
    liq = np.isin(keys, LIQ_ORIGIN_KEYS)
    assert (liq == origin["liq_in_interval"].to_numpy()).all()
    group = s7_flag_group(hf_le1, liq)
    assert (group != "neither").all(), "An S7 arrival with neither HF <= 1 nor a liquidationCall."
    assert (np.where(hf_le1, "S7_hf", "S7_liquidation_call") == origin["outcome"].to_numpy()).all(), "The flags and the outcome of Section 8 disagree."
    arrivals = [
        pd.DataFrame(
            {"kind": "transition_in_N", "user_id": origin["user_id"], "sid": origin["sid"], "day": origin["day"],
             "debt_usd": origin["total_debt_usd"], "hf_le1": hf_le1, "liq": liq, "group": group}
        )
    ]  # fmt: skip

    spells = summary.loc[summary["scenario"].eq(scenario_key) & summary["profile"].eq(credibility_class) & summary["type"].isin(S7_TYPES)]
    first = spells.loc[spells["first_day"] == spells["landing"], ["user_id", "first_day"]].rename_axis("sid").reset_index()
    if len(first):
        rows = first.merge(
            obs_class[["sid", "day", "key", "total_debt_usd", "health_factor", "s7_trigger"]],
            left_on=["sid", "first_day"], right_on=["sid", "day"], how="left", validate="one_to_one",
        )  # fmt: skip
        keys = rows["key"].to_numpy().astype("int64")
        hf_first = rows["health_factor"].to_numpy() <= 1.0
        liq_first = np.isin(keys - 1, LIQ_ORIGIN_KEYS) & (rows["day"].to_numpy() > CAL_START_IDX)  # the rule of assign_day_states
        group_first = s7_flag_group(hf_first, liq_first)
        assert (group_first != "neither").all()
        assert (np.where(hf_first, "S7_hf", "S7_liquidation_call") == rows["s7_trigger"].to_numpy()).all()
        arrivals.append(
            pd.DataFrame(
                {"kind": "first_observation_is_S7", "user_id": rows["user_id"], "sid": rows["sid"], "day": rows["day"],
                 "debt_usd": rows["total_debt_usd"], "hf_le1": hf_first, "liq": liq_first, "group": group_first}
            )
        )  # fmt: skip
    return pd.concat(arrivals, ignore_index=True)


s7_arrivals_by_class = {
    (scenario_key, credibility_class): s7_arrival_table(scenario_key, credibility_class)
    for scenario_key, _ in SCENARIO_KEYS
    for credibility_class in CREDIBILITY_CLASSES
}
composition_rows = []
for (scenario_key, credibility_class), arrivals in s7_arrivals_by_class.items():
    for kind in ("transition_in_N", "first_observation_is_S7"):
        block = arrivals.loc[arrivals["kind"] == kind]
        for group in S7_ARRIVAL_GROUPS + ["total"]:
            part = block if group == "total" else block.loc[block["group"] == group]
            composition_rows.append(
                {"scenario": scenario_key, "class": credibility_class, "kind": kind, "group": group, "n": len(part),
                 "share": len(part) / len(block) if len(block) else np.nan,
                 "median_debt_usd": float(part["debt_usd"].median()) if len(part) else np.nan}
            )  # fmt: skip
s7_composition = pd.DataFrame(composition_rows)
for kind in ("transition_in_N", "first_observation_is_S7"):
    block = s7_composition.loc[s7_composition["kind"] == kind]
    counts = block.pivot_table(index=["scenario", "class"], columns="group", values="n", sort=False)[S7_ARRIVAL_GROUPS + ["total"]].astype(int)
    debts = block.pivot_table(index=["scenario", "class"], columns="group", values="median_debt_usd", sort=False, dropna=False).reindex(columns=S7_ARRIVAL_GROUPS)
    print(f"S7 arrivals in [t-30, t], {kind}: counts and median origin debt (USD)")
    display(counts.join(debts.add_prefix("median debt, ").round(0)))
assert s7_composition.loc[(s7_composition["kind"] == "transition_in_N") & (s7_composition["group"] == "total"), "n"].sum() == int(
    (markov_transitions_df["next_state"] == "S7").sum() + (aux_transitions_df["next_state"] == "S7").sum()
), "The arrivals do not add up to the transitions into S7 of the five classes."

reconciliation_rows = []
landing_rows = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        arrivals = s7_arrivals_by_class[(scenario_key, profile)]
        entry = arrivals.loc[arrivals["kind"] == "transition_in_N"]
        seg_obs = cal_obs.loc[cal_obs["scenario"].eq(scenario_key) & cal_obs["profile"].eq(profile)]
        seg_summary = wallet_summary.loc[wallet_summary["scenario"].eq(scenario_key) & wallet_summary["profile"].eq(profile)]
        seg_spells = s7_spells.loc[s7_spells["scenario"].eq(scenario_key) & s7_spells["profile"].eq(profile)]
        day1 = seg_summary.loc[seg_summary["first_day"] == CAL_START_IDX]
        day1_state = seg_obs.loc[seg_obs["day"] == CAL_START_IDX].set_index("sid")["state"].reindex(day1.index)
        day1_s7 = day1.loc[day1["final_state"] == "S7"]
        at_t = seg_obs.loc[(seg_obs["day"] == T_IDX) & (seg_obs["state"] == "S7")]
        day1_liq = set(day1_s7.loc[day1_s7["type"] == "S7_liquidation_call", "user_id"])
        valuation_liq = set(at_t.loc[at_t["s7_trigger"] == "S7_liquidation_call", "user_id"])
        union = day1_liq | valuation_liq
        liq_entries = set(entry.loc[~entry["hf_le1"], "user_id"])
        reconciliation_rows.append(
            {
                "scenario": scenario_key, "profile": profile,
                "into S7 in N": len(entry),
                "spells ending in S7": len(seg_spells),
                "of them, without an entry transition": int((seg_spells["entry_class"] != "entry_transition_in_N").sum()),
                "day-1 cohort ending in S7": len(day1_s7),
                "of them, at risk on day 1": int(((day1["final_state"] == "S7") & (day1_state != "S7")).sum()),
                "wallets in S7 on t": int(at_t["user_id"].nunique()),
                "liquidationCall wallets, day-1 cohort or t": len(union),
                "N entries by liquidationCall in the union": len(liq_entries & union),
                "N entries by liquidationCall outside the union": len(liq_entries - union),
                "N entries with HF <= 1 on landing": int(entry["hf_le1"].sum()),
                "union without an entry transition": len(union - liq_entries),
            }
        )  # fmt: skip
        assert len(entry) == len(liq_entries & union) + len(liq_entries - union) + int(entry["hf_le1"].sum()), "The entries do not add up."
        at_risk = day1_s7.loc[(day1_state != "S7").reindex(day1_s7.index).to_numpy()]
        days_before_t = T_IDX - at_risk["landing"].astype(int)
        landing_rows.append(
            {
                "scenario": scenario_key, "profile": profile, "at-risk day-1 events": len(at_risk),
                "landing on the snapshot of t (%)": 100 * float((days_before_t == 0).mean()) if len(at_risk) else np.nan,
                "landing in the last 3 days (%)": 100 * float((days_before_t <= 2).mean()) if len(at_risk) else np.nan,
                "landing in the first 15 days (%)": 100 * float((days_before_t >= 15).mean()) if len(at_risk) else np.nan,
            }
        )  # fmt: skip
s7_reconciliation = pd.DataFrame(reconciliation_rows).set_index(["scenario", "profile"])
print("Reconciliation of the S7 counts of the A and B segments (all inside [t-30, t]):")
display(s7_reconciliation.T)
print("Landing of the S7 events of the at-risk day-1 cohort (the snapshot of t is day 0; an event dated t-1 lands there):")
display(pd.DataFrame(landing_rows).set_index(["scenario", "profile"]).round(1))

# %% [markdown]
# ### 9.4 Liquidation calls before t: collateral seized, debt covered and the snapshots around them
#
# The chain says *when* a wallet arrives at `S7`; the notebooks that measure the loss need to know *what happens in a liquidation*. This section describes the `liquidationCall` events dated in $[t-60, t-1]$ of each scenario (the loaded history plus the calibration window; **nothing dated $t$ or later is read**: the file is filtered in chunks and the filter is asserted) and exports them as observations, with no estimation.
#
# - **Valuation.** Each event seizes `collateral_amount` of the collateral asset and covers `principal_amount` of the debt asset. Both are valued with the **Aave oracle price of the event date** (the `*_price_usd` columns of the events extract are unreliable and are never read). The ratio seized / covered is about $1 + LB$ by construction: it measures the bonus paid to the liquidator, not a loss.
# - **Collateral group.** The group of the seized asset (`eth_core` includes the ETH liquid staking tokens, `wbtc`, `uni`, `link`; any other asset is `other`). An *observation* is a wallet, a day and a group: the calls of the same wallet, day and group are added up (`n_calls`, `seized_usd`, `covered_usd`).
# - **Snapshots around the event.** An event dated $d$ happens between the snapshot of $d$ (before) and the snapshot of $d+1$ (after; $d+1 \le t$ always holds because $d \le t-1$). Each observation carries the wallet's debt, collateral and HF before, the debt and collateral after, and whether the profile filter held on $d$ (`profile_ab_before`). `uncovered_flag` marks a wallet that still has debt above USD 1 after the liquidation with collateral below that debt, and `uncovered_usd = debt_after - collateral_after` is the debt left uncovered on $d+1$ (`loss_rate` = `uncovered_usd / debt_before`). These are observations of what the snapshots show, not an estimate of the loss given default: the snapshot of $d+1$ is taken up to a day after the event, and the position may have moved since.
# - **Daily risk set.** For each calendar day of $[t-60, t-1]$ and each group the cell counts the wallets at risk of a liquidation seizing that group (debt of at least `MIN_DEBT_USD` and at least USD 1 of the group in the snapshot of the day) and the wallets liquidated among them (`wallets_liquidated`: observations of the group with a snapshot before and at least USD 1 of the group before). This is the exposure that a model of the probability of liquidation per day and group needs.
#
# The cell builds two tables (`liquidation_observations_df`, `liquidation_daily_risk_df`) that Section 18 exports.

# %%
LIQUIDATION_GROUPS = ["eth_core", "wbtc", "uni", "link"]  # collateral groups with a market price in notebook 03; any other seized asset is "other"
LIQUIDATION_SYMBOL_GROUP = {symbol: group for symbol, group in SYMBOL_GROUP.items() if group in LIQUIDATION_GROUPS}
LIQUIDATION_MIN_GROUP_USD = 1.0  # a wallet "holds" a group above this value (risk set of the daily table)
LIQUIDATION_EVENT_COLUMNS = [
    "id", "date", "user_id", "collateral_symbol", "collateral_underlying_asset", "collateral_decimals",
    "principal_underlying_asset", "principal_decimals", "collateral_amount", "principal_amount",
]  # fmt: skip
LIQUIDATION_OBS_COLUMNS = [
    "scenario", "date", "user_id", "group", "n_calls", "collateral_symbols", "seized_usd", "covered_usd", "has_before", "has_after",
    "debt_before", "collateral_before", "hf_before", "debt_after", "collateral_after", "uncovered_flag", "uncovered_usd", "loss_rate",
    "profile_ab_before",
]  # fmt: skip


def assert_before_valuation(dates: pd.Series, scenario_key: str, what: str) -> None:
    """The liquidation tables hold only dates in [t - HISTORY_DAYS, t - 1]."""
    first, last = VALUATION_DATE[scenario_key] - pd.Timedelta(HISTORY_DAYS, unit="D"), VALUATION_DATE[scenario_key] - pd.Timedelta(1, unit="D")
    assert dates.empty or (dates.min() >= first and dates.max() <= last), f"{scenario_key}: {what} has dates outside [{first.date()}, {last.date()}]."


def load_liquidation_window(scenario_key: str, scenario_label: str) -> pd.DataFrame:
    """The liquidationCall events dated in [t - HISTORY_DAYS, t - 1], filtered chunk by chunk (nothing later is kept)."""
    first = VALUATION_DATE[scenario_key] - pd.Timedelta(HISTORY_DAYS, unit="D")
    last = VALUATION_DATE[scenario_key] - pd.Timedelta(1, unit="D")
    kept = []
    reader = pd.read_csv(
        RAW_DATA_DIR / scenario_label / "thegraph_events" / "liquidation_calls.csv",
        usecols=LIQUIDATION_EVENT_COLUMNS, dtype={"date": str, "collateral_amount": str, "principal_amount": str}, chunksize=100_000,
    )  # fmt: skip
    for chunk in reader:
        dates = pd.to_datetime(chunk["date"])
        part = chunk.loc[(dates >= first) & (dates <= last)].copy()
        part["date"] = dates.loc[part.index]
        kept.append(part)
    events = pd.concat(kept, ignore_index=True)
    assert_before_valuation(events["date"], scenario_key, "the liquidation events")
    events["collateral_amount"] = events["collateral_amount"].astype(float)
    events["principal_amount"] = events["principal_amount"].astype(float)
    events["user_id"] = events["user_id"].str.lower()
    return events


def value_liquidation_events(events: pd.DataFrame, scenario_key: str) -> pd.DataFrame:
    """Seized collateral and covered debt in USD, with the oracle price of the event date (``covered_usd`` is the principal)."""
    oracle = oracle_by_scenario[scenario_key]
    oracle = oracle.loc[oracle["date"].between(events["date"].min(), events["date"].max()), ["date", "underlying_asset", "price_usd"]].copy()
    oracle["underlying_asset"] = oracle["underlying_asset"].str.lower()
    work = events.assign(
        collateral_underlying_asset=events["collateral_underlying_asset"].str.lower(),
        principal_underlying_asset=events["principal_underlying_asset"].str.lower(),
    )  # fmt: skip
    work = work.merge(
        oracle.rename(columns={"underlying_asset": "collateral_underlying_asset", "price_usd": "collateral_price"}),
        on=["date", "collateral_underlying_asset"], how="left", validate="many_to_one",
    )  # fmt: skip
    work = work.merge(
        oracle.rename(columns={"underlying_asset": "principal_underlying_asset", "price_usd": "principal_price"}),
        on=["date", "principal_underlying_asset"], how="left", validate="many_to_one",
    )  # fmt: skip
    work["seized_usd"] = work["collateral_amount"] / 10.0 ** work["collateral_decimals"].astype(float) * work["collateral_price"]
    work["covered_usd"] = work["principal_amount"] / 10.0 ** work["principal_decimals"].astype(float) * work["principal_price"]
    work["group"] = work["collateral_symbol"].map(LIQUIDATION_SYMBOL_GROUP).fillna("other")
    return work.drop(columns=["collateral_price", "principal_price"])


def liquidation_observations(events: pd.DataFrame, scenario_key: str, scenario_label: str) -> pd.DataFrame:
    """One row per wallet, day and collateral group, crossed with the wallet's snapshots of d (before) and d + 1 (after)."""
    t = VALUATION_DATE[scenario_key]
    obs = (
        events.groupby(["user_id", "date", "group"], sort=True)
        .agg(n_calls=("id", "size"), seized_usd=("seized_usd", "sum"), covered_usd=("covered_usd", "sum"),
             collateral_symbols=("collateral_symbol", lambda symbols: "|".join(sorted(set(symbols)))))
        .reset_index()
    )  # fmt: skip
    obs.insert(0, "scenario", scenario_label)
    snapshots = user_day.loc[(user_day["scenario"] == scenario_key) & (user_day["date"] <= t)]  # the snapshot of t is the last one used
    assert snapshots["date"].max() <= t, "A snapshot after t."
    columns = ["user_id", "date", "total_debt_usd", "total_collateral_usd", "health_factor", "is_profile_a", "is_profile_b"]
    snapshots = snapshots[columns].assign(user_id=snapshots["user_id"].str.lower())
    before = snapshots.rename(columns={"total_debt_usd": "debt_before", "total_collateral_usd": "collateral_before", "health_factor": "hf_before",
                                       "is_profile_a": "profile_a_before", "is_profile_b": "profile_b_before"})  # fmt: skip
    after = snapshots[["user_id", "date", "total_debt_usd", "total_collateral_usd"]].rename(columns={"total_debt_usd": "debt_after", "total_collateral_usd": "collateral_after"})
    after = after.assign(date=after["date"] - pd.Timedelta(1, unit="D"))  # the snapshot of d + 1 is matched on d
    obs = obs.merge(before, on=["user_id", "date"], how="left", validate="many_to_one").merge(after, on=["user_id", "date"], how="left", validate="many_to_one")
    obs["has_before"] = obs["debt_before"].notna()
    obs["has_after"] = obs["debt_after"].notna()
    ends_with_debt = obs["debt_after"] > 1.0
    obs["uncovered_flag"] = (ends_with_debt & (obs["collateral_after"] < obs["debt_after"])).where(obs["has_after"], False)
    obs["uncovered_usd"] = np.where(obs["uncovered_flag"], obs["debt_after"] - obs["collateral_after"], 0.0)
    obs["loss_rate"] = np.where(obs["has_before"] & (obs["debt_before"] > 0), obs["uncovered_usd"] / obs["debt_before"].where(obs["debt_before"] > 0), np.nan)
    obs["profile_ab_before"] = obs["profile_a_before"].eq(True) | obs["profile_b_before"].eq(True)
    assert_before_valuation(obs["date"], scenario_key, "the observations")
    return obs


def liquidation_daily_risk(obs: pd.DataFrame, scenario_key: str, scenario_label: str) -> pd.DataFrame:
    """Wallets at risk and wallets liquidated by calendar day of [t - HISTORY_DAYS, t - 1] and collateral group."""
    t = VALUATION_DATE[scenario_key]
    days = pd.date_range(t - pd.Timedelta(HISTORY_DAYS, unit="D"), t - pd.Timedelta(1, unit="D"), freq="D")
    snapshots = user_day.loc[(user_day["scenario"] == scenario_key) & user_day["date"].isin(days) & (user_day["total_debt_usd"] >= MIN_DEBT_USD)]
    assert_before_valuation(snapshots["date"], scenario_key, "the risk-set snapshots")
    held = snapshots.assign(user_id=snapshots["user_id"].str.lower())
    parts = []
    for group in LIQUIDATION_GROUPS:
        at_risk = held.loc[held[f"{group}_usd"] >= LIQUIDATION_MIN_GROUP_USD].groupby("date").size().reindex(days, fill_value=0)
        block = obs.loc[obs["group"].eq(group) & obs["has_before"]].merge(
            held[["user_id", "date", f"{group}_usd"]].rename(columns={f"{group}_usd": "group_usd_before"}), on=["user_id", "date"], how="inner"
        )
        liquidated = block.loc[block["group_usd_before"] >= LIQUIDATION_MIN_GROUP_USD].groupby("date").size().reindex(days, fill_value=0)
        parts.append(pd.DataFrame({"scenario": scenario_label, "date": days, "group": group, "wallets_at_risk": at_risk.to_numpy(), "wallets_liquidated": liquidated.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


observation_parts, risk_parts, liquidation_checks = [], [], []
for scenario_key, scenario_label in SCENARIO_KEYS:
    liquidation_events = value_liquidation_events(load_liquidation_window(scenario_key, scenario_label), scenario_key)
    assert liquidation_events[["seized_usd", "covered_usd"]].notna().all().all(), f"{scenario_label}: a liquidation event has no oracle price."
    scenario_obs = liquidation_observations(liquidation_events, scenario_key, scenario_label)
    observation_parts.append(scenario_obs)
    risk_parts.append(liquidation_daily_risk(scenario_obs, scenario_key, scenario_label))
    ratio = (liquidation_events["seized_usd"] / liquidation_events["covered_usd"]).where(liquidation_events["covered_usd"] > 0)
    for group in LIQUIDATION_GROUPS + ["other"]:
        mask = liquidation_events["group"] == group
        both = scenario_obs.loc[scenario_obs["group"].eq(group) & scenario_obs["has_before"] & scenario_obs["has_after"]]
        liquidation_checks.append(
            {
                "scenario": scenario_key, "group": group, "events": int(mask.sum()), "wallets": liquidation_events.loc[mask, "user_id"].nunique(),
                "wallet-days": len(liquidation_events.loc[mask].drop_duplicates(["user_id", "date"])), "days": liquidation_events.loc[mask, "date"].nunique(),
                "seized / covered, median": float(ratio[mask].median()) if mask.any() else np.nan,
                "with both snapshots": len(both), "uncovered on d+1": int(both["uncovered_flag"].sum()),
                "uncovered USD": float(both["uncovered_usd"].sum()),
            }
        )  # fmt: skip

liquidation_observations_df = pd.concat(observation_parts, ignore_index=True)[LIQUIDATION_OBS_COLUMNS]
liquidation_observations_df["date"] = liquidation_observations_df["date"].dt.strftime(DATE_FORMAT)
liquidation_daily_risk_df = pd.concat(risk_parts, ignore_index=True)
liquidation_daily_risk_df["date"] = liquidation_daily_risk_df["date"].dt.strftime(DATE_FORMAT)
assert not liquidation_observations_df.duplicated(["scenario", "date", "user_id", "group"]).any()
assert not liquidation_daily_risk_df.duplicated(["scenario", "date", "group"]).any()
assert len(liquidation_daily_risk_df) == len(SCENARIO_KEYS) * HISTORY_DAYS * len(LIQUIDATION_GROUPS), "The daily risk table must cover every calendar day and group."
assert (liquidation_daily_risk_df["wallets_liquidated"] <= liquidation_daily_risk_df["wallets_at_risk"]).all()

print(f"Liquidation calls dated in [t-{HISTORY_DAYS}, t-1], by scenario and collateral group (oracle prices of the event date):")
display(pd.DataFrame(liquidation_checks).set_index(["scenario", "group"]).round(3))
print(
    "Observations (wallet x day x group): "
    f"{len(liquidation_observations_df):,}; the daily risk table has {len(liquidation_daily_risk_df):,} rows "
    f"({HISTORY_DAYS} days x {len(LIQUIDATION_GROUPS)} groups x {len(SCENARIO_KEYS)} scenarios)."
)

# %% [markdown]
# ### 9.5 Partial liquidations before t: how much of the debt a liquidation covers and what is left open
#
# The chain ends its follow-up at `S7`, but a `liquidationCall` need not close the position: the call covers part of the debt and the wallet may keep borrowing against what is left. This section **describes** that, with no estimation and no choice between alternatives, to delimit the scope of the stylised one-liquidation assumption of the LGD (notebook 04, Part 2). It uses only what Section 9.4 already loads: the `liquidationCall` events dated in $[t-60, t-1]$ (asserted again below) and the snapshots of $d$ (before) and $d+1$ (after), both $\le t$. Nothing dated $t$ or later is read.
#
# **Unit.** One row per scenario, wallet and day: the collateral groups of the observations of Section 9.4 are added up (`n_calls`, `seized_usd`, `covered_usd`); the wallet's debt, collateral and HF before and the debt and collateral after are already wallet-day values (checked to be constant across the groups). Every measure is given for all wallets and, apart, for the wallets that were profile A or B on $d$ (`profile_ab_before`).
#
# **Measures.**
# - **(a) Covered share** = `covered_usd` of the day / `debt_before` (needs the snapshot before): quantiles 5, 25, 50, 75 and 95, and the share of wallet-days below 25%, from 25% to 50%, from 50% to 99% and of 99% or more.
# - **(b) Calls per wallet-day**: 1, 2, or 3 or more.
# - **(c) Position on $d+1$.** *Closed*: the wallet is absent from the snapshot of $d+1$ or `debt_after` $\le$ USD 1. *Open* otherwise, split by $C/D$ = `total_collateral_usd` / `total_debt_usd` on $d+1$ and by the wallet's weighted liquidation bonus $LB$ (`lb_w` of $d+1$, from `user_day`): $C/D \ge 1 + LB$; $1 \le C/D < 1 + LB$; $C/D < 1$. The function `classify_position_after` is the pure rule (unit-tested in `tests/test_fase3_markov.py`). The cell also counts how many open positions still have $HF \le 1$ on $d+1$ (still eligible for liquidation).
# - **(d) Repeated liquidations.** The number of distinct liquidation dates of each wallet inside the window; the share of wallet-days followed by another liquidation date of the same wallet inside $[t-60, t-1]$, and the gap in days. **The follow-up is right-truncated at $t-1$** (a later liquidation dated $t$ or after is not read), and the first date seen in the window is not necessarily the first liquidation of the wallet (left-truncated at $t-60$); the share restricted to wallet-days with at least 7 days of follow-up left in the window is shown next to it. For the A/B rows the distinct dates are those of the wallets with at least one A/B wallet-day, counting all their dates.
# - **(e) Where the uncovered debt appears.** For the wallet-days with uncovered debt on $d+1$ (the `uncovered_flag` rule of Section 9.4 at wallet level: debt above USD 1 with collateral below the debt), the position of that date in the wallet's sequence of liquidation dates (first, second, ...) and whether the wallet was already uncovered on $d$ (`collateral_before` $<$ `debt_before`).
# - **(f) Consistency with Section 9.4**: the wallet-days with both snapshots and the uncovered counts and USD reproduce the totals of the table of Section 9.4 once the wallet-days with more than one collateral group (counted once per group there) are taken into account.
#
# **What the snapshots can and cannot show.** The two snapshots are a day apart: a repayment, a withdrawal, a new borrowing, or a price move between $d$ and $d+1$ other than the liquidation itself cannot be separated from its effect, and a wallet absent from the snapshot of $d+1$ is read as closed without knowing how (full repayment, a later liquidation, or a data gap). `debt_before` is the snapshot of the start of $d$, so the covered share can exceed 100% if the wallet borrowed during the day. These are descriptive measures of the observed positions, **not an estimate of the loss given default**; the protocol rules (close factor, bonus, what happens to debt without collateral) and the reading for the LGD are documented in notebook 04, Part 2.
#
# The cell builds `partial_liquidations_df`, which Section 18 exports as `markov_partial_liquidations_not_for_prod.csv`.

# %%
POSITION_CLOSED = "closed"
POSITION_OPEN_ABOVE_BONUS = "open_cd_ge_1_plus_lb"  # open, C/D >= 1 + LB
POSITION_OPEN_BELOW_BONUS = "open_cd_between_1_and_1_plus_lb"  # open, 1 <= C/D < 1 + LB
POSITION_OPEN_UNDERWATER = "open_cd_lt_1"  # open, C/D < 1 (debt above the collateral)
POSITION_NO_BEFORE = "no_snapshot_before"  # the wallet has no snapshot on d: outside the population of the measures
POSITION_AFTER_CATEGORIES = [POSITION_CLOSED, POSITION_OPEN_ABOVE_BONUS, POSITION_OPEN_BELOW_BONUS, POSITION_OPEN_UNDERWATER]
PARTIAL_LIQ_MIN_DEBT_USD = 1.0  # a position with at most this debt after the call is closed (same dust level as Section 9.4)
COVERED_SHARE_QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]
PARTIAL_LIQ_COLUMNS = [
    "scenario", "date", "user_id", "n_calls", "n_groups", "seized_usd", "covered_usd", "has_before", "has_after",
    "debt_before", "collateral_before", "hf_before", "debt_after", "collateral_after", "hf_after", "lb_w_after", "profile_ab_before",
    "covered_share", "position_after", "still_eligible_after", "uncovered_flag", "uncovered_usd", "uncovered_before",
    "n_liq_dates_wallet", "liq_date_rank", "next_liq_date", "days_to_next_liq", "followed_by_liq", "days_to_window_end",
]  # fmt: skip


def classify_position_after(has_after: bool, debt_after: float, collateral_after: float, lb_w: float, min_debt_usd: float = PARTIAL_LIQ_MIN_DEBT_USD) -> str:
    """Position of a wallet on d + 1: closed, or open by C/D against 1 and 1 + LB (``lb_w`` is the weighted bonus of d + 1).

    Closed: absent from the snapshot of d + 1 (``has_after`` false) or ``debt_after`` <= ``min_debt_usd``. Open: C/D = ``collateral_after`` /
    ``debt_after`` below 1 (underwater), from 1 up to but excluding 1 + LB, or at least 1 + LB.
    """
    if not has_after:
        return POSITION_CLOSED
    if pd.isna(debt_after) or pd.isna(collateral_after):
        raise ValueError("A wallet present on d + 1 needs a debt and a collateral value.")
    if debt_after <= min_debt_usd:
        return POSITION_CLOSED
    ratio = collateral_after / debt_after
    if ratio < 1.0:
        return POSITION_OPEN_UNDERWATER
    if pd.isna(lb_w):
        raise ValueError("An open position with C/D >= 1 needs the weighted liquidation bonus of d + 1.")
    return POSITION_OPEN_ABOVE_BONUS if ratio >= 1.0 + lb_w else POSITION_OPEN_BELOW_BONUS


def build_partial_liquidation_table(obs: pd.DataFrame, after_lookup: pd.DataFrame, valuation_date: pd.Timestamp) -> pd.DataFrame:
    """One row per wallet and day of one scenario from the observations of Section 9.4 (wallet, day, group), plus d + 1 lookups.

    ``after_lookup`` has ``user_id``, ``date`` (the day d whose next-day snapshot it describes), ``hf_after`` and ``lb_w_after``.
    The sequence fields use only the liquidation dates of the table itself, all dated up to ``valuation_date - 1`` day.
    """
    assert obs["scenario"].nunique() <= 1, "One scenario at a time."
    keys = ["scenario", "user_id", "date"]
    work = obs.assign(date=pd.to_datetime(obs["date"]))
    wallet_cols = ["has_before", "has_after", "debt_before", "collateral_before", "hf_before", "debt_after", "collateral_after", "profile_ab_before"]
    assert work.groupby(keys)[wallet_cols].nunique(dropna=False).max().max() <= 1, "A wallet-day value differs across collateral groups."
    table = (
        work.groupby(keys, sort=True)
        .agg(n_calls=("n_calls", "sum"), n_groups=("group", "size"), seized_usd=("seized_usd", "sum"), covered_usd=("covered_usd", "sum"),
             **{column: (column, "first") for column in wallet_cols})
        .reset_index()
    )  # fmt: skip
    table = table.merge(after_lookup[["user_id", "date", "hf_after", "lb_w_after"]], on=["user_id", "date"], how="left", validate="many_to_one")
    table["has_before"] = table["has_before"].astype(bool)
    table["has_after"] = table["has_after"].astype(bool)
    table["profile_ab_before"] = table["profile_ab_before"].astype(bool)
    positive_debt = table["has_before"] & (table["debt_before"] > 0)
    table["covered_share"] = np.where(positive_debt, table["covered_usd"] / table["debt_before"].where(table["debt_before"] > 0), np.nan)
    positions = [
        classify_position_after(has_after, debt, collateral, bonus) if has_before else POSITION_NO_BEFORE
        for has_before, has_after, debt, collateral, bonus in zip(
            table["has_before"], table["has_after"], table["debt_after"], table["collateral_after"], table["lb_w_after"]
        )
    ]  # fmt: skip
    table["position_after"] = positions
    is_open = table["position_after"].isin(POSITION_AFTER_CATEGORIES[1:])
    table["still_eligible_after"] = is_open & (table["hf_after"] <= 1.0)
    ends_with_debt = table["debt_after"] > 1.0
    table["uncovered_flag"] = (ends_with_debt & (table["collateral_after"] < table["debt_after"])).where(table["has_after"], False).astype(bool)  # the rule of Section 9.4
    table["uncovered_usd"] = np.where(table["uncovered_flag"], table["debt_after"] - table["collateral_after"], 0.0)
    table["uncovered_before"] = table["has_before"] & (table["collateral_before"] < table["debt_before"])
    table = table.sort_values(["user_id", "date"], kind="mergesort").reset_index(drop=True)
    by_wallet = table.groupby("user_id", sort=False)
    table["n_liq_dates_wallet"] = by_wallet["date"].transform("size").astype("int64")
    table["liq_date_rank"] = (by_wallet.cumcount() + 1).astype("int64")
    next_date = by_wallet["date"].shift(-1)
    table["followed_by_liq"] = next_date.notna()
    table["days_to_next_liq"] = (next_date - table["date"]).dt.days.astype("float64")
    last_day = valuation_date - pd.Timedelta(1, unit="D")
    assert table.empty or table["date"].max() <= last_day, "A liquidation date at or after t."
    table["days_to_window_end"] = (last_day - table["date"]).dt.days.astype("int64")
    table["next_liq_date"] = next_date.dt.strftime(DATE_FORMAT)
    table["date"] = table["date"].dt.strftime(DATE_FORMAT)
    return table.sort_values(["date", "user_id"], kind="mergesort").reset_index(drop=True)[PARTIAL_LIQ_COLUMNS]


def validate_partial_liquidation_table(table: pd.DataFrame, valuation_dates: dict[str, pd.Timestamp]) -> None:
    """Checks of the export: columns, key, dates before t, positions and flags consistent with each other and with the counts."""
    assert list(table.columns) == PARTIAL_LIQ_COLUMNS, "Unexpected columns."
    assert not table.duplicated(["scenario", "date", "user_id"]).any(), "Duplicated wallet-days."
    for label, valuation_date in valuation_dates.items():
        dates = pd.to_datetime(table.loc[table["scenario"] == label, "date"])
        first, last = valuation_date - pd.Timedelta(HISTORY_DAYS, unit="D"), valuation_date - pd.Timedelta(1, unit="D")
        assert dates.empty or (dates.min() >= first and dates.max() <= last), f"{label}: a date outside [{first.date()}, {last.date()}]."
    assert set(table["scenario"]) <= set(valuation_dates), "Unknown scenario."
    assert set(table["position_after"]) <= set(POSITION_AFTER_CATEGORIES + [POSITION_NO_BEFORE]), "Unknown position."
    assert (table["position_after"].eq(POSITION_NO_BEFORE) == ~table["has_before"].astype(bool)).all(), "Position without the snapshot before."
    assert (table["n_calls"] >= table["n_groups"]).all() and (table["n_groups"] >= 1).all()
    assert (table["covered_usd"] >= 0).all() and (table["seized_usd"] >= 0).all()
    assert (table["covered_share"].dropna() >= 0).all() and table["covered_share"].notna().sum() <= table["has_before"].sum()
    in_population = table["has_before"].astype(bool)
    assert (table.loc[in_population, "uncovered_flag"].astype(bool) == table.loc[in_population, "position_after"].eq(POSITION_OPEN_UNDERWATER)).all(), "uncovered_flag and C/D < 1 disagree."
    assert (table["uncovered_usd"] >= 0).all() and ((table["uncovered_usd"] > 0) == table["uncovered_flag"].astype(bool)).all()
    assert (table.loc[table["still_eligible_after"].astype(bool), "position_after"] != POSITION_CLOSED).all(), "A closed position still eligible."
    assert (table["liq_date_rank"] <= table["n_liq_dates_wallet"]).all() and (table["days_to_window_end"] >= 0).all()
    assert (table["followed_by_liq"].astype(bool) == table["next_liq_date"].notna()).all()
    assert (table["followed_by_liq"].astype(bool) == table["days_to_next_liq"].notna()).all()
    assert (table["days_to_next_liq"].dropna() >= 1).all(), "The next liquidation date must be later."
    assert (table["days_to_next_liq"].dropna() <= table.loc[table["days_to_next_liq"].notna(), "days_to_window_end"]).all(), "A follow-up after t - 1."


def share_pct(mask: pd.Series, base: pd.Series) -> float:
    """Percentage of the rows of ``base`` that also satisfy ``mask`` (NaN on an empty base)."""
    return 100.0 * float((mask & base).sum()) / float(base.sum()) if base.sum() else np.nan


def partial_liquidation_summary(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The measures (a)-(e) by scenario and population (all wallets, A/B wallets on d); one table per measure."""
    covered_rows, calls_rows, position_rows, repeat_rows, uncovered_rows = [], [], [], [], []
    for scenario, block in table.groupby("scenario", sort=False):
        for population, rows in (("all wallets", block), ("A/B wallets", block.loc[block["profile_ab_before"]])):
            index = (scenario, population)
            everyone = pd.Series(True, index=rows.index)
            with_before = rows["has_before"]
            share = rows.loc[with_before & rows["covered_share"].notna(), "covered_share"]
            quantiles = share.quantile(COVERED_SHARE_QUANTILES) if len(share) else pd.Series(np.nan, index=COVERED_SHARE_QUANTILES)
            covered_rows.append(
                {
                    "scenario": scenario, "population": population, "wallet-days": len(rows), "with snapshot before": int(with_before.sum()),
                    "with a covered share": len(share),
                    **{f"p{int(100 * q)}": float(quantiles[q]) for q in COVERED_SHARE_QUANTILES},
                    "< 25% (%)": 100 * float((share < 0.25).mean()) if len(share) else np.nan,
                    "25-50% (%)": 100 * float(((share >= 0.25) & (share < 0.50)).mean()) if len(share) else np.nan,
                    "50-99% (%)": 100 * float(((share >= 0.50) & (share < 0.99)).mean()) if len(share) else np.nan,
                    ">= 99% (%)": 100 * float((share >= 0.99).mean()) if len(share) else np.nan,
                    "above 100% (%)": 100 * float((share > 1.0).mean()) if len(share) else np.nan,
                }
            )  # fmt: skip
            calls_rows.append(
                {
                    "scenario": scenario, "population": population, "wallet-days": len(rows),
                    "1 call (%)": share_pct(rows["n_calls"] == 1, everyone), "2 calls (%)": share_pct(rows["n_calls"] == 2, everyone),
                    "3 or more (%)": share_pct(rows["n_calls"] >= 3, everyone), "max calls": int(rows["n_calls"].max()) if len(rows) else 0,
                }
            )  # fmt: skip
            position = rows["position_after"]
            is_open = position.isin(POSITION_AFTER_CATEGORIES[1:])
            position_rows.append(
                {
                    "scenario": scenario, "population": population, "wallet-days (snapshot before)": int(with_before.sum()),
                    "closed": int((position == POSITION_CLOSED).sum()),
                    "  of which absent on d+1": int(((position == POSITION_CLOSED) & ~rows["has_after"]).sum()),
                    "open, C/D >= 1+LB": int((position == POSITION_OPEN_ABOVE_BONUS).sum()),
                    "open, 1 <= C/D < 1+LB": int((position == POSITION_OPEN_BELOW_BONUS).sum()),
                    "open, C/D < 1": int((position == POSITION_OPEN_UNDERWATER).sum()),
                    "closed (%)": share_pct(position == POSITION_CLOSED, with_before),
                    "open, C/D >= 1+LB (%)": share_pct(position == POSITION_OPEN_ABOVE_BONUS, with_before),
                    "open, 1 <= C/D < 1+LB (%)": share_pct(position == POSITION_OPEN_BELOW_BONUS, with_before),
                    "open, C/D < 1 (%)": share_pct(position == POSITION_OPEN_UNDERWATER, with_before),
                    "open with HF <= 1 on d+1": int(rows["still_eligible_after"].sum()),
                    "  as % of open": share_pct(rows["still_eligible_after"], is_open),
                }
            )  # fmt: skip
            wallets = rows.groupby("user_id")["n_liq_dates_wallet"].first()  # all the liquidation dates of the wallet, also for the A/B rows
            followed = rows["followed_by_liq"]
            gaps = rows.loc[followed, "days_to_next_liq"]
            long_follow_up = rows["days_to_window_end"] >= 7
            repeat_rows.append(
                {
                    "scenario": scenario, "population": population, "wallets": len(wallets),
                    "1 date (%)": 100 * float((wallets == 1).mean()) if len(wallets) else np.nan,
                    "2 dates (%)": 100 * float((wallets == 2).mean()) if len(wallets) else np.nan,
                    "3 or more (%)": 100 * float((wallets >= 3).mean()) if len(wallets) else np.nan,
                    "max dates": int(wallets.max()) if len(wallets) else 0,
                    "wallet-days followed (%)": share_pct(followed, everyone),
                    "followed, >= 7 days of follow-up (%)": share_pct(followed, long_follow_up),
                    "gap p25 (days)": float(gaps.quantile(0.25)) if len(gaps) else np.nan,
                    "gap median": float(gaps.median()) if len(gaps) else np.nan,
                    "gap p75": float(gaps.quantile(0.75)) if len(gaps) else np.nan,
                    "gap = 1 day (% of followed)": share_pct(gaps == 1, pd.Series(True, index=gaps.index)),
                }
            )  # fmt: skip
            both = rows["has_before"] & rows["has_after"]
            uncovered = rows.loc[both & rows["uncovered_flag"]]
            uncovered_rows.append(
                {
                    "scenario": scenario, "population": population, "wallet-days with both snapshots": int(both.sum()),
                    "uncovered on d+1": len(uncovered), "uncovered USD": float(uncovered["uncovered_usd"].sum()),
                    "1st date of the wallet": int((uncovered["liq_date_rank"] == 1).sum()),
                    "2nd date": int((uncovered["liq_date_rank"] == 2).sum()),
                    "3rd or later": int((uncovered["liq_date_rank"] >= 3).sum()),
                    "already uncovered on d": int(uncovered["uncovered_before"].sum()),
                    "covered on d": int((~uncovered["uncovered_before"]).sum()),
                    "1st date, all wallet-days with both (%)": share_pct(rows["liq_date_rank"] == 1, both),
                }
            )  # fmt: skip
    return {
        name: pd.DataFrame(data).set_index(["scenario", "population"])
        for name, data in (("covered", covered_rows), ("calls", calls_rows), ("position", position_rows), ("repeat", repeat_rows), ("uncovered", uncovered_rows))
    }


partial_parts = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    valuation = VALUATION_DATE[scenario_key]
    after_snapshots = user_day.loc[(user_day["scenario"] == scenario_key) & (user_day["date"] <= valuation), ["user_id", "date", "health_factor", "lb_w"]]
    assert after_snapshots["date"].max() <= valuation, "A snapshot after t."
    after_lookup = after_snapshots.assign(user_id=after_snapshots["user_id"].str.lower(), date=after_snapshots["date"] - pd.Timedelta(1, unit="D"))  # the snapshot of d + 1 is matched on d
    after_lookup = after_lookup.rename(columns={"health_factor": "hf_after", "lb_w": "lb_w_after"})
    partial_parts.append(
        build_partial_liquidation_table(liquidation_observations_df.loc[liquidation_observations_df["scenario"] == scenario_label], after_lookup, valuation)
    )
partial_liquidations_df = pd.concat(partial_parts, ignore_index=True)
PARTIAL_LIQ_VALUATION_DATES = {label: VALUATION_DATE[key] for key, label in SCENARIO_KEYS}
validate_partial_liquidation_table(partial_liquidations_df, PARTIAL_LIQ_VALUATION_DATES)

# (f) consistency with Section 9.4: wallet-days with both snapshots, uncovered counts and USD (Section 9.4 counts a wallet-day once per collateral group)
liquidation_checks_df = pd.DataFrame(liquidation_checks)
consistency_rows = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    totals = liquidation_checks_df.loc[liquidation_checks_df["scenario"] == scenario_key]
    obs_both = liquidation_observations_df.loc[(liquidation_observations_df["scenario"] == scenario_label) & liquidation_observations_df["has_before"] & liquidation_observations_df["has_after"]]
    obs_uncovered = obs_both.loc[obs_both["uncovered_flag"]]
    mine = partial_liquidations_df.loc[(partial_liquidations_df["scenario"] == scenario_label) & partial_liquidations_df["has_before"] & partial_liquidations_df["has_after"]]
    mine_uncovered = mine.loc[mine["uncovered_flag"]]
    duplicate_rows = len(obs_both) - len(obs_both.drop_duplicates(["date", "user_id"]))
    duplicate_uncovered = len(obs_uncovered) - len(obs_uncovered.drop_duplicates(["date", "user_id"]))
    assert int(totals["with both snapshots"].sum()) == len(obs_both), f"{scenario_label}: Section 9.4 and its observations disagree."
    assert len(mine) == len(obs_both) - duplicate_rows, f"{scenario_label}: wallet-days with both snapshots differ from Section 9.4."
    assert int(totals["uncovered on d+1"].sum()) == len(obs_uncovered) and len(mine_uncovered) == len(obs_uncovered) - duplicate_uncovered, f"{scenario_label}: uncovered counts differ from Section 9.4."
    obs_usd = float(obs_uncovered["uncovered_usd"].sum())
    mine_usd = float(mine_uncovered["uncovered_usd"].sum())
    assert np.isclose(float(totals["uncovered USD"].sum()), obs_usd, rtol=1e-9, atol=1e-6), f"{scenario_label}: uncovered USD differs from Section 9.4."
    assert np.isclose(mine_usd, float(obs_uncovered.drop_duplicates(["date", "user_id"])["uncovered_usd"].sum()), rtol=1e-9, atol=1e-6)
    assert int(mine["position_after"].eq(POSITION_OPEN_UNDERWATER).sum()) == len(mine_uncovered), f"{scenario_label}: C/D < 1 and uncovered_flag disagree."
    consistency_rows.append(
        {
            "scenario": scenario_label, "9.4: rows with both snapshots": len(obs_both), "wallet-days with both": len(mine),
            "9.4: uncovered rows": len(obs_uncovered), "wallet-days uncovered": len(mine_uncovered),
            "9.4: uncovered USD": obs_usd, "wallet-days uncovered USD": mine_usd, "wallet-days with several groups": duplicate_rows,
        }
    )  # fmt: skip

partial_summary = partial_liquidation_summary(partial_liquidations_df)
print(f"Partial liquidations: {len(partial_liquidations_df):,} wallet-days (one row per scenario, wallet and day) from {len(liquidation_observations_df):,} observations.")
print("(f) Consistency with Section 9.4 (asserted):")
display(pd.DataFrame(consistency_rows).set_index("scenario").round(2))
print("(a) Covered share of the debt before (covered USD of the day / debt before; quantiles, and the share of wallet-days by bucket):")
display(partial_summary["covered"].round(3))
print("(b) Calls per wallet-day:")
display(partial_summary["calls"].round(2))
print("(c) Position on d+1 (closed: absent or debt <= USD 1; open: split by C/D against 1 and 1 + LB; still eligible: open with HF <= 1 on d+1):")
display(partial_summary["position"].round(2).T)
print("(d) Repeated liquidations (the follow-up is right-truncated at t-1; 'followed' = another liquidation date of the wallet inside [t-60, t-1]):")
display(partial_summary["repeat"].round(2).T)
print("(e) Where the uncovered debt appears (wallet-days with both snapshots and debt above USD 1 with collateral below the debt on d+1):")
display(partial_summary["uncovered"].round(2).T)

# %% [markdown]
# The left panel shows how much of the debt a liquidation covers on the wallet-day, with the close factor marked, and the right panel what the next snapshot shows for the same wallet-days: closed, or open by collateral against debt. Both use the wallet-days of the tables above that have a snapshot before.

# %%
PARTIAL_LIQ_COLORS = {"baseline": "#2a78d6", "stress": "#eb6834"}
POSITION_LABELS = ["closed", "open,\nC/D >= 1+LB", "open,\n1 <= C/D < 1+LB", "open,\nC/D < 1"]
fig, (ax_share, ax_position) = plt.subplots(1, 2, figsize=(13, 5))
bar_width = 0.8 / len(SCENARIO_KEYS)
for k, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    rows = partial_liquidations_df.loc[partial_liquidations_df["scenario"] == scenario_label]
    share = rows.loc[rows["has_before"] & rows["covered_share"].notna(), "covered_share"].to_numpy(dtype=float)
    if len(share):
        ax_share.hist(share, bins=np.linspace(0.0, 1.0, 26), weights=np.full(len(share), 100.0 / len(share)), alpha=0.55, color=PARTIAL_LIQ_COLORS[scenario_key], label=f"{scenario_label} (n = {len(share):,})")
    with_before = rows.loc[rows["has_before"]]
    counts = np.array([int((with_before["position_after"] == category).sum()) for category in POSITION_AFTER_CATEGORIES])
    percent = 100.0 * counts / len(with_before) if len(with_before) else np.zeros(len(counts))
    bars = ax_position.bar(np.arange(len(counts)) + (k - 0.5 * (len(SCENARIO_KEYS) - 1)) * bar_width, percent, bar_width, color=PARTIAL_LIQ_COLORS[scenario_key], label=f"{scenario_label} (n = {len(with_before):,})")
    ax_position.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=2, fontsize=9)
ax_share.axvline(0.5, color="black", linestyle="--", linewidth=1, label="close factor 0.5")
ax_share.set_xlim(0.0, 1.0)
ax_share.set_title("Share of the debt covered on the wallet-day")
ax_share.set_xlabel("covered USD of the day / debt before (shares above 1 not drawn)")
ax_share.set_ylabel("% of wallet-days")
ax_share.legend(fontsize=9)
ax_position.set_xticks(np.arange(len(POSITION_AFTER_CATEGORIES)))
ax_position.set_xticklabels(POSITION_LABELS)
ax_position.set_ylim(0.0, 110.0)
ax_position.set_title("Position on the following snapshot (d+1)")
ax_position.set_ylabel("% of wallet-days with a snapshot before (count above the bar)")
ax_position.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.88))
fig.suptitle("Partial liquidations before t: covered share and position left open", fontsize=14)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Reading (full run; A/B in parentheses).** The tables reproduce the totals of Section 9.4 (asserted): baseline 185 wallet-days (49 A/B) from 126 wallets, stress 894 (508) from 571; 184 (49) and 891 (508) have the snapshot before.
#
# - **Covered share.** A single call usually covers about half of the debt that the wallet had at the start of the day: median 0.500 (0.500) in the baseline and 0.499 (0.500) under stress, with the 25th-75th percentiles at 0.384-0.500 (0.500-0.500) and 0.358-0.500 (0.427-0.500). By bucket, baseline: 9.8% below 25%, 27.2% from 25% to 50%, 57.6% from 50% to 99%, 5.4% at 99% or more (2.0%, 24.5%, 67.3%, 6.1%); stress: 7.3%, 49.3%, 38.7%, 4.7% (5.1%, 47.2%, 42.5%, 5.1%). The 95th percentile is 0.99 in all four cases. The share exceeds 100% in 4.9% (4.1%) and 2.4% (2.0%) of the wallet-days: the wallet borrowed again during the day, or the debt moved between the snapshot and the call.
# - **Calls.** One call per wallet-day in 92.4% (87.8%) of the baseline and 91.9% (92.7%) of the stress wallet-days; two calls in 6.5% (8.2%) and 5.6% (5.3%); three or more in 1.1% (4.1%) and 2.5% (2.0%). The maximum is 8 calls in the baseline and 72 in a single stress wallet-day (5 among the A/B wallet-days).
# - **Position on $d+1$** (wallet-days with the snapshot before). Closed: 10 of 184 (5.4%; 9 of them absent from the snapshot of $d+1$) and 2 of 49 (4.1%) in the baseline; 55 of 891 (6.2%; 24 absent) and 32 of 508 (6.3%) under stress. Open with $C/D \ge 1 + LB$: 170 (92.4%) and 46 (93.9%) in the baseline, 825 (92.6%) and 474 (93.3%) under stress. **No open position falls in $1 \le C/D < 1 + LB$** (0 in the four columns). Open with $C/D < 1$: 4 (2.2%) and 1 (2.0%) in the baseline, 11 (1.2%) and 2 (0.4%) under stress. Open positions still with $HF \le 1$ on $d+1$: 6 (3.4% of the open ones) and 3 (6.4%) in the baseline, 11 (1.3%) and 2 (0.4%) under stress. So after a call the position is mostly still open and mostly well above the bonus threshold: the call leaves a position that is not underwater; what is left uncovered is rare.
# - **Repeated liquidations.** Distinct dates per wallet: baseline 69.0% one, 19.0% two, 11.9% three or more, maximum 6 (A/B: 79.5%, 15.4%, 5.1%, maximum 3); stress 68.0%, 20.3%, 11.7%, maximum 10 (64.5%, 21.2%, 14.3%, maximum 10). The share of wallet-days followed by another liquidation date of the wallet inside the window is 31.9% (20.4%) in the baseline and 36.1% (38.0%) under stress; restricted to the wallet-days with at least 7 days left in the window it is 34.5% (21.7%) and 48.7% (56.2%), so the truncation at $t-1$ lowers the first figure, mainly under stress. Gap to the next date: median 7 days (1.5) in the baseline and 11 (11) under stress, 25th-75th percentile 2.5-12.5 (1.0-7.8) and 2-29 (2-30); the next day in 18.6% (50.0%) and 22.6% (24.9%) of the followed wallet-days. A wallet can therefore be liquidated several times, mostly on different days, and the first date seen is not always its first liquidation (left truncation at $t-60$).
# - **Where the uncovered debt appears.** Of the wallet-days with both snapshots (175 and 867; A/B 47 and 496), 4 (1) in the baseline and 11 (2) under stress end with debt above the collateral: USD 216.6 (12.2) and USD 104,500.6 (54.9). By position in the wallet's sequence: baseline 2 first date, 1 second, 1 third or later (the A/B one is the third); stress 10 first, 1 second (both A/B ones are first). For reference, the first date is 68.0% (80.9%) and 63.1% (60.9%) of all wallet-days with both snapshots; with so few cases no pattern by position in the sequence can be read. **The wallet was already uncovered on $d$** (`collateral_before` $<$ `debt_before`) in 1 of 4 (0 of 1) baseline cases and 8 of 11 (2 of 2) stress cases: in most of the stress cases the liquidation arrived when the position was already underwater. The USD are concentrated: three wallet-days of two wallets add up to USD 103,868, 99.4% of the stress total.
# - **Scope.** In these data a liquidation call leaves the position open in about nine out of ten wallet-days and, in most cases, with collateral above the debt plus the bonus; repeated liquidation dates are common (a third of the wallet-days are followed by another one inside the window), and the uncovered debt on $d+1$ is rare (about 2% of the baseline and 1% of the stress wallet-days with both snapshots) and concentrated in a few wallet-days that were already underwater. The snapshots do not show whether the debt left uncovered was later repaid, written off or liquidated again beyond $d+1$, so this is not a measure of residual debt; how this delimits the stylised one-liquidation assumption is discussed in notebook 04, Part 2.

# %% [markdown]
# ### 9.6 Following the day-1 cohort outside the profile filter
#
# The matrix is estimated with the transitions **inside** the filter, so a wallet that leaves it (`censored_filter_exit`) is cut at its last observation: its later life is not in $\mathbf{N}$. That a wallet's Health Factor at the exit is high does not show that the exit is harmless (a wallet can change its collateral mix, or its debt can fall below the minimum, and still be liquidated or repay afterwards). This section follows the outcomes of the day-1 cohort **whether or not the wallet stays A or B**. It was pre-registered on 2026-11-14 (follow-up of the initial cohort outside the profile filter); the rules below are the ones written then, before any figure was computed.
#
# **Population.** The day-1 cohort of production (wallets observed on $t-30$, no late entrants: the spell with `first_day = CAL_START_IDX`) whose spell has `exit_reason = censored_filter_exit`. They are followed from the day after their last observation inside the filter up to the snapshot of $t$, with the snapshots of **all** borrowers (`user_day`, whatever the profile or the debt) and the `liquidationCall` and `repay` tables, with the dating convention of the chain: an event dated $d$ happens between the snapshots of $d$ and $d+1$ and gives an arrival on $d+1$ (`LIQUIDATION_DAY_OFFSET = REPAY_DAY_OFFSET = 0`, asserted). **Only snapshots up to $t$ and events dated up to $t-1$ are used** (asserted); nothing of $(t, t+30]$ is read.
#
# **Followed outcome** (the first one that happens, interval by interval; `followed_outcome` is the pure rule, unit-tested in `tests/test_fase3_markov.py`):
# - `S7`: a `liquidationCall` dated $d$ (trigger `liquidation_call`), or $HF \le 1$ on the snapshot of $d+1$ with a total debt of at least `MIN_DEBT_USD` (USD 100, the minimum of the panel; trigger `hf`). When both fall in the same interval the trigger is `hf`, as in the chain.
# - `S1`: a `repay` dated $d$ with a total debt of at most `DUST_DEBT_USD` on the snapshot of $d+1$, or the wallet absent from it. If an `S7` and an `S1` fall in the same interval, `S7` wins, as in the production chain.
# - Otherwise, **open on $t$**: the wallet is in the snapshot of $t$; its state is the Health Factor state of Section 7 if its debt on $t$ is at least USD 1 (`open_debt_below_1` otherwise, and `hf_le_1_dust` if $HF \le 1$ with a debt below the minimum), or **`unobserved`**: the wallet is gone from the snapshots without a `repay`. Nothing is imputed.
#
# **Apart, not counted as `S7`.** A snapshot with $HF \le 1$ and a debt below USD 100 (`dust_hf_le_1`, the dust that liquidators ignore; Section 5) is reported as a count of wallets, and as a **sensitivity** the outcome is recomputed with every $HF \le 1$ counted as `S7`, whatever the debt.
#
# **Exit cause**, from the first snapshot outside the filter (the day after the last observation), with the order of Section 9.1: the wallet is absent from the snapshot (`out_of_snapshot`); its debt is below the minimum (`debt_below_min`); its debt is no longer 100% stablecoin (`debt_not_100pct_stable`); it qualifies for the **other** profile (`other_profile_label`); otherwise its collateral mix is outside both profiles (`collateral_mix`: dominance below 85% or a non-admitted asset, also a position with unpriced assets). A wallet with several reasons takes the first one in that order.
#
# **Evidence on informative censoring.** The last table puts the `S7` and `S1` rates of the wallets that left the filter (after the exit) next to those of the wallets that stayed (the rest of the day-1 cohort, over the whole window), as a share of the group and per 1,000 wallet-days at risk, and the day-1 cohort with its leavers censored (production) against the same cohort with its leavers followed. It replaces the argument "the HF at the exit is high", which does not show that the exit is harmless.
#
# **Limits stated in the pre-registration.** (i) The matrix is estimated with the transitions inside the filter: the followed comparison evaluates the model **together with** the assumption that leaving the filter does not inform about the outcome. (ii) It is still an **in-sample** exercise (days up to $t$). (iii) The snapshots are a day apart and the follow-up stops at $t$: an `open` wallet may still have an event after $t$ (that belongs to the out-of-time window, not read here). The four exported columns (`followed_final_state`, `followed_event_date`, `followed_s7_trigger`, `filter_exit_cause`) are appended to `markov_wallet_cohorts_not_for_prod.csv` in Section 18.

# %%
FOLLOWED_COLUMNS = ["followed_final_state", "followed_event_date", "followed_s7_trigger", "filter_exit_cause"]
EXIT_CAUSES = ["out_of_snapshot", "debt_below_min", "debt_not_100pct_stable", "other_profile_label", "collateral_mix"]
FOLLOWED_OPEN_STATES = TRANSIENT_STATES + ["hf_le_1_dust", "open_debt_below_1"]
FOLLOWED_STATES = STATE_ORDER + ["hf_le_1_dust", "open_debt_below_1", "unobserved"]  # values of followed_final_state


def followed_outcome(
    days: np.ndarray,
    debt: np.ndarray,
    hf: np.ndarray,
    liq_days: np.ndarray,
    repay_days: np.ndarray,
    first_origin: int,
    end_day: int,
    s7_min_debt_usd: float = MIN_DEBT_USD,
    dust_debt_usd: float = DUST_DEBT_USD,
) -> dict[str, object]:
    """First outcome of a wallet followed from the day ``first_origin`` (its last observation in the filter) up to ``end_day`` (t).

    ``days``, ``debt`` and ``hf`` are the wallet's snapshots (the days it is present, with its total debt and Health Factor);
    ``liq_days`` and ``repay_days`` the dates of its events (an event dated d gives an arrival on d + 1). Interval by interval,
    origin = first_origin, ..., end_day - 1, the first of these ends the follow-up (S7 wins a tie with S1):
    S7 if an event is dated on the origin or the snapshot of origin + 1 has HF <= 1 with debt >= ``s7_min_debt_usd``;
    S1 if a repay is dated on the origin and the snapshot of origin + 1 has debt <= ``dust_debt_usd`` or is missing.
    Otherwise "open" if the wallet is in the snapshot of ``end_day`` and "unobserved" if not. ``dust_hf_le_1`` marks a snapshot with
    HF <= 1 and debt below ``s7_min_debt_usd`` before the end of the follow-up (it is not an S7 by itself). Events dated on or after
    ``end_day`` are never read; a snapshot after ``end_day`` is rejected. Nothing is imputed.
    """
    days = np.asarray(days, dtype="int64")
    debt = np.asarray(debt, dtype="float64")
    hf = np.asarray(hf, dtype="float64")
    if not (len(days) == len(debt) == len(hf)):
        raise ValueError("days, debt and hf must have the same length.")
    if len(days) and days.max() > end_day:
        raise ValueError("A snapshot after the end day cannot be used.")
    snapshot = {int(day): (float(d), float(h)) for day, d, h in zip(days, debt, hf)}
    liquidated = {int(day) for day in np.asarray(liq_days, dtype="int64")}
    repaid = {int(day) for day in np.asarray(repay_days, dtype="int64")}
    dust, last_seen = False, int(first_origin)
    for origin in range(int(first_origin), int(end_day)):
        landing = origin + 1
        seen = snapshot.get(landing)
        low_hf = False
        if seen is not None:
            last_seen = landing
            low_hf = seen[1] <= LIQUIDATION_HF_THRESHOLD
            dust = dust or (low_hf and seen[0] < s7_min_debt_usd)
        by_hf = low_hf and seen[0] >= s7_min_debt_usd
        if by_hf or origin in liquidated:
            return {"outcome": "S7", "followed_day": landing, "trigger": "hf" if by_hf else "liquidation_call", "dust_hf_le_1": dust, "debt_end": np.nan, "hf_end": np.nan}
        if origin in repaid and (seen is None or seen[0] <= dust_debt_usd):
            return {"outcome": "S1", "followed_day": landing, "trigger": "", "dust_hf_le_1": dust, "debt_end": np.nan, "hf_end": np.nan}
    end = snapshot.get(int(end_day))
    if end is not None:
        return {"outcome": "open", "followed_day": int(end_day), "trigger": "", "dust_hf_le_1": dust, "debt_end": end[0], "hf_end": end[1]}
    return {"outcome": "unobserved", "followed_day": last_seen, "trigger": "", "dust_hf_le_1": dust, "debt_end": np.nan, "hf_end": np.nan}


def followed_state_label(outcome: str, debt_end: float, hf_end: float) -> str:
    """Value of ``followed_final_state``: S7, S1, unobserved, or the state of an open wallet on t (HF state if its debt is at least USD 1)."""
    if outcome in ("S7", "S1", "unobserved"):
        return outcome
    if outcome != "open":
        raise ValueError(f"Unknown outcome {outcome!r}.")
    if debt_end < DUST_DEBT_USD:
        return "open_debt_below_1"
    if hf_end <= LIQUIDATION_HF_THRESHOLD:
        return "hf_le_1_dust"  # HF <= 1 with a debt below the minimum (above it the wallet would be S7)
    return str(map_health_factor_to_state(pd.Series([hf_end])).iloc[0])


def classify_exit_cause(present: np.ndarray, debt_usd: np.ndarray, stable_debt_ok: np.ndarray, other_label: np.ndarray, own_label: np.ndarray, min_debt_usd: float = MIN_DEBT_USD) -> np.ndarray:
    """Cause of the exit from the first snapshot outside the filter, in the order of Section 9.1 (the first reason that applies)."""
    debt = np.nan_to_num(np.asarray(debt_usd, dtype="float64"), nan=np.inf)
    return np.select(
        [~np.asarray(present, dtype=bool), debt < min_debt_usd, ~np.asarray(stable_debt_ok, dtype=bool), np.asarray(other_label, dtype=bool) & ~np.asarray(own_label, dtype=bool), ~np.asarray(own_label, dtype=bool)],
        EXIT_CAUSES,
        default="in_filter_UNEXPECTED",
    )  # fmt: skip


def event_days_by_wallet(events: pd.DataFrame, last_event_day: int) -> dict[int, np.ndarray]:
    """Sorted event days (day index) of each wallet code, keeping only the events dated up to ``last_event_day``."""
    valid = events["wid"].notna() & events["day"].between(0, last_event_day)
    frame = events.loc[valid, ["wid", "day"]]
    assert frame.empty or int(frame["day"].max()) <= last_event_day, "An event after the last day allowed."
    return {int(wid): np.sort(group.to_numpy()) for wid, group in frame.groupby(frame["wid"].astype("int64"))["day"]}


def day_index_to_date(scenario: pd.Series, day: pd.Series) -> pd.Series:
    """Calendar date string (DATE_FORMAT) of a day index, by scenario key; NaN stays empty."""
    return (scenario.map(DAY0_DATE) + pd.to_timedelta(day, unit="D")).dt.strftime(DATE_FORMAT)


assert LIQUIDATION_DAY_OFFSET == 0 and REPAY_DAY_OFFSET == 0, "Section 9.6 uses the convention: an event dated d gives an arrival on d + 1."
day1_spells = wallet_summary.loc[wallet_summary["first_day"] == CAL_START_IDX].copy()  # the day-1 cohort of production (spell 0 of each wallet)
assert day1_spells["wid"].is_unique and not day1_spells["is_late_entrant"].any()
leavers = day1_spells.loc[day1_spells["exit_reason"] == "censored_filter_exit"].copy()
stayers = day1_spells.loc[day1_spells["exit_reason"] != "censored_filter_exit"].copy()

# Events dated up to t - 1 (an event dated d arrives on d + 1 <= t) and snapshots up to t only.
FOLLOWED_LIQ_DAYS = event_days_by_wallet(liquidation_calls, T_IDX - 1)
FOLLOWED_REPAY_DAYS = event_days_by_wallet(repays, T_IDX - 1)
EMPTY_DAYS = np.array([], dtype="int64")

leaver_wid = leavers["wid"].to_numpy().astype("int64")
leaver_last_day = leavers["last_day"].to_numpy().astype("int64")
spans = T_IDX - leaver_last_day
assert (spans >= 1).all(), "A censored_filter_exit wallet observed on t."
offsets = np.concatenate([[0], np.cumsum(spans)])
if len(leavers):
    flat_day = np.concatenate([np.arange(last + 1, T_IDX + 1) for last in leaver_last_day])
    assert int(flat_day.max()) <= T_IDX, "A snapshot after t."
    flat_position = UD_INDEX.get_indexer(np.repeat(leaver_wid, spans) * DAY_STRIDE + flat_day)
else:
    flat_day, flat_position = np.array([], dtype="int64"), np.array([], dtype="int64")
flat_present = flat_position >= 0
flat_debt = np.where(flat_present, UD_DEBT[np.maximum(flat_position, 0)], np.nan)
flat_hf = np.where(flat_present, UD_HF[np.maximum(flat_position, 0)], np.nan)


def follow_leavers(s7_min_debt_usd: float) -> pd.DataFrame:
    """The followed outcome of every leaver (``followed_outcome`` over its span of days), with the S7 debt floor given."""
    rows = []
    for number, (wid, last_day) in enumerate(zip(leaver_wid, leaver_last_day)):
        part, here = slice(offsets[number], offsets[number + 1]), flat_present[offsets[number] : offsets[number + 1]]
        rows.append(
            followed_outcome(
                flat_day[part][here], flat_debt[part][here], flat_hf[part][here], FOLLOWED_LIQ_DAYS.get(int(wid), EMPTY_DAYS),
                FOLLOWED_REPAY_DAYS.get(int(wid), EMPTY_DAYS), int(last_day), T_IDX, s7_min_debt_usd=s7_min_debt_usd,
            )
        )  # fmt: skip
    return pd.DataFrame(rows, index=leavers.index, columns=["outcome", "followed_day", "trigger", "dust_hf_le_1", "debt_end", "hf_end"])


followed = follow_leavers(MIN_DEBT_USD)
sensitivity = follow_leavers(0.0)  # every HF <= 1 counts as S7, whatever the debt
leavers = leavers.join(followed)
leavers["followed_state"] = [followed_state_label(o, d, h) for o, d, h in zip(leavers["outcome"], leavers["debt_end"], leavers["hf_end"])]
leavers["sens_outcome"], leavers["sens_day"] = sensitivity["outcome"], sensitivity["followed_day"]
leavers["days_to_event"] = np.where(leavers["outcome"].isin(["S7", "S1"]), leavers["followed_day"] - leavers["last_day"], np.nan)

# Exit cause: the first snapshot outside the filter (the day after the last observation).
first_position = UD_INDEX.get_indexer(leaver_wid * DAY_STRIDE + leaver_last_day + 1)
first_present = first_position >= 0
first_debt = np.where(first_present, UD_DEBT[np.maximum(first_position, 0)], np.nan)
first_rows = user_day.iloc[np.maximum(first_position, 0)]
first_stable_debt = np.where(first_present, first_rows["stable_debt_usd"].to_numpy(dtype=float), np.nan)
stable_debt_ok = first_stable_debt >= first_debt * (1.0 - STABLE_DEBT_TOLERANCE)
wallet_is_a = (leavers["profile"] == "A").to_numpy()
is_label_a = first_present & first_rows["is_profile_a"].eq(True).to_numpy()
is_label_b = first_present & first_rows["is_profile_b"].eq(True).to_numpy()
leavers["filter_exit_cause"] = classify_exit_cause(
    first_present, first_debt, stable_debt_ok,
    other_label=np.where(wallet_is_a, is_label_b, is_label_a), own_label=np.where(wallet_is_a, is_label_a, is_label_b),
)  # fmt: skip

# Checks: the rules against the production chain and the protected stretch.
assert leavers["filter_exit_cause"].isin(EXIT_CAUSES).all(), "A leaver is still in the filter on the day after its last observation."
assert leavers["followed_day"].between(leavers["last_day"] + 1, T_IDX).all(), "A followed event outside (last observation, t]."
assert leavers["outcome"].isin(["S7", "S1", "open", "unobserved"]).all()
assert (leavers["sens_outcome"].isin(["S7"]) | ~leavers["outcome"].eq("S7")).all(), "The sensitivity lost an S7 of the main rule."
assert (leavers.loc[leavers["outcome"] == "S7", "followed_day"] >= leavers.loc[leavers["outcome"] == "S7", "sens_day"]).all(), "The sensitivity is later than the main S7."
first_interval = leavers["followed_day"] == leavers["last_day"] + 1
assert not (first_interval & ((leavers["trigger"] == "liquidation_call") | (leavers["outcome"] == "S1"))).any(), (
    "An event of the first interval would already have ended the production spell."
)

# Table 1: the cohort and its exit reasons (production chain).
segment = pd.MultiIndex.from_product([SCENARIO_PRINT_ORDER, PROFILE_PRINT_ORDER], names=["scenario", "profile"])
cohort_exits = day1_spells.groupby(["scenario", "profile", "exit_reason"]).size().unstack("exit_reason").reindex(index=segment, columns=EXIT_REASONS).fillna(0).astype(int)
cohort_exits.insert(0, "day-1 cohort", day1_spells.groupby(["scenario", "profile"]).size().reindex(segment, fill_value=0))
cohort_exits["filter exits (%)"] = 100 * cohort_exits["censored_filter_exit"] / cohort_exits["day-1 cohort"].where(cohort_exits["day-1 cohort"] > 0)
assert (cohort_exits[EXIT_REASONS].sum(axis=1) == cohort_exits["day-1 cohort"]).all()
print("Day-1 cohort of production by exit reason (one row per wallet; the leavers are the `censored_filter_exit` column):")
display(cohort_exits.rename(index=SCENARIO_LABEL, level="scenario").round(1))

# Table 2: exit causes.
exit_causes = leavers.groupby(["scenario", "profile", "filter_exit_cause"]).size().unstack("filter_exit_cause").reindex(index=segment, columns=EXIT_CAUSES).fillna(0).astype(int)
exit_causes["leavers"] = exit_causes.sum(axis=1)
assert (exit_causes["leavers"].to_numpy() == cohort_exits["censored_filter_exit"].to_numpy()).all()
print("Exit cause, from the first snapshot outside the filter (the first reason that applies, in this order):")
display(exit_causes.rename(index=SCENARIO_LABEL, level="scenario"))

# Table 3: followed outcomes.
leavers["outcome_label"] = np.select(
    [leavers["outcome"] == "S7", leavers["outcome"].isin(["S1", "unobserved"]), leavers["outcome"] == "open"],
    ["S7 by " + leavers["trigger"].replace({"liquidation_call": "liquidationCall", "hf": "HF <= 1"}), leavers["outcome"], "open on t: " + leavers["followed_state"]],
    default="",
)
OUTCOME_COLUMNS = ["S7 by liquidationCall", "S7 by HF <= 1", "S1"] + [f"open on t: {state}" for state in FOLLOWED_OPEN_STATES] + ["unobserved"]
followed_outcomes = leavers.groupby(["scenario", "profile", "outcome_label"]).size().unstack("outcome_label").reindex(index=segment, columns=OUTCOME_COLUMNS).fillna(0).astype(int)
followed_outcomes["leavers"] = followed_outcomes.sum(axis=1)
assert (followed_outcomes["leavers"].to_numpy() == cohort_exits["censored_filter_exit"].to_numpy()).all(), "Followed outcomes do not add up to the leavers."
print("Followed outcome of the leavers up to the snapshot of t (the first event; open wallets by their Health Factor state on t):")
display(followed_outcomes.loc[:, (followed_outcomes != 0).any(axis=0) | followed_outcomes.columns.isin(OUTCOME_COLUMNS[:3] + ["unobserved", "leavers"])].rename(index=SCENARIO_LABEL, level="scenario").T)

# Table 4: dust HF <= 1 and the sensitivity with every HF <= 1 counted as S7.
dust_table = pd.DataFrame(
    {
        "leavers": leavers.groupby(["scenario", "profile"]).size(),
        "HF <= 1 with debt < USD 100 (wallets, not S7)": leavers.groupby(["scenario", "profile"])["dust_hf_le_1"].sum(),
        "S7 (main rule)": leavers.loc[leavers["outcome"] == "S7"].groupby(["scenario", "profile"]).size(),
        "S7 if every HF <= 1 counts": leavers.loc[leavers["sens_outcome"] == "S7"].groupby(["scenario", "profile"]).size(),
    }
).reindex(segment).fillna(0).astype(int)  # fmt: skip
dust_table["extra S7 in the sensitivity"] = dust_table["S7 if every HF <= 1 counts"] - dust_table["S7 (main rule)"]
assert (dust_table["extra S7 in the sensitivity"] >= 0).all()
print("Dust: wallets with HF <= 1 and a debt below the minimum before the end of their follow-up (not counted as S7), and the sensitivity:")
display(dust_table.rename(index=SCENARIO_LABEL, level="scenario"))

# Table 5: days from the last observation in the filter to the arrival at the event.
timing = (
    leavers.loc[leavers["outcome"].isin(["S7", "S1"])].groupby(["scenario", "profile", "outcome_label"])["days_to_event"]
    .describe(percentiles=[0.25, 0.5, 0.75])[["count", "min", "25%", "50%", "75%", "max"]]
)  # fmt: skip
print("Days from the last observation in the filter to the arrival at S7 or S1 (day of arrival minus day of the last observation):")
display(timing.rename(index=SCENARIO_LABEL, level="scenario").round(1))

# Table 6: informative censoring: leavers (after the exit) against stayers (whole window), and the cohort with its leavers censored or followed.
stayers["final_label"] = stayers["final_state"].where(stayers["final_state"].isin(["S7", "S1"]), "open")
stayers["days_at_risk"] = stayers["event_day"] - CAL_START_IDX
leavers["days_at_risk"] = leavers["followed_day"] - leavers["last_day"]
comparison_rows = []
for scenario_key, profile in segment:
    s_block = stayers.loc[(stayers["scenario"] == scenario_key) & (stayers["profile"] == profile)]
    l_block = leavers.loc[(leavers["scenario"] == scenario_key) & (leavers["profile"] == profile)]
    cohort_size = len(s_block) + len(l_block)
    s_s7, s_s1 = int((s_block["final_label"] == "S7").sum()), int((s_block["final_label"] == "S1").sum())
    l_s7, l_s1 = int((l_block["outcome"] == "S7").sum()), int((l_block["outcome"] == "S1").sum())

    def comparison_row(group: str, n: int, s7: int, s1: int, days: float) -> dict[str, object]:
        return {
            "scenario": SCENARIO_LABEL[scenario_key], "profile": profile, "group": group, "wallets": n, "S7": s7, "S1": s1,
            "S7 (%)": 100 * s7 / n if n else np.nan, "S1 (%)": 100 * s1 / n if n else np.nan,
            "wallet-days at risk": days, "S7 per 1,000 wallet-days": 1000 * s7 / days if days else np.nan, "S1 per 1,000 wallet-days": 1000 * s1 / days if days else np.nan,
        }  # fmt: skip

    comparison_rows += [
        comparison_row("stayed in the filter (whole window)", len(s_block), s_s7, s_s1, float(s_block["days_at_risk"].sum())),
        comparison_row("left the filter, followed after the exit", len(l_block), l_s7, l_s1, float(l_block["days_at_risk"].sum())),
        comparison_row("day-1 cohort, leavers censored (production)", cohort_size, s_s7, s_s1, np.nan),
        comparison_row("day-1 cohort, leavers followed", cohort_size, s_s7 + l_s7, s_s1 + l_s1, np.nan),
    ]
censoring_comparison = pd.DataFrame(comparison_rows).set_index(["scenario", "profile", "group"])
print("Informative censoring: S7 and S1 of the wallets that left the filter (after the exit) against those that stayed, and the cohort with its leavers censored or followed:")
display(censoring_comparison.round(2))

# The four exported columns for the whole day-1 cohort: the leavers by the followed rules, the others repeat the production outcome.
trigger_name = {"S7_hf": "hf", "S7_liquidation_call": "liquidation_call"}
stayers_part = pd.DataFrame(
    {
        "scenario": stayers["scenario"], "user_id": stayers["user_id"], "followed_final_state": stayers["final_state"],
        "followed_event_date": day_index_to_date(stayers["scenario"], stayers["event_day"]),
        "followed_s7_trigger": stayers["type"].map(trigger_name), "filter_exit_cause": np.nan,
    }
)  # fmt: skip
leavers_part = pd.DataFrame(
    {
        "scenario": leavers["scenario"], "user_id": leavers["user_id"], "followed_final_state": leavers["followed_state"],
        "followed_event_date": day_index_to_date(leavers["scenario"], leavers["followed_day"]),
        "followed_s7_trigger": leavers["trigger"].mask(leavers["trigger"] == "").where(leavers["outcome"] == "S7"), "filter_exit_cause": leavers["filter_exit_cause"],
    }
)  # fmt: skip
followed_export_df = pd.concat([stayers_part, leavers_part], ignore_index=True)
followed_export_df["scenario"] = followed_export_df["scenario"].map(SCENARIO_LABEL)
followed_export_df.insert(2, "cohort", "day1")
assert len(followed_export_df) == len(day1_spells) and not followed_export_df.duplicated(["scenario", "user_id"]).any()
assert followed_export_df["followed_final_state"].isin(FOLLOWED_STATES).all()
assert int(stayers["event_day"].max()) <= T_IDX and int(leavers["followed_day"].max()) <= T_IDX, "A followed or production event after t."
print(f"Followed columns built for {len(followed_export_df):,} day-1 wallets ({len(leavers):,} leavers followed after the exit); exported in Section 18.")

# %% [markdown]
# **Reading (full run; baseline A, baseline B, stress A, stress B).**
#
# - **Who leaves.** Of the day-1 cohorts of 2,519, 266, 3,679 and 340 wallets, 114, 12, 128 and 14 end as `censored_filter_exit` (4.5%, 4.5%, 3.5%, 4.1%).
# - **Exit causes** (first snapshot outside the filter): collateral mix 60, 6, 97, 11; debt no longer 100% stablecoin 37, 5, 23, 2; debt below the minimum 17, 1, 8, 1. **No leaver is absent from that snapshot and none qualifies for the other profile** (0 in `out_of_snapshot` and in `other_profile_label`): the exits are changes in the composition of the same position, not wallets that vanish or switch from A to B.
# - **Followed outcome up to $t$.** `S7`: none in the baseline, 4 in stress A (3 by `liquidationCall` and 1 by $HF \le 1$) and none in stress B. `S1`: 10 in baseline A (8.8% of its leavers), none in baseline B, 7 in stress A (5.5%), none in stress B. The rest are open on $t$ (104, 12, 117 and 14 wallets, mostly in `S2`-`S4`; 4, 1, 4 and 1 of them with $HF \le 1$ and a debt below the minimum) and **no wallet is `unobserved`**: every leaver either has an event or is in the snapshot of $t$.
# - **Dust and sensitivity.** The wallets with $HF \le 1$ and a debt below USD 100 at some snapshot of their follow-up (not counted as `S7`) are 5, 1, 5 and 1. If every $HF \le 1$ counted as `S7`, the leavers' `S7` would be 5, 1, 8 and 1 (instead of 0, 0, 4 and 0): small positions that the minimum debt leaves out.
# - **Timing.** Days from the last observation in the filter to the arrival: `S1` median 8.5 days in baseline A (quartiles 3.25 and 12, maximum 20; 10 wallets) and 3 in stress A (quartiles 3 and 9, maximum 26; 7 wallets); the stress `S7` by `liquidationCall` arrive after 2 days (median; maximum 9; 3 wallets) and the one by $HF \le 1$ after 1 day.
# - **Leavers against stayers** (`S7` and `S1` as a share of the group, and per 1,000 wallet-days at risk; the leavers only after the exit). Baseline A: stayers 0.62% `S7` (15 of 2,405; 0.22 per 1,000 days) and 11.4% `S1` (275; 4.03), leavers 0% (0 of 114) and 8.8% (10; 6.07 per 1,000 days). Baseline B: stayers 1.18% (3 of 254) and 8.3% (21), leavers 0 of 12 and 0 of 12 (195 wallet-days). Stress A: stayers 3.86% (137 of 3,551; 1.35 per 1,000 days) and 8.2% (291; 2.86), leavers 3.1% (4 of 128; 2.53 per 1,000 days) and 5.5% (7; 4.43). Stress B: stayers 4.0% (13 of 326) and 4.0% (13), leavers 0 of 14 and 0 of 14 (118 wallet-days). The leavers' wallet-days are few (1,647, 195, 1,581 and 118) and the events are 0 to 10 per cell, so the rates are imprecise and no interval is computed: in stress A the `S7` rate after the exit is about twice that of the stayers on 4 events, and in baseline A the `S1` rate is higher, but these figures do not allow concluding that the exit is uninformative or that it is informative.
# - **Effect on the cohort.** With the leavers censored (production) or followed, the share of the day-1 cohort ending in `S7` is 0.60% and 0.60% in baseline A, 1.13% and 1.13% in baseline B, 3.72% and 3.83% in stress A (137 and 141 wallets) and 3.82% and 3.82% in stress B; in `S1`, 10.9% and 11.3% (275 and 285), 7.9% and 7.9%, 7.9% and 8.1% (291 and 298) and 3.8% and 3.8%. Following the leavers changes the cohort rates by about 0.1 percentage points in `S7` and at most 0.4 in `S1`, because the leavers are 3.5%-4.5% of each cohort and few of them have an event before $t$.
# - **Scope.** This is an in-sample comparison up to $t$ and a day-1 cohort that leaves the filter for composition reasons; it tests the chain together with the assumption that leaving the filter does not inform about the outcome. An open wallet may still have an event after $t$ (it belongs to the out-of-time window). The comparison of the in-sample backtest with the three treatments of the leavers (censored in their last state, left out, followed) is made in notebook 04 from the four exported columns.

# %% [markdown]
# # Part D. Estimation
#
# From the calibration transitions `markov_transitions_df` (always split by market regime, `baseline_mar2024` and `stress_aug2024`, and collateral profile, A and B): the count matrices $\mathbf{N}$ and the row-stochastic daily matrices $\mathbf{P}$ (Section 10), and the 30-day projection $\mathbf{P}^{30}$, the PD $[\mathbf{P}^{30}]_{i,S7}$ and its wallet-level bootstrap intervals (Section 11).
#
# ## 10. Empirical transition matrices N and P
#
# ### 10.1 Daily matrices
#
# Four daily count matrices $\mathbf{N}$ and probability matrices $\mathbf{P}$ are assembled from `transition_pair` in the calibration transitions: one per market regime (`baseline_mar2024`, `stress_aug2024`) and collateral profile (A, B).
#
# Rows and columns follow `STATE_ORDER`. Each transient row (S2-S6) is normalized by its sum. **The rows of `S1` and `S7` are set to the identity by definition** ($P_{S1,S1} = P_{S7,S7} = 1$): they are absorbing states, so no transition out of them is ever observed and their rows of $\mathbf{N}$ are 0 (the old notebook obtained them from forward-filled frozen paths). A transient row with no observed transition cannot be estimated; it takes the identity so that $\mathbf{P}$ stays row-stochastic, and it is flagged in the printout (its `n` is 0, `row_empty` is `True` in the export, and its $\mathbf{P}^{30}$ row is left empty there).

# %%
def row_normalize(counts: np.ndarray, empty_value: float) -> np.ndarray:
    """Row-normalize stacked count matrices (..., K, K); empty rows take empty_value."""
    row_totals = counts.sum(axis=-1, keepdims=True)
    safe_totals = np.where(row_totals > 0, row_totals, 1.0)
    return np.where(row_totals > 0, counts / safe_totals, empty_value)


def set_absorbing_rows(matrix: np.ndarray) -> np.ndarray:
    """Set the S1 and S7 rows of stacked matrices (..., K, K) to the identity (absorbing by definition)."""
    out = matrix.copy()
    for idx in ABSORBING_IDX:
        out[..., idx, :] = 0.0
        out[..., idx, idx] = 1.0
    return out


def fill_empty_rows(matrix: np.ndarray) -> np.ndarray:
    """Replace the all-NaN rows (transient states never observed as origin) by identity rows."""
    empty = np.isnan(matrix).all(axis=-1, keepdims=True)
    return np.where(empty, np.eye(N_STATES), matrix)


def build_empirical_transition_matrices(subset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return empirical count matrix N and row-stochastic matrix P.

    N is the frequency of transition_pair values (S1 and S7 rows are 0). In P the S1 and S7 rows are
    identity by definition, and transient rows without observed transitions are identity as well.
    """
    counts = pd.DataFrame(0.0, index=STATE_ORDER, columns=STATE_ORDER)
    if not subset.empty:
        counts = (
            pd.crosstab(subset["state"], subset["next_state"])
            .reindex(index=STATE_ORDER, columns=STATE_ORDER, fill_value=0)
            .astype(float)
        )
    assert counts.loc[ABSORBING_STATES].to_numpy().sum() == 0, "Counts found on an absorbing row."
    daily = fill_empty_rows(set_absorbing_rows(row_normalize(counts.to_numpy(dtype=float), np.nan)))
    return counts, pd.DataFrame(daily, index=STATE_ORDER, columns=STATE_ORDER)


def unobserved_origin_states(counts_n: pd.DataFrame) -> list[str]:
    """Transient states without a single observed transition."""
    return [state for state in TRANSIENT_STATES if counts_n.loc[state].sum() == 0]


def subset_transitions(transitions: pd.DataFrame, scenario_key: str, profile: str) -> pd.DataFrame:
    """Return the transitions of one market regime and collateral profile."""
    mask = transitions["scenario"].eq(scenario_key) & transitions["profile"].eq(profile)
    return transitions.loc[mask]


empirical_N: dict[tuple[str, str], pd.DataFrame] = {}
empirical_P: dict[tuple[str, str], pd.DataFrame] = {}
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.ravel()

plot_idx = 0
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        subset = subset_transitions(markov_transitions_df, scenario_key, profile)
        counts_n, transition_p = build_empirical_transition_matrices(subset)
        counts_n = counts_n.astype(int).rename_axis(index="current_state", columns="next_state")
        empirical_N[(scenario_label, profile)] = counts_n
        empirical_P[(scenario_label, profile)] = transition_p
        assert np.allclose(transition_p.sum(axis=1), 1.0), "A row of P does not sum to 1."

        ax = axes[plot_idx]
        sns.heatmap(
            transition_p,
            ax=ax,
            annot=True,
            fmt=".4f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            linewidths=0.4,
            cbar_kws={"label": "Transition probability"},
        )
        ax.set_title(f"Empirical daily P  |  {scenario_label}  |  {PROFILE_TITLES[profile]}")
        ax.set_xlabel("Next state")
        ax.set_ylabel("Current state")

        print(
            f"{scenario_label} | {PROFILE_TITLES[profile]}: N={len(subset):,}  "
            f"N(S2..S6 -> S1)={int(counts_n['S1'].sum()):,}  N(S2..S6 -> S7)={int(counts_n['S7'].sum()):,}  "
            f"P(S1->S1)={transition_p.loc['S1', 'S1']:.1f}  P(S7->S7)={transition_p.loc['S7', 'S7']:.1f}"
        )
        print(f"  row sums: {transition_p.sum(axis=1).round(6).tolist()}")
        missing_states = unobserved_origin_states(counts_n)
        if missing_states:
            print(f"  WARNING: no observed transitions from {missing_states}; their rows are identity (not estimated).")
        plot_idx += 1

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 10.2 Absolute frequency matrices N
#
# Rows are the state at day $t$ and columns the state at $t+1$, both ordered `S1` to `S7`. Row totals give the number of observed transitions behind each row of $\mathbf{P}$; the `S1` and `S7` rows are 0 by construction. Origin states with fewer than `MIN_ROW_DEPTH` transitions are flagged as thin; their probabilities should be read together with the bootstrap intervals of Section 11.

# %%
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        subset = subset_transitions(markov_transitions_df, scenario_key, profile)
        counts_n = empirical_N[(scenario_label, profile)]

        frequency_table = counts_n.copy()
        frequency_table["row_total"] = frequency_table.sum(axis=1)
        frequency_table.loc["column_total"] = frequency_table.sum(axis=0)

        row_depth = counts_n.loc[TRANSIENT_STATES].sum(axis=1)
        thin_rows = row_depth.loc[row_depth < MIN_ROW_DEPTH]
        print(
            f"\n{scenario_label} | {PROFILE_TITLES[profile]}  "
            f"(N={int(row_depth.sum()):,}, wallets with a transition={subset['user_id'].nunique():,})"
        )
        display(frequency_table)
        if thin_rows.empty:
            print(f"  All transient origin states have at least {MIN_ROW_DEPTH} transitions.")
        else:
            thin_text = ", ".join(f"{state}={n}" for state, n in thin_rows.items())
            print(f"  Thin origin states (< {MIN_ROW_DEPTH} transitions): {thin_text}")

# %% [markdown]
# ## 11. 30-day horizon: P^30, PD and bootstrap confidence intervals
#
# ### 11.1 Projection P^30 and PD by origin state
#
# The 30-day matrix is the matrix power of the daily matrix, $\mathbf{P}^{30}$, and the PD of an origin state $i$ is the probability of having arrived at `S7` (liquidation or eligibility for liquidation) at least once within the horizon, the first arrival: $\text{PD}_i = [\mathbf{P}^{30}]_{i,S7}$. It is not the probability that the protocol ends with bad debt. Every projection of the notebook (the point estimate, each bootstrap replicate, the sensitivities of Part E and the round trip of the export) goes through `project_horizon`, which applies `np.linalg.matrix_power` to a single matrix or to a stack of matrices. `compute_horizon_matrix` wraps it with shape and finiteness checks, and `validate_horizon_matrix` checks that the result is stochastic and that its `S7` column equals `horizon_pd`. A transient row without observed transitions is an identity row of $\mathbf{P}$ (Section 10) and is not an estimate.

# %%
def project_horizon(daily: np.ndarray, horizon_days: int = HORIZON_DAYS) -> np.ndarray:
    """Horizon projection P^horizon_days of a daily matrix (K, K) or of a stack of matrices (..., K, K)."""
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be a positive integer, got {horizon_days}.")
    return np.linalg.matrix_power(daily, horizon_days)


def horizon_pd(transition_p: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> pd.Series:
    """Cumulative probability of reaching S7 within horizon_days, by origin state."""
    power = project_horizon(transition_p.to_numpy(), horizon_days)
    return pd.Series(power[:, S7_STATE_IDX], index=transition_p.index)


def compute_horizon_matrix(transition_p: pd.DataFrame, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """Return the full horizon_days-step transition matrix P^horizon_days."""
    if list(transition_p.index) != STATE_ORDER or list(transition_p.columns) != STATE_ORDER:
        raise ValueError("Daily transition matrix rows and columns must follow STATE_ORDER.")
    daily = transition_p.to_numpy(dtype=float)
    if not np.isfinite(daily).all():
        raise ValueError("Daily transition matrix contains non-finite values.")
    return pd.DataFrame(
        project_horizon(daily, horizon_days),
        index=pd.Index(STATE_ORDER, name="current_state"),
        columns=STATE_ORDER,
    )


def validate_horizon_matrix(
    horizon_p: pd.DataFrame, daily_p: pd.DataFrame, segment: str, horizon_days: int = HORIZON_DAYS, tolerance: float = STOCHASTIC_TOLERANCE
) -> None:
    """Raise if P^horizon_days is not a valid stochastic matrix consistent with ``horizon_pd``."""
    values = horizon_p.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{segment}: P^{horizon_days} contains non-finite values.")
    if (values < -tolerance).any():
        raise ValueError(f"{segment}: P^{horizon_days} contains negative probabilities.")
    if not np.allclose(values.sum(axis=1), 1.0, atol=tolerance):
        raise ValueError(f"{segment}: P^{horizon_days} rows do not sum to 1.")
    reference_pd = horizon_pd(daily_p, horizon_days).to_numpy(dtype=float)
    if not np.allclose(values[:, S7_STATE_IDX], reference_pd, atol=tolerance):
        raise AssertionError(f"{segment}: S7 column does not match horizon_pd.")


empirical_P30: dict[tuple[str, str], pd.DataFrame] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        daily_p = empirical_P[(scenario_label, profile)]
        horizon_p = compute_horizon_matrix(daily_p)
        validate_horizon_matrix(horizon_p, daily_p, f"{scenario_label} | {profile}")
        empirical_P30[(scenario_label, profile)] = horizon_p
print(f"P^{HORIZON_DAYS} computed and validated for {len(empirical_P30)} segments (stochastic rows, S7 column equal to horizon_pd).")

# %% [markdown]
# ### 11.2 Wallet-level bootstrap confidence intervals
#
# Daily transitions of the same wallet are serially dependent, so resampling individual transitions would understate the variance. The bootstrap resamples **wallets** (the cluster) with replacement and keeps each wallet's full path.
#
# Implementation: each wallet's transitions are compressed into a 7x7 count vector $C_w$. A replicate draws multinomial weights $w \sim \text{Multinomial}(n, 1/n)$ over the $n$ wallets, which is equivalent to sampling `user_id` with replacement, and its count matrix is $\sum_w w_w C_w$. All $B = 500$ replicates are obtained with a single matrix product. In every replicate the `S1` and `S7` rows are the identity by definition.
#
# For each origin state the table reports the point estimate and the 2.5% / 97.5% percentiles of the one-step probability $P_{i,S7}$ of arriving at `S7`, plus the same interval for the 30-day PD $[\mathbf{P}^{30}]_{i,S7}$. Replicates in which an origin state is never visited are excluded from that row's daily percentiles (`n_valid_draws`); for the 30-day PD such a row follows the Section 10 convention (an identity row).

# %%
def wallet_count_matrix(subset: pd.DataFrame) -> np.ndarray:
    """Return per-wallet transition counts with shape (n_wallets, n_states**2)."""
    wallet_codes, _ = pd.factorize(subset["user_id"])
    origin = subset["state"].map(STATE_INDEX)
    target = subset["next_state"].map(STATE_INDEX)
    if origin.isna().any() or target.isna().any():
        raise ValueError("Transitions contain states outside STATE_ORDER.")

    n_cells = N_STATES * N_STATES
    n_wallets = int(wallet_codes.max()) + 1
    flat_index = (
        wallet_codes.astype(np.int64) * n_cells
        + origin.to_numpy(dtype=np.int64) * N_STATES
        + target.to_numpy(dtype=np.int64)
    )
    counts = np.bincount(flat_index, minlength=n_wallets * n_cells)
    return counts.reshape(n_wallets, n_cells).astype(np.float64)


def wallet_bootstrap_s7_ci(
    subset: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    horizon_days: int = HORIZON_DAYS,
    return_replicates: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Wallet-level (cluster) bootstrap of the transition probabilities into S7.

    user_ids are resampled with replacement through multinomial weights, so
    every replicate keeps complete wallet paths and their serial dependence.
    Returns point estimates and percentile intervals for the one-step
    probability P[i, S7] and the horizon PD [P^horizon_days][i, S7]. An empty
    subset returns a table of NaN.

    With ``return_replicates = True`` (opt-in; the table is the same) it returns ``(table, replicates)``,
    where ``replicates`` has shape (n_bootstrap, N_STATES) and holds the horizon PD of every replicate and
    origin state (NaN for an empty subset); Section 11.3 uses it to count the replicates with PD = 0.
    """
    if subset.empty:
        empty_columns = [
            "row_depth_N", "n_valid_draws", "pd_daily_point", "pd_daily_ci_low", "pd_daily_ci_high",
            "pd_daily_boot_se", f"pd_{horizon_days}d_point", f"pd_{horizon_days}d_ci_low", f"pd_{horizon_days}d_ci_high",
        ]  # fmt: skip
        empty_table = pd.DataFrame(np.nan, index=pd.Index(STATE_ORDER, name="current_state"), columns=empty_columns)
        return (empty_table, np.full((n_bootstrap, N_STATES), np.nan)) if return_replicates else empty_table

    wallet_counts = wallet_count_matrix(subset)
    n_wallets = wallet_counts.shape[0]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_wallets, np.full(n_wallets, 1.0 / n_wallets), size=n_bootstrap).astype(np.float64)
    boot_counts = (weights @ wallet_counts).reshape(n_bootstrap, N_STATES, N_STATES)
    point_counts = wallet_counts.sum(axis=0).reshape(N_STATES, N_STATES)

    point_daily = set_absorbing_rows(row_normalize(point_counts, empty_value=np.nan))
    boot_daily = set_absorbing_rows(row_normalize(boot_counts, empty_value=np.nan))
    point_horizon = project_horizon(fill_empty_rows(point_daily), horizon_days)
    boot_horizon = project_horizon(fill_empty_rows(boot_daily), horizon_days)

    boot_pd_daily = boot_daily[:, :, S7_STATE_IDX]
    boot_pd_horizon = boot_horizon[:, :, S7_STATE_IDX]
    low_q, high_q = CI_PERCENTILES
    with warnings.catch_warnings():
        # Origin states never visited in any replicate produce all-NaN slices.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        daily_low, daily_high = np.nanpercentile(boot_pd_daily, [low_q, high_q], axis=0)
        daily_se = np.nanstd(boot_pd_daily, axis=0, ddof=1)
    horizon_low, horizon_high = np.percentile(boot_pd_horizon, [low_q, high_q], axis=0)

    table = pd.DataFrame(
        {
            "row_depth_N": point_counts.sum(axis=1).astype(int),
            "n_valid_draws": np.isfinite(boot_pd_daily).sum(axis=0),
            "pd_daily_point": point_daily[:, S7_STATE_IDX],
            "pd_daily_ci_low": daily_low,
            "pd_daily_ci_high": daily_high,
            "pd_daily_boot_se": daily_se,
            f"pd_{horizon_days}d_point": point_horizon[:, S7_STATE_IDX],
            f"pd_{horizon_days}d_ci_low": horizon_low,
            f"pd_{horizon_days}d_ci_high": horizon_high,
        },
        index=pd.Index(STATE_ORDER, name="current_state"),
    )
    return (table, boot_pd_horizon) if return_replicates else table


bootstrap_s7_ci: dict[tuple[str, str], pd.DataFrame] = {}

for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        subset = subset_transitions(markov_transitions_df, scenario_key, profile)
        ci_table = wallet_bootstrap_s7_ci(subset)
        bootstrap_s7_ci[(scenario_label, profile)] = ci_table

        if not subset.empty:
            reference_pd = empirical_P[(scenario_label, profile)]["S7"].to_numpy()
            point_pd = ci_table["pd_daily_point"].to_numpy()
            observed_rows = ~np.isnan(point_pd)
            if not np.allclose(point_pd[observed_rows], reference_pd[observed_rows]):
                raise AssertionError(f"Bootstrap point estimates do not match Section 10 for {scenario_label} | {profile}.")

        print(
            f"\n{scenario_label} | {PROFILE_TITLES[profile]}  "
            f"(wallets with a transition={subset['user_id'].nunique():,}, B={N_BOOTSTRAP}, "
            f"CI={CI_PERCENTILES[0]}%-{CI_PERCENTILES[1]}%)"
        )
        display(ci_table.round(6))

# %% [markdown]
# #### Per-class transitions and per-wallet counts (input of the credibility part)
#
# The credibility part works on all the classes together. The next cell exposes, for every scenario and every class of `ACTIVE_CLASSES` (the five of `CREDIBILITY_CLASSES`, or four when AAVE is merged into GOV, Section 9.2):
#
# - `CLASS_TRANSITIONS[(scenario_label, class)]`: the calibration transitions of the class, with the same columns as `subset_transitions`. For A and B they are exactly the tables of Sections 10-11 (`subset_transitions(markov_transitions_df, ...)`); for the auxiliary classes they come from the chains of Section 9.2.
# - `CLASS_WALLET_COUNTS[(scenario_label, class)]`: `wallet_count_matrix` of those transitions, shape (wallets, 49) with the cells in row-major (origin, target) order, wallets in order of first appearance, as the bootstrap of this section uses them.
#
# The keys follow `empirical_N` and `bootstrap_s7_ci` (the scenario label of Section 1). The cell checks that the summed per-wallet counts are the count matrix $\mathbf{N}$ of Section 10 for A and B and the one `build_empirical_transition_matrices` gives for the other classes.

# %%
CLASS_TRANSITIONS: dict[tuple[str, str], pd.DataFrame] = {}
CLASS_WALLET_COUNTS: dict[tuple[str, str], np.ndarray] = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    for credibility_class in ACTIVE_CLASSES:
        source = markov_transitions_df if credibility_class in PROFILE_KEYS else aux_class_transitions_df
        subset = subset_transitions(source, scenario_key, credibility_class)
        wallet_counts = wallet_count_matrix(subset) if not subset.empty else np.zeros((0, N_STATES * N_STATES))
        CLASS_TRANSITIONS[(scenario_label, credibility_class)] = subset
        CLASS_WALLET_COUNTS[(scenario_label, credibility_class)] = wallet_counts

        summed = wallet_counts.sum(axis=0).reshape(N_STATES, N_STATES)
        expected = build_empirical_transition_matrices(subset)[0].to_numpy()
        assert np.array_equal(summed, expected), f"{scenario_label} | {credibility_class}: wallet counts differ from N."
        if credibility_class in PROFILE_KEYS:
            assert np.array_equal(summed, empirical_N[(scenario_label, credibility_class)].to_numpy())

print(f"Per-class objects: {len(CLASS_TRANSITIONS)} (scenario, class) pairs for the classes {ACTIVE_CLASSES}")
print("Transitions and wallets with a transition by (scenario, class):")
display(
    pd.DataFrame(
        {
            "transitions": {key: len(table) for key, table in CLASS_TRANSITIONS.items()},
            "wallets_with_transition": {key: counts.shape[0] for key, counts in CLASS_WALLET_COUNTS.items()},
        }
    ).rename_axis(["scenario", "credibility_class"])
)

# %% [markdown]
# ### 11.3 Data sufficiency by origin state
#
# Before any smoothing, how much information does each origin state carry? For every segment (the four A and B segments; the auxiliary classes only as context) and every origin state S2-S6 the section reports:
#
# - **Events.** Transitions $n$, distinct wallets, transitions into S6 and into S7, the daily frequencies $\hat p(i \to S7)$ and $\hat p(i \to \text{worse})$ (any state after $i$ in the S2-S7 order; a repayment is not worse), and, for a cell with no event, the **rule-of-three** 95% upper bound $3/n$.
# - **Interval of the PD.** $\text{PD}_{30}$ with its 95% wallet-bootstrap interval of Section 11.2, the interval width and the share of bootstrap replicates with $\text{PD}_{30} = 0$ (`wallet_bootstrap_s7_ci(..., return_replicates=True)` returns the replicates; its table is the one of 11.2, asserted). A replicate in which the origin state is never visited has an identity row, hence $\text{PD}_{30} = 0$, as in 11.2.
# - **Concentration.** The share of the worsening transitions and of the S7 transitions of the row that come from the five wallets with the most of them: a high share means the row depends on a handful of wallets.
# - **Required sample size.** The $n$ that gives a 95% interval of $\pm 50\%$ (relative) for $p = p(i \to S7)$: $n^{*} = (1.96 / 0.5)^2 \, (1 - p) / p$, using $p = 3/n$ when the cell has no S7 event, and its ratio to the $n$ available. It assumes independent transitions, so it is a lower bound: the transitions of a wallet are serially dependent and the wallet bootstrap interval is wider.

# %%
def top_wallet_share(by_wallet: np.ndarray, top: int = SUFFICIENCY_TOP_WALLETS) -> float:
    """Share of the total that comes from the ``top`` wallets with the largest value (NaN if the total is 0)."""
    total = by_wallet.sum()
    return float(np.sort(by_wallet)[::-1][:top].sum() / total) if total > 0 else np.nan


def origin_state_sufficiency(wallet_counts: np.ndarray, ci_table: pd.DataFrame, boot_pd_horizon: np.ndarray) -> pd.DataFrame:
    """Data sufficiency of every transient origin state of one segment (events, interval, concentration, required n).

    ``wallet_counts`` is the per-wallet count matrix (wallets, 49), ``ci_table`` the table of ``wallet_bootstrap_s7_ci``
    and ``boot_pd_horizon`` its replicates of the horizon PD (replicates, 7).
    """
    counts = wallet_counts.reshape(-1, N_STATES, N_STATES)  # (wallet, origin, target)
    top = SUFFICIENCY_TOP_WALLETS
    rows = {}
    for origin in TRANSIENT_STATES:
        i = STATE_INDEX[origin]
        from_origin = counts[:, i, :]
        n = float(from_origin.sum())
        worse_by_wallet = from_origin[:, i + 1 :].sum(axis=1)  # the states after the origin (S1 is column 0)
        s7_by_wallet = from_origin[:, S7_STATE_IDX]
        n_worse, n_s7 = float(worse_by_wallet.sum()), float(s7_by_wallet.sum())
        has_rows = n > 0
        p_s7 = n_s7 / n if has_rows else np.nan
        p_worse = n_worse / n if has_rows else np.nan
        p_basis = "none" if not has_rows else ("observed" if n_s7 > 0 else "rule of three")
        p_used = p_s7 if n_s7 > 0 else (RULE_OF_THREE / n if has_rows else np.nan)
        n_required = (Z_95 / SUFFICIENCY_REL_HALFWIDTH) ** 2 * (1.0 - p_used) / p_used if has_rows and p_used < 1.0 else np.nan
        low, high = ci_table.loc[origin, f"pd_{HORIZON_DAYS}d_ci_low"], ci_table.loc[origin, f"pd_{HORIZON_DAYS}d_ci_high"]
        rows[origin] = {
            "n": int(n),
            "wallets": int((from_origin.sum(axis=1) > 0).sum()),
            "to_s6": int(from_origin[:, STATE_INDEX["S6"]].sum()),
            "to_s7": int(n_s7),
            "to_worse": int(n_worse),
            "p_s7": p_s7,
            "p_worse": p_worse,
            "s7_upper_rule3": RULE_OF_THREE / n if has_rows and n_s7 == 0 else np.nan,
            "worse_upper_rule3": RULE_OF_THREE / n if has_rows and n_worse == 0 else np.nan,
            "pd30": ci_table.loc[origin, f"pd_{HORIZON_DAYS}d_point"] if has_rows else np.nan,  # a row without transitions is not estimated
            "pd30_ci_low": low if has_rows else np.nan,
            "pd30_ci_high": high if has_rows else np.nan,
            "pd30_ci_width": high - low if has_rows else np.nan,
            "share_pd30_zero": float((boot_pd_horizon[:, i] == 0.0).mean()) if has_rows else np.nan,
            f"top{top}_share_worse": top_wallet_share(worse_by_wallet),
            f"top{top}_share_s7": top_wallet_share(s7_by_wallet),
            "p_basis": p_basis,
            "n_required": float(np.ceil(n_required)) if np.isfinite(n_required) else np.nan,
            "n_over_required": n / n_required if np.isfinite(n_required) and n_required > 0 else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("origin_state")


sufficiency_parts = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    for credibility_class in ACTIVE_CLASSES:
        key = (scenario_label, credibility_class)
        ci_table, boot_pd_horizon = wallet_bootstrap_s7_ci(CLASS_TRANSITIONS[key], return_replicates=True)
        if credibility_class in PROFILE_KEYS:
            pd.testing.assert_frame_equal(ci_table, bootstrap_s7_ci[key])  # the opt-in return leaves the table of 11.2 unchanged
        sufficiency_parts[key] = origin_state_sufficiency(CLASS_WALLET_COUNTS[key], ci_table, boot_pd_horizon)
data_sufficiency = pd.concat(sufficiency_parts, names=["scenario", "credibility_class"])

TOP = SUFFICIENCY_TOP_WALLETS
SUFFICIENCY_VIEWS = {
    "events and rule of three": ["n", "wallets", "to_s6", "to_s7", "to_worse", "p_s7", "p_worse", "s7_upper_rule3", "worse_upper_rule3"],
    "PD30 and its wallet-bootstrap interval": ["pd30", "pd30_ci_low", "pd30_ci_high", "pd30_ci_width", "share_pd30_zero"],
    "concentration and required sample size": [f"top{TOP}_share_worse", f"top{TOP}_share_s7", "p_basis", "n_required", "n_over_required"],
}


def show_sufficiency(classes: list[str], title: str) -> None:
    """Display the three views of the sufficiency table for the given classes."""
    block = data_sufficiency.loc[data_sufficiency.index.get_level_values("credibility_class").isin(classes)]
    print(f"\n=== {title} ===")
    for view_title, columns in SUFFICIENCY_VIEWS.items():
        print(f"-- {view_title}")
        display(block[columns].round(6))


show_sufficiency(PROFILE_KEYS, "Data sufficiency by origin state: the four A and B segments")
show_sufficiency([name for name in ACTIVE_CLASSES if name not in PROFILE_KEYS], "Context: auxiliary credibility classes")

# Sanity checks: counts add up to the transition tables, probabilities are probabilities.
for (scenario_label, credibility_class), block in sufficiency_parts.items():
    assert block["n"].sum() == len(CLASS_TRANSITIONS[(scenario_label, credibility_class)])
    assert (block["to_s7"] <= block["to_worse"]).all() and (block["to_worse"] <= block["n"]).all()
    assert block["p_s7"].dropna().between(0, 1).all() and block["share_pd30_zero"].dropna().between(0, 1).all()
    assert (block["wallets"] <= CLASS_WALLET_COUNTS[(scenario_label, credibility_class)].shape[0]).all()

# --- one compact figure: transitions available versus required, by segment -------------------------------
SERIES_BLUE, SERIES_ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 of the reference palette
positions = np.arange(len(TRANSIENT_STATES))
bar_width = 0.38
fig, axes = plt.subplots(len(SCENARIO_KEYS), len(PROFILE_KEYS), figsize=(12, 7.5), sharey=True)
for row_idx, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    for col_idx, profile in enumerate(PROFILE_KEYS):
        ax = axes[row_idx, col_idx]
        block = data_sufficiency.xs((scenario_label, profile), level=["scenario", "credibility_class"]).reindex(TRANSIENT_STATES)
        for position, available in zip(positions, block["n"]):
            if available > 0:
                ax.bar(position - bar_width / 2, available, bar_width, color=SERIES_BLUE)
        for position, required, basis in zip(positions, block["n_required"], block["p_basis"]):
            if np.isfinite(required):
                zero_event = basis == "rule of three"
                ax.bar(
                    position + bar_width / 2, required, bar_width, color=SERIES_ORANGE,
                    hatch="////" if zero_event else None, edgecolor="white" if zero_event else SERIES_ORANGE, linewidth=0.5,
                )  # fmt: skip
        ratios = [f"{ratio:.2f}x" if np.isfinite(ratio) else "n/a" for ratio in block["n_over_required"]]
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{state}\n{ratio}" for state, ratio in zip(TRANSIENT_STATES, ratios)])
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.7)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{scenario_label}  |  {PROFILE_TITLES[profile]}", fontsize=11)
        if col_idx == 0:
            ax.set_ylabel("transitions (log scale)")
        if row_idx == len(SCENARIO_KEYS) - 1:
            ax.set_xlabel("origin state  /  second line: n available / n required")
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=SERIES_BLUE),
    plt.Rectangle((0, 0), 1, 1, color=SERIES_ORANGE),
    plt.Rectangle((0, 0), 1, 1, facecolor=SERIES_ORANGE, edgecolor="white", hatch="////"),
]
fig.legend(
    legend_handles,
    ["n available (transitions)", r"n required, $\pm 50\%$ interval of p(i$\to$S7)", "n required with p = 3/n (no S7 event)"],
    loc="lower center", ncol=3, fontsize=9, frameon=True,
)  # fmt: skip
fig.suptitle(r"Data sufficiency by origin state: transitions available versus required for a $\pm 50\%$ interval", fontsize=13)
plt.tight_layout(rect=(0, 0.05, 1, 0.97))
plt.show()

# --- short printed reading of the table -----------------------------------------------------------------
print("\nReading of the table (A and B segments):")
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        block = data_sufficiency.xs((scenario_label, profile), level=["scenario", "credibility_class"])
        observed = block.loc[block["n"] > 0]
        zero_rows = list(observed.index[observed["to_s7"] == 0])
        short_rows = list(observed.index[observed["n_over_required"] < 1.0])
        concentrated = list(observed.index[observed[f"top{TOP}_share_s7"] >= 0.5])
        print(
            f"  {scenario_label} | {profile}: S7 transitions {int(observed['to_s7'].sum())} in {int(observed['n'].sum()):,}; "
            f"rows with no S7 event {zero_rows or 'none'}; rows with n below n required {short_rows or 'none'}; "
            f"top-{TOP} wallets hold >= 50% of the S7 transitions in {concentrated or 'none'}; "
            f"widest PD30 interval {observed['pd30_ci_width'].max():.3f}"
        )

# %% [markdown]
# **Reading of 11.3.** The table asks of every row S2-S6 whether the data can say what the PD of that row is, before any model is imposed.
#
# - **Zero-event rows.** A row with no S7 transition has $\hat p(i \to S7) = 0$, but the rule of three says the data cannot rule out a daily probability as large as $3/n$, so the direct one-step PD it implies is an artefact of the sample, not an estimate. The $\text{PD}_{30}$ of such a row can still be positive through the other states (for example S5 to S6 to S7), and the share of bootstrap replicates with $\text{PD}_{30} = 0$ tells how much of it is anchored in the data: a share close to 1 means that the point estimate and the interval are the zero of the sample. In the full run baseline B has no S7 arrival in the calibration window, so every one-step S7 cell of that segment is of this kind; the sample run of this notebook is stratified and says nothing about the real frequencies.
# - **Rows with events.** Even with events, $n^{*}$ shows how far a row is from a $\pm 50\%$ interval: the rarer the S7 transition, the larger $n^{*}$ (it grows like $1/p$), and a row can have thousands of transitions and still be far from $n^{*}$. A ratio $n / n^{*}$ below 1 marks the rows that the credibility part is expected to shrink towards the collective; a ratio above 1 marks rows whose own data are already enough for that precision (without the clustering of wallets, which makes $n^{*}$ a lower bound).
# - **Concentration.** A high top-5 share of the worsening or S7 transitions means that the row depends on a few wallets: its bootstrap interval is then driven by whether those wallets are resampled, and the daily transitions of the same wallet are not independent evidence. A small number of distinct wallets behind a row has the same effect.
# - **Use.** The context rows by class show where the auxiliary classes bring data that A and B lack and where they do not, which is the question the Bühlmann-Straub weights of the credibility part answer.

# %% [markdown]
# # Part E. Robustness and calibration window
#
# Three checks on the estimates of Part D. They reuse `STATE_ORDER`, `SCENARIO_KEYS`, `PROFILE_KEYS`, `PROFILE_TITLES`, `build_empirical_transition_matrices` and `subset_transitions` from Section 10, `horizon_pd` and `wallet_bootstrap_s7_ci` from Section 11, `run_chain` and `drop_hybrid_wallets` from Sections 6 and 8, and `HF_STATE_BINS` / `HF_STATE_LABELS` from Section 1: the calibration window, with a sub-window comparison and an out-of-sample selection of its length (Section 12), the sensitivity to the Health Factor cut points (Section 13) and the sensitivity to the minimum debt (Section 14).
#
# ## 12. Calibration window: sub-window comparison and out-of-sample selection
#
# The $\mathbf{P}^{30}$ projection assumes a daily matrix that does not change, and the matrix is estimated on a window whose length (30 days) is a design choice. Two questions follow. Do the probabilities change radically between sub-windows of the calibration window (Section 12.1)? And is 30 days a good length, judged by out-of-sample predictions that use only the information available at each date (Section 12.2)? Section 12.3 shows how much the PD moves with the selected length.
#
# **Scope.** `CALIBRATION_DAYS` stays 30: every production table and both exports keep using $[t-30, t]$ unless the window decision is revised. In this section the 30 extra days of history $[t-60, t-31]$ serve only to select the window length; they never enter $\mathbf{N}$, $\mathbf{P}$ or the PD of production (Sections 9.4, 9.5 and 17 also read them, for the liquidation calls dated before $t$ and for the out-of-sample evaluation of the credibility estimators). The selection criterion is **one day ahead** (the next-day transition); the 30-day projection is assessed by the out-of-time backtest, not here.

# %% [markdown]
# ### 12.1 Sub-window comparison
#
# The transitions of the production window are split by the date of their origin day: days 1-15 ($t-30$ to $t-16$) versus days 16-30 ($t-15$ to $t-1$). $\mathbf{P}$ is estimated on each half and the 30-day PD of every transient origin state, $\text{PD}_i = [\mathbf{P}^{30}]_{i,S7}$, is shown side by side with its 95% wallet-bootstrap interval (the bootstrap of Section 11.2 applied to each half, $B$ = `N_BOOTSTRAP_SUBWINDOW` = 200). An origin state without a single transition in a half is not estimated and is left empty. The figure uses a symmetric-log axis because the PD runs from almost 0 (`S2`) to the order of 1 (`S6`).
#
# Second, **rolling windows** of `ROLLING_WINDOW_DAYS` = 10 origin days that end every `ROLLING_STEP_DAYS` = 5 days give the point 30-day PD by state, to see whether the estimate drifts through the window. The halves and the rolling windows are subsets of the transitions of Section 8, not new chains.
#
# The Anderson-Goodman likelihood-ratio test of equal rows across the two halves (pooled over the testable transient rows) is kept as a compact table at the end. It is a side note: within-wallet dependence makes its p-values too small on large samples, and a significant test does not say whether the PD moves enough to matter, which is what the intervals show.

# %%
def chi2_sf(statistic: float, dof: int) -> float:
    """Chi-square survival function (``scipy.special`` only: ``scipy.stats`` is blocked on some Windows setups)."""
    return float(gammaincc(dof / 2.0, statistic / 2.0))


def label_window_half(transitions: pd.DataFrame) -> pd.Series:
    """Label each calibration transition by the half of the window [t - 30, t] that contains its origin day."""
    is_first_half = (transitions["day"] - CAL_START_IDX) < HALF_WINDOW_DAYS
    return pd.Series(
        np.where(is_first_half, FIRST_HALF, SECOND_HALF),
        index=transitions.index,
        name="window_half",
    )


def homogeneity_lr_test(
    counts_first: pd.DataFrame,
    counts_second: pd.DataFrame,
    p_first: pd.DataFrame,
    p_second: pd.DataFrame,
    origin_states: list[str] = TRANSIENT_STATES,
) -> pd.DataFrame:
    """Anderson-Goodman likelihood-ratio test of equal transition rows across two periods.

    For each transient origin state i: G2_i = 2 * sum_h sum_j n_hij * ln(n_hij / E_hij), with E_hij = n_hi. * n_.ij / n_.i.
    and K_i - 1 degrees of freedom (K_i = next states observed from i). The last row pools the testable states.
    """
    records = []
    for origin in origin_states:
        table = np.vstack(
            [
                counts_first.loc[origin].to_numpy(dtype=float),
                counts_second.loc[origin].to_numpy(dtype=float),
            ]
        )
        table = table[:, table.sum(axis=0) > 0]
        n_first, n_second = table.sum(axis=1) if table.shape[1] else (0.0, 0.0)
        dof = table.shape[1] - 1
        if dof < 1 or n_first == 0 or n_second == 0:
            g_stat, p_value, dof = np.nan, np.nan, 0
        else:
            expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
            ratio = np.where(table > 0, table / expected, 1.0)
            g_stat = float(2.0 * np.sum(table * np.log(ratio)))
            p_value = chi2_sf(g_stat, dof)
        both_halves = n_first > 0 and n_second > 0
        records.append(
            {
                "current_state": origin,
                f"n_{FIRST_HALF}": int(n_first),
                f"n_{SECOND_HALF}": int(n_second),
                f"pd_daily_{FIRST_HALF}": p_first.loc[origin, "S7"] if n_first > 0 else np.nan,
                f"pd_daily_{SECOND_HALF}": p_second.loc[origin, "S7"] if n_second > 0 else np.nan,
                "max_abs_row_diff": float((p_second.loc[origin] - p_first.loc[origin]).abs().max()) if both_halves else np.nan,
                "g_statistic": g_stat,
                "dof": dof,
                "p_value": p_value,
            }
        )
    result = pd.DataFrame(records).set_index("current_state")

    tested = result["dof"] > 0
    pooled_g = float(result.loc[tested, "g_statistic"].sum())
    pooled_dof = int(result.loc[tested, "dof"].sum())
    pooled_row = pd.DataFrame(
        {
            f"n_{FIRST_HALF}": [int(result[f"n_{FIRST_HALF}"].sum())],
            f"n_{SECOND_HALF}": [int(result[f"n_{SECOND_HALF}"].sum())],
            f"pd_daily_{FIRST_HALF}": [np.nan],
            f"pd_daily_{SECOND_HALF}": [np.nan],
            "max_abs_row_diff": [float(result["max_abs_row_diff"].max())],
            "g_statistic": [pooled_g if pooled_dof > 0 else np.nan],
            "dof": [pooled_dof],
            "p_value": [chi2_sf(pooled_g, pooled_dof) if pooled_dof > 0 else np.nan],
        },
        index=pd.Index(["pooled_transient"], name="current_state"),
    )
    result = pd.concat([result, pooled_row])
    result["homogeneous_at_5pct"] = np.where(
        result["p_value"].isna(),
        "not testable",
        np.where(result["p_value"] >= HOMOGENEITY_ALPHA, "yes", "no"),
    )
    return result


HALVES = (FIRST_HALF, SECOND_HALF)
HALF_TITLES = {FIRST_HALF: "Days 1-15", SECOND_HALF: "Days 16-30"}
HALF_COLORS = {FIRST_HALF: "#4C72B0", SECOND_HALF: "#DD8452"}
PD_COLUMN = f"pd_{HORIZON_DAYS}d"

transitions_by_half = markov_transitions_df.assign(window_half=label_window_half(markov_transitions_df))
subwindow_records, homogeneity_pooled = [], []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        subset = subset_transitions(transitions_by_half, scenario_key, profile)
        counts_half, p_half, pd_half, ci_half = {}, {}, {}, {}
        for half in HALVES:
            half_subset = subset.loc[subset["window_half"].eq(half)]
            counts_half[half], p_half[half] = build_empirical_transition_matrices(half_subset)
            pd_half[half] = horizon_pd(p_half[half])
            ci_half[half] = wallet_bootstrap_s7_ci(half_subset, n_bootstrap=N_BOOTSTRAP_SUBWINDOW)

        test_table = homogeneity_lr_test(counts_half[FIRST_HALF], counts_half[SECOND_HALF], p_half[FIRST_HALF], p_half[SECOND_HALF])
        homogeneity_pooled.append(
            {"scenario": scenario_label, "profile": profile}
            | test_table.loc["pooled_transient", ["g_statistic", "dof", "p_value", "max_abs_row_diff", "homogeneous_at_5pct"]].to_dict()
        )

        for state in TRANSIENT_STATES:
            record = {"scenario": scenario_label, "profile": profile, "current_state": state}
            for half in HALVES:
                depth = int(counts_half[half].loc[state].sum())
                estimated = depth > 0
                record[f"n_{half}"] = depth
                record[f"{PD_COLUMN}_{half}"] = pd_half[half][state] if estimated else np.nan
                record[f"ci_low_{half}"] = ci_half[half].loc[state, f"{PD_COLUMN}_ci_low"] if estimated else np.nan
                record[f"ci_high_{half}"] = ci_half[half].loc[state, f"{PD_COLUMN}_ci_high"] if estimated else np.nan
            subwindow_records.append(record)

subwindow_table = pd.DataFrame(subwindow_records).set_index(["scenario", "profile", "current_state"])
overlap_low = np.maximum(subwindow_table[f"ci_low_{FIRST_HALF}"], subwindow_table[f"ci_low_{SECOND_HALF}"])
overlap_high = np.minimum(subwindow_table[f"ci_high_{FIRST_HALF}"], subwindow_table[f"ci_high_{SECOND_HALF}"])
subwindow_table["intervals_overlap"] = np.select(
    [overlap_low.isna() | overlap_high.isna(), overlap_low <= overlap_high], ["not comparable", "yes"], default="no"
)
print(
    f"{HORIZON_DAYS}-day PD by origin state, calibration transitions split by origin day "
    f"(95% wallet-bootstrap intervals, B={N_BOOTSTRAP_SUBWINDOW}):"
)
display(subwindow_table.round(5))
comparable = subwindow_table["intervals_overlap"] != "not comparable"
print(
    f"Intervals overlap in {int((subwindow_table['intervals_overlap'] == 'yes').sum())} of {int(comparable.sum())} "
    f"comparable (segment, state) cells; the others are listed above ('no')."
)

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
for ax, ((scenario_key, scenario_label), profile) in zip(
    axes.ravel(), [(scenario, profile) for scenario in SCENARIO_KEYS for profile in PROFILE_KEYS]
):
    block = subwindow_table.loc[(scenario_label, profile)]
    positions = np.arange(len(TRANSIENT_STATES))
    for shift, half in ((-0.12, FIRST_HALF), (0.12, SECOND_HALF)):
        point = block[f"{PD_COLUMN}_{half}"].to_numpy(dtype=float)
        low, high = block[f"ci_low_{half}"].to_numpy(dtype=float), block[f"ci_high_{half}"].to_numpy(dtype=float)
        ax.errorbar(
            positions + shift,
            point,
            yerr=[np.clip(point - low, 0.0, None), np.clip(high - point, 0.0, None)],
            fmt="o",
            color=HALF_COLORS[half],
            capsize=3,
            label=HALF_TITLES[half],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(TRANSIENT_STATES)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{scenario_label} | {PROFILE_TITLES[profile]}")
    ax.set_xlabel("Origin state")
    ax.set_ylabel(f"{HORIZON_DAYS}-day PD (symlog)")
    ax.legend()
fig.suptitle(f"PD by origin state: days 1-15 versus days 16-30 of [t-30, t] (95% wallet-bootstrap, B={N_BOOTSTRAP_SUBWINDOW})", fontsize=14)
plt.tight_layout()
plt.show()

# %%
ROLLING_ENDS = list(range(ROLLING_WINDOW_DAYS - 1, CALIBRATION_DAYS, ROLLING_STEP_DAYS))  # offsets (0 = day 1) of the last origin day


def rolling_label(end_offset: int) -> str:
    """Label of the rolling window by the calibration days (1-based) of its first and last landing day."""
    return f"days_{end_offset - ROLLING_WINDOW_DAYS + 2:02d}_{end_offset + 1:02d}"


rolling_records = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        subset = subset_transitions(markov_transitions_df, scenario_key, profile)
        origin_offset = subset["day"] - CAL_START_IDX
        for end_offset in ROLLING_ENDS:
            window_subset = subset.loc[origin_offset.between(end_offset - ROLLING_WINDOW_DAYS + 1, end_offset)]
            counts_roll, p_roll = build_empirical_transition_matrices(window_subset)
            pd_roll = horizon_pd(p_roll)
            for state in TRANSIENT_STATES:
                depth = int(counts_roll.loc[state].sum())
                rolling_records.append(
                    {
                        "scenario": scenario_label,
                        "profile": profile,
                        "current_state": state,
                        "window": rolling_label(end_offset),
                        "end_day": end_offset + 1,
                        "n": depth,
                        "pd30": pd_roll[state] if depth > 0 else np.nan,
                    }
                )
rolling = pd.DataFrame(rolling_records)
rolling_pd = rolling.pivot_table(index=["scenario", "profile", "current_state"], columns="window", values="pd30", dropna=False)
rolling_n = rolling.pivot_table(index=["scenario", "profile", "current_state"], columns="window", values="n", aggfunc="sum")
print(f"Point {HORIZON_DAYS}-day PD by origin state: rolling windows of {ROLLING_WINDOW_DAYS} origin days ending every {ROLLING_STEP_DAYS} days (calibration days of the landing dates)")
display(rolling_pd.round(5))
print("Transitions behind each cell:")
display(rolling_n.astype(int))

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
for ax, ((scenario_key, scenario_label), profile) in zip(
    axes.ravel(), [(scenario, profile) for scenario in SCENARIO_KEYS for profile in PROFILE_KEYS]
):
    block = rolling.loc[(rolling["scenario"] == scenario_label) & (rolling["profile"] == profile)]
    for state in TRANSIENT_STATES:
        line = block.loc[block["current_state"] == state].sort_values("end_day")
        ax.plot(line["end_day"], line["pd30"], marker="o", label=state)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks([end + 1 for end in ROLLING_ENDS])
    ax.set_title(f"{scenario_label} | {PROFILE_TITLES[profile]}")
    ax.set_xlabel(f"Last day of the {ROLLING_WINDOW_DAYS}-day window (day 1 = t-30)")
    ax.set_ylabel(f"{HORIZON_DAYS}-day PD (symlog)")
    ax.legend(title="Origin state", ncol=5, fontsize=8)
fig.suptitle(f"Point PD by origin state: rolling {ROLLING_WINDOW_DAYS}-day windows ending every {ROLLING_STEP_DAYS} days", fontsize=14)
plt.tight_layout()
plt.show()

# %%
homogeneity_summary = pd.DataFrame(homogeneity_pooled).set_index(["scenario", "profile"])
print("Anderson-Goodman test, days 1-15 versus days 16-30, pooled over the testable transient rows (side note):")
display(homogeneity_summary.round(5))
print(
    "Note: the test rejects equality when the p-value is below 5%, but within-wallet dependence inflates the statistic on large samples; "
    "read it together with max_abs_row_diff and the intervals above."
)

# %% [markdown]
# ### 12.2 Out-of-sample selection of the window length
#
# **Question.** A short window follows the current regime but rests on few transitions (the sparse profile B suffers most); a long window has more data but mixes regimes. The selection is a rolling-origin forecast evaluation that uses only the information available at each origin.
#
# **Design.**
#
# 1. **Origins and windows.** The origins are $s \in \{t-30, \dots, t-1\}$ (`SELECTION_ORIGINS`), so nothing after $t$ is used. For every origin $s$ and every candidate length $W \in$ `WINDOW_GRID` $= \{5, 7, 10, 14, 21, 30\}$ the chain is rebuilt with the rules of Sections 6-8 (`window_transitions`, which calls `drop_hybrid_wallets` and `run_chain`) on the panel truncated to $[s-W,\, s+1]$, so that nothing before the window affects it: the profile of a wallet is the set of labels it shows on $[s-W, s]$, a `liquidationCall` before $s-W$ is not used (Section 7), and the spells, late entrants, exclusion after `S7` and censoring of Section 8 act inside the window. The earliest window starts at $t-60$.
# 2. **Estimation and evaluation transitions.** *Estimation*: the transitions with origin day in $[s-W, s-1]$; $\hat{\mathbf{P}}$ is estimated from them for each scenario and profile. *Evaluation*: the transitions with origin day $s$ (transient origins `S2`-`S6` only), each with its realised next state on $s+1$.
# 3. **Estimator.** A Jeffreys pseudo-count of `JEFFREYS_PSEUDOCOUNT` = 0.5 is added to each of the 7 cells of every transient row, the same for every $W$: $\hat P_{ij} = (n_{ij} + 0.5)/(n_{i\cdot} + 3.5)$. It keeps every probability positive so that the log score is defined even for a transition that the window never showed.
# 4. **Score.** The **log score** is the mean of $\ln \hat P_{i \to j}$ over the evaluation transitions (higher is better). The **multi-class Brier score**, $\sum_k (\hat P_{ik} - \mathbb{1}\{k = j\})^2$, is the secondary metric (lower is better).
# 5. **Common evaluation set.** The rules of Section 8 can drop a wallet from a long window and keep it in a short one (a wallet that is hybrid over the long window, or that reappears after an `S7`). To compare the lengths on the same events, at each origin only the evaluation transitions that exist for every $W$ of the grid are scored; the number of transitions left out is reported.
# 6. **Standard error.** The log score of each $W$ is accumulated per wallet (summed over origins, since one wallet is evaluated at several origins and those are dependent) and the wallets are resampled with replacement (`N_BOOTSTRAP_SELECTION` = 500 replicates). A replicate is one vector of multinomial weights **shared by all $W$**, so the differences between lengths are paired.
#
# **Decision rule (one $W$ for both profiles and both scenarios).** The total score pools all the evaluation transitions of profiles A and B in both scenarios, each segment scored with its own $\hat{\mathbf{P}}$. Let $W_{best}$ be the length with the highest total mean log score and $\Delta_W$ the paired difference of the mean log score between $W_{best}$ and $W$, with bootstrap standard error $\text{SE}(\Delta_W)$. The selected length $W^*$ is the **longest** $W$ with $\Delta_W \le \text{SE}(\Delta_W)$ (the "1-SE rule"). Among lengths that cannot be told apart from the best, the longest is preferred for its stability, and because it protects the sparse profile B. The curves by scenario and profile are diagnostics; they do not enter the rule.

# %%
SELECTION_COLUMNS = ["scenario", "user_id", "wid", "date", "day", "key", "profile", "is_profile_a", "is_profile_b", "health_factor"]
selection_panel = hf_panel_full[SELECTION_COLUMNS].copy()  # every loaded day, history included
selection_panel["state_hf"] = map_health_factor_to_state(selection_panel["health_factor"])  # a pure function of the HF

SEGMENTS = [(scenario_key, profile) for scenario_key, _ in SCENARIO_KEYS for profile in PROFILE_KEYS]
SEGMENT_NAMES = [f"{SCENARIO_LABEL[scenario_key]} | {profile}" for scenario_key, profile in SEGMENTS]
N_SEGMENTS = len(SEGMENTS)
SCENARIO_CODE = {scenario_key: code for code, (scenario_key, _) in enumerate(SCENARIO_KEYS)}
PROFILE_CODE = {profile: code for code, profile in enumerate(PROFILE_KEYS)}
TRANSIENT_IDX = np.array([STATE_INDEX[state] for state in TRANSIENT_STATES])
ROW_OF_STATE = np.full(N_STATES, -1)
ROW_OF_STATE[TRANSIENT_IDX] = np.arange(len(TRANSIENT_IDX))


def window_transitions(first_day: int, last_day: int, label_last_day: int) -> pd.DataFrame:
    """Counted transitions of the chain built on the days [first_day, last_day] of the whole loaded panel.

    Same rules as the production chain (Sections 6-8): the wallet profile is the set of labels on
    [first_day, label_last_day] (hybrid wallets are dropped), liquidations before ``first_day`` are not used, and a
    transition counts when it lands on a day <= ``last_day``. Nothing outside the window affects the result.
    """
    window = selection_panel.loc[selection_panel["day"].between(first_day, last_day)]
    pure, _ = drop_hybrid_wallets(window, first_day, label_last_day)
    return run_chain(pure, first_day, last_day, full_summary=False)["transitions"]


def encode_transitions(transitions: pd.DataFrame) -> dict[str, np.ndarray]:
    """Integer codes of the transitions: wallet, origin day, segment (scenario x profile), origin and next state."""
    scenario_code = transitions["scenario"].map(SCENARIO_CODE)
    profile_code = transitions["profile"].map(PROFILE_CODE)
    return {
        "wid": transitions["wid"].to_numpy(dtype=np.int64),
        "day": transitions["day"].to_numpy(dtype=np.int64),
        "segment": (scenario_code * len(PROFILE_KEYS) + profile_code).to_numpy(dtype=np.int64),
        "origin": transitions["state"].map(STATE_INDEX).to_numpy(dtype=np.int64),
        "target": transitions["next_state"].map(STATE_INDEX).to_numpy(dtype=np.int64),
    }


def segment_count_matrices(segment: np.ndarray, origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Count matrices N of every segment, shape (segments, K, K)."""
    flat = (segment * N_STATES + origin) * N_STATES + target
    return np.bincount(flat, minlength=N_SEGMENTS * N_STATES * N_STATES).reshape(N_SEGMENTS, N_STATES, N_STATES).astype(np.float64)


def jeffreys_transient_rows(counts: np.ndarray, pseudo_count: float = JEFFREYS_PSEUDOCOUNT) -> np.ndarray:
    """Rows S2-S6 of P_hat with a pseudo-count on each of the K cells of the row, shape (segments, 5, K)."""
    smoothed = counts[:, TRANSIENT_IDX, :] + pseudo_count
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def fit_and_score(window_length: int, origin_day: int) -> dict[str, np.ndarray]:
    """Estimate P_hat on the window [s - W, s + 1] (origin days < s) and score the transitions that start on day s."""
    transitions = window_transitions(origin_day - window_length, origin_day + 1, origin_day)
    coded = encode_transitions(transitions)
    estimation = coded["day"] < origin_day
    evaluation = coded["day"] == origin_day
    counts = segment_count_matrices(coded["segment"][estimation], coded["origin"][estimation], coded["target"][estimation])
    p_hat = jeffreys_transient_rows(counts)

    segment, origin, target = (coded[name][evaluation] for name in ("segment", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all(), "An evaluation transition starts in an absorbing state."
    probabilities = p_hat[segment, row]  # (n_eval, K): the predicted row of each evaluation transition
    realised = probabilities[np.arange(len(target)), target]
    return {
        "wid": coded["wid"][evaluation],
        "segment": segment,
        "origin": origin,
        "target": target,
        "log_score": np.log(realised),
        "brier": (probabilities**2).sum(axis=1) - 2.0 * realised + 1.0,
        "n_estimation": np.array([int(estimation.sum())]),
    }


selection_results: dict[tuple[int, int], dict[str, np.ndarray]] = {}
build_seconds: list[float] = []
for window_length in WINDOW_GRID:
    for origin_day in SELECTION_ORIGINS:
        started = time.perf_counter()
        selection_results[(origin_day, window_length)] = fit_and_score(window_length, origin_day)
        build_seconds.append(time.perf_counter() - started)
n_builds = len(build_seconds)
print(
    f"{n_builds} chain builds ({len(WINDOW_GRID)} lengths x {len(SELECTION_ORIGINS)} origins): {sum(build_seconds):.1f} s in total, "
    f"{np.mean(build_seconds):.2f} s per build on average (min {min(build_seconds):.2f}, max {max(build_seconds):.2f}) "
    f"[{'sample' if IS_SAMPLE_RUN else 'full data'} run]"
)

# %%
# Common evaluation set: at each origin keep the wallets evaluated under every W, in the same (sorted) order.
aligned: dict[int, dict[str, list[np.ndarray]]] = {w: {name: [] for name in ("wid", "segment", "origin", "target", "log_score", "brier", "day")} for w in WINDOW_GRID}
n_all = dict.fromkeys(WINDOW_GRID, 0)
for origin_day in SELECTION_ORIGINS:
    results = {w: selection_results[(origin_day, w)] for w in WINDOW_GRID}
    for w, result in results.items():
        assert len(np.unique(result["wid"])) == len(result["wid"]), "A wallet has two evaluation transitions at one origin."
        n_all[w] += len(result["wid"])
    common = reduce(np.intersect1d, [result["wid"] for result in results.values()])
    reference = None
    for w, result in results.items():
        keep = np.flatnonzero(np.isin(result["wid"], common))
        keep = keep[np.argsort(result["wid"][keep], kind="stable")]
        for name in ("wid", "segment", "origin", "target", "log_score", "brier"):
            aligned[w][name].append(result[name][keep])
        aligned[w]["day"].append(np.full(len(keep), origin_day))
        if reference is None:
            reference = {name: result[name][keep] for name in ("wid", "segment", "origin", "target")}
        else:  # the same wallet-origin has the same segment, origin state and realised next state under every W
            for name in ("wid", "segment", "origin", "target"):
                assert np.array_equal(reference[name], result[name][keep]), f"W={w}: the common evaluation set is not aligned ({name})."
aligned = {w: {name: np.concatenate(parts) for name, parts in arrays.items()} for w, arrays in aligned.items()}
n_common = len(aligned[WINDOW_GRID[0]]["wid"])
print(f"Common evaluation transitions (all origins, all segments): {n_common:,}")
print("Evaluation transitions left out because another W drops the wallet (per W):", {w: n_all[w] - n_common for w in WINDOW_GRID})

# Per-wallet sums by segment (a wallet can be A at one origin and B at another, so the segment is kept).
wallet_ids, wallet_index = np.unique(aligned[WINDOW_GRID[0]]["wid"], return_inverse=True)
n_wallets_eval = len(wallet_ids)
cell = wallet_index * N_SEGMENTS + aligned[WINDOW_GRID[0]]["segment"]
cell_size = n_wallets_eval * N_SEGMENTS


def wallet_segment_sums(values: np.ndarray | None) -> np.ndarray:
    """Sum of ``values`` (or count if None) by wallet and segment, shape (wallets, segments)."""
    return np.bincount(cell, weights=values, minlength=cell_size).reshape(n_wallets_eval, N_SEGMENTS)


count_by_wallet = wallet_segment_sums(None)
log_by_wallet = {w: wallet_segment_sums(aligned[w]["log_score"]) for w in WINDOW_GRID}
brier_by_wallet = {w: wallet_segment_sums(aligned[w]["brier"]) for w in WINDOW_GRID}

# Wallet bootstrap: one weight vector per replicate, shared by every W (paired differences).
rng = np.random.default_rng(SELECTION_SEED)
boot_weights = rng.multinomial(n_wallets_eval, np.full(n_wallets_eval, 1.0 / n_wallets_eval), size=N_BOOTSTRAP_SELECTION).astype(np.float64)
boot_count = boot_weights @ count_by_wallet  # (B, segments)


def scores_from_sums(sums: np.ndarray, counts: np.ndarray) -> tuple[float, np.ndarray]:
    """Total mean score and mean score by segment from the (segments,) sums and counts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(sums.sum() / counts.sum()), sums / counts


point = {}
boot_total, boot_segment = {}, {}
for w in WINDOW_GRID:
    total_log, segment_log = scores_from_sums(log_by_wallet[w].sum(axis=0), count_by_wallet.sum(axis=0))
    total_brier, segment_brier = scores_from_sums(brier_by_wallet[w].sum(axis=0), count_by_wallet.sum(axis=0))
    point[w] = {"log": total_log, "brier": total_brier, "log_segment": segment_log, "brier_segment": segment_brier}
    boot_log_sums = boot_weights @ log_by_wallet[w]
    boot_brier_sums = boot_weights @ brier_by_wallet[w]
    boot_total[w] = {"log": boot_log_sums.sum(axis=1) / boot_count.sum(axis=1), "brier": boot_brier_sums.sum(axis=1) / boot_count.sum(axis=1)}
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_segment[w] = boot_log_sums / boot_count

best_window = max(WINDOW_GRID, key=lambda w: point[w]["log"])
best_brier_window = min(WINDOW_GRID, key=lambda w: point[w]["brier"])
selection_rows = []
for w in WINDOW_GRID:
    diff_boot = boot_total[best_window]["log"] - boot_total[w]["log"]
    diff_point = point[best_window]["log"] - point[w]["log"]
    se_diff = float(np.std(diff_boot, ddof=1)) if w != best_window else 0.0
    selection_rows.append(
        {
            "W": w,
            "n_eval": n_common,
            "mean_log_score": point[w]["log"],
            "se_log_score": float(np.std(boot_total[w]["log"], ddof=1)),
            "diff_vs_best": diff_point,
            "se_diff_paired": se_diff,
            "within_1se": bool(diff_point <= se_diff) if w != best_window else True,
            "mean_brier": point[w]["brier"],
            "brier_diff_vs_best": point[w]["brier"] - point[best_brier_window]["brier"],
        }
    )
selection_table = pd.DataFrame(selection_rows).set_index("W")
SELECTED_WINDOW = int(selection_table.index[selection_table["within_1se"]].max())

segment_log_table = pd.DataFrame({SEGMENT_NAMES[k]: [point[w]["log_segment"][k] for w in WINDOW_GRID] for k in range(N_SEGMENTS)}, index=pd.Index(WINDOW_GRID, name="W"))
segment_se_table = pd.DataFrame(
    {SEGMENT_NAMES[k]: [float(np.nanstd(boot_segment[w][:, k], ddof=1)) for w in WINDOW_GRID] for k in range(N_SEGMENTS)},
    index=pd.Index(WINDOW_GRID, name="W"),
)
segment_n = pd.Series(count_by_wallet.sum(axis=0).astype(int), index=SEGMENT_NAMES, name="n_eval")

print(f"Out-of-sample log score by window length W (origins t-30 ... t-1, B={N_BOOTSTRAP_SELECTION} wallet-bootstrap replicates, paired):")
display(selection_table.round(5))
print(f"Best total log score: W = {best_window}. Best Brier score: W = {best_brier_window}.")
print(f"Selected by the 1-SE rule (longest W within one paired SE of the best): W* = {SELECTED_WINDOW}")
print("\nDiagnostic: mean log score by scenario and profile (each segment with its own P_hat):")
display(segment_log_table.round(5))
print("Evaluation transitions by segment:")
display(segment_n.to_frame().T)
if IS_SAMPLE_RUN:
    print("\nSAMPLE RUN: the sample is stratified (liquidated and repaid wallets are over-represented), so W* above is not an estimate.")

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
ax = axes[0]
ax.errorbar(WINDOW_GRID, selection_table["mean_log_score"], yerr=selection_table["se_log_score"], fmt="o-", color="#4C72B0", capsize=3)
ax.axvline(SELECTED_WINDOW, color="#C44E52", linestyle="--", label=f"W* = {SELECTED_WINDOW}")
ax.scatter([best_window], [point[best_window]["log"]], s=140, facecolors="none", edgecolors="black", label=f"best W = {best_window}")
ax.set_xlabel("Window length W (days)")
ax.set_ylabel("Mean log score (total, higher is better)")
ax.set_title("Total log score (bars: unpaired bootstrap SE)")
ax.legend()

ax = axes[1]
ax.errorbar(
    WINDOW_GRID, selection_table["diff_vs_best"], yerr=selection_table["se_diff_paired"], fmt="o-", color="#55A868", capsize=3
)
ax.plot(WINDOW_GRID, selection_table["se_diff_paired"], color="#C44E52", linestyle=":", label="1 paired SE (rule threshold)")
ax.axvline(SELECTED_WINDOW, color="#C44E52", linestyle="--")
ax.set_xlabel("Window length W (days)")
ax.set_ylabel("Log score of the best W minus log score of W")
ax.set_title("Loss against the best W (paired, bars: paired SE)")
ax.legend()

ax = axes[2]
ax.plot(WINDOW_GRID, selection_table["mean_brier"], "o-", color="#8172B2")
ax.axvline(SELECTED_WINDOW, color="#C44E52", linestyle="--")
ax.set_xlabel("Window length W (days)")
ax.set_ylabel("Mean multi-class Brier score (lower is better)")
ax.set_title("Secondary metric: Brier score")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
for k, ax in enumerate(axes.ravel()):
    ax.errorbar(WINDOW_GRID, segment_log_table[SEGMENT_NAMES[k]], yerr=segment_se_table[SEGMENT_NAMES[k]], fmt="o-", capsize=3, color="#4C72B0")
    ax.axvline(SELECTED_WINDOW, color="#C44E52", linestyle="--", label=f"W* = {SELECTED_WINDOW}")
    ax.set_title(f"{SEGMENT_NAMES[k]}  (n = {int(segment_n.iloc[k]):,})")
    ax.set_xlabel("Window length W (days)")
    ax.set_ylabel("Mean log score")
    ax.legend()
fig.suptitle("Diagnostic: mean log score by scenario and profile (bars: unpaired bootstrap SE; the rule uses the total)", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 12.3 Impact of the selected window on the PD
#
# The 30-day PD by origin state is recomputed with the calibration window $[t-W^*, t]$ and compared with the production window $W = 30$, for each scenario and profile. Both use the same chain rules and the raw empirical $\hat{\mathbf{P}}$ of Section 10 (no pseudo-count), through `window_transitions` with the labels taken on the whole window; with $W = 30$ it reproduces the production $\mathbf{N}$ exactly (checked below). The second table shows the PD for every length of the grid, anchored at $t$.
#
# **What this is and is not.** `CALIBRATION_DAYS` stays 30 for the production tables and the exports unless the window decision is revised. In this section the extra 30 days of history are used only to select $W^*$. The criterion of Section 12.2 is one day ahead; whether the 30-day projection improves with a shorter or longer window is assessed by the out-of-time backtest, not here. When $W^* = 30$ the table shows no change.

# %%
def anchored_window_matrices(window_length: int) -> dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]:
    """Count and probability matrices of every segment for the calibration window [t - W, t] (production rules)."""
    transitions = window_transitions(T_IDX - window_length, T_IDX, T_IDX)
    return {
        (scenario_label, profile): build_empirical_transition_matrices(subset_transitions(transitions, scenario_key, profile))
        for scenario_key, scenario_label in SCENARIO_KEYS
        for profile in PROFILE_KEYS
    }


production_check = anchored_window_matrices(CALIBRATION_DAYS)
for key, (counts_check, p_check) in production_check.items():
    assert np.array_equal(counts_check.to_numpy(), empirical_N[key].to_numpy()), f"{key}: window_transitions does not reproduce the production N."
    assert np.abs(p_check.to_numpy() - empirical_P[key].to_numpy()).max() < 1e-12, f"{key}: window_transitions does not reproduce the production P."
print(f"Check passed: the window machinery with W = {CALIBRATION_DAYS} reproduces the production N and P of the four segments.")

anchored = {w: (production_check if w == CALIBRATION_DAYS else anchored_window_matrices(w)) for w in sorted(set(WINDOW_GRID) | {SELECTED_WINDOW, CALIBRATION_DAYS})}

impact_records = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        key = (scenario_label, profile)
        counts_star, p_star = anchored[SELECTED_WINDOW][key]
        counts_ref, p_ref = anchored[CALIBRATION_DAYS][key]
        pd_star, pd_ref = horizon_pd(p_star), horizon_pd(p_ref)
        for state in TRANSIENT_STATES:
            n_star, n_ref = int(counts_star.loc[state].sum()), int(counts_ref.loc[state].sum())
            value_star = pd_star[state] if n_star > 0 else np.nan
            value_ref = pd_ref[state] if n_ref > 0 else np.nan
            impact_records.append(
                {
                    "scenario": scenario_label,
                    "profile": profile,
                    "current_state": state,
                    f"n_W{SELECTED_WINDOW}": n_star,
                    f"pd30_W{SELECTED_WINDOW}": value_star,
                    f"n_W{CALIBRATION_DAYS}": n_ref,
                    f"pd30_W{CALIBRATION_DAYS}": value_ref,
                    "abs_diff": value_star - value_ref,
                    "rel_diff": (value_star - value_ref) / value_ref if value_ref and np.isfinite(value_ref) else np.nan,
                }
            )
window_impact = pd.DataFrame(impact_records).set_index(["scenario", "profile", "current_state"])
print(f"{HORIZON_DAYS}-day PD by origin state: W* = {SELECTED_WINDOW} versus the production window W = {CALIBRATION_DAYS} (point estimates, raw empirical P)")
display(window_impact.round(5))

grid_records = []
for w in sorted(anchored):
    for (scenario_label, profile), (counts_w, p_w) in anchored[w].items():
        pd_w = horizon_pd(p_w)
        for state in TRANSIENT_STATES:
            grid_records.append(
                {
                    "scenario": scenario_label,
                    "profile": profile,
                    "current_state": state,
                    "W": w,
                    "pd30": pd_w[state] if counts_w.loc[state].sum() > 0 else np.nan,
                }
            )
pd_by_window = pd.DataFrame(grid_records).pivot_table(index=["scenario", "profile", "current_state"], columns="W", values="pd30", dropna=False)
print(f"{HORIZON_DAYS}-day PD by origin state for every candidate length, window [t-W, t]:")
display(pd_by_window.round(5))

# %% [markdown]
# ## 13. Threshold sensitivity analysis
#
# `compute_transition_matrix(panel, bins, labels)` rebuilds the chain from the observed pure-wallet Health Factor panel (Section 6) for any set of cut points:
#
# 1. Map HF to states with left-closed bins `[a, b)` and force `S7` for `HF <= 1.0`. The liquidation threshold is a protocol rule, not a modelling choice, so it is never shifted.
# 2. Re-apply the rules of Section 8 end to end through `run_chain`: day-level `S7` (HF or `liquidationCall`), observed `S1`, first absorption, censoring and no transitions across gaps.
# 3. Return $\mathbf{P}$ for each regime and profile.
#
# The cut points that bound the intermediate states `S4`, `S5`, `S6` (1.10, 1.25, 1.50) are shifted by $-0.05$ and $+0.05$; the liquidation boundary 1.0 and the `S3`/`S2` boundary 2.0 stay fixed. Because a shifted label covers a different HF band, the summary also reports the 30-day PD of the **performing portfolio**: the distribution of each wallet's first observed state over `S2` to `S6`, multiplied by $[\mathbf{P}^{30}]_{\cdot,S7}$. Figures that move little across the three runs indicate that the PD is not an artefact of the chosen boundaries.
#
# A sanity check first confirms that the base cut points reproduce the Section 10 matrices.

# %%
def map_hf_to_states(health_factor: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    """Discretize HF with left-closed bins [a, b); HF <= 1.0 is always S7."""
    edges = np.asarray(bins, dtype=float)
    if len(labels) != len(edges) - 1:
        raise ValueError(f"Expected {len(edges) - 1} labels for {len(edges)} bin edges, got {len(labels)}.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError(f"Bin edges must be strictly increasing: {list(bins)}")
    unknown_labels = set(labels) - set(STATE_ORDER)
    if unknown_labels:
        raise ValueError(f"Labels outside STATE_ORDER: {sorted(unknown_labels)}")

    states = pd.cut(health_factor, bins=edges, labels=labels, right=False).astype("object")
    states = states.mask(health_factor.le(LIQUIDATION_HF_THRESHOLD), "S7")
    n_unmapped = int(states.isna().sum())
    if n_unmapped:
        raise ValueError(f"{n_unmapped:,} Health Factor values fall outside the bin edges.")
    return states.rename("state_hf")


def compute_transition_matrix(
    panel: pd.DataFrame, bins: list[float], labels: list[str]
) -> dict[tuple[str, str], pd.DataFrame]:
    """Recompute the empirical P for custom Health Factor boundaries (Section 8 rules, calibration window).

    Returns one row-stochastic matrix per (scenario_label, profile).
    """
    panel = panel.assign(state_hf=map_hf_to_states(panel["health_factor"], bins, labels))
    transitions = run_chain(panel)["transitions"]

    matrices: dict[tuple[str, str], pd.DataFrame] = {}
    for scenario_key, scenario_label in SCENARIO_KEYS:
        for profile in PROFILE_KEYS:
            _, transition_p = build_empirical_transition_matrices(subset_transitions(transitions, scenario_key, profile))
            matrices[(scenario_label, profile)] = transition_p
    return matrices


def shift_intermediate_boundaries(
    bins: list[float], shift: float, boundaries: tuple[float, ...] = INTERMEDIATE_BOUNDARIES
) -> list[float]:
    """Shift only the selected cut points; every other edge is left unchanged."""
    return [edge + shift if any(np.isclose(edge, target) for target in boundaries) else edge for edge in bins]


def performing_portfolio_pd(
    panel: pd.DataFrame,
    bins: list[float],
    labels: list[str],
    transition_p: pd.DataFrame,
    scenario_key: str,
    profile: str,
    horizon_days: int = HORIZON_DAYS,
) -> float:
    """30-day PD of wallets whose first observed state is transient (S2 to S6)."""
    segment = panel.loc[(panel["scenario"] == scenario_key) & (panel["profile"] == profile)]
    first_obs = segment.sort_values("day", kind="mergesort").drop_duplicates("wid", keep="first")
    if first_obs.empty:
        return np.nan
    initial_states = map_hf_to_states(first_obs["health_factor"], bins, labels)
    weights = initial_states.value_counts().reindex(TRANSIENT_STATES, fill_value=0).astype(float)
    if weights.sum() == 0:
        return np.nan
    weights = weights / weights.sum()
    return float((weights * horizon_pd(transition_p, horizon_days).loc[TRANSIENT_STATES]).sum())


pure_hf_panel = pure_panel.loc[pure_panel["day"] <= T_IDX].reset_index(drop=True)

sensitivity_bins = {
    f"-{SENSITIVITY_SHIFT:.2f}": shift_intermediate_boundaries(HF_STATE_BINS, -SENSITIVITY_SHIFT),
    "base": list(HF_STATE_BINS),
    f"+{SENSITIVITY_SHIFT:.2f}": shift_intermediate_boundaries(HF_STATE_BINS, SENSITIVITY_SHIFT),
}
print("Health Factor bin edges by run (labels: " + ", ".join(HF_STATE_LABELS) + "):")
for run_name, edges in sensitivity_bins.items():
    print(f"  {run_name:>6}: {[round(edge, 4) for edge in edges]}")

sensitivity_P = {
    run_name: compute_transition_matrix(pure_hf_panel, edges, HF_STATE_LABELS)
    for run_name, edges in sensitivity_bins.items()
}

print("\nSanity check: base bins versus Section 10 matrices")
for key, matrix in sensitivity_P["base"].items():
    max_gap = float((matrix - empirical_P[key]).abs().to_numpy().max())
    print(f"  {key[0]} | Profile {key[1]}: max |P_recomputed - P_section10| = {max_gap:.2e}")
    assert max_gap < 1e-12, "Base-bin chain does not reproduce Section 10."

portfolio_records = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        key = (scenario_label, profile)
        daily_pd = pd.DataFrame({run: sensitivity_P[run][key]["S7"] for run in sensitivity_bins})
        cumulative_pd = pd.DataFrame({run: horizon_pd(sensitivity_P[run][key]) for run in sensitivity_bins})
        sensitivity_table = pd.concat({"pd_daily": daily_pd, f"pd_{HORIZON_DAYS}d": cumulative_pd}, axis=1)
        sensitivity_table[("max_abs_delta_vs_base", "pd_daily")] = daily_pd.sub(daily_pd["base"], axis=0).abs().max(axis=1)
        sensitivity_table[("max_abs_delta_vs_base", f"pd_{HORIZON_DAYS}d")] = cumulative_pd.sub(cumulative_pd["base"], axis=0).abs().max(axis=1)
        sensitivity_table.index.name = "current_state"

        print(f"\n{scenario_label} | {PROFILE_TITLES[profile]}: S7 column under shifted boundaries")
        display(sensitivity_table.round(6))

        record = {"scenario": scenario_label, "profile": profile}
        for run_name, edges in sensitivity_bins.items():
            record[run_name] = performing_portfolio_pd(
                pure_hf_panel, edges, HF_STATE_LABELS, sensitivity_P[run_name][key], scenario_key, profile
            )
        portfolio_records.append(record)

portfolio_sensitivity = pd.DataFrame(portfolio_records).set_index(["scenario", "profile"])
run_columns = list(sensitivity_bins)
portfolio_sensitivity["max_relative_change_vs_base"] = (
    portfolio_sensitivity[run_columns]
    .sub(portfolio_sensitivity["base"], axis=0)
    .abs()
    .max(axis=1)
    .div(portfolio_sensitivity["base"].replace(0, np.nan))
)
print(f"\nPerforming-portfolio {HORIZON_DAYS}-day PD by boundary run")
display(portfolio_sensitivity.round(6))

# %% [markdown]
# ## 14. Minimum-debt sensitivity
#
# The base panel keeps user-days with at least USD 100 of debt (`MIN_DEBT_USD`). This check re-runs the **same functions** (`qualifying_panel`, `drop_hybrid_wallets`, `run_chain`) with a USD 1,000 minimum, so purity, `S1` detection and censoring are recomputed under the stricter filter, and compares the transition counts $N$ and the 30-day PD by origin state. It is a compact comparison, not a second full pipeline. A higher minimum removes the small positions that liquidators ignore; if the PD of the larger positions differs markedly from the base, the choice of minimum debt matters for the thesis.

# %%
panel_sensitivity, _ = drop_hybrid_wallets(production_window(qualifying_panel(user_day, MIN_DEBT_SENSITIVITY_USD)))
panel_sensitivity = panel_sensitivity.loc[panel_sensitivity["day"] <= T_IDX].reset_index(drop=True)
panel_sensitivity["state_hf"] = map_health_factor_to_state(panel_sensitivity["health_factor"])
chain_sensitivity = run_chain(panel_sensitivity)

min_debt_records = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        n_base, p_base = empirical_N[(scenario_label, profile)], empirical_P[(scenario_label, profile)]
        n_alt, p_alt = build_empirical_transition_matrices(
            subset_transitions(chain_sensitivity["transitions"], scenario_key, profile)
        )
        pd_base, pd_alt = horizon_pd(p_base), horizon_pd(p_alt)
        for state in TRANSIENT_STATES:
            min_debt_records.append(
                {
                    "scenario": scenario_label,
                    "profile": profile,
                    "current_state": state,
                    f"N_min{MIN_DEBT_USD:.0f}": int(n_base.loc[state].sum()),
                    f"N_min{MIN_DEBT_SENSITIVITY_USD:.0f}": int(n_alt.loc[state].sum()),
                    f"pd30_min{MIN_DEBT_USD:.0f}": pd_base[state] if n_base.loc[state].sum() > 0 else np.nan,
                    f"pd30_min{MIN_DEBT_SENSITIVITY_USD:.0f}": pd_alt[state] if n_alt.loc[state].sum() > 0 else np.nan,
                }
            )
min_debt_sensitivity = pd.DataFrame(min_debt_records).set_index(["scenario", "profile", "current_state"])
print(f"Transition counts N and 30-day PD by origin state: minimum debt USD {MIN_DEBT_USD:,.0f} versus USD {MIN_DEBT_SENSITIVITY_USD:,.0f}")
display(min_debt_sensitivity.round(6))
print("Total N by segment:")
display(min_debt_sensitivity.groupby(["scenario", "profile"])[[f"N_min{MIN_DEBT_USD:.0f}", f"N_min{MIN_DEBT_SENSITIVITY_USD:.0f}"]].sum())

# %% [markdown]
# # Part F. Credibility across collateral classes (Bühlmann-Straub)
#
# **Why.** The empirical row of a segment is a poor estimate where the segment has few transitions or no event. In the full baseline run profile B has no arrival in S6 or S7, so its PD is 0 in every state: the absence of events, not evidence of safety; in stress its S6 row has a very wide interval. This part replaces the empirical row of every class by a **credibility combination** of the class's own experience and the experience of a **collective**, with a weight estimated from the data: Bühlmann-Straub in the fictitious-transitions (Dirichlet-multinomial) form. It is the estimator of the four segments, not a patch for baseline B, and it is built **per scenario**: the collective of baseline is made of baseline classes only, so the difference between scenarios is not shrunk. The method was pre-registered on 2026-10-31; the estimators live in `src/utils/credibility.py` (`buhlmann_straub`, `credibility_factor`, `collective_rows`, `credibility_matrix`) and this notebook prepares their inputs and reads their results.
#
# **What the model compares.** Credibility does not compare B with a reference that is assumed right. It asks whether the collateral classes really behave differently or whether the observed differences are noise, and for that it needs several classes, because what is measured is the dispersion **between** them. If the classes differ a lot (high variance of the hypothetical means), each class's own experience is informative and its credibility $Z$ is close to 1; if they differ little, what distinguishes a small class is mostly noise and its row is moved towards the collective. The auxiliary classes are additional observations to estimate that dispersion, not a pattern B is measured against, and they appear in the results only as an annex.
#
# | Bühlmann-Straub | In the model |
# |---|---|
# | Risk | collateral class: A, B and the auxiliary classes of `ACTIVE_CLASSES` |
# | Parameter | row $i$ of the daily matrix of the class (where a wallet in state $i$ goes next) |
# | Period | day $d$ of the calibration window $[t-30, t]$ |
# | Exposure | the transitions observed from $i$ (the row sum of $\mathbf{N}$ of the class; censored days have no next observation and are not counted) |
# | EPV | how much the experience of one class varies from day to day: sampling noise plus daily volatility |
# | VHM | how much the classes truly differ, net of that noise |
#
# **Layout of the part.** Section 15 builds the daily series and the variance components; Section 16 builds the credibility matrices, the 30-day PD and its bootstrap interval; Section 17 evaluates the credibility estimators out of sample and gives the evidence on $k$ (the pre-registered rule sets the common $k$); 17.5 shows the credibility matrices of the two estimators that are reported side by side, a common $k$ and Bühlmann-Straub with wallets as periods.

# %% [markdown]
# ## 15. Daily worsening series and variance components
#
# For every scenario, class $c$, transient origin state $i \in \{S2, \dots, S6\}$ and calibration day $d$ (the origin day; day 1 is $t-30$, day 30 is $t-1$):
#
# - $w_{cd}$ is the number of counted transitions from $i$ on day $d$ (the wallets of the class in state $i$ whose next day is observed);
# - $X_{cd}$ is the share of them that move to a **worse** state: any state after $i$ in the order S2-S7, with S7 included (a repayment, S1, is an improvement and does not count). The quantity is "worsening" and not "arrival in S7" because S7 is too rare to estimate variances; in row S6, worsening is moving to S7.
#
# They are kept in the long table `credibility_daily_df` (`scenario`, `class`, `state`, `day`, `w`, `x`); a day with $w_{cd} = 0$ has no $X_{cd}$ and is left out. The cell checks that $\sum_d w_{cd}$ is the row sum of $\mathbf{N}$ of the class and that $\sum_d w_{cd} X_{cd}$ is its number of worsening transitions.
#
# The variance components of each scenario and row come from `buhlmann_straub(w, x, class)`. With $C$ classes, $D_c$ days with observations of class $c$, $w_c = \sum_d w_{cd}$ and $w = \sum_c w_c$:
#
# $$m_c = \frac{\sum_d w_{cd} X_{cd}}{w_c}, \qquad m = \frac{\sum_c w_c m_c}{w}, \qquad \widehat{\text{EPV}} = \frac{\sum_c \sum_d w_{cd} (X_{cd} - m_c)^2}{\sum_c (D_c - 1)}, \qquad \widehat{\text{VHM}} = \frac{\sum_c w_c (m_c - m)^2 - (C - 1)\,\widehat{\text{EPV}}}{w - \sum_c w_c^2 / w},$$
#
# $$k = \frac{\widehat{\text{EPV}}}{\widehat{\text{VHM}}}, \qquad Z_{c,i} = \frac{n_{c,i}}{n_{c,i} + k_i}, \qquad n_{c,i} = w_c.$$
#
# **One scalar per row, applied to the whole row.** The variance components are estimated on a scalar, the share $X_{cd}$ of the transitions from $i$ that worsen, and the resulting $Z_{c,i}$ is applied to the whole multinomial row (all seven cells). This is an adaptation of Bühlmann-Straub, not the model itself. One weight per row keeps every credibility row a valid probability vector, and "worsening" is the scalar summary closest to the event of interest: the arrival at `S7` is too rare to estimate variances, and in row S6 worsening is the arrival at `S7`. But the optimality of Bühlmann-Straub (the best linear estimator of the hypothetical mean) holds for that scalar, not cell by cell. For the row as a whole, $Z$ is a **regularisation**, and its value is judged by its predictive performance (Section 17.2), not by that optimality.
#
# A VHM that is not positive means that the data show no heterogeneity between classes: $Z = 0$ for every class of that row (full pooling), flagged `vhm_nonpositive`. The same holds when fewer than two classes have transitions from $i$ (the VHM is not identified). Days are the periods, as in the guide; the days of a scenario share market shocks, which inflate the EPV and push $k$ up (more smoothing). The diagnostics that group days or use wallets as periods belong to Section 17 and do not decide.

# %%
N_CAL_DAYS = CALIBRATION_DAYS  # origin days of the calibration window: day indices CAL_START_IDX, ..., T_IDX - 1
N_TRANSIENT = len(TRANSIENT_STATES)
CLASS_ROLE = {name: ("profile" if name in PROFILE_KEYS else "auxiliary") for name in CREDIBILITY_CLASSES}
SCENARIO_LABELS = list(SCENARIO_LABEL.values())
assert T_IDX - CAL_START_IDX == N_CAL_DAYS


def wallet_day_arrays(subset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-wallet daily transitions and worsening transitions of one class: two arrays (wallets, days, transient rows).

    The wallet order is that of ``wallet_count_matrix`` (``pd.factorize`` of ``user_id``), the day axis is the origin day of the
    calibration window (0 = t - 30) and the row axis follows ``TRANSIENT_STATES``. ``worse`` counts the transitions to a state after
    the origin in the S2-S7 order (S7 included; S1 and improvements are not worse).
    """
    if subset.empty:
        empty = np.zeros((0, N_CAL_DAYS, N_TRANSIENT))
        return empty, empty.copy()
    wallet_codes, _ = pd.factorize(subset["user_id"])
    day = subset["day"].to_numpy(dtype=np.int64) - CAL_START_IDX
    origin = subset["state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
    target = subset["next_state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
    row = ROW_OF_STATE[origin]
    if (row < 0).any() or ((day < 0) | (day >= N_CAL_DAYS)).any():
        raise ValueError("Transitions outside the transient origin states or the calibration window.")
    n_wallets = int(wallet_codes.max()) + 1
    shape = (n_wallets, N_CAL_DAYS, N_TRANSIENT)
    flat = (wallet_codes.astype(np.int64) * N_CAL_DAYS + day) * N_TRANSIENT + row
    transitions = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    worse = np.bincount(flat[target > origin], minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    return transitions, worse


CLASS_DAILY: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
for (scenario_label, credibility_class), subset in CLASS_TRANSITIONS.items():
    transitions_wdr, worse_wdr = wallet_day_arrays(subset)
    CLASS_DAILY[(scenario_label, credibility_class)] = (transitions_wdr, worse_wdr)
    counts_w = CLASS_WALLET_COUNTS[(scenario_label, credibility_class)].reshape(-1, N_STATES, N_STATES)
    assert transitions_wdr.shape[0] == counts_w.shape[0], "Wallet axes of the daily arrays and of the wallet counts differ."
    # the daily arrays add up, wallet by wallet, to the per-wallet counts of Section 11.2 (this also checks the wallet order)
    assert np.array_equal(transitions_wdr.sum(axis=1), counts_w[:, TRANSIENT_IDX, :].sum(axis=2))
    assert np.array_equal(worse_wdr.sum(axis=1), np.stack([counts_w[:, i, i + 1 :].sum(axis=1) for i in TRANSIENT_IDX], axis=1))


def scenario_class_arrays(scenario_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N (C, K, K), daily transitions (C, days, rows) and daily worsening transitions of the active classes of a scenario."""
    counts = np.stack([CLASS_WALLET_COUNTS[(scenario_label, name)].sum(axis=0).reshape(N_STATES, N_STATES) for name in ACTIVE_CLASSES])
    daily_w = np.stack([CLASS_DAILY[(scenario_label, name)][0].sum(axis=0) for name in ACTIVE_CLASSES])
    daily_worse = np.stack([CLASS_DAILY[(scenario_label, name)][1].sum(axis=0) for name in ACTIVE_CLASSES])
    return counts, daily_w, daily_worse


daily_records = []
for scenario_label in SCENARIO_LABELS:
    counts_c, daily_w_c, daily_worse_c = scenario_class_arrays(scenario_label)
    for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
        day_idx, row_idx = np.nonzero(daily_w_c[c_idx] > 0)
        order = np.lexsort((day_idx, row_idx))  # by state, then day
        day_idx, row_idx = day_idx[order], row_idx[order]
        weights = daily_w_c[c_idx][day_idx, row_idx]
        daily_records.append(
            pd.DataFrame(
                {
                    "scenario": scenario_label,
                    "class": credibility_class,
                    "state": np.array(TRANSIENT_STATES)[row_idx],
                    "day": day_idx + 1,
                    "w": weights.astype(np.int64),
                    "x": daily_worse_c[c_idx][day_idx, row_idx] / weights,
                }
            )
        )
        # checks against N: sum_d w_cd = row sum of N; sum_d w_cd X_cd = worsening transitions of the row
        for r_idx, i in enumerate(TRANSIENT_IDX):
            assert daily_w_c[c_idx][:, r_idx].sum() == counts_c[c_idx, i, :].sum()
            assert daily_worse_c[c_idx][:, r_idx].sum() == counts_c[c_idx, i, i + 1 :].sum()
credibility_daily_df = pd.concat(daily_records, ignore_index=True)

# the long table adds up to N as well
by_row = credibility_daily_df.groupby(["scenario", "class", "state"])["w"].sum()
for scenario_label in SCENARIO_LABELS:
    counts_c = scenario_class_arrays(scenario_label)[0]
    for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
        for state, i in zip(TRANSIENT_STATES, TRANSIENT_IDX):
            assert by_row.get((scenario_label, credibility_class, state), 0) == counts_c[c_idx, i, :].sum()
assert credibility_daily_df["x"].between(0.0, 1.0).all() and (credibility_daily_df["w"] > 0).all()

print(f"credibility_daily_df: {len(credibility_daily_df):,} records (scenario, class, state, day) with at least one transition; sum of w equals the row sums of N.")
display(credibility_daily_df.head(8))
print("Records and transitions by scenario and class:")
display(credibility_daily_df.groupby(["scenario", "class"], sort=False).agg(records=("w", "size"), transitions=("w", "sum")))

# %%
def row_variance_components(daily_w: np.ndarray, daily_worse: np.ndarray) -> dict:
    """Bühlmann-Straub variance components of ONE origin state.

    ``daily_w`` and ``daily_worse`` have shape (classes, days): the transitions from the state and those that worsen, per class and
    day. Days without transitions are dropped (X is undefined). Returns ``epv``, ``vhm``, ``k``, ``vhm_nonpositive``, ``epv_dof`` and,
    per class, ``n`` (exposure), ``periods`` (days with transitions), ``mean`` (m_c) and ``z``. With fewer than two classes with
    exposure the VHM is not identified: the row is pooled (``k = inf``, ``Z = 0``, flagged like a non-positive VHM).
    """
    n_classes = daily_w.shape[0]
    class_idx, day_idx = np.nonzero(daily_w > 0)
    weights = daily_w[class_idx, day_idx]
    values = daily_worse[class_idx, day_idx] / weights
    exposure = daily_w.sum(axis=1)
    out = {
        "n": exposure,
        "periods": np.bincount(class_idx, minlength=n_classes),
        "mean": np.where(exposure > 0, daily_worse.sum(axis=1) / np.where(exposure > 0, exposure, 1.0), np.nan),
        "z": np.zeros(n_classes),
        "epv": np.nan,
        "vhm": np.nan,
        "k": np.inf,
        "vhm_nonpositive": True,
        "epv_dof": 0,
    }
    if len(np.unique(class_idx)) < 2:
        return out
    result = buhlmann_straub(weights, values, class_idx)
    out["z"][result.risk_ids.astype(int)] = result.z
    out.update(epv=result.epv, vhm=result.vhm, k=result.k, vhm_nonpositive=result.vhm_nonpositive, epv_dof=result.epv_dof)
    return out


component_rows, class_component_rows = [], []
for scenario_label in SCENARIO_LABELS:
    counts_c, daily_w_c, daily_worse_c = scenario_class_arrays(scenario_label)
    for r_idx, state in enumerate(TRANSIENT_STATES):
        comp = row_variance_components(daily_w_c[:, :, r_idx], daily_worse_c[:, :, r_idx])
        assert np.all((comp["z"] >= 0.0) & (comp["z"] <= 1.0)), "Z outside [0, 1]."
        assert np.array_equal(comp["n"], counts_c[:, TRANSIENT_IDX[r_idx], :].sum(axis=1)), "Exposure differs from the row sum of N."
        component_rows.append(
            {
                "scenario": scenario_label,
                "state": state,
                "classes_with_data": int((comp["n"] > 0).sum()),
                "epv_dof": comp["epv_dof"],
                "epv": comp["epv"],
                "vhm": comp["vhm"],
                "k": comp["k"],
                "vhm_nonpositive": comp["vhm_nonpositive"],
            }
        )
        for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
            class_component_rows.append(
                {
                    "scenario": scenario_label,
                    "state": state,
                    "class": credibility_class,
                    "n": int(comp["n"][c_idx]),
                    "periods": int(comp["periods"][c_idx]),
                    "m_c": comp["mean"][c_idx],
                    "z": comp["z"][c_idx],
                }
            )
variance_components = pd.DataFrame(component_rows).set_index(["scenario", "state"])
class_components = pd.DataFrame(class_component_rows).set_index(["scenario", "state", "class"])

print("Bühlmann-Straub variance components by scenario and origin state (k = EPV / VHM; k = inf when the VHM is not positive):")
display(variance_components)
print("Exposure n = transitions from the state, by class:")
display(class_components["n"].unstack("class")[ACTIVE_CLASSES])
print("Share m_c of the transitions that worsen, by class:")
display(class_components["m_c"].unstack("class")[ACTIVE_CLASSES].round(5))
print("Credibility factor Z = n / (n + k) of the Bühlmann-Straub k, by class:")
display(class_components["z"].unstack("class")[ACTIVE_CLASSES].round(4))

# %% [markdown]
# ## 16. Credibility matrices and PD
#
# **Rows.** For every scenario, class $c$ and transient origin state $i$ (S2-S6) the credibility row is the one of the fictitious-transitions form,
#
# $$\hat P^{cred}_{c,ij} = \frac{N_{c,ij} + k_i\, \hat P^{col}_{ij}}{n_{c,i} + k_i} = Z_{c,i}\, \hat P^{emp}_{c,ij} + (1 - Z_{c,i})\, \hat P^{col}_{ij}, \qquad Z_{c,i} = \frac{n_{c,i}}{n_{c,i} + k_i},$$
#
# where the **collective** row is the standard Bühlmann-Straub one, weighted by $Z$ and not by exposure, $\hat P^{col}_{i\cdot} = \sum_c Z_{c,i} \hat P^{emp}_{c,i\cdot} / \sum_c Z_{c,i}$ (weighting by exposure would turn the baseline collective into profile A, which has ten times the transitions of B; $Z \le 1$ caps the weight of the big classes). If every $Z$ of the row is 0 the collective is the pooled row of the summed counts. A class with no transitions from $i$ has $Z = 0$ and takes the collective row. `S1` and `S7` stay absorbing. If no class has a transition from $i$ in the scenario nothing can be estimated and the row is the identity, as in Section 10 (it does not occur in a full run). `credibility_estimate` does all of this for one scenario and is the single code path of the point estimate and of every bootstrap replicate; its optional `k_override` replaces the Bühlmann-Straub $k$ (Section 17).
#
# **When the VHM is not positive.** (i) With the Bühlmann-Straub $k$ (days or wallets as periods) a row whose estimated VHM is not positive, or with transitions in fewer than two classes, has $k = \infty$ and $Z = 0$ for every class (flagged `vhm_nonpositive`): the collective is then the **count-pooled row** (`collective_rows` with every $Z$ equal to 0) and every class takes it. (ii) With a fixed common $k$ the credibility factor is $Z_{c,i} = n_{c,i} / (n_{c,i} + k)$, positive whenever $n_{c,i} > 0$ whatever the VHM of the row: `vhm_nonpositive` is then informative only, it does not change $Z$. (iii) If no class has a transition from the state the row is the identity row. The table of Section 17.4 shows which rows of each scenario hit each case.
#
# **k source.** `SELECTED_K_SOURCE = "bs"`: the $k$ of Bühlmann-Straub (EPV / VHM, Section 15) is the one used here and the one the export labels. Section 17 compares it with the grid of $k$ out of sample and may overwrite the variable; the tables of this section are then rebuilt with the selected $k$.
#
# **Checks.** Rows sum to 1, $Z \in [0, 1]$, probabilities are non-negative, and $k = 0$ reproduces the empirical row of every class on the rows with $n > 0$. Overriding $k$ with the estimated one gives the same matrices.
#
# **PD.** $\text{PD}^{cred}_{30,i} = [(\hat P^{cred})^{30}]_{i,S7}$ with the horizon functions of Section 11. The empirical $\text{PD}_{30}$ is the one of Section 11 (it is left empty for a class without transitions from the state, as in the exports).
#
# **Bootstrap (wallets, within each class).** The intervals have to include the uncertainty of $k$, so every replicate repeats the whole estimation: multinomial wallet weights are drawn **within each class** (all the active classes, own random stream per scenario and class from `CREDIBILITY_SEED`), and from the weights the replicate's $\mathbf{N}$, $w_{cd}$ and $X_{cd}$ are rebuilt (per class a wallet $\times$ day $\times$ row array of transitions and of worsening transitions, and the per-wallet $7 \times 7$ counts, all combined by one matrix product), and then $k$, $Z$, the collective, $\hat P^{cred}$ and $\text{PD}_{30}$ of every class are recomputed. Intervals are the 2.5% and 97.5% percentiles of the replicates ($B$ = `N_BOOTSTRAP_CREDIBILITY`). A fixed $k$ would make them too narrow.
#
# **What the intervals measure.** The wallet bootstrap measures the **between-wallet** uncertainty conditional on the observed market period: it resamples the wallets of a window that shares one market, so the common component of the period (the market shocks that hit every wallet of a scenario at the same time) is the same in every replicate. Taking wallets as periods in the variance decomposition does not remove that common component either. The intervals are therefore conditional on the market period of the window; they are not a statement about other periods.

# %%
SELECTED_K_SOURCE = "bs"  # k of the credibility matrices and of the export: "bs" = Bühlmann-Straub EPV / VHM (this section); Section 17 may overwrite it


def empirical_pd30(class_counts: np.ndarray) -> np.ndarray:
    """30-day PD of the empirical matrix of every class, (C, K); NaN for the origin states without transitions."""
    daily = fill_empty_rows(set_absorbing_rows(row_normalize(class_counts, np.nan)))
    pd30 = project_horizon(daily, HORIZON_DAYS)[..., S7_STATE_IDX]
    return np.where(class_counts.sum(axis=-1) == 0.0, np.nan, pd30)


def credibility_estimate(
    class_counts: np.ndarray,
    daily_w: np.ndarray,
    daily_worse: np.ndarray,
    k_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Credibility matrices of every class of ONE scenario (Bühlmann-Straub, fictitious-transitions form).

    ``class_counts`` is (C, K, K), the count matrix N of each class; ``daily_w`` and ``daily_worse`` are (C, days, rows), the daily
    transitions and worsening transitions of the transient rows. Per transient row: variance components (``row_variance_components``),
    Z, collective row (``collective_rows``: Z-weighted, pooled if all Z are 0; the identity row if no class has a transition from the
    state) and, per class, the credibility row (``credibility_matrix``; S1 and S7 absorbing). ``k_override`` (one value per transient
    row, ``inf`` allowed) replaces the Bühlmann-Straub k and recomputes Z = n / (n + k); the variance components are still reported.
    Returns ``p_cred`` (C, K, K), ``p_emp`` (C, K, K; NaN rows without transitions), ``collective`` (rows, K), ``k`` (rows), ``z`` and
    ``exposure`` (C, rows), ``epv``, ``vhm`` and ``vhm_nonpositive`` (rows).
    """
    n_classes = class_counts.shape[0]
    p_emp = row_normalize(class_counts, np.nan)
    k_rows = np.empty(N_TRANSIENT)
    epv_rows, vhm_rows = np.empty(N_TRANSIENT), np.empty(N_TRANSIENT)
    nonpositive_rows = np.empty(N_TRANSIENT, dtype=bool)
    z = np.zeros((n_classes, N_TRANSIENT))
    exposure = np.zeros((n_classes, N_TRANSIENT))
    collective = np.empty((N_TRANSIENT, N_STATES))
    for r_idx, i in enumerate(TRANSIENT_IDX):
        comp = row_variance_components(daily_w[:, :, r_idx], daily_worse[:, :, r_idx])
        counts_i = class_counts[:, i, :]
        exposure[:, r_idx] = counts_i.sum(axis=1)
        epv_rows[r_idx], vhm_rows[r_idx], nonpositive_rows[r_idx] = comp["epv"], comp["vhm"], comp["vhm_nonpositive"]
        if k_override is None:
            k_rows[r_idx], z[:, r_idx] = comp["k"], comp["z"]
        else:
            k_rows[r_idx] = k_override[r_idx]
            z[:, r_idx] = credibility_factor(exposure[:, r_idx], k_rows[r_idx])
        if exposure[:, r_idx].sum() == 0.0:
            collective[r_idx] = np.eye(N_STATES)[i]
        else:
            collective[r_idx] = collective_rows(p_emp[:, i, :], z[:, r_idx], counts_i)
    p_cred = np.stack([credibility_matrix(class_counts[c], k_rows, collective, TRANSIENT_IDX, ABSORBING_IDX) for c in range(n_classes)])
    return {
        "p_cred": p_cred, "p_emp": p_emp, "collective": collective, "k": k_rows, "z": z, "exposure": exposure,
        "epv": epv_rows, "vhm": vhm_rows, "vhm_nonpositive": nonpositive_rows,
    }  # fmt: skip


CRED_POINT: dict[str, dict[str, np.ndarray]] = {}
for scenario_label in SCENARIO_LABELS:
    counts_c, daily_w_c, daily_worse_c = scenario_class_arrays(scenario_label)
    estimate = credibility_estimate(counts_c, daily_w_c, daily_worse_c)
    estimate["counts"] = counts_c
    has_rows = estimate["exposure"] > 0.0  # (C, rows)

    assert np.allclose(estimate["p_cred"].sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE), "A credibility row does not sum to 1."
    assert (estimate["p_cred"] >= 0.0).all() and ((estimate["z"] >= 0.0) & (estimate["z"] <= 1.0)).all()
    assert np.allclose(estimate["collective"].sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE)
    assert (estimate["z"][~has_rows] == 0.0).all(), "A class without transitions from the state must have Z = 0."
    for idx in ABSORBING_IDX:
        assert np.array_equal(estimate["p_cred"][:, idx, :], np.broadcast_to(np.eye(N_STATES)[idx], (len(ACTIVE_CLASSES), N_STATES)))
    # k = 0 reproduces the empirical rows with n > 0
    p_k0 = credibility_estimate(counts_c, daily_w_c, daily_worse_c, k_override=np.zeros(N_TRANSIENT))["p_cred"]
    for r_idx, i in enumerate(TRANSIENT_IDX):
        used = has_rows[:, r_idx]
        assert np.allclose(p_k0[used, i, :], estimate["p_emp"][used, i, :], rtol=0.0, atol=1e-12), "k = 0 does not give the empirical row."
    # overriding k with the estimated one is the same estimate
    p_same = credibility_estimate(counts_c, daily_w_c, daily_worse_c, k_override=estimate["k"])["p_cred"]
    assert np.allclose(p_same, estimate["p_cred"], rtol=0.0, atol=1e-12)
    CRED_POINT[scenario_label] = estimate

print(f"Credibility matrices built for {len(SCENARIO_LABELS)} scenarios x {len(ACTIVE_CLASSES)} classes; checks passed: rows sum to 1, Z in [0, 1], k = 0 gives P_emp where n > 0.")


# %%
def credibility_bootstrap(
    scenario_index: int,
    scenario_label: str,
    n_bootstrap: int = N_BOOTSTRAP_CREDIBILITY,
    seed: int = CREDIBILITY_SEED,
    k_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Wallet bootstrap of the credibility estimator of one scenario, with k re-estimated in every replicate.

    For each class, multinomial wallet weights are drawn within the class (stream ``[seed, scenario_index, class position in
    CREDIBILITY_CLASSES]``) and one matrix product gives, for all replicates, N, the daily transitions and the daily worsening
    transitions. Every replicate then goes through ``credibility_estimate``. Returns ``pd30`` (replicates, C, K), ``k`` and
    ``vhm_nonpositive`` (replicates, rows) and ``z`` (replicates, C, rows). With ``k_override`` (one value per transient row,
    Section 17) k is fixed across the replicates; Z and the collective are still re-estimated in each one.
    """
    n_classes = len(ACTIVE_CLASSES)
    boot_counts = np.zeros((n_bootstrap, n_classes, N_STATES, N_STATES))
    boot_w = np.zeros((n_bootstrap, n_classes, N_CAL_DAYS, N_TRANSIENT))
    boot_worse = np.zeros_like(boot_w)
    for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
        wallet_counts = CLASS_WALLET_COUNTS[(scenario_label, credibility_class)]
        transitions_wdr, worse_wdr = CLASS_DAILY[(scenario_label, credibility_class)]
        n_wallets = wallet_counts.shape[0]
        if n_wallets == 0:
            continue
        rng = np.random.default_rng([seed, scenario_index, CREDIBILITY_CLASSES.index(credibility_class)])
        weights = rng.multinomial(n_wallets, np.full(n_wallets, 1.0 / n_wallets), size=n_bootstrap).astype(np.float64)
        boot_counts[:, c_idx] = (weights @ wallet_counts).reshape(n_bootstrap, N_STATES, N_STATES)
        boot_w[:, c_idx] = (weights @ transitions_wdr.reshape(n_wallets, -1)).reshape(n_bootstrap, N_CAL_DAYS, N_TRANSIENT)
        boot_worse[:, c_idx] = (weights @ worse_wdr.reshape(n_wallets, -1)).reshape(n_bootstrap, N_CAL_DAYS, N_TRANSIENT)
    # the three resampled objects describe the same wallets: the daily series add up to the rows of N, replicate by replicate
    assert np.array_equal(boot_w.sum(axis=2), boot_counts[:, :, TRANSIENT_IDX, :].sum(axis=3))
    assert np.array_equal(boot_worse.sum(axis=2), np.stack([boot_counts[:, :, i, i + 1 :].sum(axis=2) for i in TRANSIENT_IDX], axis=2))

    p_cred = np.empty((n_bootstrap, n_classes, N_STATES, N_STATES))
    k_rep = np.empty((n_bootstrap, N_TRANSIENT))
    nonpositive_rep = np.empty((n_bootstrap, N_TRANSIENT), dtype=bool)
    z_rep = np.empty((n_bootstrap, n_classes, N_TRANSIENT))
    for b in range(n_bootstrap):
        replicate = credibility_estimate(boot_counts[b], boot_w[b], boot_worse[b], k_override=k_override)
        p_cred[b], k_rep[b], z_rep[b], nonpositive_rep[b] = replicate["p_cred"], replicate["k"], replicate["z"], replicate["vhm_nonpositive"]
    pd30 = project_horizon(p_cred, HORIZON_DAYS)[..., S7_STATE_IDX]
    return {"pd30": pd30, "k": k_rep, "vhm_nonpositive": nonpositive_rep, "z": z_rep}


CRED_BOOT: dict[str, dict[str, np.ndarray]] = {}
started = time.perf_counter()
for scenario_index, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    CRED_BOOT[scenario_label] = credibility_bootstrap(scenario_index, scenario_label)
CREDIBILITY_BOOTSTRAP_SECONDS = time.perf_counter() - started
for scenario_label, boot in CRED_BOOT.items():
    assert np.isfinite(boot["pd30"]).all() and (boot["pd30"] >= 0.0).all() and (boot["pd30"] <= 1.0 + STOCHASTIC_TOLERANCE).all()
    assert ((boot["z"] >= 0.0) & (boot["z"] <= 1.0)).all(), "Z outside [0, 1] in a replicate."
print(
    f"Credibility bootstrap: B = {N_BOOTSTRAP_CREDIBILITY} replicates, {len(ACTIVE_CLASSES)} classes, {len(SCENARIO_LABELS)} scenarios, "
    f"k re-estimated in every replicate: {CREDIBILITY_BOOTSTRAP_SECONDS:.1f} s"
)

# %%
def build_credibility_table(k_source: str) -> pd.DataFrame:
    """One row per (scenario, class, origin state S2-S6): exposure, variance components, k, Z, empirical / collective / credibility rows, PD30.

    The empirical PD30 is empty for a state without transitions of the class; the interval of the credibility PD30 is the
    percentile interval of the bootstrap of this section. ``s7_events`` and ``rule3_upper`` are diagnostics (not exported).
    """
    rows = []
    for scenario_label in SCENARIO_LABELS:
        estimate, boot = CRED_POINT[scenario_label], CRED_BOOT[scenario_label]
        counts_c = estimate["counts"]
        pd30_cred = project_horizon(estimate["p_cred"], HORIZON_DAYS)[..., S7_STATE_IDX]
        pd30_emp = empirical_pd30(counts_c)
        low, high = np.percentile(boot["pd30"], CI_PERCENTILES, axis=0)
        for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
            for r_idx, (state, i) in enumerate(zip(TRANSIENT_STATES, TRANSIENT_IDX)):
                n = int(estimate["exposure"][c_idx, r_idx])
                n_s7 = int(counts_c[c_idx, i, S7_STATE_IDX])
                row = {
                    "scenario": scenario_label, "class": credibility_class, "role": CLASS_ROLE[credibility_class], "state": state,
                    "n": n, "epv": estimate["epv"][r_idx], "vhm": estimate["vhm"][r_idx],
                    "vhm_nonpositive": bool(estimate["vhm_nonpositive"][r_idx]), "k": estimate["k"][r_idx], "k_source": k_source,
                    "z": estimate["z"][c_idx, r_idx],
                }  # fmt: skip
                row.update({f"p_emp_{target}": estimate["p_emp"][c_idx, i, j] for j, target in enumerate(STATE_ORDER)})
                row.update({f"p_col_{target}": estimate["collective"][r_idx, j] for j, target in enumerate(STATE_ORDER)})
                row.update({f"p_cred_{target}": estimate["p_cred"][c_idx, i, j] for j, target in enumerate(STATE_ORDER)})
                row.update(
                    {
                        "pd30_emp": pd30_emp[c_idx, i], "pd30_cred": pd30_cred[c_idx, i],
                        "pd30_cred_lo": low[c_idx, i], "pd30_cred_hi": high[c_idx, i],
                        "s7_events": n_s7, "rule3_upper": RULE_OF_THREE / n if n > 0 and n_s7 == 0 else np.nan,
                    }
                )  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows)


credibility_table = build_credibility_table(SELECTED_K_SOURCE)
credibility_view = credibility_table.set_index(["scenario", "class", "state"])


def segment_block(table: pd.DataFrame, scenario_label: str, credibility_class: str) -> pd.DataFrame:
    """Rows of one (scenario, class) of a table indexed by (scenario, class, state), indexed by state."""
    in_segment = (table.index.get_level_values("scenario") == scenario_label) & (table.index.get_level_values("class") == credibility_class)
    return table.loc[in_segment].droplevel(["scenario", "class"])


# the empirical PD30 of the A and B rows is the one of Section 11 (empty rows aside)
for scenario_label in SCENARIO_LABELS:
    for profile in PROFILE_KEYS:
        block = segment_block(credibility_view, scenario_label, profile).reindex(TRANSIENT_STATES)
        reference = empirical_P30[(scenario_label, profile)]["S7"].reindex(TRANSIENT_STATES)
        observed = block["n"] > 0
        assert np.allclose(block.loc[observed, "pd30_emp"], reference[observed], rtol=0.0, atol=1e-12), "PD30 differs from Section 11."
assert np.allclose(credibility_table[[f"p_cred_{s}" for s in STATE_ORDER]].sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE)

# empirical PD30 intervals of Section 11.2 (A and B) and of the same bootstrap applied to the auxiliary classes
EMP_CI = {}
for scenario_key, scenario_label in SCENARIO_KEYS:
    for credibility_class in ACTIVE_CLASSES:
        key = (scenario_label, credibility_class)
        EMP_CI[key] = bootstrap_s7_ci[key] if credibility_class in PROFILE_KEYS else wallet_bootstrap_s7_ci(CLASS_TRANSITIONS[key])


def build_pd30_comparison() -> pd.DataFrame:
    """PD30 of the empirical and of the credibility matrix by (scenario, class, state), with intervals and their difference."""
    rows = []
    for (scenario_label, credibility_class, state), row in credibility_view.iterrows():
        has_rows = row["n"] > 0
        ci = EMP_CI[(scenario_label, credibility_class)]
        rows.append(
            {
                "scenario": scenario_label, "class": credibility_class, "state": state, "n": row["n"],
                "pd30_emp": row["pd30_emp"],
                "emp_lo": ci.loc[state, f"pd_{HORIZON_DAYS}d_ci_low"] if has_rows else np.nan,
                "emp_hi": ci.loc[state, f"pd_{HORIZON_DAYS}d_ci_high"] if has_rows else np.nan,
                "pd30_cred": row["pd30_cred"], "cred_lo": row["pd30_cred_lo"], "cred_hi": row["pd30_cred_hi"],
                "cred_minus_emp": row["pd30_cred"] - row["pd30_emp"],
            }
        )  # fmt: skip
    return pd.DataFrame(rows).set_index(["scenario", "class", "state"])


pd30_comparison = build_pd30_comparison()

# %%
profile_view = credibility_view.loc[credibility_view["role"] == "profile"].copy()
profile_view["cred_within_rule3"] = pd.array(
    [None if np.isnan(bound) else bool(p <= bound) for p, bound in zip(profile_view["p_cred_S7"], profile_view["rule3_upper"])], dtype="boolean"
)
print("Credibility by segment and origin state (the daily probability of arriving in S7 is p(i -> S7); k and Z from the Bühlmann-Straub estimate):")
display(profile_view[["n", "k", "z", "p_emp_S7", "p_col_S7", "p_cred_S7", "rule3_upper", "cred_within_rule3"]].round(6))
print("rule3_upper = 3 / n is the 95% upper bound of p(i -> S7) of a row with n transitions and no S7 event; cred_within_rule3 says whether the credibility value is below it.")

print(f"\n{HORIZON_DAYS}-day PD by segment and origin state, empirical (wallet-bootstrap interval of Section 11.2) versus credibility (interval of the bootstrap that re-estimates k):")
display(pd30_comparison.loc[pd30_comparison.index.get_level_values("class").isin(PROFILE_KEYS)].round(6))

print("\nAnnex: auxiliary classes (inputs of the variance components and of the collective; no PD of their own is reported in the thesis):")
display(
    credibility_view.loc[credibility_view["role"] == "auxiliary", ["n", "z", "p_emp_S7", "p_cred_S7", "pd30_emp", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]].round(6)
)

# stability of k under the wallet bootstrap
k_stability_rows = []
for scenario_label in SCENARIO_LABELS:
    for r_idx, state in enumerate(TRANSIENT_STATES):
        k_rep = CRED_BOOT[scenario_label]["k"][:, r_idx]
        k_finite = np.where(np.isfinite(k_rep), k_rep, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            k_low, k_mid, k_high = np.nanpercentile(k_finite, [CI_PERCENTILES[0], 50.0, CI_PERCENTILES[1]]) if np.isfinite(k_finite).any() else (np.nan,) * 3
        k_stability_rows.append(
            {
                "scenario": scenario_label, "state": state, "k_point": CRED_POINT[scenario_label]["k"][r_idx],
                "k_boot_p2.5": k_low, "k_boot_median": k_mid, "k_boot_p97.5": k_high,
                "share_vhm_nonpositive": float(CRED_BOOT[scenario_label]["vhm_nonpositive"][:, r_idx].mean()),
            }
        )  # fmt: skip
print("\nStability of k in the bootstrap replicates (percentiles over the replicates with a positive VHM; the share of replicates with Z = 0 for every class is shown apart):")
display(pd.DataFrame(k_stability_rows).set_index(["scenario", "state"]).round(4))

# %%
SERIES_BLUE, SERIES_ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 of the reference palette (as in Section 11.3)
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
for ax, ((scenario_key, scenario_label), profile) in zip(axes.ravel(), [(scenario, profile) for scenario in SCENARIO_KEYS for profile in PROFILE_KEYS]):
    block = segment_block(pd30_comparison, scenario_label, profile).reindex(TRANSIENT_STATES)
    positions = np.arange(len(TRANSIENT_STATES))
    for shift, prefix, color, marker, label in (
        (-0.12, "emp", SERIES_BLUE, "o", "Empirical (Section 11.2)"),
        (0.12, "cred", SERIES_ORANGE, "s", "Credibility (k re-estimated)"),
    ):
        point = block[f"pd30_{prefix}"].to_numpy(dtype=float)
        low, high = block[f"{prefix}_lo"].to_numpy(dtype=float), block[f"{prefix}_hi"].to_numpy(dtype=float)
        ax.errorbar(
            positions + shift, point, yerr=[np.clip(point - low, 0.0, None), np.clip(high - point, 0.0, None)],
            fmt=marker, color=color, capsize=3, label=label,
        )  # fmt: skip
    ax.set_xticks(positions)
    ax.set_xticklabels(TRANSIENT_STATES)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{scenario_label} | {PROFILE_TITLES[profile]}")
    ax.set_xlabel("Origin state")
    ax.set_ylabel(f"{HORIZON_DAYS}-day PD (symlog)")
    ax.legend()
fig.suptitle(f"PD by origin state: empirical versus credibility (95% wallet-bootstrap, B={N_BOOTSTRAP_CREDIBILITY})", fontsize=14)
plt.tight_layout()
plt.show()

# --- printed reading of the run (the numbers of whatever data the notebook runs on) ----------------------------
print("Reading of this run (A and B segments): Z by origin state, and PD30 credibility minus empirical.")
for scenario_label in SCENARIO_LABELS:
    for profile in PROFILE_KEYS:
        block = segment_block(pd30_comparison, scenario_label, profile).reindex(TRANSIENT_STATES)
        z_block = segment_block(credibility_view, scenario_label, profile)["z"].reindex(TRANSIENT_STATES)
        z_text = ", ".join(f"{state} {z_block[state]:.2f}" for state in TRANSIENT_STATES)
        diff_text = ", ".join(f"{state} {block.loc[state, 'cred_minus_emp']:+.4f}" if block.loc[state, "n"] > 0 else f"{state} n/a" for state in TRANSIENT_STATES)
        print(f"  {scenario_label} | {profile}: Z [{z_text}]; PD30 cred - emp [{diff_text}]")
print(
    "Rows with vhm_nonpositive (Z = 0 for every class, collective = pooled row): "
    + (", ".join(f"{scenario} {state}" for (scenario, state), flag in variance_components["vhm_nonpositive"].items() if flag) or "none")
)

# %% [markdown]
# **Reading of 16.**
#
# **What to expect, segment by segment.** The credibility estimator is applied to the four segments with the same rule; the guide predicts these effects on the full data.
#
# | Segment | Expected effect | Why |
# |---|---|---|
# | Baseline A | $Z \approx 1$ in S2-S5, lower in S6; small changes in the PD | the class that dominates the exposure; it works as a control |
# | Stress A | $Z \approx 1$ in almost every row; practically the same PD | thousands of transitions per row |
# | Stress B | $Z$ high where B has data, moderate in S6; the S6 PD moves towards the collective and its interval narrows | the S6 row has few transitions |
# | Baseline B | $Z < 1$ in S2-S5 and $Z = 0$ in S6; the PD stops being 0 | B has transitions without events in S2-S5 (that is what gives it $Z > 0$) and none in S6 |
#
# The scenarios are never mixed (each has its own collective), so the credibility does not erase the difference between baseline and stress; between classes it only softens the differences that the data do not support. If B really differs from the other classes, the VHM detects it, $k$ falls and $Z$ rises. In stress B the estimator may moderate the PD of the compromised states, which can change the comparison of B with A (the part of hypothesis H1 on the profiles: a higher 30-day frequency, in the same origin state, for the profile with more market risk): that conclusion has to come from the final estimator and from the full run. For a row of B with no S7 event, `rule3_upper` ($3/n$) next to `p_cred_S7` shows whether the value taken from the collective is compatible with what B did not observe.
#
# **What the development sample shows (a functional check, not an estimate).** The sample has about 30 wallets per auxiliary class and a few hundred transitions per row, and it is stratified, not representative: its numbers say nothing about the real frequencies and will change on the full data. With that caveat:
#
# - The variance components are noisy. The VHM is not positive in four of the ten (scenario, row) pairs (baseline S3 and stress S3-S5), which sets $Z = 0$ for every class there (the collective is the pooled row, dominated by A), and in the bootstrap 56% of the baseline S6 replicates and more than 90% of the stress S4-S5 replicates have a non-positive VHM. $k$ is large in baseline S2 (above 1,000), so even profile A has $Z$ of 0.6-0.7 in S2 and S5 and 0.29 in S6, below what the guide expects of a control; the interval of $k$ is very wide in every row.
# - **Baseline B** behaves as designed: the PD, 0 in S2-S5 with a degenerate interval, becomes positive (about 0.02 in S2 to 0.12 in S5, intervals that are no longer a point) and in S6, where $n = 0$ and $Z = 0$, it is the one of the collective (about 0.31). The credibility one-step probability of reaching S7 is below $3/n$ in every zero-event row. **Baseline A** moves by -0.7 to -5.5 points of PD, the most in S6, where the collective (WBTC and AAVE also have transitions there) is below A. **Stress A** moves by less than 3 points. **Stress B** loses 0.6 to 4 points in S2-S5, and its S6 row (3 transitions, 2 of them to S7: empirical PD 1.0 with interval [0, 1]) goes to about 0.61 with an interval of about [0.38, 0.85].
# - In the rows with a non-positive VHM the credibility matrix of every class is the pooled row, so the result is the same for A and B: the method does not distinguish the classes where the data show no heterogeneity. That is the rule of the guide, and the share of replicates in which it applies is a measure of how much of the result rests on it.
#
# **Reading the full run.** Look first at $Z$ and $k$ by row and at the share of replicates with a non-positive VHM (the S6 row of baseline is the weak one: only A, WBTC and AAVE have transitions there), then at the PD difference of each segment, and last at the interval of the credibility PD against the empirical one. Section 17 decides whether the Bühlmann-Straub $k$ is kept.

# %% [markdown]
# ## 17. Out-of-sample evaluation of the credibility estimators and evidence on $k$
#
# The Bühlmann-Straub constant $\hat k = \widehat{\text{EPV}} / \widehat{\text{VHM}}$ of Section 15 comes from a variance decomposition whose assumptions (independent periods, no shock shared by the classes) only hold approximately. This section gives the evidence on it. **17.1** reports how $\hat k$ moves when the *periods* are defined differently: it is a diagnostic. **17.2** and **17.3** check **out of sample** whether credibility rows predict the next day of profiles A and B better than the empirical rows, and apply the rule pre-registered on 2026-10-31 to compare the Bühlmann-Straub $k$ estimated with days as periods against the best common $k$ of a grid. The rule and its result stay as evidence: they fix the common $k$ of the matrices of Section 16 and of the export (`SELECTED_K_SOURCE`, `"bs"` or `"oos"`, defined in Section 16; if it is `"oos"` the tables, the PD and the bootstrap of Section 16 are rebuilt with that $k$). **17.4** adds the estimator with wallets as periods and **17.5** shows the matrices of the two estimators.
#
# **Two estimators, side by side.** The common $k$ of the out-of-sample grid and Bühlmann-Straub with wallets as periods are reported at the same level, in the tables, the exports and the figures; neither is "selected" here. The choice between them is deferred to temporal evaluations at valuation dates **before** $t$; the out-of-time window $(t, t+30]$ is kept as the final test and does not choose.
#
# ### 17.1 Diagnostics of $k$
#
# The same variance components of Section 15 (`row_variance_components`) are recomputed on the same transitions with four definitions of the *period* $d$ of the model; only the way the transitions are grouped changes:
#
# | Periods | $w_{cd}$ and $X_{cd}$ |
# |---|---|
# | days (production) | one period per day of the calibration window $[t-30, t-1]$ (Section 15) |
# | 3-day and 5-day blocks (`K_BLOCK_DAYS`) | transitions and worsening transitions are summed over consecutive blocks of 3 (resp. 5) origin days; 10 (resp. 6) periods |
# | wallets | one period per wallet $w$ of the class: $X_{cw}$ is the share of its transitions from $i$ that worsen and $w_{cw}$ their number |
#
# Why these: days of a scenario share market shocks, which inflate the EPV computed from days in proportion to the exposure of the day and push $\hat k$ up (more smoothing). Longer blocks average part of that common shock inside the period, and wallets as periods remove the time dimension altogether (but a wallet's transitions are serially dependent). If $\hat k$ is stable across definitions the choice of the period is not driving the result; if it falls a lot, days are over-smoothing. Nothing here enters the rule of 17.3. $\hat k = \infty$ means a non-positive VHM (full pooling, $Z = 0$).

# %%
SECTION17_STARTED = time.perf_counter()
A_IDX, B_IDX = ACTIVE_CLASSES.index("A"), ACTIVE_CLASSES.index("B")


def block_sums(series: np.ndarray, block_days: int) -> np.ndarray:
    """Sum a (classes, days, rows) series over consecutive blocks of ``block_days`` origin days (the last block may be shorter)."""
    return np.add.reduceat(series, np.arange(0, series.shape[1], block_days), axis=1)


def wallet_period_arrays(scenario_label: str) -> tuple[np.ndarray, np.ndarray]:
    """Transitions and worsening transitions per class and wallet, (classes, wallets, rows), zero-padded to the largest class.

    Wallets are the periods: a wallet without transitions from a state has weight 0 in that row and is dropped by
    ``row_variance_components``.
    """
    per_class = []
    for credibility_class in ACTIVE_CLASSES:
        transitions_wdr, worse_wdr = CLASS_DAILY[(scenario_label, credibility_class)]
        per_class.append((transitions_wdr.sum(axis=1), worse_wdr.sum(axis=1)))
    padded_w = np.zeros((len(ACTIVE_CLASSES), max(max(w.shape[0] for w, _ in per_class), 1), N_TRANSIENT))
    padded_worse = np.zeros_like(padded_w)
    for c_idx, (w, worse) in enumerate(per_class):
        padded_w[c_idx, : w.shape[0]] = w
        padded_worse[c_idx, : w.shape[0]] = worse
    return padded_w, padded_worse


PERIOD_DEFINITIONS = ["days (production)"] + [f"{b}-day blocks" for b in K_BLOCK_DAYS] + ["wallets"]
diagnostic_records, diagnostic_index = [], []
for scenario_label in SCENARIO_LABELS:
    _, daily_w_c, daily_worse_c = scenario_class_arrays(scenario_label)
    period_series = [(daily_w_c, daily_worse_c)] + [(block_sums(daily_w_c, b), block_sums(daily_worse_c, b)) for b in K_BLOCK_DAYS] + [wallet_period_arrays(scenario_label)]
    for r_idx, state in enumerate(TRANSIENT_STATES):
        record = {}
        for definition, (series_w, series_worse) in zip(PERIOD_DEFINITIONS, period_series):
            comp = row_variance_components(series_w[:, :, r_idx], series_worse[:, :, r_idx])
            record[(definition, "k")], record[(definition, "Z_A")], record[(definition, "Z_B")] = comp["k"], comp["z"][A_IDX], comp["z"][B_IDX]
            if definition == PERIOD_DEFINITIONS[0]:  # the production definition is the one of Section 15
                reference_k = variance_components.loc[(scenario_label, state), "k"]
                assert comp["k"] == reference_k or np.isclose(comp["k"], reference_k, rtol=1e-12), "Days as periods differ from Section 15."
        diagnostic_records.append(record)
        diagnostic_index.append((scenario_label, state))
k_diagnostics = pd.DataFrame(diagnostic_records, index=pd.MultiIndex.from_tuples(diagnostic_index, names=["scenario", "state"]))
k_diagnostics.columns = pd.MultiIndex.from_tuples(k_diagnostics.columns, names=["periods", "quantity"])

print("Diagnostic of k (not decisive): Bühlmann-Straub k and Z of profiles A and B by definition of the period (k = inf: non-positive VHM, Z = 0):")
display(k_diagnostics.round(3))
print("\nBy definition of the period, over the 10 (scenario, row) pairs:")
for definition in PERIOD_DEFINITIONS:
    k_values = k_diagnostics[(definition, "k")]
    finite = k_values[np.isfinite(k_values)]
    print(
        f"  {definition:>18}: pairs with positive VHM {len(finite)}/{len(k_values)}, median finite k "
        f"{finite.median() if len(finite) else np.nan:.4g}, mean Z_A {k_diagnostics[(definition, 'Z_A')].mean():.3f}, mean Z_B {k_diagnostics[(definition, 'Z_B')].mean():.3f}"
    )

# %% [markdown]
# **Reading of 17.1.** On the development sample $\hat k$ does not fall when the periods are grouped: the median finite $\hat k$ is 99 with days, 109 with 3-day blocks, 185 with 5-day blocks and 221 with wallets, and the rows with a non-positive VHM stay at 4-5 of 10, so days as periods do not look like over-smoothing here (a functional check on a stratified sample, not an estimate); on the full data read the same table, and a markedly lower $\hat k$ with blocks or wallets would flag the common-shock inflation of the EPV.

# %% [markdown]
# ### 17.2 Out-of-sample score of the credibility estimators
#
# **Question.** Does borrowing strength from the other collateral classes predict the next day of A and B better than the class's own row, and which $k$ does it prefer? The comparison reuses the machinery of Section 12.2 (rolling origins, rebuilt chains, Jeffreys base, log score, paired wallet bootstrap) with the window fixed at $W^* = $ `CALIBRATION_DAYS` = 30.
#
# **Design.**
#
# 1. **Origins and window.** The origins are $s \in \{t-30, \dots, t-1\}$ (`SELECTION_ORIGINS`). For each one, `class_window_transitions` rebuilds the transitions of **all** the active classes on the panel truncated to $[s-30, s+1]$ with the rules of Section 12.2: for A and B it calls `window_transitions` (hybrid wallets dropped over the labels of $[s-30, s]$, liquidations before $s-30$ not used, spells and censoring inside the window); for the auxiliary classes it builds the panel of Section 6.1 (`auxiliary_class_panel`, the same function) with the label window $[s-30, s]$, restricts it to $[s-30, s+1]$ and runs the same chain (a wallet is left out when it is A or B on a day of $[s-30, s]$ or falls in several auxiliary classes there; AAVE is relabelled as in Section 9.2). The exclusions use the labels up to $s$ only, never later days, exactly as the production panel uses $[t-30, t]$. The A and B transitions are **identical** to those of Section 12.2 with $W = 30$ (checked: evaluation transitions, number of estimation transitions and the Jeffreys log and Brier scores of $k = 0$ against `selection_results`); the functions of Section 12.2 and their outputs are not changed.
# 2. **Estimation and evaluation.** *Estimation*: the transitions of every active class with origin day in $[s-30, s-1]$ give the count matrices $\mathbf N_c$ and, for the variance components, the daily series $(w_{cd}, X_{cd})$ of Section 15 on those 30 days (**raw counts**). *Evaluation*: the transitions of A and B with origin day $s$ (transient origins S2-S6), each with the state realised on $s+1$.
# 3. **Estimators.** Every estimator starts from the class counts plus the Jeffreys pseudo-count of 0.5 on each of the 7 cells of the transient rows (`JEFFREYS_PSEUDOCOUNT`), so every probability is positive and the log score is defined. With $n_{c,i}$ the raw transitions of class $c$ from $i$:
#
# $$\hat P_{c,i\cdot} = \frac{N_{c,i\cdot} + 0.5\cdot\mathbf 1 + k_i\,\hat P^{col}_{i\cdot}}{n_{c,i} + 3.5 + k_i}, \qquad \hat P^{col}_{i\cdot} = \frac{\sum_c Z_{c,i}\,\tilde P_{c,i\cdot}}{\sum_c Z_{c,i}}, \quad \tilde P_{c,i\cdot} = \frac{N_{c,i\cdot} + 0.5\cdot\mathbf 1}{n_{c,i} + 3.5}, \quad Z_{c,i} = \frac{n_{c,i}}{n_{c,i} + k_i}.$$
#
#    $k = 0$ is the Jeffreys estimator of Section 12.2 (the benchmark); $k_i = \infty$ is the collective row. $Z$ uses the raw exposure, so a class with no transitions from $i$ has $Z = 0$ and does not enter the collective; if every $Z$ is 0 the collective is the pooled row with the same pseudo-count. Two families, scored on the same transitions:
#    - **(i) $k_{BS}$:** the Bühlmann-Straub $k$ **re-estimated in each window** from the raw daily series, specific to each scenario and row, days as periods (`row_variance_components`); a non-positive VHM gives $k = \infty$.
#    - **(ii) common $k$:** the same $k$ for every row, $k \in$ `K_GRID` $= \{0, 3, 10, 30, 100, 300, 1000, 3000\}$ ($k = 0$ is the empirical estimator with Jeffreys smoothing).
# 4. **Score.** The **log score** (mean of $\ln \hat P_{i \to j}$ over the evaluation transitions, higher is better) is the primary metric and the multi-class **Brier** score the secondary one, **pooled** over the four A/B segments (scenario $\times$ profile, each scored with the rows of its own scenario and class) and **per segment**.
# 5. **Standard error.** The same wallet bootstrap as Section 12.2 (`N_BOOTSTRAP_SELECTION`, `SELECTION_SEED`): scores are summed per wallet and segment, wallets are resampled with multinomial weights, one weight vector per replicate **shared by every estimator**. The paired standard error of an estimator is that of its difference against the **best common $k$ of the grid** (highest pooled log score).

# %%
OOS_WINDOW = CALIBRATION_DAYS  # W* of the out-of-sample comparison
assert OOS_WINDOW in WINDOW_GRID and K_GRID[0] == 0.0 and min(SELECTION_ORIGINS) - OOS_WINDOW >= 0
N_CLASSES, N_SCENARIOS = len(ACTIVE_CLASSES), len(SCENARIO_KEYS)
assert ACTIVE_CLASSES[: len(PROFILE_KEYS)] == PROFILE_KEYS, "A and B must be the first classes: the segment code of Section 12.2 relies on it."
CLASS_CODE = {name: code for code, name in enumerate(ACTIVE_CLASSES)}
EST_NAMES = ["BS"] + [f"k={k:g}" for k in K_GRID]  # estimator 0 = k_BS re-estimated per window; then the common-k grid
N_ESTIMATORS = len(EST_NAMES)
K0_EST = 1  # index of k = 0 (Jeffreys benchmark of Section 12.2)

# Day-level class labels of every qualifying user-day (A, B and the auxiliary classes) over all loaded days.
CLASS_DAYS_FULL = user_day.loc[
    (user_day["total_debt_usd"] >= MIN_DEBT_USD) & user_day["credibility_class"].isin(CREDIBILITY_CLASSES),
    [column for column in PANEL_COLUMNS if column != "profile"] + ["credibility_class"],
]


def aux_window_panel(first_day: int, last_day: int, label_last_day: int) -> pd.DataFrame:
    """Panel of the auxiliary classes on [first_day, last_day]; wallet exclusions from the labels on [first_day, label_last_day].

    ``auxiliary_class_panel`` (Section 6.1) with the label window of the origin, restricted to the days of the chain window, so
    nothing after the origin decides who is left out. A kept wallet carries its class on the days of the window on which it has that
    label; the days up to ``last_day`` after ``label_last_day`` are added with the same rule.
    """
    labelled_days = CLASS_DAYS_FULL.loc[CLASS_DAYS_FULL["day"].between(first_day, label_last_day)]
    if not labelled_days["credibility_class"].isin(AUX_CLASSES).any():
        return CLASS_DAYS_FULL.iloc[0:0].assign(profile="")[PANEL_COLUMNS + ["credibility_class"]]
    panel, _ = auxiliary_class_panel(CLASS_DAYS_FULL, label_first_day=first_day, label_last_day=label_last_day)
    return panel.loc[panel["day"].between(first_day, last_day)].reset_index(drop=True)


def class_window_transitions(first_day: int, last_day: int, label_last_day: int) -> pd.DataFrame:
    """Counted transitions of ALL the active classes of the window [first_day, last_day] (same rules as ``window_transitions``).

    A and B come from ``window_transitions`` itself; the auxiliary classes from ``run_chain`` on ``aux_window_panel``, relabelled
    with ``CLASS_RELABEL`` (AAVE into GOV when merged). ``profile`` is the class.
    """
    profiles = window_transitions(first_day, last_day, label_last_day)
    aux_panel = aux_window_panel(first_day, last_day, label_last_day)
    if aux_panel.empty:
        return profiles
    aux_panel["state_hf"] = map_health_factor_to_state(aux_panel["health_factor"])
    auxiliary = run_chain(aux_panel, first_day, last_day, full_summary=False)["transitions"]
    auxiliary = auxiliary.assign(profile=auxiliary["profile"].replace(CLASS_RELABEL))
    return pd.concat([profiles, auxiliary], ignore_index=True)


def encode_class_transitions(transitions: pd.DataFrame) -> dict[str, np.ndarray]:
    """Integer codes of the transitions: wallet, origin day, scenario, class, origin and next state."""
    assert set(transitions["profile"]) <= set(ACTIVE_CLASSES), "A transition of a class that is not active."
    return {
        "wid": transitions["wid"].to_numpy(dtype=np.int64),
        "day": transitions["day"].to_numpy(dtype=np.int64),
        "scenario": transitions["scenario"].map(SCENARIO_CODE).to_numpy(dtype=np.int64),
        "cls": transitions["profile"].map(CLASS_CODE).to_numpy(dtype=np.int64),
        "origin": transitions["state"].map(STATE_INDEX).to_numpy(dtype=np.int64),
        "target": transitions["next_state"].map(STATE_INDEX).to_numpy(dtype=np.int64),
    }


def estimation_arrays(coded: dict[str, np.ndarray], origin_day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N (scenarios, C, K, K) and daily series (scenarios, C, days, rows) of the transitions with origin day in [s - W, s - 1]."""
    use = coded["day"] < origin_day
    scenario, cls, origin, target = (coded[name][use] for name in ("scenario", "cls", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all() and ((coded["day"][use] >= origin_day - OOS_WINDOW)).all(), "A transition outside the transient rows or the window."
    flat_counts = ((scenario * N_CLASSES + cls) * N_STATES + origin) * N_STATES + target
    counts = np.bincount(flat_counts, minlength=N_SCENARIOS * N_CLASSES * N_STATES**2).reshape(N_SCENARIOS, N_CLASSES, N_STATES, N_STATES).astype(np.float64)
    day_index = coded["day"][use] - (origin_day - OOS_WINDOW)
    flat_daily = ((scenario * N_CLASSES + cls) * OOS_WINDOW + day_index) * N_TRANSIENT + row
    shape = (N_SCENARIOS, N_CLASSES, OOS_WINDOW, N_TRANSIENT)
    daily_w = np.bincount(flat_daily, minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    daily_worse = np.bincount(flat_daily[target > origin], minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    assert np.array_equal(daily_w.sum(axis=2), counts[:, :, TRANSIENT_IDX, :].sum(axis=3)), "The daily series do not add up to N."
    return counts, daily_w, daily_worse


def jeffreys_credibility_rows(counts: np.ndarray, k_rows: np.ndarray) -> np.ndarray:
    """Rows S2-S6 of the credibility matrix of every class of ONE scenario with the Jeffreys base, shape (C, rows, K).

    ``counts`` is (C, K, K) with RAW counts; ``k_rows`` has one value per transient row (``inf`` allowed). See Section 17.2 for the
    formula: Z from the raw exposure, collective Z-weighted over the Jeffreys rows (pooled with the pseudo-count if every Z is 0),
    and the fictitious-transitions row on the pseudo-counted N (``credibility_matrix``).
    """
    transient = counts[:, TRANSIENT_IDX, :]
    exposure = transient.sum(axis=-1)  # (C, rows) raw transitions
    smoothed_counts = counts.copy()
    smoothed_counts[:, TRANSIENT_IDX, :] += JEFFREYS_PSEUDOCOUNT
    jeffreys_rows = smoothed_counts[:, TRANSIENT_IDX, :] / smoothed_counts[:, TRANSIENT_IDX, :].sum(axis=-1, keepdims=True)
    collective = np.empty((N_TRANSIENT, N_STATES))
    for r_idx in range(N_TRANSIENT):
        z = credibility_factor(exposure[:, r_idx], k_rows[r_idx])
        if z.sum() > 0.0:
            collective[r_idx] = collective_rows(jeffreys_rows[:, r_idx, :], z, transient[:, r_idx, :])
        else:  # no class has credibility in this row: pooled row with the pseudo-count (uniform if nothing was observed)
            pooled = transient[:, r_idx, :].sum(axis=0) + JEFFREYS_PSEUDOCOUNT
            collective[r_idx] = pooled / pooled.sum()
    rows = np.stack([credibility_matrix(smoothed_counts[c], k_rows, collective, TRANSIENT_IDX, ABSORBING_IDX)[TRANSIENT_IDX] for c in range(counts.shape[0])])
    assert (rows > 0.0).all(), "A Jeffreys credibility row has a zero probability."
    return rows


oos_log, oos_brier, oos_wid, oos_segment, oos_k_bs = [], [], [], [], {}
oos_build_seconds = []
oos_estimation_transitions = 0
for origin_day in SELECTION_ORIGINS:
    started = time.perf_counter()
    coded = encode_class_transitions(class_window_transitions(origin_day - OOS_WINDOW, origin_day + 1, origin_day))
    oos_build_seconds.append(time.perf_counter() - started)
    counts_s, daily_w_s, daily_worse_s = estimation_arrays(coded, origin_day)

    # k of every estimator, scenario and row: (estimators, scenarios, rows)
    k_all = np.empty((N_ESTIMATORS, N_SCENARIOS, N_TRANSIENT))
    for scenario_code in range(N_SCENARIOS):
        for r_idx in range(N_TRANSIENT):
            comp = row_variance_components(daily_w_s[scenario_code, :, :, r_idx], daily_worse_s[scenario_code, :, :, r_idx])
            k_all[0, scenario_code, r_idx] = comp["k"]
        oos_k_bs[(origin_day, scenario_code)] = k_all[0, scenario_code].copy()
    k_all[1:] = np.array(K_GRID)[:, None, None]
    p_all = np.stack([[jeffreys_credibility_rows(counts_s[scenario_code], k_all[e, scenario_code]) for scenario_code in range(N_SCENARIOS)] for e in range(N_ESTIMATORS)])  # (E, S, C, rows, K)

    # evaluation: transitions of A and B with origin day s
    evaluation = (coded["day"] == origin_day) & (coded["cls"] < len(PROFILE_KEYS))
    scenario, cls, origin, target = (coded[name][evaluation] for name in ("scenario", "cls", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all(), "An evaluation transition starts in an absorbing state."
    probabilities = p_all[:, scenario, cls, row, :]  # (E, n_eval, K)
    realised = np.take_along_axis(probabilities, target[None, :, None], axis=2)[..., 0]
    log_score, brier = np.log(realised), (probabilities**2).sum(axis=2) - 2.0 * realised + 1.0
    segment = scenario * len(PROFILE_KEYS) + cls

    # A and B are exactly the transitions of Section 12.2 with W = 30, and k = 0 is its Jeffreys benchmark
    reference = selection_results[(origin_day, OOS_WINDOW)]
    assert np.array_equal(coded["wid"][evaluation], reference["wid"]) and np.array_equal(segment, reference["segment"]), "Evaluation transitions differ from Section 12.2."
    assert np.array_equal(origin, reference["origin"]) and np.array_equal(target, reference["target"])
    is_profile = coded["cls"] < len(PROFILE_KEYS)
    assert int((is_profile & (coded["day"] < origin_day)).sum()) == int(reference["n_estimation"][0]), "Estimation transitions differ from Section 12.2."
    assert np.allclose(log_score[K0_EST], reference["log_score"], rtol=0.0, atol=1e-12) and np.allclose(brier[K0_EST], reference["brier"], rtol=0.0, atol=1e-12), (
        "k = 0 does not reproduce the Jeffreys score of Section 12.2."
    )
    oos_estimation_transitions += int((coded["day"] < origin_day).sum())
    oos_log.append(log_score)
    oos_brier.append(brier)
    oos_wid.append(coded["wid"][evaluation])
    oos_segment.append(segment)

oos_log, oos_brier = np.concatenate(oos_log, axis=1), np.concatenate(oos_brier, axis=1)
oos_wid, oos_segment = np.concatenate(oos_wid), np.concatenate(oos_segment)
print(
    f"{len(SELECTION_ORIGINS)} chain builds of all classes ({OOS_WINDOW}-day windows): {sum(oos_build_seconds):.1f} s in total, {np.mean(oos_build_seconds):.2f} s per origin "
    f"[{'sample' if IS_SAMPLE_RUN else 'full data'} run]"
)
print(
    f"Evaluation transitions (A and B, all origins): {len(oos_wid):,} from {len(np.unique(oos_wid)):,} wallets; estimation transitions of all classes summed over origins: {oos_estimation_transitions:,}. "
    "Check passed: A and B transitions and the k = 0 Jeffreys scores equal those of Section 12.2 with W = 30."
)

# %%
# Per-wallet sums by segment (a wallet can be A at one origin and B at another, so the segment is kept) and the paired wallet bootstrap.
oos_wallet_ids, oos_wallet_index = np.unique(oos_wid, return_inverse=True)
oos_n_wallets = len(oos_wallet_ids)
oos_cell = oos_wallet_index * N_SEGMENTS + oos_segment


def oos_wallet_sums(values: np.ndarray | None) -> np.ndarray:
    """Sum of ``values`` (or count if None) by wallet and segment, shape (wallets, segments)."""
    return np.bincount(oos_cell, weights=values, minlength=oos_n_wallets * N_SEGMENTS).reshape(oos_n_wallets, N_SEGMENTS)


oos_count_by_wallet = oos_wallet_sums(None)
oos_log_by_wallet = np.stack([oos_wallet_sums(oos_log[e]) for e in range(N_ESTIMATORS)])  # (estimators, wallets, segments)
oos_brier_by_wallet = np.stack([oos_wallet_sums(oos_brier[e]) for e in range(N_ESTIMATORS)])
oos_rng = np.random.default_rng(SELECTION_SEED)
oos_boot_weights = oos_rng.multinomial(oos_n_wallets, np.full(oos_n_wallets, 1.0 / oos_n_wallets), size=N_BOOTSTRAP_SELECTION).astype(np.float64)  # one vector per replicate, shared by every estimator
oos_boot_count = oos_boot_weights @ oos_count_by_wallet  # (replicates, segments)
oos_segment_n = oos_count_by_wallet.sum(axis=0)  # (segments,)

with np.errstate(invalid="ignore", divide="ignore"):
    point_log_segment = oos_log_by_wallet.sum(axis=1) / oos_segment_n  # (estimators, segments)
    point_brier_segment = oos_brier_by_wallet.sum(axis=1) / oos_segment_n
    boot_log_sums = np.einsum("bw,ews->ebs", oos_boot_weights, oos_log_by_wallet)  # (estimators, replicates, segments)
    boot_brier_sums = np.einsum("bw,ews->ebs", oos_boot_weights, oos_brier_by_wallet)
    boot_log_segment = boot_log_sums / oos_boot_count[None]
point_log = oos_log_by_wallet.sum(axis=(1, 2)) / oos_segment_n.sum()  # pooled over the four segments
point_brier = oos_brier_by_wallet.sum(axis=(1, 2)) / oos_segment_n.sum()
boot_log = boot_log_sums.sum(axis=2) / oos_boot_count.sum(axis=1)[None]  # (estimators, replicates)
boot_brier = boot_brier_sums.sum(axis=2) / oos_boot_count.sum(axis=1)[None]

# best common k of the grid (highest pooled log score) and the paired differences against it
BEST_GRID_EST = 1 + int(np.argmax(point_log[1:]))
BEST_GRID_K = float(K_GRID[BEST_GRID_EST - 1])
oos_rows = []
for e, name in enumerate(EST_NAMES):
    diff_boot = boot_log[e] - boot_log[BEST_GRID_EST]
    brier_diff_boot = boot_brier[e] - boot_brier[BEST_GRID_EST]
    oos_rows.append(
        {
            "estimator": name,
            "k": np.nan if e == 0 else K_GRID[e - 1],
            "n_eval": int(oos_segment_n.sum()),
            "mean_log_score": point_log[e],
            "se_log_score": float(np.std(boot_log[e], ddof=1)),
            "diff_vs_best_grid": point_log[e] - point_log[BEST_GRID_EST],
            "se_paired": float(np.std(diff_boot, ddof=1)) if e != BEST_GRID_EST else 0.0,
            "mean_brier": point_brier[e],
            "brier_diff_vs_best_grid": point_brier[e] - point_brier[BEST_GRID_EST],
            "se_paired_brier": float(np.std(brier_diff_boot, ddof=1)) if e != BEST_GRID_EST else 0.0,
        }
    )
oos_table = pd.DataFrame(oos_rows).set_index("estimator")
oos_segment_log = pd.DataFrame(point_log_segment.T, index=SEGMENT_NAMES, columns=EST_NAMES)
oos_segment_brier = pd.DataFrame(point_brier_segment.T, index=SEGMENT_NAMES, columns=EST_NAMES)

# credibility against the empirical estimator (k = 0), by segment: Bühlmann-Straub k and the best common k
effect_rows = []
for segment_idx, segment_name in enumerate(SEGMENT_NAMES):
    for e in (0, BEST_GRID_EST):
        diff_boot = boot_log_segment[e][:, segment_idx] - boot_log_segment[K0_EST][:, segment_idx]
        diff = point_log_segment[e, segment_idx] - point_log_segment[K0_EST, segment_idx]
        se = float(np.nanstd(diff_boot, ddof=1))
        effect_rows.append(
            {
                "segment": segment_name, "estimator": EST_NAMES[e], "n_eval": int(oos_segment_n[segment_idx]),
                "log_score_k0": point_log_segment[K0_EST, segment_idx], "log_score": point_log_segment[e, segment_idx],
                "diff_vs_k0": diff, "se_paired": se,
                "verdict": "better" if diff > se else ("worse" if diff < -se else "same (within 1 SE)"),
            }
        )  # fmt: skip
oos_effect = pd.DataFrame(effect_rows).set_index(["segment", "estimator"])

print(f"Out-of-sample score by estimator (origins t-30 ... t-1, W = {OOS_WINDOW}, B = {N_BOOTSTRAP_SELECTION} paired wallet-bootstrap replicates; Jeffreys base 0.5):")
display(oos_table.round(5))
print(f"Best common k of the grid by pooled log score: k = {BEST_GRID_K:g}.")
print("\nLog score by segment (higher is better):")
display(oos_segment_log.round(5))
print("Brier score by segment (lower is better):")
display(oos_segment_brier.round(5))
print("Evaluation transitions by segment:")
display(pd.Series(oos_segment_n.astype(int), index=SEGMENT_NAMES, name="n_eval").to_frame().T)
print("Credibility against the empirical estimator (k = 0), by segment (difference of mean log score, paired SE):")
display(oos_effect.round(5))

k_bs_rows = []
for scenario_code, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    for r_idx, state in enumerate(TRANSIENT_STATES):
        values = np.array([oos_k_bs[(origin_day, scenario_code)][r_idx] for origin_day in SELECTION_ORIGINS])
        finite = values[np.isfinite(values)]
        k_bs_rows.append(
            {
                "scenario": scenario_label, "state": state, "share_k_infinite": float(np.mean(~np.isfinite(values))),
                "k_median_finite": float(np.median(finite)) if len(finite) else np.nan, "k_min": float(finite.min()) if len(finite) else np.nan,
                "k_max": float(finite.max()) if len(finite) else np.nan,
            }
        )  # fmt: skip
print("\nk_BS re-estimated in the 30 windows of the origins (k = inf: non-positive VHM, the row is the collective):")
display(pd.DataFrame(k_bs_rows).set_index(["scenario", "state"]).round(3))
if IS_SAMPLE_RUN:
    print("SAMPLE RUN: the sample is stratified (liquidated and repaid wallets are over-represented), so the scores above are not estimates.")

# %%
GRID_X = np.where(np.array(K_GRID) == 0.0, 1.0, np.array(K_GRID))  # k = 0 drawn at the left edge of the log axis (x = 1)
GRID_LABELS = ["0"] + [f"{k:g}" for k in K_GRID[1:]]
BEST_GRID_X = GRID_X[BEST_GRID_EST - 1]
se_bs_vs_best = oos_table.loc["BS", "se_paired"]


def draw_k_axis(ax, grid_scores: np.ndarray, bs_score: float, band: float | None, title: str, best_idx: int | None = None) -> None:
    """Mean log score against the common k (log axis, k = 0 at the left edge), with the k_BS score as a horizontal line and its band."""
    ax.plot(GRID_X, grid_scores, "o-", color=SERIES_BLUE, label="Common k (grid)")
    if best_idx is not None:
        ax.scatter([GRID_X[best_idx]], [grid_scores[best_idx]], s=150, facecolors="none", edgecolors="black", label=f"best grid k = {K_GRID[best_idx]:g}")
    ax.axhline(bs_score, color=SERIES_ORANGE, label="Bühlmann-Straub k (re-estimated, by row)")
    if band is not None:
        ax.axhspan(bs_score - band, bs_score + band, color=SERIES_ORANGE, alpha=0.18, label="k_BS ± 1 paired SE (vs best grid k)")
    ax.set_xscale("log")
    ax.set_xticks(GRID_X)
    ax.set_xticklabels(GRID_LABELS)
    ax.minorticks_off()
    ax.set_xlabel("Common k of every row (0 = empirical)")
    ax.set_ylabel("Mean log score (higher is better)")
    ax.set_title(title)


fig, ax = plt.subplots(figsize=(9, 5.2))
draw_k_axis(
    ax, point_log[1:], point_log[0], se_bs_vs_best,
    f"Out-of-sample log score, A and B pooled (n = {int(oos_segment_n.sum()):,})", best_idx=BEST_GRID_EST - 1,
)  # fmt: skip
ax.axhline(point_log[BEST_GRID_EST], color="grey", linestyle=":", linewidth=1)
ax.legend(loc="best", fontsize=9)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
for segment_idx, ax in enumerate(axes.ravel()):
    se_segment = float(np.nanstd(boot_log_segment[0][:, segment_idx] - boot_log_segment[BEST_GRID_EST][:, segment_idx], ddof=1))
    draw_k_axis(
        ax, point_log_segment[1:, segment_idx], point_log_segment[0, segment_idx], se_segment,
        f"{SEGMENT_NAMES[segment_idx]}  (n = {int(oos_segment_n[segment_idx]):,})", best_idx=int(np.argmax(point_log_segment[1:, segment_idx])),
    )  # fmt: skip
    ax.legend(fontsize=8)
fig.suptitle("Diagnostic: out-of-sample log score by segment (the rule of 17.3 uses the pooled score)", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 17.3 Rule for the common $k$ (pre-registered)
#
# Fixed on 2026-10-31, before any result was seen, and applied mechanically, one rule for the four segments. Let $\bar s(k)$ be the pooled out-of-sample mean log score of 17.2, $k_{best}$ the common $k$ of `K_GRID` with the highest pooled score and $\text{SE}_{paired}$ the bootstrap standard error of $\bar s(k_{BS}) - \bar s(k_{best})$ (same wallets in every replicate):
#
# - if $\bar s(k_{BS}) \ge \bar s(k_{best}) - \text{SE}_{paired}$: the Bühlmann-Straub $k$ is kept, `SELECTED_K_SOURCE = "bs"`, and nothing in Section 16 changes;
# - otherwise `SELECTED_K_SOURCE = "oos"` and `K_SELECTED` $= k_{best}$ is applied to **every row** and scenario. The credibility table, the 30-day PD and the bootstrap of Section 16 are rebuilt with `k_override`: $k$ is fixed across the replicates, and $Z$ and the collective are re-estimated in each one (so the intervals still carry the uncertainty of the data, but no longer that of $k$).
#
# It is the same 1-SE logic as the selection of $W^*$ (Section 12.2): among estimators that cannot be told apart from the best, the Bühlmann-Straub $k$ is preferred because it is data-driven by row and does not depend on a grid. The segment scores below are descriptive (does credibility hurt A? does it help B?) and do not enter the rule. The rule compares the common-$k$ family with the Bühlmann-Straub $k$ estimated from days; it does not choose between the two estimators of Section 17.5, which are reported together (Section 17).

# %%
score_bs, score_best, se_bs = float(point_log[0]), float(point_log[BEST_GRID_EST]), float(oos_table.loc["BS", "se_paired"])
RULE_BS_PASSES = bool(score_bs >= score_best - se_bs)
SELECTED_K_SOURCE = "bs" if RULE_BS_PASSES else "oos"
K_SELECTED = None if RULE_BS_PASSES else BEST_GRID_K

print("Pre-registered rule (pooled out-of-sample log score, A and B in both scenarios):")
print(f"  score(k_BS)            = {score_bs:.5f}")
print(f"  score(best grid k={BEST_GRID_K:g}) = {score_best:.5f}   (k = 0, the empirical estimator: {point_log[K0_EST]:.5f})")
print(f"  paired SE (k_BS - best) = {se_bs:.5f};  threshold score(best) - SE = {score_best - se_bs:.5f}")
print(f"  score(k_BS) >= threshold: {RULE_BS_PASSES}  ->  SELECTED_K_SOURCE = '{SELECTED_K_SOURCE}'" + ("" if RULE_BS_PASSES else f", K_SELECTED = {K_SELECTED:g} for every row"))
print("Pooled mean log score and paired SE against the best grid k:")
print("  " + ", ".join(f"{name}: {oos_table.loc[name, 'mean_log_score']:.5f} (diff {oos_table.loc[name, 'diff_vs_best_grid']:+.5f}, SE {oos_table.loc[name, 'se_paired']:.5f})" for name in EST_NAMES))
print("Mean log score by segment, k = 0 / k_BS / best grid k (credibility against the empirical row):")
for segment_idx, segment_name in enumerate(SEGMENT_NAMES):
    effect = oos_effect.loc[segment_name]
    print(
        f"  {segment_name}: k=0 {point_log_segment[K0_EST, segment_idx]:.5f}, k_BS {point_log_segment[0, segment_idx]:.5f} "
        f"({effect.loc['BS', 'diff_vs_k0']:+.5f} +- {effect.loc['BS', 'se_paired']:.5f}, {effect.loc['BS', 'verdict']}), "
        f"k={BEST_GRID_K:g} {point_log_segment[BEST_GRID_EST, segment_idx]:.5f} ({effect.loc[EST_NAMES[BEST_GRID_EST], 'diff_vs_k0']:+.5f} +- {effect.loc[EST_NAMES[BEST_GRID_EST], 'se_paired']:.5f}, {effect.loc[EST_NAMES[BEST_GRID_EST], 'verdict']})"
    )  # fmt: skip

if SELECTED_K_SOURCE == "oos":
    # Rebuild Section 16 with the selected k: point estimate, bootstrap (k fixed, Z and the collective re-estimated), table, PD30.
    k_fixed = np.full(N_TRANSIENT, K_SELECTED)
    rebuild_started = time.perf_counter()
    for scenario_index, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
        counts_c, daily_w_c, daily_worse_c = scenario_class_arrays(scenario_label)
        estimate = credibility_estimate(counts_c, daily_w_c, daily_worse_c, k_override=k_fixed)
        estimate["counts"] = counts_c
        has_rows = estimate["exposure"] > 0.0
        assert np.allclose(estimate["p_cred"].sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE) and (estimate["p_cred"] >= 0.0).all()
        assert ((estimate["z"] >= 0.0) & (estimate["z"] <= 1.0)).all() and (estimate["z"][~has_rows] == 0.0).all()
        assert np.array_equal(estimate["k"], k_fixed)
        CRED_POINT[scenario_label] = estimate
        CRED_BOOT[scenario_label] = credibility_bootstrap(scenario_index, scenario_label, k_override=k_fixed)
        boot = CRED_BOOT[scenario_label]
        assert np.isfinite(boot["pd30"]).all() and (boot["pd30"] >= 0.0).all() and (boot["pd30"] <= 1.0 + STOCHASTIC_TOLERANCE).all()
        assert ((boot["z"] >= 0.0) & (boot["z"] <= 1.0)).all() and (boot["k"] == K_SELECTED).all(), "k is not fixed in the bootstrap replicates."
    credibility_table = build_credibility_table(SELECTED_K_SOURCE)
    credibility_view = credibility_table.set_index(["scenario", "class", "state"])
    pd30_comparison = build_pd30_comparison()
    assert (credibility_table["k"] == K_SELECTED).all() and (credibility_table["k_source"] == "oos").all()
    assert np.allclose(credibility_table[[f"p_cred_{s}" for s in STATE_ORDER]].sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE)
    print(f"\nSection 16 rebuilt with k = {K_SELECTED:g} in every row ({time.perf_counter() - rebuild_started:.1f} s). Profiles A and B, PD30 and credibility factors:")
    display(credibility_view.loc[credibility_view["role"] == "profile", ["n", "k", "z", "pd30_emp", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]].round(6))
else:
    print(f"\nThe Bühlmann-Straub k is kept: the credibility table, PD30 and bootstrap of Section 16 stay as they are (k_source = '{SELECTED_K_SOURCE}').")
assert (credibility_table["k_source"] == SELECTED_K_SOURCE).all()

SECTION17_SECONDS = time.perf_counter() - SECTION17_STARTED
print(f"Section 17 (diagnostics, {len(SELECTION_ORIGINS)} chain rebuilds of all classes, out-of-sample score, rule" + (", rebuild of Section 16" if SELECTED_K_SOURCE == "oos" else "") + f"): {SECTION17_SECONDS:.1f} s")

# %% [markdown]
# **Reading of 17.** What the development sample shows (a functional check, not an estimate: about 390 evaluation wallets, stratified, and the numbers will change on the full data).
#
# - **Rule.** The pooled log score of the Bühlmann-Straub $k$ (re-estimated in each of the 30 windows) is -0.4142, above the best common $k$ of the grid ($k = 300$: -0.4155) and the empirical estimator ($k = 0$: -0.4164); the paired SE of its difference with the best grid $k$ is 0.0005, so the rule keeps `SELECTED_K_SOURCE = "bs"` and Section 16 is unchanged. The score is flat in the common $k$ (the whole grid spans 0.001 of log score) and the gain of credibility over the empirical rows is small, about 0.002 per transition.
# - **Does credibility hurt A?** No. In baseline A it helps (+0.0028, 2.4 paired SE); in stress A it is indistinguishable from the empirical row (+0.0001 with $k_{BS}$). A large common $k$ does hurt stress A (its curve falls beyond $k = 30$ and $k = 300$ loses 0.0007), which is consistent with a row-specific $k$ (pooling only where the classes do not differ) being a better bet than one $k$ for all rows.
# - **Does it help B?** In the point estimate yes, in both scenarios: +0.0030 in baseline and +0.0075 in stress with $k_{BS}$, which beats every common $k$ in stress B; but B has about 900 evaluation transitions per scenario and the gains are within about 1 paired SE (1.2 in stress), so on the sample this is suggestive, not conclusive. The conclusion for B has to come from the full run.
# - **Instability of $k_{BS}$.** In the 30 windows the VHM is not positive (so $k = \infty$ and the rows are the collective) in 0-43% of the windows depending on the row (80% for stress S4); that is the price of estimating the variance of the hypothetical means from 30 daily records per class, and the reason the rule compares the whole estimator and not only a value of $k$.
#
# The branch `"oos"` (best grid $k$ for every row, Section 16 rebuilt with `k_override`) was exercised once by forcing the rule on the sample: the point estimate, the bootstrap (with $k$ fixed and $Z$ and the collective re-estimated per replicate), the table and the export (`k_source = "oos"`, $k = 300$) work and keep the A and B exports of Section 18 unchanged.

# %% [markdown]
# ### 17.4 Sensitivities of the credibility estimator (reported alongside)
#
# Nothing in this subsection changes the result of 17.3 (`SELECTED_K_SOURCE`, `K_SELECTED`), the tables of Section 16 or the first three exports of Section 18: the rule was fixed before any result was seen. Here the two choices that the pre-registration leaves open are varied, to show how much the conclusions depend on them, and the estimator with wallets as periods is reported at the same level as the common $k$. The new file (`markov_credibility_wallets_not_for_prod.csv`) is written apart, after the existing exports.
#
# 1. **Extended grid (diagnostic).** The grid of 17.2 stops at $k = 3000$ and, on the full data, the pooled log score still rises there. `K_GRID_EXTRA` adds $k \in \{10{,}000,\ 30{,}000,\ \infty\}$ to show where the pooled optimum lies. $k = \infty$ is the **pooled row**: $Z = 0$ for every class and the collective is the pooled count row, so A and B get the same row in each scenario. Same evaluation transitions, Jeffreys base and paired bootstrap weights as 17.2; the scores of the estimators already in 17.2 are reproduced exactly (checked).
# 2. **Bühlmann-Straub with wallets as periods ($k_{BS,w}$).** The period of the variance decomposition is the wallet: $X_{cw}$ is the share of the transitions from $i$ of wallet $w$ of class $c$, inside the window, that worsen, and its weight is their number. It is re-estimated in every origin window, row by row, and enters the out-of-sample comparison as one more estimator. Days as periods share market shocks, which inflate the EPV and push $k$ up; wallets as periods remove the time dimension, at the cost of the serial dependence of the transitions of one wallet (Section 17.1).
# 3. **Best $k$ by segment** on the extended grid, with one sentence on the heterogeneity across segments.
# 4. **Fit at $t$ with wallets as periods** (`CRED_WALLETS_POINT`, `CRED_WALLETS_BOOT`): row-specific $k$, $Z$-weighted collective, and a wallet bootstrap that re-estimates $k$ in every replicate with the same definition (the same wallet weights as the production bootstrap of Section 16, so the two are paired). `credibility_estimate` is reused as it is: its second and third arguments only need a period axis, which here is the wallet. The table is exported at the end of Section 18.
# 5. **Reading**, with the consequence for the comparison of B with A (the part of hypothesis H1 on the profiles).
#
# The extension compares estimators by the same pooled and per-segment log score as 17.2 (paired SE from the wallet bootstrap of 17.2); the Brier score is not repeated. Per-segment best-$k$ choices are made on the evaluation data themselves, so they describe where each segment's optimum lies and are not out-of-sample choices.

# %%
# --- 17.4 parameters (diagnostic only; the production parameters are in Section 1) ---------------------------------
SECTION174_STARTED = time.perf_counter()
K_GRID_EXTRA = [10000.0, 30000.0, np.inf]  # extension of K_GRID; np.inf is the pooled row (Z = 0 for every class, collective = pooled counts)
K_GRID_EXT = list(K_GRID) + K_GRID_EXTRA
EXT_NAMES = ["BS", "BS_wallets"] + [f"k={k:g}" for k in K_GRID_EXT]  # k_BS with days (as in 17.2), k_BS with wallets, then the extended grid
N_EXT = len(EXT_NAMES)
EXT_GRID = np.arange(2, N_EXT)  # columns of the extended grid
EXT_K0 = 2  # column of k = 0
EXT_OF_K = {k: 2 + idx for idx, k in enumerate(K_GRID_EXT)}
assert K_SELECTED is None or K_SELECTED in EXT_OF_K
EXT_PRODUCTION = 0 if SELECTED_K_SOURCE == "bs" else EXT_OF_K[K_SELECTED]  # column of the estimator that the production tables use
PRODUCTION_SNAPSHOT = (SELECTED_K_SOURCE, K_SELECTED, credibility_table.copy(deep=True))  # checked to be unchanged at the end of 17.4


def wallet_window_arrays(coded: dict[str, np.ndarray], origin_day: int) -> tuple[np.ndarray, np.ndarray]:
    """Transitions and worsening transitions per scenario, class and wallet with origin day in [s - W, s - 1]: (scenarios, C, wallets, rows).

    The wallet is the period of the Bühlmann-Straub estimator of 17.4. The wallet axis is zero-padded to the largest (scenario, class);
    a wallet without transitions from a row has weight 0 in it and is dropped by ``row_variance_components``.
    """
    use = coded["day"] < origin_day
    scenario, cls, wid, origin, target = (coded[name][use] for name in ("scenario", "cls", "wid", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all(), "A transition outside the transient rows."
    group = scenario * N_CLASSES + cls
    stride = int(wid.max()) + 1
    key, inverse = np.unique(group * stride + wid, return_inverse=True)
    key_group = key // stride
    first_of_group = np.searchsorted(key_group, np.arange(N_SCENARIOS * N_CLASSES))
    position = np.arange(len(key)) - first_of_group[key_group]  # wallet slot inside its (scenario, class)
    n_slots = int(position.max()) + 1
    shape = (N_SCENARIOS * N_CLASSES, n_slots, N_TRANSIENT)
    flat = (group * n_slots + position[inverse]) * N_TRANSIENT + row
    transitions = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    worse = np.bincount(flat[target > origin], minlength=int(np.prod(shape))).reshape(shape).astype(np.float64)
    final_shape = (N_SCENARIOS, N_CLASSES, n_slots, N_TRANSIENT)
    return transitions.reshape(final_shape), worse.reshape(final_shape)


def extension_scores(origin_day: int) -> dict[str, np.ndarray]:
    """Log score of every estimator of 17.4 on the evaluation transitions of one origin (same transitions and order as 17.2).

    The estimation window, the Jeffreys base and the credibility rows are those of 17.2 (``estimation_arrays``,
    ``jeffreys_credibility_rows``). Estimator 0 is k_BS with days as periods (a check against 17.2), estimator 1 is k_BS with
    wallets as periods, and the rest is the extended grid. Returns ``log_score`` (estimators, evaluation transitions), ``wid`` and
    ``segment`` of the evaluation transitions, and ``k`` (2, scenarios, rows) of the two Bühlmann-Straub estimators.
    """
    coded = encode_class_transitions(class_window_transitions(origin_day - OOS_WINDOW, origin_day + 1, origin_day))
    counts_s, daily_w_s, daily_worse_s = estimation_arrays(coded, origin_day)
    wallet_w_s, wallet_worse_s = wallet_window_arrays(coded, origin_day)
    assert np.array_equal(wallet_w_s.sum(axis=2), daily_w_s.sum(axis=2)) and np.array_equal(wallet_worse_s.sum(axis=2), daily_worse_s.sum(axis=2)), (
        "The wallet series do not add up to the daily series."
    )

    k_ext = np.empty((N_EXT, N_SCENARIOS, N_TRANSIENT))
    for scenario_code in range(N_SCENARIOS):
        for r_idx in range(N_TRANSIENT):
            k_ext[0, scenario_code, r_idx] = row_variance_components(daily_w_s[scenario_code, :, :, r_idx], daily_worse_s[scenario_code, :, :, r_idx])["k"]
            k_ext[1, scenario_code, r_idx] = row_variance_components(wallet_w_s[scenario_code, :, :, r_idx], wallet_worse_s[scenario_code, :, :, r_idx])["k"]
    k_ext[2:] = np.array(K_GRID_EXT)[:, None, None]

    evaluation = (coded["day"] == origin_day) & (coded["cls"] < len(PROFILE_KEYS))
    scenario, cls, origin, target = (coded[name][evaluation] for name in ("scenario", "cls", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all(), "An evaluation transition starts in an absorbing state."
    log_score = np.empty((N_EXT, len(origin)))
    for e in range(N_EXT):
        p_e = np.stack([jeffreys_credibility_rows(counts_s[scenario_code], k_ext[e, scenario_code]) for scenario_code in range(N_SCENARIOS)])  # (S, C, rows, K)
        log_score[e] = np.log(p_e[scenario, cls, row, target])
    return {"log_score": log_score, "wid": coded["wid"][evaluation], "segment": scenario * len(PROFILE_KEYS) + cls, "k": k_ext[:2]}


ext_parts = [extension_scores(origin_day) for origin_day in SELECTION_ORIGINS]
ext_log = np.concatenate([part["log_score"] for part in ext_parts], axis=1)  # (estimators, evaluation transitions of all origins)
# same evaluation transitions as 17.2, and the estimators that 17.2 already scored are reproduced
assert np.array_equal(np.concatenate([part["wid"] for part in ext_parts]), oos_wid), "Evaluation wallets differ from 17.2."
assert np.array_equal(np.concatenate([part["segment"] for part in ext_parts]), oos_segment), "Evaluation segments differ from 17.2."
assert np.allclose(ext_log[0], oos_log[0], rtol=0.0, atol=1e-12) and np.allclose(ext_log[2 : 2 + len(K_GRID)], oos_log[1:], rtol=0.0, atol=1e-12), "17.2 scores not reproduced."
ext_k_days = np.stack([part["k"][0] for part in ext_parts])  # (origins, scenarios, rows)
ext_k_wallets = np.stack([part["k"][1] for part in ext_parts])
for scenario_code in range(N_SCENARIOS):
    for origin_pos, origin_day in enumerate(SELECTION_ORIGINS):
        assert np.array_equal(ext_k_days[origin_pos, scenario_code], oos_k_bs[(origin_day, scenario_code)]), "k_BS (days) differs from 17.2."

# --- paired wallet bootstrap: the weights, wallets and segment counts of 17.2 ---------------------------------------
ext_log_by_wallet = np.stack([oos_wallet_sums(ext_log[e]) for e in range(N_EXT)])  # (estimators, wallets, segments)
with np.errstate(invalid="ignore", divide="ignore"):
    ext_point_segment = ext_log_by_wallet.sum(axis=1) / oos_segment_n  # (estimators, segments)
    ext_boot_sums = np.einsum("bw,ews->ebs", oos_boot_weights, ext_log_by_wallet)  # (estimators, replicates, segments)
    ext_boot_segment = ext_boot_sums / oos_boot_count[None]
ext_point = ext_log_by_wallet.sum(axis=(1, 2)) / oos_segment_n.sum()  # pooled over the four segments
ext_boot = ext_boot_sums.sum(axis=2) / oos_boot_count.sum(axis=1)[None]  # (estimators, replicates)
in_172 = [0] + list(range(2, 2 + len(K_GRID)))
assert np.allclose(ext_point[in_172], point_log, rtol=0.0, atol=1e-12) and np.allclose(ext_boot[in_172], boot_log, rtol=0.0, atol=1e-12), "Pooled scores differ from 17.2."


def paired_difference(scope: int, e: int, ref: int) -> tuple[float, float]:
    """Difference of the mean log score of estimator ``e`` against ``ref`` and its paired bootstrap SE (``scope`` -1: pooled, else segment)."""
    if scope < 0:
        return float(ext_point[e] - ext_point[ref]), float(np.std(ext_boot[e] - ext_boot[ref], ddof=1))
    return float(ext_point_segment[e, scope] - ext_point_segment[ref, scope]), float(np.nanstd(ext_boot_segment[e][:, scope] - ext_boot_segment[ref][:, scope], ddof=1))


EXT_BEST = int(EXT_GRID[np.argmax(ext_point[EXT_GRID])])  # best common k of the extended grid (pooled), k = inf included
BEST_BY_SEGMENT = [int(EXT_GRID[np.argmax(ext_point_segment[EXT_GRID, s])]) for s in range(N_SEGMENTS)]


def ext_k_label(e: int) -> str:
    return EXT_NAMES[e].replace("k=", "")


# --- 1. extended grid, pooled -----------------------------------------------------------------------------------------
ext_rows = []
for e, name in enumerate(EXT_NAMES):
    diff_k0, se_k0 = paired_difference(-1, e, EXT_K0)
    diff_best, se_best = paired_difference(-1, e, EXT_BEST)
    ext_rows.append({"estimator": name, "mean_log_score": ext_point[e], "diff_vs_k0": diff_k0, "se_vs_k0": se_k0, "diff_vs_best": diff_best, "se_vs_best": se_best})
ext_table = pd.DataFrame(ext_rows).set_index("estimator")
ext_segment_log = pd.DataFrame(ext_point_segment.T, index=SEGMENT_NAMES, columns=EXT_NAMES)

print(f"Pooled out-of-sample log score on the extended grid (same {int(oos_segment_n.sum()):,} evaluation transitions and paired bootstrap as 17.2; k = inf is the pooled row):")
display(ext_table.round(5))
print(f"Best common k of the extended grid (pooled): {ext_k_label(EXT_BEST)}  (the best of the 17.2 grid was k = {BEST_GRID_K:g}; the production decision of 17.3 is unchanged).")
print("\nLog score by segment on the extended grid (higher is better):")
display(ext_segment_log.round(5))

# --- 2. Bühlmann-Straub with wallets as periods: pooled and per segment, paired against k = 0 and against the best grid k --------
ext_effect_rows = []
for scope, scope_name in [(-1, "pooled")] + list(enumerate(SEGMENT_NAMES)):
    best = EXT_BEST if scope < 0 else BEST_BY_SEGMENT[scope]
    for e in dict.fromkeys([0, 1, EXT_PRODUCTION, best]):  # k_BS days, k_BS wallets, production estimator, best grid k (no repeats)
        diff_k0, se_k0 = paired_difference(scope, e, EXT_K0)
        diff_best, se_best = paired_difference(scope, e, best)
        ext_effect_rows.append(
            {
                "scope": scope_name, "estimator": EXT_NAMES[e] + (" (production)" if e == EXT_PRODUCTION else "") + (" (best grid k)" if e == best else ""),
                "n_eval": int(oos_segment_n.sum() if scope < 0 else oos_segment_n[scope]),
                "diff_vs_k0": diff_k0, "se_vs_k0": se_k0, "diff_vs_best": diff_best, "se_vs_best": se_best,
            }
        )  # fmt: skip
ext_effect = pd.DataFrame(ext_effect_rows).set_index(["scope", "estimator"])
print("\nBühlmann-Straub with days (production definition) and with wallets as periods, against k = 0 and against the best common k of the extended grid")
print("(difference of mean log score and paired SE; the best k is that of the pooled score for 'pooled' and of the segment's own score for each segment):")
display(ext_effect.round(5))
RULE_REFERENCE = EXT_OF_K[BEST_GRID_K]  # best common k of the 17.2 grid, the reference of the pre-registered criterion
print(f"For reference only (the decision of 17.3 is not revisited): score(estimator) - [score(k={BEST_GRID_K:g}) - paired SE], the quantity that 17.3 requires to be >= 0:")
for e in (0, 1):
    se_reference = paired_difference(-1, e, RULE_REFERENCE)[1]
    print(f"  {EXT_NAMES[e]:>10}: {ext_point[e] - (ext_point[RULE_REFERENCE] - se_reference):+.6f}  (score {ext_point[e]:.6f}, best {ext_point[RULE_REFERENCE]:.6f}, paired SE {se_reference:.6f})")

k_wallet_rows = []
for scenario_code, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    for r_idx, state in enumerate(TRANSIENT_STATES):
        values = ext_k_wallets[:, scenario_code, r_idx]
        finite = values[np.isfinite(values)]
        k_wallet_rows.append(
            {
                "scenario": scenario_label, "state": state, "share_k_infinite": float(np.mean(~np.isfinite(values))),
                "k_median_finite": float(np.median(finite)) if len(finite) else np.nan, "k_min": float(finite.min()) if len(finite) else np.nan,
                "k_max": float(finite.max()) if len(finite) else np.nan,
            }
        )  # fmt: skip
print("\nk_BS with wallets as periods, re-estimated in the 30 windows of the origins (k = inf: non-positive VHM, the row is the collective):")
display(pd.DataFrame(k_wallet_rows).set_index(["scenario", "state"]).round(3))

# --- 3. best k by segment on the extended grid --------------------------------------------------------------------------
segment_best_rows = []
for s_idx, segment_name in enumerate(SEGMENT_NAMES):
    best = BEST_BY_SEGMENT[s_idx]
    best_vs_k0, se_best_vs_k0 = paired_difference(s_idx, best, EXT_K0)
    production_vs_best, se_production_vs_best = paired_difference(s_idx, EXT_PRODUCTION, best)
    segment_best_rows.append(
        {
            "segment": segment_name, "n_eval": int(oos_segment_n[s_idx]), "best_k": ext_k_label(best), "log_score_best": ext_point_segment[best, s_idx],
            "best_minus_k0": best_vs_k0, "se_best_vs_k0": se_best_vs_k0,
            "production": EXT_NAMES[EXT_PRODUCTION], "production_minus_best": production_vs_best, "se_production_vs_best": se_production_vs_best,
        }
    )  # fmt: skip
segment_best_table = pd.DataFrame(segment_best_rows).set_index("segment")
print("\nBest common k by segment on the extended grid (best_minus_k0: gain of the segment's best k over the empirical row; production_minus_best: what the production estimator gives up against it):")
display(segment_best_table.round(5))
best_text = ", ".join(f"{name} k={ext_k_label(best)}" for name, best in zip(SEGMENT_NAMES, BEST_BY_SEGMENT))
if len(set(BEST_BY_SEGMENT)) > 1:
    print(f"Heterogeneity: the best common k is {best_text}, against k={ext_k_label(EXT_BEST)} for the pooled score, so no single common k is best for the four segments.")
else:
    print(f"The best common k is the same in the four segments (k={ext_k_label(EXT_BEST)}, as for the pooled score).")
if IS_SAMPLE_RUN:
    print("SAMPLE RUN: the sample is stratified, so these scores are not estimates.")

# %%
EXT_X = np.array([1.0 if k == 0.0 else (1e5 if np.isinf(k) else k) for k in K_GRID_EXT])  # k = 0 at the left edge of the log axis, k = inf at its right edge
EXT_X_LABELS = ["0"] + [f"{k:g}" for k in K_GRID_EXT[1:]]
SERIES_GREEN = "#2a9d6e"  # third categorical colour: k_BS with wallets as periods


def draw_extended_axis(ax, scope: int, title: str) -> None:
    """Mean log score against the common k of the extended grid, with the two Bühlmann-Straub estimators as horizontal lines."""
    scores = ext_point[EXT_GRID] if scope < 0 else ext_point_segment[EXT_GRID, scope]
    best = EXT_BEST if scope < 0 else BEST_BY_SEGMENT[scope]
    bs_days, bs_wallets = (ext_point[0], ext_point[1]) if scope < 0 else (ext_point_segment[0, scope], ext_point_segment[1, scope])
    band = paired_difference(scope, 1, best)[1]
    ax.plot(EXT_X, scores, "o-", color=SERIES_BLUE, label="Common k (grid; right edge = pooled row, k = inf)")
    ax.scatter([EXT_X[best - 2]], [scores[best - 2]], s=150, facecolors="none", edgecolors="black", label="best common k of the panel (circled)")
    ax.axhline(bs_days, color=SERIES_ORANGE, label="Bühlmann-Straub, days as periods")
    ax.axhline(bs_wallets, color=SERIES_GREEN, linestyle="--", label="Bühlmann-Straub, wallets as periods")
    ax.axhspan(bs_wallets - band, bs_wallets + band, color=SERIES_GREEN, alpha=0.15, label="wallets ± 1 paired SE (vs best k)")
    ax.axvline(K_GRID[-1], color="grey", linestyle=":", linewidth=1)  # the grid of 17.2 ends here
    ax.set_xscale("log")
    ax.set_xticks(EXT_X)
    ax.set_xticklabels(EXT_X_LABELS, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("Common k of every row (0 = empirical, dotted line = end of the 17.2 grid)")
    ax.set_ylabel("Mean log score (higher is better)")
    ax.set_title(title, fontsize=11)


fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
draw_extended_axis(axes[0, 0], -1, f"Pooled (n = {int(oos_segment_n.sum()):,})")
for s_idx, ax in enumerate([axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]):
    draw_extended_axis(ax, s_idx, f"{SEGMENT_NAMES[s_idx]}  (n = {int(oos_segment_n[s_idx]):,})")
handles, labels = axes[0, 0].get_legend_handles_labels()
axes[1, 2].axis("off")
axes[1, 2].legend(handles, labels, loc="center", fontsize=10)
fig.suptitle("Diagnostic: out-of-sample log score on the extended grid of k, and the two Bühlmann-Straub estimators", fontsize=14)
plt.tight_layout()
plt.show()

# %%
# --- 17.4 (4): fit at t with wallets as periods ------------------------------------------------------------------------
def credibility_bootstrap_wallets(
    scenario_index: int,
    scenario_label: str,
    n_bootstrap: int = N_BOOTSTRAP_CREDIBILITY,
    seed: int = CREDIBILITY_SEED,
) -> dict[str, np.ndarray]:
    """Wallet bootstrap of the credibility estimator with wallets as periods, k re-estimated in every replicate.

    The wallet weights are those of ``credibility_bootstrap`` (same stream ``[seed, scenario_index, class position]``), so the two
    bootstraps resample the same wallets. In a replicate a wallet drawn ``m`` times is ``m`` periods with the same ``(w_cw, X_cw)``;
    the replicate has as many periods per class as the class has wallets. N comes from the same matrix product as in Section 16 and
    every replicate goes through ``credibility_estimate`` with the wallet series in place of the daily ones. Returns ``pd30``
    (replicates, C, K), ``k`` and ``vhm_nonpositive`` (replicates, rows) and ``z`` (replicates, C, rows).
    """
    n_classes = len(ACTIVE_CLASSES)
    boot_counts = np.zeros((n_bootstrap, n_classes, N_STATES, N_STATES))
    class_weights, class_w, class_worse = [], [], []
    for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
        wallet_counts = CLASS_WALLET_COUNTS[(scenario_label, credibility_class)]
        transitions_wdr, worse_wdr = CLASS_DAILY[(scenario_label, credibility_class)]
        n_wallets = wallet_counts.shape[0]
        class_w.append(transitions_wdr.sum(axis=1))  # (wallets, rows)
        class_worse.append(worse_wdr.sum(axis=1))
        if n_wallets == 0:
            class_weights.append(None)
            continue
        rng = np.random.default_rng([seed, scenario_index, CREDIBILITY_CLASSES.index(credibility_class)])
        weights = rng.multinomial(n_wallets, np.full(n_wallets, 1.0 / n_wallets), size=n_bootstrap)
        boot_counts[:, c_idx] = (weights.astype(np.float64) @ wallet_counts).reshape(n_bootstrap, N_STATES, N_STATES)
        class_weights.append(weights)
    n_slots = max(max((w.shape[0] for w in class_w), default=0), 1)
    series_w, series_worse = np.zeros((n_classes, n_slots, N_TRANSIENT)), np.zeros((n_classes, n_slots, N_TRANSIENT))

    p_cred = np.empty((n_bootstrap, n_classes, N_STATES, N_STATES))
    k_rep = np.empty((n_bootstrap, N_TRANSIENT))
    nonpositive_rep = np.empty((n_bootstrap, N_TRANSIENT), dtype=bool)
    z_rep = np.empty((n_bootstrap, n_classes, N_TRANSIENT))
    for b in range(n_bootstrap):
        series_w[:], series_worse[:] = 0.0, 0.0
        for c_idx, weights in enumerate(class_weights):
            if weights is None:
                continue
            drawn = np.repeat(np.arange(weights.shape[1]), weights[b])  # the resampled wallets, one entry per period
            series_w[c_idx, : len(drawn)] = class_w[c_idx][drawn]
            series_worse[c_idx, : len(drawn)] = class_worse[c_idx][drawn]
        # the resampled series describe the same wallets as the resampled N, replicate by replicate
        assert np.array_equal(series_w.sum(axis=1), boot_counts[b][:, TRANSIENT_IDX, :].sum(axis=2))
        assert np.array_equal(series_worse.sum(axis=1), np.stack([boot_counts[b][:, i, i + 1 :].sum(axis=1) for i in TRANSIENT_IDX], axis=1))
        replicate = credibility_estimate(boot_counts[b], series_w, series_worse)
        p_cred[b], k_rep[b], z_rep[b], nonpositive_rep[b] = replicate["p_cred"], replicate["k"], replicate["z"], replicate["vhm_nonpositive"]
    pd30 = project_horizon(p_cred, HORIZON_DAYS)[..., S7_STATE_IDX]
    return {"pd30": pd30, "k": k_rep, "vhm_nonpositive": nonpositive_rep, "z": z_rep}


def build_credibility_table_from(point_by_scenario: dict, boot_by_scenario: dict, k_source: str) -> pd.DataFrame:
    """Table of ``build_credibility_table`` (Section 16) for any pair of point estimates and bootstraps, indexed like the estimates.

    The same columns and the same formulas; the production function reads ``CRED_POINT`` and ``CRED_BOOT``, so a second estimator
    needs its own copy. The copy is checked below against the production table (it must reproduce it exactly).
    """
    rows = []
    for scenario_label in SCENARIO_LABELS:
        estimate, boot = point_by_scenario[scenario_label], boot_by_scenario[scenario_label]
        counts_c = estimate["counts"]
        pd30_cred = project_horizon(estimate["p_cred"], HORIZON_DAYS)[..., S7_STATE_IDX]
        pd30_emp = empirical_pd30(counts_c)
        low, high = np.percentile(boot["pd30"], CI_PERCENTILES, axis=0)
        for c_idx, credibility_class in enumerate(ACTIVE_CLASSES):
            for r_idx, (state, i) in enumerate(zip(TRANSIENT_STATES, TRANSIENT_IDX)):
                n = int(estimate["exposure"][c_idx, r_idx])
                n_s7 = int(counts_c[c_idx, i, S7_STATE_IDX])
                row = {
                    "scenario": scenario_label, "class": credibility_class, "role": CLASS_ROLE[credibility_class], "state": state,
                    "n": n, "epv": estimate["epv"][r_idx], "vhm": estimate["vhm"][r_idx],
                    "vhm_nonpositive": bool(estimate["vhm_nonpositive"][r_idx]), "k": estimate["k"][r_idx], "k_source": k_source,
                    "z": estimate["z"][c_idx, r_idx],
                }  # fmt: skip
                row.update({f"p_emp_{target}": estimate["p_emp"][c_idx, i, j] for j, target in enumerate(STATE_ORDER)})
                row.update({f"p_col_{target}": estimate["collective"][r_idx, j] for j, target in enumerate(STATE_ORDER)})
                row.update({f"p_cred_{target}": estimate["p_cred"][c_idx, i, j] for j, target in enumerate(STATE_ORDER)})
                row.update(
                    {
                        "pd30_emp": pd30_emp[c_idx, i], "pd30_cred": pd30_cred[c_idx, i],
                        "pd30_cred_lo": low[c_idx, i], "pd30_cred_hi": high[c_idx, i],
                        "s7_events": n_s7, "rule3_upper": RULE_OF_THREE / n if n > 0 and n_s7 == 0 else np.nan,
                    }
                )  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows)


# the copy of the builder reproduces the production table exactly
pd.testing.assert_frame_equal(build_credibility_table_from(CRED_POINT, CRED_BOOT, SELECTED_K_SOURCE), credibility_table, check_dtype=False, rtol=0, atol=0)

CRED_WALLETS_POINT: dict[str, dict[str, np.ndarray]] = {}
CRED_WALLETS_BOOT: dict[str, dict[str, np.ndarray]] = {}
started = time.perf_counter()
for scenario_index, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    counts_c, _, _ = scenario_class_arrays(scenario_label)
    wallet_w_c, wallet_worse_c = wallet_period_arrays(scenario_label)  # (C, wallets, rows): periods are the wallets (Section 17.1)
    assert np.array_equal(wallet_w_c.sum(axis=1), counts_c[:, TRANSIENT_IDX, :].sum(axis=2)), "Wallet series differ from the row sums of N."
    assert np.array_equal(wallet_worse_c.sum(axis=1), np.stack([counts_c[:, i, i + 1 :].sum(axis=1) for i in TRANSIENT_IDX], axis=1))
    estimate = credibility_estimate(counts_c, wallet_w_c, wallet_worse_c)
    estimate["counts"] = counts_c
    has_rows = estimate["exposure"] > 0.0
    # the same checks as Section 16
    assert np.allclose(estimate["p_cred"].sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE) and (estimate["p_cred"] >= 0.0).all()
    assert ((estimate["z"] >= 0.0) & (estimate["z"] <= 1.0)).all() and (estimate["z"][~has_rows] == 0.0).all()
    assert np.allclose(estimate["collective"].sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE)
    for idx in ABSORBING_IDX:
        assert np.array_equal(estimate["p_cred"][:, idx, :], np.broadcast_to(np.eye(N_STATES)[idx], (len(ACTIVE_CLASSES), N_STATES)))
    p_k0 = credibility_estimate(counts_c, wallet_w_c, wallet_worse_c, k_override=np.zeros(N_TRANSIENT))["p_cred"]
    for r_idx, i in enumerate(TRANSIENT_IDX):
        assert np.allclose(p_k0[has_rows[:, r_idx], i, :], estimate["p_emp"][has_rows[:, r_idx], i, :], rtol=0.0, atol=1e-12), "k = 0 does not give the empirical row."
    assert np.allclose(credibility_estimate(counts_c, wallet_w_c, wallet_worse_c, k_override=estimate["k"])["p_cred"], estimate["p_cred"], rtol=0.0, atol=1e-12)
    CRED_WALLETS_POINT[scenario_label] = estimate
    CRED_WALLETS_BOOT[scenario_label] = credibility_bootstrap_wallets(scenario_index, scenario_label)
    boot = CRED_WALLETS_BOOT[scenario_label]
    assert np.isfinite(boot["pd30"]).all() and (boot["pd30"] >= 0.0).all() and (boot["pd30"] <= 1.0 + STOCHASTIC_TOLERANCE).all()
    assert ((boot["z"] >= 0.0) & (boot["z"] <= 1.0)).all(), "Z outside [0, 1] in a replicate."
CREDIBILITY_WALLETS_SECONDS = time.perf_counter() - started
print(f"Wallets as periods: point estimate and bootstrap (B = {N_BOOTSTRAP_CREDIBILITY} replicates, k re-estimated in every one): {CREDIBILITY_WALLETS_SECONDS:.1f} s")

credibility_wallets_table = build_credibility_table_from(CRED_WALLETS_POINT, CRED_WALLETS_BOOT, "bs_wallets")
credibility_wallets_view = credibility_wallets_table.set_index(["scenario", "class", "state"])
assert np.allclose(credibility_wallets_table[[f"p_cred_{s}" for s in STATE_ORDER]].sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE)
assert (credibility_wallets_table["k_source"] == "bs_wallets").all()
assert (np.isinf(credibility_wallets_table["k"]) | ~credibility_wallets_table["vhm_nonpositive"]).all(), "A non-positive VHM must give k = inf."

# k, VHM and bootstrap stability of k by definition of the period, at t
k_wallet_t = []
for scenario_label in SCENARIO_LABELS:
    for r_idx, state in enumerate(TRANSIENT_STATES):
        k_rep = CRED_WALLETS_BOOT[scenario_label]["k"][:, r_idx]
        k_finite = np.where(np.isfinite(k_rep), k_rep, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            k_low, k_mid, k_high = np.nanpercentile(k_finite, [CI_PERCENTILES[0], 50.0, CI_PERCENTILES[1]]) if np.isfinite(k_finite).any() else (np.nan,) * 3
        k_wallet_t.append(
            {
                "scenario": scenario_label, "state": state,
                "k_days": variance_components.loc[(scenario_label, state), "k"], "k_wallets": CRED_WALLETS_POINT[scenario_label]["k"][r_idx],
                "k_production": credibility_view.loc[(scenario_label, "A", state), "k"],
                "vhm_nonpositive_days": bool(variance_components.loc[(scenario_label, state), "vhm_nonpositive"]),
                "vhm_nonpositive_wallets": bool(CRED_WALLETS_POINT[scenario_label]["vhm_nonpositive"][r_idx]),
                "k_wallets_boot_p2.5": k_low, "k_wallets_boot_median": k_mid, "k_wallets_boot_p97.5": k_high,
                "share_vhm_nonpositive_boot": float(CRED_WALLETS_BOOT[scenario_label]["vhm_nonpositive"][:, r_idx].mean()),
            }
        )  # fmt: skip
print("\nBühlmann-Straub k at t by definition of the period (days: Section 15; wallets: this fit) and the production k; k = inf is a non-positive VHM:")
display(pd.DataFrame(k_wallet_t).set_index(["scenario", "state"]).round(3))

# %%
# --- which rows hit each case of the rule when the VHM is not positive (Section 16) --------------------------------------------------
def credibility_case(estimate: dict[str, np.ndarray], r_idx: int, common_k: bool) -> str:
    """Case of one origin row: identity row, pooled row (k = inf, Z = 0 for every class) or Z from k."""
    with_data = int((estimate["exposure"][:, r_idx] > 0).sum())
    if with_data == 0:
        return "identity row (no class has transitions)"
    if common_k:
        return "Z = n / (n + k) > 0 where n > 0"
    return "pooled row: k = inf, Z = 0, collective = count-pooled" if bool(estimate["vhm_nonpositive"][r_idx]) else "Z from the Bühlmann-Straub k"


case_rows = []
for scenario_label in SCENARIO_LABELS:
    for r_idx, state in enumerate(TRANSIENT_STATES):
        point_days, point_wallets = CRED_POINT[scenario_label], CRED_WALLETS_POINT[scenario_label]
        case_rows.append(
            {
                "scenario": scenario_label, "state": state, "classes with transitions": int((point_days["exposure"][:, r_idx] > 0).sum()),
                "VHM <= 0, days": bool(point_days["vhm_nonpositive"][r_idx]), "VHM <= 0, wallets": bool(point_wallets["vhm_nonpositive"][r_idx]),
                "days as periods": credibility_case(point_days, r_idx, False), "wallets as periods": credibility_case(point_wallets, r_idx, False),
                "common k": credibility_case(point_days, r_idx, True),
            }
        )  # fmt: skip
credibility_cases = pd.DataFrame(case_rows).set_index(["scenario", "state"])
print("Case of every row at t (the common-k column applies to any fixed k; `VHM <= 0` is then informative only):")
display(credibility_cases)

# %%
# PD30 of A and B by state: production versus wallets as periods, and the comparison of B with A (H1, profile part)
profile_rows = []
for scenario_label in SCENARIO_LABELS:
    for profile in PROFILE_KEYS:
        for state in TRANSIENT_STATES:
            production, wallets = credibility_view.loc[(scenario_label, profile, state)], credibility_wallets_view.loc[(scenario_label, profile, state)]
            profile_rows.append(
                {
                    "scenario": scenario_label, "class": profile, "state": state, "n": int(production["n"]), "pd30_emp": production["pd30_emp"],
                    "z_production": production["z"], "pd30_production": production["pd30_cred"], "lo_production": production["pd30_cred_lo"], "hi_production": production["pd30_cred_hi"],
                    "k_wallets": wallets["k"], "z_wallets": wallets["z"], "pd30_wallets": wallets["pd30_cred"], "lo_wallets": wallets["pd30_cred_lo"], "hi_wallets": wallets["pd30_cred_hi"],
                }
            )  # fmt: skip
wallets_profile_table = pd.DataFrame(profile_rows).set_index(["scenario", "class", "state"])
print(f"PD30 of the profiles by origin state: empirical, production (k source '{SELECTED_K_SOURCE}') and credibility with wallets as periods (k_source 'bs_wallets'):")
display(wallets_profile_table.round(5))

PROFILE_GAP_ESTIMATORS = (("production", CRED_BOOT, credibility_view), ("wallets", CRED_WALLETS_BOOT, credibility_wallets_view))
profile_gap_rows = []
for scenario_label in SCENARIO_LABELS:
    for r_idx, (state, i) in enumerate(zip(TRANSIENT_STATES, TRANSIENT_IDX)):
        record = {"scenario": scenario_label, "state": state}
        emp_a, emp_b = credibility_view.loc[(scenario_label, "A", state), "pd30_emp"], credibility_view.loc[(scenario_label, "B", state), "pd30_emp"]
        record["emp_B_minus_A"] = emp_b - emp_a  # NaN where B has no transitions from the state
        for tag, boot_by_scenario, view in PROFILE_GAP_ESTIMATORS:
            pd_a, pd_b = view.loc[(scenario_label, "A", state), "pd30_cred"], view.loc[(scenario_label, "B", state), "pd30_cred"]
            replicate_difference = boot_by_scenario[scenario_label]["pd30"][:, B_IDX, i] - boot_by_scenario[scenario_label]["pd30"][:, A_IDX, i]
            low, high = np.percentile(replicate_difference, CI_PERCENTILES)
            record.update(
                {f"{tag}_A": pd_a, f"{tag}_B": pd_b, f"{tag}_B_minus_A": pd_b - pd_a, f"{tag}_lo": low, f"{tag}_hi": high, f"{tag}_share_B_gt_A": float((replicate_difference > 0.0).mean())}
            )
        profile_gap_rows.append(record)
profile_gap_table = pd.DataFrame(profile_gap_rows).set_index(["scenario", "state"])
print("Comparison of B with A (H1, profile part: PD30 of B against A in the same origin state), by scenario and origin state. PD30 of A and B, B minus A, the 95% bootstrap interval of the difference")
print("and the share of replicates with PD30(B) > PD30(A); 'production' is the estimator of 17.3, 'wallets' the one of this subsection:")
display(profile_gap_table.round(5))
for tag, _, _ in PROFILE_GAP_ESTIMATORS:
    for scenario_label in SCENARIO_LABELS:
        block = profile_gap_table.loc[scenario_label]
        above = [state for state in TRANSIENT_STATES if block.loc[state, f"{tag}_lo"] > 0.0]
        below = [state for state in TRANSIENT_STATES if block.loc[state, f"{tag}_hi"] < 0.0]
        print(
            f"  {tag:>10} | {scenario_label}: B above A (interval above 0) in {', '.join(above) or 'no state'}; "
            f"B below A (interval below 0) in {', '.join(below) or 'no state'}; point estimate B > A in {int((block[f'{tag}_B_minus_A'] > 0).sum())} of {len(TRANSIENT_STATES)} states"
        )

# --- 17.4 changes no production object --------------------------------------------------------------------------------
assert SELECTED_K_SOURCE == PRODUCTION_SNAPSHOT[0] and K_SELECTED == PRODUCTION_SNAPSHOT[1], "17.4 changed the decision of 17.3."
pd.testing.assert_frame_equal(credibility_table, PRODUCTION_SNAPSHOT[2], check_dtype=False, rtol=0, atol=0)
pd.testing.assert_frame_equal(build_credibility_table_from(CRED_POINT, CRED_BOOT, SELECTED_K_SOURCE), credibility_table, check_dtype=False, rtol=0, atol=0)
SECTION174_SECONDS = time.perf_counter() - SECTION174_STARTED
print(f"\nSection 17.4 (extended grid, wallets as periods in the out-of-sample comparison and at t, bootstrap): {SECTION174_SECONDS:.1f} s. Production objects unchanged: SELECTED_K_SOURCE = '{SELECTED_K_SOURCE}'.")

# %% [markdown]
# **Reading of 17.4** (full run on the production data, run of 2026-10-31; the numbers change if the data or the seeds change). **The result of the pre-registered rule of 17.3 is $k = 3000$ for every row** (`k_source = "oos"`); nothing below revisits it. The estimator with wallets as periods is reported next to it, and neither is selected.
#
# - **Pooling versus class differences.** On the extended grid the pooled log score peaks at $k = 3000$ and then falls: $-0.27505$ at 3,000, $-0.27516$ at 10,000, $-0.27531$ at 30,000 and $-0.27555$ for the pooled row, which is worse than not pooling at all ($k = 0$: $-0.27527$; the pooled row gives up 0.00028, 2 SE). The optimum of 17.3 is therefore not an artefact of the boundary of the pre-registered grid: the data support borrowing strength across classes, but not full pooling. The curve is flat (0.0002 of log score between $k = 0$ and $k = 3000$).
# - **Heterogeneity across segments.** The best common $k$ is 30,000 in baseline A, 3,000 in baseline B, 10,000 in stress A and 30 in stress B: three segments want almost full pooling, and stress B, the only one hurt by a large $k$ ($k = 3000$ gives up 0.0026, 3.1 SE, against its own best), wants little. The pooled optimum is that of A, which holds 91% of the evaluation transitions, so a single common $k$ is a compromise that is paid for by stress B.
# - **Wallets as periods.** $k_{BS,w}$ scores $-0.27509$ pooled: $+0.00018$ over $k = 0$ (SE 0.00003) and 0.00004 below the best grid $k$ (SE 0.00004), against $-0.27546$ for the days-as-periods $k_{BS}$, which is below $k = 0$. In every segment it is above the empirical row: $+0.0002$ in baseline A (7 SE), $+0.0006$ in baseline B (1.1 SE), $+0.0001$ in stress A (6 SE) and $+0.0005$ in stress B (1.5 SE), where days as periods lose 0.0094 and $k = 3000$ loses 0.0022. For reference only, the criterion of 17.3 applied to it is just met ($+0.000004$ above the threshold); for the days-as-periods estimator it fails by 0.00035. At $t$ the VHM is positive in 9 of the 10 rows (only baseline S6 is not; with days, 5 of 10 are not) and $k$ is row-specific, from 11 to 7,449: large in baseline S2-S4 (1,370 to 7,449, where the classes differ little relative to the noise) and small in stress S4-S6 (11 to 257).
# - **Consequence for H1, the part on the profiles (PD30 of B, the profile with the more volatile collateral, above that of A in the same origin state).** In the baseline B is below A in every state with every estimator (B has no S7 event; its credibility PD comes from the collective), so that part of H1 is not supported there whichever $k$ is used. In stress the empirical PD30 of B is above that of A in the five states. With the production $k = 3000$ it is above only in S2 ($+0.0017$, interval $[-0.0002, 0.0035]$) and below in S3-S6, with intervals that exclude 0 in S4-S6 ($-0.016$, $-0.036$, $-0.024$). With wallets as periods B stays above A in the five states ($+0.012$, $+0.020$, $+0.026$, $+0.028$, $+0.231$; the interval excludes 0 in S2 and S6, and 80% to 100% of the replicates have PD30(B) > PD30(A)). The difference is the credibility factor of stress B ($Z_B$ = 0.61, 0.52, 0.41, 0.17, 0.01 in S2-S6 with $k = 3000$; 0.80, 0.80, 0.89, 0.79, 0.75 with wallets), and it agrees with the out-of-sample evidence that stress B is the segment where a large common $k$ hurts. The conclusion on that part of H1 in stress therefore depends on the estimator and cannot be presented as robust to it: the production result and this sensitivity should be reported together.
# - **Limits.** One window per scenario; the variance of the wallet periods ignores the serial dependence of the transitions of a wallet; the per-segment best $k$ are chosen on the evaluation data themselves; and the score is that of one-day transitions, not of the 30-day PD. The estimator with wallets as periods is exported apart (`markov_credibility_wallets_not_for_prod.csv`, `k_source = "bs_wallets"`).

# %% [markdown]
# ### 17.5 Credibility transition matrices of the two estimators
#
# Two credibility estimators are reported side by side: (i) $k = 3000$ in every row (the result of the rule of 17.3 on the full data) and (ii) Bühlmann-Straub with wallets as periods (row-specific $k$, 17.4). Neither is selected in this notebook: the choice is left to temporal evaluations at valuation dates before $t$, and the out-of-time window $(t, t+30]$ is kept as the final test. This subsection shows, for the four segments (baseline/stress $\times$ A/B) and for each estimator:
#
# - (a) the daily credibility matrix $\hat P^{cred}$;
# - (b) its difference with the empirical matrix of Section 10.1, $\hat P^{cred} - \hat P^{emp}$, in percentage points;
# - (c) the 30-day matrix $(\hat P^{cred})^{30}$, whose S7 column is the PD30 of Sections 16 and 17.4;
# - (d) a table of $k$, exposure $n$ and $Z$ of A and B by origin state.
#
# Nothing here changes the production objects or the exports. The $k = 3000$ matrices are computed with `k_override` whatever the rule of 17.3 selected, so a sample run also shows $k = 3000$ (on the full run they equal the production matrices, checked). S1 and S7 are absorbing. A row where the class has no transitions (e.g. baseline B S6 on the full data) has no empirical row: its credibility row is the collective row of the scenario, and it is masked in the difference plots.

# %%
# --- 17.5 Build the candidate matrices and check them --------------------------------------------------------------------
K_CANDIDATE = 3000.0  # result of the rule of 17.3 on the full run; one of the two estimators that are reported side by side
assert K_CANDIDATE in K_GRID
CANDIDATE_ESTIMATORS = {"k3000": f"k = {K_CANDIDATE:g} (every row)", "wallets": "Bühlmann-Straub, wallets as periods"}

CANDIDATE_POINT: dict[tuple[str, str], dict[str, np.ndarray]] = {}
for _, scenario_label in SCENARIO_KEYS:
    CANDIDATE_POINT[("k3000", scenario_label)] = credibility_estimate(*scenario_class_arrays(scenario_label), k_override=np.full(N_TRANSIENT, K_CANDIDATE))
    CANDIDATE_POINT[("wallets", scenario_label)] = CRED_WALLETS_POINT[scenario_label]

CLASS_INDEX = {"A": A_IDX, "B": B_IDX}


def as_state_frame(matrix: np.ndarray) -> pd.DataFrame:
    """Wrap a (K, K) array in a DataFrame indexed by the current state and columned by the next state."""
    frame = pd.DataFrame(np.asarray(matrix, dtype=float), index=STATE_ORDER, columns=STATE_ORDER)
    frame.index.name = "current_state"
    frame.columns.name = "next_state"
    return frame


cred_daily_P: dict[tuple[str, str, str], pd.DataFrame] = {}
cred_P30: dict[tuple[str, str, str], pd.DataFrame] = {}
cred_emp_P: dict[tuple[str, str, str], pd.DataFrame] = {}
for estimator in CANDIDATE_ESTIMATORS:
    for _, scenario_label in SCENARIO_KEYS:
        estimate = CANDIDATE_POINT[(estimator, scenario_label)]
        for profile in PROFILE_KEYS:
            c_idx = CLASS_INDEX[profile]
            key = (estimator, scenario_label, profile)
            daily = np.asarray(estimate["p_cred"][c_idx], dtype=float)
            cred_daily_P[key] = as_state_frame(daily)
            cred_P30[key] = as_state_frame(project_horizon(daily, HORIZON_DAYS))
            cred_emp_P[key] = as_state_frame(estimate["p_emp"][c_idx])

            # Checks: stochastic rows, absorbing states, non-negativity, empirical rows equal to Section 10.1
            for name, frame in (("daily", cred_daily_P[key]), ("30-day", cred_P30[key])):
                assert np.allclose(frame.sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE), f"{key}: a {name} row does not sum to 1."
                assert (frame.to_numpy() >= -STOCHASTIC_TOLERANCE).all(), f"{key}: negative {name} probability."
            for idx in ABSORBING_IDX:
                assert np.array_equal(cred_daily_P[key].to_numpy()[idx], np.eye(N_STATES)[idx]), f"{key}: absorbing row {STATE_ORDER[idx]} is not the identity."
            observed = cred_emp_P[key].notna().all(axis=1).to_numpy()
            assert np.allclose(cred_emp_P[key].to_numpy()[observed], empirical_P[(scenario_label, profile)].to_numpy()[observed], rtol=0.0, atol=1e-12), f"{key}: p_emp differs from Section 10.1."

            if estimator == "wallets":
                wallet_rows = credibility_wallets_view.loc[[(scenario_label, profile, state) for state in TRANSIENT_STATES]]
                assert np.allclose(cred_daily_P[key].loc[TRANSIENT_STATES].to_numpy(), wallet_rows[[f"p_cred_{s}" for s in STATE_ORDER]].to_numpy(), rtol=0.0, atol=1e-12), f"{key}: daily rows differ from credibility_wallets_view."
                assert np.allclose(cred_P30[key].loc[TRANSIENT_STATES, "S7"].to_numpy(), wallet_rows["pd30_cred"].to_numpy(), rtol=0.0, atol=1e-12), f"{key}: PD30 differs from credibility_wallets_view."

# The k = 3000 matrices equal the production ones when the rule of 17.3 kept k = 3000
if SELECTED_K_SOURCE == "oos" and K_SELECTED == K_CANDIDATE:
    for _, scenario_label in SCENARIO_KEYS:
        assert np.allclose(CANDIDATE_POINT[("k3000", scenario_label)]["p_cred"], CRED_POINT[scenario_label]["p_cred"], rtol=0.0, atol=1e-12), "k = 3000 differs from the production p_cred."
        for profile in PROFILE_KEYS:
            production_pd30 = credibility_view.loc[[(scenario_label, profile, state) for state in TRANSIENT_STATES], "pd30_cred"].to_numpy()
            assert np.allclose(cred_P30[("k3000", scenario_label, profile)].loc[TRANSIENT_STATES, "S7"].to_numpy(), production_pd30, rtol=0.0, atol=1e-12), "k = 3000 PD30 differs from the production PD30."
    print("Check against the production credibility matrices (k = 3000): done.")
else:
    print(f"Check against the production credibility matrices: skipped (the rule of 17.3 selected k_source = '{SELECTED_K_SOURCE}', K_SELECTED = {K_SELECTED}).")

# k, exposure and Z of A and B by origin state
kz_columns: dict[tuple[str, str], list[float]] = {}
kz_index = pd.MultiIndex.from_product([SCENARIO_LABELS, TRANSIENT_STATES], names=["scenario", "state"])
for estimator, estimator_label in CANDIDATE_ESTIMATORS.items():
    series: dict[str, list[float]] = {"k": [], "n_A": [], "Z_A": [], "n_B": [], "Z_B": []}
    for scenario_label in SCENARIO_LABELS:
        estimate = CANDIDATE_POINT[(estimator, scenario_label)]
        series["k"].extend(np.asarray(estimate["k"], dtype=float).tolist())
        for profile in PROFILE_KEYS:
            c_idx = CLASS_INDEX[profile]
            series[f"n_{profile}"].extend(np.rint(np.asarray(estimate["exposure"][c_idx], dtype=float)).astype(int).tolist())
            series[f"Z_{profile}"].extend(np.asarray(estimate["z"][c_idx], dtype=float).tolist())
    for quantity, values in series.items():
        kz_columns[(estimator_label, quantity)] = values
candidate_kz_table = pd.DataFrame(kz_columns, index=kz_index)
candidate_kz_table.columns = pd.MultiIndex.from_tuples(candidate_kz_table.columns, names=["estimator", "quantity"])
print("k, exposure n (transitions from the state) and credibility factor Z of A and B, by scenario and origin state:")
display(candidate_kz_table.round(4))

# %%
# --- 17.5 Daily credibility matrices ---------------------------------------------------------------------------------------
def probability_labels(values: np.ndarray) -> np.ndarray:
    """Annotation labels of a probability matrix: exact 0 as '0', four decimals from 1e-3, scientific notation below."""
    labels = np.empty(values.shape, dtype=object)
    for pos, value in np.ndenumerate(values):
        labels[pos] = "0" if value == 0.0 else (f"{value:.4f}" if value >= 1e-3 else f"{value:.1e}")
    return labels


def difference_labels(values_pp: np.ndarray) -> np.ndarray:
    """Annotation labels of a difference matrix in percentage points: empty for NaN, '0' for exact 0, signed otherwise."""
    labels = np.empty(values_pp.shape, dtype=object)
    for pos, value in np.ndenumerate(values_pp):
        if np.isnan(value):
            labels[pos] = ""
        elif value == 0.0:
            labels[pos] = "0"
        else:
            labels[pos] = f"{value:+.2f}" if abs(value) >= 0.01 else f"{value:+.1e}"
    return labels


def plot_segment_matrices(matrices: dict[tuple[str, str], pd.DataFrame], suptitle: str, *, mode: str = "prob", diff_limit: float | None = None) -> None:
    """2 x 2 heatmaps (rows = scenarios, columns = profiles). ``mode='prob'`` for probabilities, ``mode='diff'`` for differences in pp (symlog scale)."""
    assert mode in ("prob", "diff")
    fig, axes = plt.subplots(len(SCENARIO_KEYS), len(PROFILE_KEYS), figsize=(14, 12))
    for row_idx, (_, scenario_label) in enumerate(SCENARIO_KEYS):
        for col_idx, profile in enumerate(PROFILE_KEYS):
            ax = axes[row_idx, col_idx]
            frame = matrices[(scenario_label, profile)]
            if mode == "prob":
                sns.heatmap(frame, ax=ax, annot=probability_labels(frame.to_numpy()), fmt="", cmap="Blues", vmin=0.0, vmax=1.0, linewidths=0.4, cbar_kws={"label": "Transition probability"})
            else:
                assert diff_limit is not None
                sns.heatmap(
                    frame, ax=ax, mask=frame.isna(), annot=difference_labels(frame.to_numpy()), fmt="", cmap="RdBu_r",
                    norm=SymLogNorm(linthresh=0.1, vmin=-diff_limit, vmax=diff_limit), linewidths=0.4, cbar_kws={"label": "Credibility minus empirical (pp)"},
                )
            ax.grid(False)  # the style's grid would show through the masked cells
            ax.set_title(f"{scenario_label}  |  {PROFILE_TITLES[profile]}")
            ax.set_xlabel("Next state")
            ax.set_ylabel("Current state")
    fig.suptitle(suptitle, fontsize=14)
    plt.tight_layout()
    plt.show()


for estimator, estimator_label in CANDIDATE_ESTIMATORS.items():
    plot_segment_matrices({(s, p): cred_daily_P[(estimator, s, p)] for s in SCENARIO_LABELS for p in PROFILE_KEYS}, f"Credibility daily P: {estimator_label}")

# %%
# --- 17.5 Credibility minus empirical daily matrix (percentage points) ---------------------------------------------------
cred_diff_pp: dict[tuple[str, str, str], pd.DataFrame] = {}
masked_rows: dict[tuple[str, str, str], list[str]] = {}
for key, cred_frame in cred_daily_P.items():
    diff = (cred_frame - cred_emp_P[key]) * 100.0
    for state in ABSORBING_STATES:  # absorbing rows have no estimate to compare: the difference is 0
        diff.loc[state] = 0.0
    cred_diff_pp[key] = diff
    masked_rows[key] = [state for state in TRANSIENT_STATES if diff.loc[state].isna().all()]

finite_diffs = np.concatenate([frame.to_numpy()[np.isfinite(frame.to_numpy())] for frame in cred_diff_pp.values()])
diff_limit = float(np.abs(finite_diffs).max()) if finite_diffs.size else 1.0
if diff_limit == 0.0:
    diff_limit = 1.0
print(f"Common symmetric limit of the difference scale: +/- {diff_limit:.2f} pp (symlog scale, linear below 0.1 pp).")

for estimator, estimator_label in CANDIDATE_ESTIMATORS.items():
    plot_segment_matrices(
        {(s, p): cred_diff_pp[(estimator, s, p)] for s in SCENARIO_LABELS for p in PROFILE_KEYS},
        f"Credibility minus empirical daily P (percentage points): {estimator_label}", mode="diff", diff_limit=diff_limit,
    )

any_masked = False
for (estimator, scenario_label, profile), states in masked_rows.items():
    if states:
        any_masked = True
        print(f"{CANDIDATE_ESTIMATORS[estimator]} | {scenario_label} | {profile} rows [{', '.join(states)}]: no transitions of the class; the credibility row is the collective row.")
if not any_masked:
    print("No masked rows.")

# %%
# --- 17.5 30-day credibility matrices and closing checks -----------------------------------------------------------------
for estimator, estimator_label in CANDIDATE_ESTIMATORS.items():
    plot_segment_matrices(
        {(s, p): cred_P30[(estimator, s, p)] for s in SCENARIO_LABELS for p in PROFILE_KEYS},
        f"Credibility {HORIZON_DAYS}-day matrix P^{HORIZON_DAYS}: {estimator_label} (S7 column = PD{HORIZON_DAYS})",
    )

# --- 17.5 changes no production object ---------------------------------------------------------------------------------
assert SELECTED_K_SOURCE == PRODUCTION_SNAPSHOT[0] and K_SELECTED == PRODUCTION_SNAPSHOT[1], "17.5 changed the result of 17.3."
pd.testing.assert_frame_equal(credibility_table, PRODUCTION_SNAPSHOT[2], check_dtype=False, rtol=0, atol=0)
print(f"Section 17.5: daily, difference and {HORIZON_DAYS}-day credibility matrices of the two candidate estimators. Production objects unchanged: SELECTED_K_SOURCE = '{SELECTED_K_SOURCE}'.")

# %% [markdown]
# **Reading of 17.5** (full run: the numbers are those of the exports of 2026-10-31, from which the matrices of this subsection are rebuilt exactly; a sample run shows other numbers). The choice between the two estimators is left to the pre-registered out-of-time backtest; nothing here changes production.
#
# - **Credibility factors.** The estimators differ mainly in stress. With wallets as periods $Z$ of stress B is 0.75 to 0.89 across S2-S6, against 0.61 falling to 0.01 with $k = 3000$; for stress A it is 0.98 to 0.99, against 0.95 falling to 0.27. In baseline the $Z$ of the two estimators move in both directions (B: 0.67 against 0.45 in S2, 0.35 against 0.54 in S3, 0.03 against 0.17 in S5); in baseline S6 the VHM with wallets is not positive ($Z = 0$ for every class, the pooled row) and with $k = 3000$ $Z_A$ is 0.05.
# - **Daily matrices.** In baseline the two credibility matrices are almost indistinguishable: the largest cell gap is 0.08 pp in A and 1.2 pp in B, both in the S5 row. The visible differences are in the S6 rows of stress: in stress B the daily $p(S6 \to S7)$ is 0.394 empirical, 0.134 with $k = 3000$ and 0.345 with wallets, and the total-variation distance of the S6 row to the empirical row is 0.282 and 0.054 (stress A: 0.0195 and 0.0005). In stress the wallets row is closer to the empirical row in all ten rows. Baseline B S6 has no empirical row (masked in the difference plots) and takes the collective row under both estimators.
# - **30-day matrices.** The PD30 of stress B in S6 is 0.762 empirical, 0.428 with $k = 3000$ and 0.716 with wallets (interval [0.550, 0.911]). Stress A with wallets reproduces the empirical PD30 almost exactly (S6: 0.4846 against 0.4846; $k = 3000$: 0.4524). In stress, PD30(B) − PD30(A) is positive in the five states with wallets and negative from S3 on with $k = 3000$ (intervals in 17.4).

# %% [markdown]
# ### 17.6 Event-specific scores for S7 and S1 at one day
#
# The multi-class log score of 17.2 is dominated by the transitions between transient states (staying in the state or moving one band): it says little about the two events that matter for the thesis, the arrival at `S7` (liquidation or eligibility for liquidation) and at `S1` (observed repayment). A better prediction of the frequent moves can coexist with a poor estimate of those two events. This section scores them apart. It is descriptive: **it does not select between the estimators**, which stay side by side (decisions of 2026-11-12 and 2026-11-14), and no existing number or export changes (own seed for the bootstrap).
#
# **Design.** Exactly the evaluation of 17.2: origins $s \in \{t-30, \dots, t-1\}$ (`SELECTION_ORIGINS`), estimation window $[s-30, s]$ with the labels up to $s$, the same evaluation transitions (A and B, transient origin state on day $s$, next state on $s+1$) and the same Jeffreys pseudo-count of 0.5 on every cell of the transient rows. The rows are built with the same functions as 17.2 and 17.4 (`class_window_transitions`, `estimation_arrays`, `wallet_window_arrays`, `row_variance_components`, `jeffreys_credibility_rows`), and the cell checks that the probability of the realised state reproduces the scores of 17.2 and 17.4 exactly. Three estimators: **empirical** ($k = 0$ with the Jeffreys pseudo-count), **credibility with $k = 3{,}000$** and **Bühlmann-Straub with wallets as periods** ($k$ per row, re-estimated in each window).
#
# **Measures.** For each event $E \in \{S7, S1\}$ and each evaluated transition, with $p$ the predicted probability of $E$ from the origin state and $y$ the indicator of $E$: the **binary log score** $y \ln p + (1 - y)\ln(1 - p)$ (higher is better), the **Brier score** $(p - y)^2$ (lower is better), and the **expected events** $\sum p$ against the observed $\sum y$. By segment (scenario $\times$ profile) and aggregated over the four segments.
#
# **Paired differences and standard errors.** For each pair of estimators the difference of the mean score per transition. The standard error comes from a wallet bootstrap (`N_BOOTSTRAP_SELECTION` = 500 replicates, own seed `EVENT_SCORE_SEED`): the scores are summed per wallet and segment (one wallet is evaluated at several origins and those transitions are dependent), the wallets of 17.2 are resampled with multinomial weights, and one weight vector per replicate is shared by every estimator, so the differences are paired. A difference above two standard errors is flagged; with three pairs, two events and five scopes the flag is a description, not a test.
#
# **Limits.** The evaluation transitions are those of $(t-30, t]$, the production calibration window, which is also the stretch used to choose $W = 30$ and $k = 3{,}000$: they are not independent evidence for those choices. The bootstrap resamples wallets inside one market period and does not capture the common component of the period. The events are rare (the baseline has few `S7` transitions and profile B almost none), so the scores of those segments rest on few events.
#
# **Output.** `event_scores_df`, exported in Section 18 as `markov_event_scores_not_for_prod.csv` in long format: one row per scope (`scenario`, `profile`; `all` is the aggregate), `event` and `estimator` with `row_type = score` (`n_transitions`, `n_events`, `expected`, `mean_log_score`, `mean_brier` and the bootstrap standard errors of the two means) and one row per pair with `row_type = paired_difference` (`estimator` = "A minus B"; `expected`, `mean_log_score` and `mean_brier` hold the differences, `se_log_score` and `se_brier` the paired standard errors).

# %%
EVENT_SCORE_SEED = 20261114  # own stream of the paired bootstrap of 17.6; the seeds of 17.2 and 16 are not consumed
EVENT_NAMES = ["S7", "S1"]
EVENT_STATE_IDX = {event: STATE_INDEX[event] for event in EVENT_NAMES}
EVENT_ESTIMATORS = ["empirical", "k=3000", "BS_wallets"]
EVENT_PAIRS = [("k=3000", "empirical"), ("BS_wallets", "empirical"), ("BS_wallets", "k=3000")]
assert K_CANDIDATE in K_GRID and K_GRID[0] == 0.0
K_COMMON_EST = 1 + K_GRID.index(K_CANDIDATE)  # column of k = 3000 in the scores of 17.2 (column 0 is k_BS with days)
EVENT_SCORE_COLUMNS = [
    "scenario", "profile", "event", "row_type", "estimator", "n_transitions", "n_events", "expected",
    "mean_log_score", "mean_brier", "se_log_score", "se_brier",
]  # fmt: skip


def binary_event_scores(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binary log score y ln p + (1 - y) ln(1 - p) and Brier score (p - y)^2 of each transition (p strictly inside (0, 1), y in {0, 1})."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError("p and y must have the same shape.")
    if ((p <= 0.0) | (p >= 1.0)).any() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("p must be strictly inside (0, 1) and y must be 0 or 1.")
    return y * np.log(p) + (1.0 - y) * np.log1p(-p), (p - y) ** 2


def event_predictions(origin_day: int) -> dict[str, np.ndarray]:
    """Predictive rows of the three estimators on the evaluation transitions of one origin: the same as 17.2 and 17.4, with their k.

    Returns ``p`` (estimators, evaluation transitions, K) with the Jeffreys credibility rows of the empirical estimator (k = 0), k = 3000 and
    Bühlmann-Straub with wallets as periods, and ``wid``, ``segment``, ``target`` of the evaluation transitions.
    """
    coded = encode_class_transitions(class_window_transitions(origin_day - OOS_WINDOW, origin_day + 1, origin_day))
    counts_s, daily_w_s, daily_worse_s = estimation_arrays(coded, origin_day)
    wallet_w_s, wallet_worse_s = wallet_window_arrays(coded, origin_day)
    k_wallets = np.array([[row_variance_components(wallet_w_s[sc, :, :, r], wallet_worse_s[sc, :, :, r])["k"] for r in range(N_TRANSIENT)] for sc in range(N_SCENARIOS)])
    k_by_estimator = [np.zeros((N_SCENARIOS, N_TRANSIENT)), np.full((N_SCENARIOS, N_TRANSIENT), K_CANDIDATE), k_wallets]
    p_all = np.stack([[jeffreys_credibility_rows(counts_s[sc], k_e[sc]) for sc in range(N_SCENARIOS)] for k_e in k_by_estimator])  # (E, S, C, rows, K)
    evaluation = (coded["day"] == origin_day) & (coded["cls"] < len(PROFILE_KEYS))
    scenario, cls, origin, target = (coded[name][evaluation] for name in ("scenario", "cls", "origin", "target"))
    row = ROW_OF_STATE[origin]
    assert (row >= 0).all(), "An evaluation transition starts in an absorbing state."
    return {"p": p_all[:, scenario, cls, row, :], "wid": coded["wid"][evaluation], "segment": scenario * len(PROFILE_KEYS) + cls, "target": target}


event_parts = [event_predictions(origin_day) for origin_day in SELECTION_ORIGINS]
event_p = np.concatenate([part["p"] for part in event_parts], axis=1)  # (estimators, evaluation transitions, K)
event_target = np.concatenate([part["target"] for part in event_parts])
assert np.array_equal(np.concatenate([part["wid"] for part in event_parts]), oos_wid) and np.array_equal(np.concatenate([part["segment"] for part in event_parts]), oos_segment), "Evaluation transitions differ from 17.2."
realised_p = np.take_along_axis(event_p, event_target[None, :, None], axis=2)[..., 0]
assert np.allclose(np.log(realised_p[0]), oos_log[K0_EST], rtol=0.0, atol=1e-12), "The empirical rows do not reproduce the k = 0 score of 17.2."
assert np.allclose(np.log(realised_p[1]), oos_log[K_COMMON_EST], rtol=0.0, atol=1e-12), "The k = 3000 rows do not reproduce the score of 17.2."
assert np.allclose(np.log(realised_p[2]), ext_log[1], rtol=0.0, atol=1e-12), "The wallets-as-periods rows do not reproduce the score of 17.4."
assert np.allclose(event_p.sum(axis=2), 1.0, rtol=0.0, atol=1e-9), "A predictive row does not sum to 1."

# Scores per transition: (estimators, events, transitions)
event_y = np.stack([(event_target == EVENT_STATE_IDX[event]).astype(np.float64) for event in EVENT_NAMES])
event_log = np.empty((len(EVENT_ESTIMATORS), len(EVENT_NAMES), len(event_target)))
event_brier = np.empty_like(event_log)
event_expected = np.empty_like(event_log)
for j, event in enumerate(EVENT_NAMES):
    for e in range(len(EVENT_ESTIMATORS)):
        event_log[e, j], event_brier[e, j] = binary_event_scores(event_p[e, :, EVENT_STATE_IDX[event]], event_y[j])
        event_expected[e, j] = event_p[e, :, EVENT_STATE_IDX[event]]

# Per wallet and segment, and the paired wallet bootstrap of the wallets of 17.2 (one weight vector per replicate, shared by every estimator).
by_wallet = {
    name: np.stack([[oos_wallet_sums(values[e, j]) for j in range(len(EVENT_NAMES))] for e in range(len(EVENT_ESTIMATORS))])
    for name, values in (("log", event_log), ("brier", event_brier), ("expected", event_expected))
}  # each (estimators, events, wallets, segments)
observed_by_wallet = np.stack([oos_wallet_sums(event_y[j]) for j in range(len(EVENT_NAMES))])  # (events, wallets, segments)
event_rng = np.random.default_rng(EVENT_SCORE_SEED)
event_weights = event_rng.multinomial(oos_n_wallets, np.full(oos_n_wallets, 1.0 / oos_n_wallets), size=N_BOOTSTRAP_SELECTION).astype(np.float64)


def with_aggregate(values: np.ndarray) -> np.ndarray:
    """Append the sum over the four segments as the last element of the last axis."""
    return np.concatenate([values, values.sum(axis=-1, keepdims=True)], axis=-1)


event_point = {name: with_aggregate(array.sum(axis=2)) for name, array in by_wallet.items()}  # (estimators, events, segments + all)
event_boot = {name: with_aggregate(np.einsum("bw,evws->evbs", event_weights, array)) for name, array in by_wallet.items()}  # (estimators, events, B, segments + all)
event_observed = with_aggregate(observed_by_wallet.sum(axis=1))  # (events, segments + all)
n_by_scope = with_aggregate(oos_segment_n.astype(np.float64))
n_boot_by_scope = with_aggregate(event_weights @ oos_count_by_wallet)  # (B, segments + all)
assert np.allclose(event_point["log"][0, 0, -1] / n_by_scope[-1], np.mean(event_log[0, 0])), "The aggregate does not match the mean over transitions."
SCOPE_LABELS = [(SCENARIO_LABEL[scenario_key], profile) for scenario_key, profile in SEGMENTS] + [("all", "all")]

event_rows = []
with np.errstate(invalid="ignore", divide="ignore"):
    mean_point = {name: event_point[name] / n_by_scope for name in ("log", "brier")}
    mean_boot = {name: event_boot[name] / n_boot_by_scope[None, None] for name in ("log", "brier")}
    for scope, (scenario_label, profile) in enumerate(SCOPE_LABELS):
        for j, event in enumerate(EVENT_NAMES):
            common = {"scenario": scenario_label, "profile": profile, "event": event, "n_transitions": int(n_by_scope[scope]), "n_events": int(event_observed[j, scope])}
            for e, name in enumerate(EVENT_ESTIMATORS):
                event_rows.append(
                    {
                        **common, "row_type": "score", "estimator": name, "expected": float(event_point["expected"][e, j, scope]),
                        "mean_log_score": float(mean_point["log"][e, j, scope]), "mean_brier": float(mean_point["brier"][e, j, scope]),
                        "se_log_score": float(np.nanstd(mean_boot["log"][e, j, :, scope], ddof=1)), "se_brier": float(np.nanstd(mean_boot["brier"][e, j, :, scope], ddof=1)),
                    }
                )  # fmt: skip
            for first, second in EVENT_PAIRS:
                a, b = EVENT_ESTIMATORS.index(first), EVENT_ESTIMATORS.index(second)
                event_rows.append(
                    {
                        **common, "row_type": "paired_difference", "estimator": f"{first} minus {second}",
                        "expected": float(event_point["expected"][a, j, scope] - event_point["expected"][b, j, scope]),
                        "mean_log_score": float(mean_point["log"][a, j, scope] - mean_point["log"][b, j, scope]),
                        "mean_brier": float(mean_point["brier"][a, j, scope] - mean_point["brier"][b, j, scope]),
                        "se_log_score": float(np.nanstd(mean_boot["log"][a, j, :, scope] - mean_boot["log"][b, j, :, scope], ddof=1)),
                        "se_brier": float(np.nanstd(mean_boot["brier"][a, j, :, scope] - mean_boot["brier"][b, j, :, scope], ddof=1)),
                    }
                )  # fmt: skip
event_scores_df = pd.DataFrame(event_rows)[EVENT_SCORE_COLUMNS]
assert not event_scores_df.duplicated(["scenario", "profile", "event", "row_type", "estimator"]).any()

score_view = event_scores_df.loc[event_scores_df["row_type"] == "score"].set_index(["event", "scenario", "profile", "estimator"]).drop(columns="row_type")
paired_view = event_scores_df.loc[event_scores_df["row_type"] == "paired_difference"].set_index(["event", "scenario", "profile", "estimator"]).drop(columns="row_type")
paired_view = paired_view.assign(
    z_log_score=paired_view["mean_log_score"] / paired_view["se_log_score"].where(paired_view["se_log_score"] > 0),
    z_brier=paired_view["mean_brier"] / paired_view["se_brier"].where(paired_view["se_brier"] > 0),
)
paired_view["flag_log_2se"] = paired_view["z_log_score"].abs() > 2.0
paired_view["flag_brier_2se"] = paired_view["z_brier"].abs() > 2.0
print(f"Event-specific scores at one day: {len(event_target):,} evaluation transitions (A and B, origins t-30 ... t-1), B = {N_BOOTSTRAP_SELECTION} paired wallet-bootstrap replicates.")
print("Expected (sum of p) against observed (sum of y), mean binary log score (higher is better) and mean Brier score (lower is better), by scope, event and estimator:")
display(score_view.drop(columns=["n_transitions"]).round(6))
print("Paired differences (first minus second estimator; mean per transition; SE from the paired wallet bootstrap; z = difference / SE, flagged above 2 in absolute value):")
display(paired_view.drop(columns=["n_transitions", "expected"]).round(6))
if IS_SAMPLE_RUN:
    print("SAMPLE RUN: the sample is stratified (liquidated and repaid wallets are over-represented), so these scores are not estimates.")

# %% [markdown]
# **Reading of 17.6** (full run on the production data, run of 2026-11-14; the numbers change if the data or the seeds change). 207,320 evaluation transitions (A and B, origins $t-30, \dots, t-1$), with 157 transitions into `S7` and 893 into `S1`. Order of the estimators below: empirical, $k = 3000$, wallets as periods.
#
# - **Expected against observed, aggregated.** `S7`: 157 observed against 142.1, 132.3 and 142.9 expected (the three are 10%, 16% and 9% below); `S1`: 893 observed against 786.6, 797.4 and 796.2 (12%, 11% and 11% below). By segment, `S7` in baseline A: 18 against 10.9, 13.0 and 12.2; stress A: 128 against 107.2, 109.1 and 110.7; baseline B: none observed against 2.8, 2.1 and 2.4; stress B: 11 against 21.1, 8.2 and 17.7 (the only segment where the three estimators are on both sides of the observed count). `S1`: baseline A 384 against 325.0, 330.4 and 328.2; stress A 461 against 399.1, 397.7 and 400.1; baseline B 31 against 31.7, 34.2 and 34.7; stress B 17 against 30.8, 35.2 and 33.3. The two large segments are under-predicted for both events by every estimator.
# - **Scores.** The aggregated mean log score is $-0.00241$, $-0.00243$ and $-0.00240$ for `S7` and $-0.02774$, $-0.02772$ and $-0.02773$ for `S1`; the aggregated Brier score is 0.00060, 0.00061 and 0.00060 for `S7` and 0.00429 for the three in `S1`. The scores of an event are small because it is rare, and the estimators are closer to one another than the standard errors of the means themselves (0.0002 for `S7`, 0.0008 for `S1`); only the paired differences can show anything.
# - **Paired differences.** They are tiny: at most 0.0003 of log score in any scope (stress B `S7`: wallets over empirical, $+0.0002$, 2.5 SE; baseline B `S1`: $+0.0003$ for both credibility estimators over empirical, 1.2 to 1.3 SE). Aggregated, $k = 3000$ is above the empirical estimator for `S1` by 0.000028 (2.4 SE; Brier also lower, 2.7 SE) and below wallets as periods for `S7` by 0.000031 (2.1 SE for the log score; Brier 1.9 SE); in `S1` wallets as periods is below $k = 3000$ by 0.000012 (2.7 SE; Brier 2.1 SE). Of the 30 paired differences of the log score (3 pairs $\times$ 2 events $\times$ 5 scopes), 13 exceed 2 SE: baseline A `S1` ($k = 3000$ over empirical, 2.1), baseline B `S7` (all three pairs, 4.8 to 7.3; with no event the score only measures how much probability each estimator puts on it), stress A `S7` ($k = 3000$ below empirical, $-2.3$, and below wallets, 4.9), stress A `S1` (all three pairs, 2.8 to 3.3), stress B `S7` (wallets over empirical, 2.5) and the three aggregated ones above. The sign changes with the segment and the event, so no estimator is better everywhere.
# - **Reading.** The three estimators differ little on the two events at one day, and which one is ahead depends on the segment and the event; the differences that exceed 2 SE are of the order of $10^{-5}$ in the log score (0.1% of the `S1` score). The count of exceedances is a description (the pairs are not independent and there are 60 comparisons with the Brier score). What the table does show is the **level**: every estimator under-predicts the arrivals at `S7` and `S1` in the two large segments by 9% to 16% in the aggregate, so the choice among the three does not change that. The evaluated stretch is the production calibration window, so this is not independent evidence for $W = 30$ or $k = 3000$.

# %% [markdown]
# ### 17.7 Calibration at 30 days from an origin before t
#
# Does the 30-day matrix of each estimator reproduce the arrivals at `S7` and `S1` that were then observed? The one-day scores of 17.6 do not answer it: the production quantity is $\mathbf{P}^{30}$. This section calibrates each estimator at an origin $s = t-30$ with the data of $[t-60, t-30]$ **only** and compares the expected number of arrivals over $(s, s+30]$, that is up to the snapshot of $t$, with the observed one. It is descriptive and selects nothing; the estimators stay side by side.
#
# **Calibration.** Each estimator is built in its **production form** (no pseudo-count) with the rules of the notebook and the labels up to $s$: the empirical matrix of Section 10 (`row_normalize`, identity for `S1`, `S7` and for a transient row without transitions), the credibility matrix with $k = 3{,}000$ in every row and the Bühlmann-Straub matrix with wallets as periods (`credibility_estimate`, as in Section 16 and 17.4), from the transitions with origin day in $[s-30, s-1]$ of the five classes (`class_window_transitions`). Nothing after $s$ enters the matrices.
#
# **Cohort (pre-registered).** The wallets that are A or B on the snapshot of $s$ by the information up to $s$ (a wallet is pure A or pure B on the labels of $[s-30, s]$, as in Section 12.2), in the filter on $s$ (debt of at least `MIN_DEBT_USD`), and **not in `S7`** on $s$. A wallet that is in the filter on $s$ in a transient state stays in the cohort even if an earlier spell of it was absorbed inside $[s-30, s)$ and it then re-entered: the production valuation cohort at $t$ keeps those re-entrants at their observed state, and the pre-registration does not drop them. Its chain outcome is the first absorption of the **current** spell in $(s, s+30]$. `first_arrival_only=True` is the stricter rule (the cohort used before this pre-registration was applied): those re-entrants are left out. The tables, the figures and the reading use the pre-registered cohort; the stricter one is a sensitivity, in the same export under `cohort_rule`. The cell compares the pre-registered cohort with the day-1 cohort of production (wallets observed on $t-30$ with the labels of $[t-30, t]$). They can differ because the label information is up to $s$ instead of up to $t$, and because the production chain ignores every event dated before its first day (Section 7), so a wallet liquidated on $s-1$ is transient on day 1 in production and already in `S7` on $s$ here.
#
# **Outcomes over $(s, s+30]$.** (a) **The chain's**: the first absorption of the spell inside the filter, with the rules of Section 8 and its censoring (a wallet that leaves the filter without an event is not counted). (b) **The followed one**: the outcome of `followed_outcome` (Section 9.6) with the snapshots of all borrowers and the events dated up to $t-1$, whether or not the wallet stays A or B. The rules are the ones of 9.6 and are not restated: `S7` by a `liquidationCall` or by $HF \le 1$ with a debt of at least USD 100, `S1` by a `repay` with a debt of at most USD 1 on the next snapshot or the wallet absent from it.
#
# **Measures** (for `S7` and for `S1`, by segment and estimator). The **expected** count is the sum over the cohort of $[\mathbf{P}^{30}]_{i_w, E}$ with $i_w$ the state of wallet $w$ on $s$; the **observed** count under (a) and (b); the **5%-95% interval of the Poisson-binomial** distribution of the count with the wallets' probabilities, under independence (**indicative only**: the wallets of a scenario share the market shocks of the period, so the independence interval is narrower than the true uncertainty); whether the observed count falls inside; and the **cumulative curve** by day $\tau = 1, \dots, 30$: the expected first arrivals $\sum_w [\mathbf{P}^\tau]_{i_w, E}$ against the observed ones (the first arrival on day $\le s + \tau$).
#
# **Limits.** (i) It evaluates the **method** at an earlier date, not the production matrix at $t$. (ii) The evaluated stretch $(t-30, t]$ is the production calibration window and the one used to choose $W = 30$ and $k = 3{,}000$ (17.2-17.3): it is not independent evidence for those choices. (iii) A homogeneous chain is an approximation, and choosing the window by its one-day performance does not show that the matrix holds for 30 days. (iv) Whether the observed count falls inside the interval has no consequence for any choice.
#
# **Reusable functions.** `calibration_experiment(origin_day, horizon_days)` and the pieces it calls take the origin and the horizon, so they can be applied to other dates later. Here they are **not** applied to $(t, t+30]$: `assert_protected_stretch` stops any origin whose horizon ends after $t$ (any snapshot after $t$ or event dated $t$ or later) and the cell asserts it on the data it reads.
#
# **Output.** `calibration_30d_df`, exported in Section 18 as `markov_calibration_30d_not_for_prod.csv`: one row per scenario, profile, estimator, event, outcome definition (`chain` or `followed`), cohort rule (`pre_registered` or `first_arrival_only`) and day $\tau$, with `expected`, `observed` and `n_cohort`; at $\tau = 30$ also the interval bounds (`interval_low`, `interval_high`) and `interval_status` (`inside` or `outside`).

# %%
CAL30_ESTIMATORS = EVENT_ESTIMATORS  # the same three estimators as 17.6, in their production form (no pseudo-count)
CAL30_OUTCOMES = ["chain", "followed"]
CAL30_COHORT_RULES = ("pre_registered", "first_arrival_only")  # pre_registered is the main cohort; first_arrival_only drops re-entrants
CAL30_COLUMNS = [
    "scenario", "profile", "estimator", "event", "outcome", "cohort_rule", "tau", "expected", "observed", "n_cohort",
    "interval_low", "interval_high", "interval_status",
]  # fmt: skip


def assert_protected_stretch(origin_day: int, horizon_days: int, last_allowed_day: int = T_IDX) -> None:
    """Stop any evaluation whose window starts before the loaded history or whose horizon ends after the valuation date t."""
    assert origin_day - OOS_WINDOW >= 0, "The calibration window starts before the loaded history."
    assert horizon_days >= 1 and origin_day + horizon_days <= last_allowed_day, "The horizon ends after t: a snapshot after t or an event dated t or later would be read."


def poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    """Distribution of the number of successes of independent Bernoulli trials with the given probabilities (length n + 1)."""
    pmf = np.array([1.0])
    for p in np.asarray(probabilities, dtype=np.float64):
        pmf = np.convolve(pmf, [1.0 - p, p])
    return pmf


def poisson_binomial_interval(probabilities: np.ndarray, lower: float = 0.05, upper: float = 0.95) -> tuple[int, int]:
    """Smallest counts x with cdf(x) >= ``lower`` and cdf(x) >= ``upper``: the 5%-95% interval of the Poisson-binomial count."""
    cdf = np.cumsum(poisson_binomial_pmf(probabilities))
    return int(np.argmax(cdf >= lower - 1e-12)), int(np.argmax(cdf >= upper - 1e-12))


def expected_cumulative_arrivals(daily: np.ndarray, start_counts: np.ndarray, target: int, horizon_days: int) -> np.ndarray:
    """Expected first arrivals at ``target`` by day tau = 1..horizon_days: sum over wallets of [P^tau]_{i, target} (``start_counts`` wallets per state)."""
    power, out = np.eye(daily.shape[0]), np.empty(horizon_days)
    for tau in range(horizon_days):
        power = power @ daily
        out[tau] = float(start_counts @ power[:, target])
    return out


def observed_cumulative_arrivals(arrival_day: np.ndarray, horizon_days: int) -> np.ndarray:
    """Number of wallets with a first arrival on a day <= tau, tau = 1..horizon_days (``arrival_day`` NaN for no arrival)."""
    arrival = np.asarray(arrival_day, dtype=np.float64)
    return np.array([int((arrival <= tau).sum()) for tau in range(1, horizon_days + 1)])


def production_form_matrices(origin_day: int) -> dict[str, np.ndarray]:
    """Daily matrices (scenarios, C, K, K) of the three estimators calibrated on [s - 30, s]: production form, labels and transitions up to s."""
    cache = getattr(production_form_matrices, "_cache", None)
    if cache is None:
        production_form_matrices._cache = {}
        cache = production_form_matrices._cache
    if origin_day in cache:
        return cache[origin_day]
    coded = encode_class_transitions(class_window_transitions(origin_day - OOS_WINDOW, origin_day, origin_day))
    assert coded["day"].size == 0 or int(coded["day"].max()) < origin_day, "A calibration transition from the origin day or later."
    counts_s, daily_w_s, daily_worse_s = estimation_arrays(coded, origin_day)
    wallet_w_s, wallet_worse_s = wallet_window_arrays(coded, origin_day)
    empirical = fill_empty_rows(set_absorbing_rows(row_normalize(counts_s, np.nan)))
    common_k = np.stack([credibility_estimate(counts_s[sc], daily_w_s[sc], daily_worse_s[sc], k_override=np.full(N_TRANSIENT, K_CANDIDATE))["p_cred"] for sc in range(N_SCENARIOS)])
    wallets = np.stack([credibility_estimate(counts_s[sc], wallet_w_s[sc], wallet_worse_s[sc])["p_cred"] for sc in range(N_SCENARIOS)])
    matrices = {"empirical": empirical, "k=3000": common_k, "BS_wallets": wallets}
    for matrix in matrices.values():
        assert np.allclose(matrix.sum(axis=-1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE) and (matrix >= 0.0).all(), "A calibration row is not stochastic."
    cache[origin_day] = matrices
    return matrices


def _calibration_materials(origin_day: int, horizon_days: int, last_allowed_day: int) -> dict[str, object]:
    """Chain and outcomes at s for every A/B wallet in the filter and not in S7, shared by the two cohort rules.

    ``absorbed_before`` marks a wallet whose current spell was already absorbed in [s - 30, s] and whose state on s is not S7
    (a re-entrant). The chain outcome is the first absorption of that current spell with landing in (s, s + horizon].
    """
    cache = getattr(_calibration_materials, "_cache", None)
    if cache is None:
        _calibration_materials._cache = {}
        cache = _calibration_materials._cache
    key = (origin_day, horizon_days, last_allowed_day)
    if key in cache:
        return cache[key]
    assert_protected_stretch(origin_day, horizon_days, last_allowed_day)
    end_day = origin_day + horizon_days
    window = selection_panel.loc[selection_panel["day"].between(origin_day - OOS_WINDOW, end_day)]
    assert window.empty or int(window["day"].max()) <= last_allowed_day, "A panel day after t."
    pure, _ = drop_hybrid_wallets(window, origin_day - OOS_WINDOW, origin_day)  # labels up to s only
    traj = run_chain(pure, origin_day - OOS_WINDOW, end_day, full_summary=False)["traj"]
    events = traj["events"].loc[lambda frame: frame["landing"] <= end_day]  # the interval t -> t + 1 of the last row is flagged by the builder; its landing is after t
    assert events.empty or int(events["landing"].max()) <= last_allowed_day, "An arrival after t (an event dated t or later)."  # an event dated d lands on d + 1
    obs_s = traj["obs"].loc[traj["obs"]["day"] == origin_day].reset_index(drop=True)
    in_s7 = (obs_s["state"] == "S7").to_numpy()
    first_before = first_absorption(events, origin_day - OOS_WINDOW, origin_day).reindex(obs_s["sid"])
    absorbed_before = first_before["type"].notna().to_numpy() & ~in_s7
    # Outcomes are attached to every wallet that is not in S7. The stricter rule drops the re-entrants afterwards.
    base = obs_s.loc[~in_s7, ["scenario", "profile", "wid", "sid", "state"]].reset_index(drop=True)
    base["absorbed_before"] = absorbed_before[~in_s7]
    first_after = first_absorption(events, origin_day + 1, end_day).reindex(base["sid"])
    chain_type = first_after["type"].to_numpy(dtype=object)
    base["chain_event"] = np.where(pd.isna(chain_type), "", np.where(pd.Series(chain_type).fillna("").str.startswith("S7"), "S7", "S1"))
    base["chain_tau"] = first_after["landing"].to_numpy(dtype=np.float64) - origin_day
    assert end_day <= last_allowed_day, "A snapshot after t."
    liquidation_days = event_days_by_wallet(liquidation_calls, end_day - 1)  # events dated up to t - 1 only
    repay_days = event_days_by_wallet(repays, end_day - 1)
    outcomes = []
    for wid in base["wid"].to_numpy(dtype=np.int64):
        days = np.arange(origin_day + 1, end_day + 1)
        position = UD_INDEX.get_indexer(wid * DAY_STRIDE + days)
        present = position >= 0
        outcomes.append(
            followed_outcome(
                days[present], UD_DEBT[position[present]], UD_HF[position[present]], liquidation_days.get(int(wid), EMPTY_DAYS), repay_days.get(int(wid), EMPTY_DAYS),
                origin_day, end_day,
            )
        )  # fmt: skip
    followed_frame = pd.DataFrame(outcomes, columns=["outcome", "followed_day", "trigger", "dust_hf_le_1", "debt_end", "hf_end"])
    base["followed_event"] = np.where(followed_frame["outcome"].isin(["S7", "S1"]), followed_frame["outcome"], "")
    base["followed_tau"] = np.where(base["followed_event"] != "", followed_frame["followed_day"] - origin_day, np.nan)
    base["followed_outcome"] = followed_frame["outcome"]
    for column in ("chain", "followed"):
        tau = base[f"{column}_tau"].dropna()
        assert tau.empty or (tau.min() >= 1 and tau.max() <= horizon_days), "An arrival outside (s, s + horizon]."
    reason = np.full(len(obs_s), "", dtype=object)
    reason[in_s7] = "in S7 on s"
    reason[absorbed_before] = "absorbed earlier in the window"
    materials = {
        "base": base, "obs_s": obs_s, "in_s7": in_s7, "absorbed_before": absorbed_before, "reason": reason,
        "observed_on_s": len(obs_s), "in_s7_on_s": int(in_s7.sum()), "absorbed_before_s": int(absorbed_before.sum()),
    }
    cache[key] = materials
    return materials


def calibration_cohort(
    origin_day: int, horizon_days: int, last_allowed_day: int = T_IDX, first_arrival_only: bool = False,
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Cohort at the origin (A or B by the labels up to s, in the filter, not in S7) with its outcomes over (s, s + horizon_days].

    ``first_arrival_only`` False (the default, the pre-registered cohort) keeps a wallet that is transient on s even if an earlier
    spell was absorbed in the window. True drops those re-entrants. The chain outcome is the first absorption of the current spell
    in (s, s + horizon]. Columns: ``state`` on s, ``chain_event`` / ``chain_tau`` and ``followed_event`` / ``followed_tau``; the event
    is "S7", "S1" or "" and tau is the day of arrival minus s.
    """
    materials = _calibration_materials(origin_day, horizon_days, last_allowed_day)
    base = materials["base"]
    keep = ~base["absorbed_before"].to_numpy() if first_arrival_only else np.ones(len(base), dtype=bool)
    cohort = base.loc[keep].drop(columns="absorbed_before").reset_index(drop=True)
    in_s7 = materials["in_s7"]
    absorbed_before = materials["absorbed_before"]
    left_out = in_s7 | (absorbed_before if first_arrival_only else False)
    obs_s = materials["obs_s"]
    excluded = obs_s.loc[left_out, ["scenario", "profile", "wid", "s7_trigger"]].copy()
    excluded["reason"] = materials["reason"][left_out]
    counts = {
        "observed_on_s": materials["observed_on_s"], "in_s7_on_s": materials["in_s7_on_s"],
        "absorbed_before_s": materials["absorbed_before_s"], "cohort": len(cohort), "first_arrival_only": int(first_arrival_only),
    }
    return cohort, counts, excluded.reset_index(drop=True)


def calibration_experiment(
    origin_day: int, horizon_days: int, last_allowed_day: int = T_IDX, first_arrival_only: bool = False,
) -> dict[str, object]:
    """Expected and observed arrivals at S7 and S1 over (s, s + horizon] for the three estimators calibrated on [s - 30, s]."""
    assert_protected_stretch(origin_day, horizon_days, last_allowed_day)
    cohort_rule = "first_arrival_only" if first_arrival_only else "pre_registered"
    matrices = production_form_matrices(origin_day)
    cohort, counts, excluded = calibration_cohort(origin_day, horizon_days, last_allowed_day, first_arrival_only=first_arrival_only)
    rows = []
    for scenario_key, profile in SEGMENTS:
        block = cohort.loc[(cohort["scenario"] == scenario_key) & (cohort["profile"] == profile)]
        state_idx = block["state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
        start_counts = np.bincount(state_idx, minlength=N_STATES).astype(np.float64)
        for estimator in CAL30_ESTIMATORS:
            daily = matrices[estimator][SCENARIO_CODE[scenario_key], CLASS_CODE[profile]]
            horizon_matrix = project_horizon(daily, horizon_days)
            for event in EVENT_NAMES:
                target = EVENT_STATE_IDX[event]
                expected = expected_cumulative_arrivals(daily, start_counts, target, horizon_days)
                assert np.isclose(expected[-1], float(horizon_matrix[state_idx, target].sum()), rtol=1e-9, atol=1e-9), "The cumulative curve does not end at the sum of P^horizon."
                low, high = poisson_binomial_interval(horizon_matrix[state_idx, target])
                for outcome in CAL30_OUTCOMES:
                    observed = observed_cumulative_arrivals(np.where(block[f"{outcome}_event"] == event, block[f"{outcome}_tau"], np.nan), horizon_days)
                    for tau in range(1, horizon_days + 1):
                        last = tau == horizon_days
                        rows.append(
                            {
                                "scenario": SCENARIO_LABEL[scenario_key], "profile": profile, "estimator": estimator, "event": event,
                                "outcome": outcome, "cohort_rule": cohort_rule, "tau": tau,
                                "expected": float(expected[tau - 1]), "observed": int(observed[tau - 1]), "n_cohort": len(block),
                                "interval_low": float(low) if last else np.nan, "interval_high": float(high) if last else np.nan,
                                "interval_status": ("inside" if low <= observed[tau - 1] <= high else "outside") if last else np.nan,
                            }
                        )  # fmt: skip
    return {"cohort": cohort, "counts": counts, "excluded": excluded, "cohort_rule": cohort_rule, "table": pd.DataFrame(rows)[CAL30_COLUMNS], "matrices": matrices}


CAL30_ORIGIN = CAL_START_IDX  # s = t - 30
CAL30_BY_RULE = {
    "pre_registered": calibration_experiment(CAL30_ORIGIN, HORIZON_DAYS, first_arrival_only=False),
    "first_arrival_only": calibration_experiment(CAL30_ORIGIN, HORIZON_DAYS, first_arrival_only=True),
}
CAL30 = CAL30_BY_RULE["pre_registered"]  # tables, figures and the reading use the pre-registered cohort
calibration_30d_df = pd.concat([CAL30_BY_RULE[rule]["table"] for rule in CAL30_COHORT_RULES], ignore_index=True)
cal30_cohort = CAL30["cohort"]
assert list(calibration_30d_df["cohort_rule"].unique()) == list(CAL30_COHORT_RULES)
assert CAL30_ORIGIN + HORIZON_DAYS == T_IDX, "The evaluated stretch must end on the snapshot of t."
assert cal30_cohort[["chain_tau", "followed_tau"]].max().max() <= HORIZON_DAYS, "An arrival after s + horizon."
# The stricter cohort is the pre-registered one without the re-entrants, and nothing else.
strict_cohort = CAL30_BY_RULE["first_arrival_only"]["cohort"]
strict_keys = set(zip(strict_cohort["scenario"], strict_cohort["wid"]))
reentered = cal30_cohort.loc[[key not in strict_keys for key in zip(cal30_cohort["scenario"], cal30_cohort["wid"])]]
assert len(cal30_cohort) == len(strict_cohort) + len(reentered), "The two cohort rules differ by more than the re-entrants."
assert int(reentered.shape[0]) == CAL30["counts"]["absorbed_before_s"], "Re-entrants differ from the absorbed-before count."

# Parity check: the same function at the production origin t reproduces the production matrices (empirical, k = 3000, wallets as periods)
parity = production_form_matrices(T_IDX)
for scenario_index, (scenario_key, scenario_label) in enumerate(SCENARIO_KEYS):
    production_empirical = fill_empty_rows(set_absorbing_rows(CANDIDATE_POINT[("k3000", scenario_label)]["p_emp"]))
    assert np.allclose(parity["empirical"][scenario_index], production_empirical, rtol=0.0, atol=1e-12), "The empirical matrices differ from the production ones."
    assert np.allclose(parity["k=3000"][scenario_index], CANDIDATE_POINT[("k3000", scenario_label)]["p_cred"], rtol=0.0, atol=1e-12), "The k = 3000 matrices differ from the production ones."
    assert np.allclose(parity["BS_wallets"][scenario_index], CRED_WALLETS_POINT[scenario_label]["p_cred"], rtol=0.0, atol=1e-12), "The wallets-as-periods matrices differ from the production ones."
print("Parity check: production_form_matrices(t) reproduces the production matrices of the three estimators.")

# Cohort against the day-1 cohort of production
day1_obs = chain["traj"]["obs"].loc[chain["traj"]["obs"]["day"] == CAL_START_IDX]
day1_not_s7 = day1_obs.loc[day1_obs["state"] != "S7"]
comparison_rows = []
for scenario_key, profile in SEGMENTS:
    prod_all = day1_obs.loc[(day1_obs["scenario"] == scenario_key) & (day1_obs["profile"] == profile), "wid"]
    prod_not_s7 = day1_not_s7.loc[(day1_not_s7["scenario"] == scenario_key) & (day1_not_s7["profile"] == profile), "wid"]
    block = cal30_cohort.loc[(cal30_cohort["scenario"] == scenario_key) & (cal30_cohort["profile"] == profile), "wid"]
    comparison_rows.append(
        {
            "scenario": SCENARIO_LABEL[scenario_key], "profile": profile, "day-1 cohort (production)": len(prod_all), "of which not S7 on day 1": len(prod_not_s7),
            "cohort at s (17.7)": len(block), "in both": len(set(block) & set(prod_not_s7)), "only in 17.7": len(set(block) - set(prod_not_s7)),
            "only in day-1 (not S7)": len(set(prod_not_s7) - set(block)),
        }
    )  # fmt: skip
print(f"Calibration at 30 days: origin s = t - {T_IDX - CAL30_ORIGIN} (day {CAL30_ORIGIN}), calibration window [t-60, t-30], outcomes over (s, s+{HORIZON_DAYS}] = up to the snapshot of t.")
print("Cohort selection on s, pre-registered rule (re-entrants kept):", CAL30["counts"])
print("Cohort selection on s, first-arrival-only rule (re-entrants dropped):", CAL30_BY_RULE["first_arrival_only"]["counts"])
print("Re-entrants kept by the pre-registered cohort and dropped by the stricter one, by segment:")
display(reentered.groupby(["scenario", "profile"]).size().rename("reentered").to_frame())
print("Cohort of 17.7 (pre-registered) against the day-1 cohort of production (labels up to s versus up to t):")
display(pd.DataFrame(comparison_rows).set_index(["scenario", "profile"]))
missing_day1 = day1_not_s7.loc[~day1_not_s7["wid"].isin(set(cal30_cohort["wid"]))].copy()
excluded_lookup = CAL30["excluded"].set_index(["scenario", "wid"])
missing_key = pd.MultiIndex.from_arrays([missing_day1["scenario"].to_numpy(), missing_day1["wid"].to_numpy()])
missing_day1["excluded_reason"] = excluded_lookup["reason"].reindex(missing_key).to_numpy()
missing_day1["s7_trigger"] = excluded_lookup["s7_trigger"].reindex(missing_key).to_numpy()
missing_day1["reason"] = np.where(
    (missing_day1["excluded_reason"] == "in S7 on s") & (missing_day1["s7_trigger"] == "S7_liquidation_call"),
    "in S7 on s (event dated s-1)",
    "other",
)
print("Why the day-1 wallets (not in S7 on day 1) are not in the pre-registered cohort of 17.7:")
display(missing_day1.groupby([missing_day1["scenario"].map(SCENARIO_LABEL), missing_day1["profile"], "reason"]).size().unstack("reason", fill_value=0))

# Reconciliation with the production day-1 chain (final_state up to t; not the out-of-time columns).
# Among day-1 wallets that are not in S7 on day 1 and are not in the 17.7 cohort, how many end in S7 inside the production window.
day1_final = day1_spells.set_index(["scenario", "wid"])["final_state"]
missing_day1["final_state"] = day1_final.reindex(missing_key).to_numpy()
assert missing_day1["final_state"].notna().all(), "A day-1 wallet has no production final_state."
reconciliation_rows = []
for scenario_key, profile in SEGMENTS:
    prod = day1_not_s7.loc[(day1_not_s7["scenario"] == scenario_key) & (day1_not_s7["profile"] == profile)]
    cohort_block = cal30_cohort.loc[(cal30_cohort["scenario"] == scenario_key) & (cal30_cohort["profile"] == profile)]
    prod_key = pd.MultiIndex.from_arrays([prod["scenario"].to_numpy(), prod["wid"].to_numpy()])
    prod_final = day1_final.reindex(prod_key).to_numpy()
    cohort_chain = cohort_block.set_index("wid")["chain_event"]
    in_cohort = prod["wid"].isin(set(cohort_block["wid"])).to_numpy()
    both_chain = prod.loc[in_cohort, "wid"].map(cohort_chain).to_numpy()
    both_final = prod_final[in_cohort]
    missing = missing_day1.loc[(missing_day1["scenario"] == scenario_key) & (missing_day1["profile"] == profile)]
    only_cohort = cohort_block.loc[~cohort_block["wid"].isin(set(prod["wid"]))]
    reconciliation_rows.append(
        {
            "scenario": SCENARIO_LABEL[scenario_key], "profile": profile,
            "prod day-1 not S7, final_state S7": int((prod_final == "S7").sum()),
            "17.7 chain S7": int((cohort_block["chain_event"] == "S7").sum()),
            "in both, prod S7": int((both_final == "S7").sum()),
            "in both, 17.7 chain S7": int((both_chain == "S7").sum()),
            "in both, S7 disagrees": int(((both_final == "S7") != (both_chain == "S7")).sum()),
            "only in 17.7, chain S7": int((only_cohort["chain_event"] == "S7").sum()),
            "missing, final_state S7": int((missing["final_state"] == "S7").sum()),
            "missing S7, event dated s-1": int(((missing["final_state"] == "S7") & (missing["reason"] == "in S7 on s (event dated s-1)")).sum()),
            "missing S7, other": int(((missing["final_state"] == "S7") & (missing["reason"] == "other")).sum()),
        }
    )  # fmt: skip
print("Reconciliation: production day-1 final_state S7 (chain, up to t) against the pre-registered cohort of 17.7.")
print("missing = day-1, not S7 on day 1, not in the 17.7 cohort. 'event dated s-1' = in S7 on s by a liquidationCall landing on s.")
display(pd.DataFrame(reconciliation_rows).set_index(["scenario", "profile"]))
missing_s7 = missing_day1.loc[missing_day1["final_state"] == "S7"]
print("Day-1 wallets outside the 17.7 cohort that end in S7 in the production chain, by segment and reason:")
display(missing_s7.groupby([missing_s7["scenario"].map(SCENARIO_LABEL), missing_s7["profile"], "reason"]).size().unstack("reason", fill_value=0))

# Where the arrivals fall: the chain's first arrivals (every wallet of the segments, labels up to s, landing <= t) in the calibration window, the rest of the stretch and day t
arrivals = window_transitions(CAL30_ORIGIN - OOS_WINDOW, T_IDX, CAL30_ORIGIN)
arrivals = arrivals.loc[arrivals["next_state"].isin(EVENT_NAMES)].assign(landing=lambda frame: frame["day"] + 1)
assert int(arrivals["landing"].max()) <= T_IDX, "An arrival after t."
arrivals["period"] = np.select(
    [arrivals["landing"] <= CAL30_ORIGIN, arrivals["landing"] < T_IDX],
    [f"calibration window (landing <= day {CAL30_ORIGIN})", f"outcome stretch before t (days {CAL30_ORIGIN + 1} to {T_IDX - 1})"],
    default="day t",
)
arrival_periods = arrivals.groupby(["next_state", "scenario", "profile", "period"]).size().unstack("period", fill_value=0)
arrival_periods = arrival_periods.reindex(columns=[c for c in arrival_periods.columns if c.startswith("calibration")] + [c for c in arrival_periods.columns if c.startswith("outcome")] + ["day t"], fill_value=0)
busiest = (
    arrivals.loc[arrivals["landing"] <= CAL30_ORIGIN].groupby(["next_state", "scenario", "profile", "landing"]).size().groupby(level=[0, 1, 2]).agg(["max", "idxmax"])
)  # fmt: skip
arrival_periods["busiest calibration day (arrivals)"] = busiest["max"]
arrival_periods["busiest calibration day (date)"] = [
    (DAY0_DATE[scenario_key] + pd.Timedelta(int(index[3]), unit="D")).strftime(DATE_FORMAT) for index, scenario_key in zip(busiest["idxmax"], busiest.index.get_level_values(1))
]
print("First arrivals at S7 and S1 of the chain (all wallets of each segment, labels up to s) by period; the busiest day of the calibration window is the day with most arrivals:")
display(arrival_periods)

at_30 = calibration_30d_df.loc[(calibration_30d_df["tau"] == HORIZON_DAYS) & (calibration_30d_df["cohort_rule"] == "pre_registered")]
at_30_strict = calibration_30d_df.loc[(calibration_30d_df["tau"] == HORIZON_DAYS) & (calibration_30d_df["cohort_rule"] == "first_arrival_only")]
at_30_view = at_30.loc[at_30["outcome"] == "chain"].set_index(["event", "scenario", "profile", "estimator"])[["n_cohort", "expected", "interval_low", "interval_high"]].join(
    at_30.loc[at_30["outcome"] == "chain"].set_index(["event", "scenario", "profile", "estimator"])[["observed", "interval_status"]].rename(columns={"observed": "observed (chain)", "interval_status": "chain"})
).join(at_30.loc[at_30["outcome"] == "followed"].set_index(["event", "scenario", "profile", "estimator"])[["observed", "interval_status"]].rename(columns={"observed": "observed (followed)", "interval_status": "followed"}))  # fmt: skip
print("Expected and observed arrivals at tau = 30, pre-registered cohort (interval: 5%-95% of the Poisson-binomial under independence, indicative only):")
display(at_30_view.round(2))
strict_view = at_30_strict.loc[at_30_strict["outcome"] == "chain"].set_index(["event", "scenario", "profile", "estimator"])[["n_cohort", "expected", "observed", "interval_status"]].join(
    at_30_strict.loc[at_30_strict["outcome"] == "followed"].set_index(["event", "scenario", "profile", "estimator"])[["observed", "interval_status"]].rename(
        columns={"observed": "observed (followed)", "interval_status": "followed"}
    )
).rename(columns={"observed": "observed (chain)", "interval_status": "chain"})  # fmt: skip
print("Sensitivity, first-arrival-only cohort (re-entrants dropped), tau = 30:")
display(strict_view.round(2))
# Curve points the reading quotes: stress A, empirical, chain, pre-registered cohort.
_stress_a = calibration_30d_df.loc[
    (calibration_30d_df["cohort_rule"] == "pre_registered") & (calibration_30d_df["scenario"] == SCENARIO_LABEL["stress"])
    & (calibration_30d_df["profile"] == "A") & (calibration_30d_df["estimator"] == "empirical") & (calibration_30d_df["event"] == "S7")
    & (calibration_30d_df["outcome"] == "chain") & (calibration_30d_df["tau"].isin([25, 30]))
]
print("Stress A, empirical, chain, pre-registered cohort, tau = 25 and 30 (expected, observed):")
display(_stress_a[["tau", "expected", "observed", "n_cohort"]])

# %%
CAL30_COLORS = {"empirical": "#2a78d6", "k=3000": "#eb6834", "BS_wallets": "#2a9d6e"}
for event in EVENT_NAMES:
    fig, axes = plt.subplots(len(SCENARIO_KEYS), len(PROFILE_KEYS), figsize=(12, 8), sharex=True)
    for ax, (scenario_key, profile) in zip(axes.ravel(), SEGMENTS):
        scenario_label = SCENARIO_LABEL[scenario_key]
        block = calibration_30d_df.loc[
            (calibration_30d_df["cohort_rule"] == "pre_registered") & (calibration_30d_df["scenario"] == scenario_label)
            & (calibration_30d_df["profile"] == profile) & (calibration_30d_df["event"] == event)
        ]
        for estimator in CAL30_ESTIMATORS:
            curve = block.loc[(block["estimator"] == estimator) & (block["outcome"] == "chain")]
            ax.plot(curve["tau"], curve["expected"], color=CAL30_COLORS[estimator], label=f"expected, {estimator}")
        for outcome, style in (("chain", "-"), ("followed", "--")):
            curve = block.loc[(block["estimator"] == "empirical") & (block["outcome"] == outcome)]
            ax.step(curve["tau"], curve["observed"], where="post", color="black", linestyle=style, label=f"observed ({outcome})")
        ax.set_title(f"{scenario_label} | {profile}  (cohort n = {int(block['n_cohort'].iloc[0]) if len(block) else 0:,})", fontsize=10)
        ax.set_xlabel("day tau after s = t-30")
        ax.set_ylabel(f"cumulative first arrivals at {event}")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Calibration at 30 days from s = t-30: expected and observed arrivals at {event}", fontsize=13)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **Reading of 17.7** (full run on the production data, run of 2026-11-14; the numbers change if the data or the seeds change). Origin $s = t-30$ (2024-02-14 in the baseline, 2024-07-06 in the stress), calibration on $[t-60, t-30]$, outcomes up to the snapshot of $t$. The tables and the figures use the **pre-registered** cohort. Order of the estimators: empirical, $k = 3000$, wallets as periods. "Outside" means outside the 5%-95% interval of the Poisson-binomial under independence, which is narrower than the true uncertainty (the wallets share the market shocks), so a count inside it says little and a count far outside it says more.
#
# - **Cohort.** 6,804 A or B wallets are in the filter on $s$ by the labels up to $s$; 119 are in `S7` on $s$. The pre-registered cohort keeps the other **6,685**, including 51 that had an earlier spell absorbed in the window, re-entered the filter and are transient on $s$ (19 baseline A, 27 stress A, 5 stress B, none in baseline B): 2,521 (baseline A), 264 (baseline B), 3,580 (stress A) and 320 (stress B). The day-1 cohort of production has 2,519, 266 (264 not in `S7`), 3,679 (3,674 not in `S7`) and 340. Against those day-1 wallets that are not in `S7`, 2 are only in the 17.7 cohort (baseline A) and 114 are only in day-1 (94 stress A, 20 stress B): 112 of the 114 are in `S7` on $s$ because of a `liquidationCall` dated $s-1$ (92 stress A, 20 stress B; production ignores events before its first day) and 2 are other (stress A).
# - **Baseline: the counts fall inside, with the same two exceptions of one or two wallets.** Baseline A (2,521), `S7`: 14.4, 13.9 and 14.3 expected against 15 observed (chain and followed), inside [9, 21], [8, 20] and [9, 21]. `S1`: 264.4, 271.6 and 270.1 against 276 (chain) and 286 (followed), inside [239, 290], [246, 297] and [245, 296]. Baseline B (264), `S7`: 2.0, 1.6 and 1.9 against 1, inside. `S1`: 28.4, 30.9 and 31.5 against 21 (chain) and 22 (followed): inside for the empirical estimator ([20, 37]) and **outside** for $k = 3000$ and wallets ([23, 40]), by 2 (chain) and 1 (followed).
# - **Stress: the counts fall outside, below the expectation.** Stress A (3,580), `S7`: 287.5, 290.8 and 291.5 expected against **94** (chain) and 97 (followed), below the lower bounds 263, 266 and 267. `S1`: 339.8, 331.8 and 339.6 against 281 and 287, below 311, 304 and 311. Stress B (320), `S7`: 42.4, 29.9 and 41.0 against 11, below 33, 22 and 32. `S1`: 30.3, 33.6 and 31.0 against 13 (chain and followed), below 22, 25 and 23. All three estimators miss in the same direction; $k = 3000$ has the lowest expectation for stress B `S7`.
# - **Reconciliation with the day-1 chain of production** (`final_state` up to $t$ of the wallets that are not in `S7` on day 1; not the out-of-time columns). Production counts 15, 1, 132 and 13 arrivals at `S7`. The pre-registered chain counts 15, 1, 94 and 11. On the wallets in both cohorts the two `S7` indicators agree in every segment (0 disagreements), and no wallet that is only in the 17.7 cohort has a chain `S7`. The gap is the day-1 wallets outside the 17.7 cohort that end in `S7`: **38 in stress A and 2 in stress B, all of them in `S7` on $s$ because of an event dated $s-1$**, and 0 for any other reason. Those 38 are the whole difference between the 132 `S7` of the stress A day-1 cohort inside the filter (notebook 04, Section 5) and the 94 of this section. Baseline has no such gap (15 and 1 on both sides).
# - **Stricter cohort, as a sensitivity** (`first_arrival_only`: the 51 re-entrants dropped). Sizes 2,502, 264, 3,553 and 315. Chain `S7` observed 14, 1, **73** and 7, against expected 13.2/12.8/13.2, 2.0/1.6/1.9, 274.6/277.8/278.5 and 40.6/28.5/39.2: inside in the baseline, outside below in the stress. Chain `S1` observed 275, 21, 280 and 13, with the same inside/outside calls as the pre-registered cohort (baseline B `S1` outside for $k = 3000$ and wallets). The 27 stress A re-entrants account for the 21 between the stricter count of 73 and the pre-registered count of 94; the 5 stress B re-entrants account for the 4 between 7 and 11.
# - **Where the stress count comes from.** On the pre-registered curves the observed cumulative count of `S7` in stress A is 7 at $\tau = 25$ against 238.9 expected (empirical) and 94 against 287.5 at $\tau = 30$. The table of first arrivals by period does not depend on the cohort rule: 70 first arrivals at `S7` land on $t$ in stress A (5 in stress B), against 7 (2) in the 29 days before $t$, while the calibration window has 138 (29), of which **64 (21) on one day, 2024-07-06** (events dated 2024-07-05, the day before $s$). The homogeneous chain turns the arrivals of that one day into a constant daily hazard, and the cohort then lives through a quiet month followed by the stress of $t$. The same day holds 45 of the 311 `S1` arrivals of the calibration window in stress A. In the baseline the busiest calibration day (2024-01-23) holds 11 of 25 `S7` arrivals in A. This is a description of where the arrivals fall.
# - **Followed against chain.** The followed outcome adds 3 `S7` and 17 `S1` (124 against 121, and 608 against 591; 10 of the 17 `S1` in baseline A, 6 in stress A). The inside/outside call is the same under both definitions.
# - **Limits of this reading.** One origin and two scenarios. The interval assumes independence. The evaluated stretch is the production calibration window, so it is not independent of the choices of $W$ and $k$. A homogeneous chain that holds for one-day prediction (17.2) does not by itself hold for 30 days. Nothing here selects an estimator, and the matrix at $t$ is not evaluated.

# %% [markdown]
# ### 17.8 Date-block bootstrap of the PD30 intervals (sensitivity)
#
# The wallet bootstrap of Sections 11.2, 16 and 17.4 measures uncertainty **across wallets conditional on the market period that was observed**. Every replicate redraws wallets inside that same window, so the common component — the market shocks that hit every wallet of a scenario on the same day — is held fixed. Resampling whole trajectories treats the dependence inside a wallet; it does not resample the shocks the wallets share. This section is the pre-registered sensitivity that does resample that common component. It does not replace the wallet intervals, and it selects nothing.
#
# **Method.** A circular moving-block bootstrap on the 30 origin days of the production calibration window $[t-30, t)$ (days $t-30, \dots, t-1$). A block is $L$ consecutive intervals, wrapping around the end of the window; blocks are concatenated until 30 intervals have been drawn. A drawn interval enters with **all** the transitions of that day, of every wallet and of the five credibility classes of the scenario together. The two scenarios are drawn separately: they are different calendars. $L \in \{1, 3, 5\}$ and $B = 500$ are fixed; $L$ is not chosen. The stream is `DATE_BLOCK_SEED`, and it is not one of the streams of Sections 11, 16 or 17.
#
# **What each replicate recomputes.** The count matrix of every class; the empirical matrix and its PD30; credibility with $k = 3000$ ($Z$ and the collective of the replicate; $k$ stays fixed); credibility with wallets as periods, whose variance components are re-estimated from the per-wallet series built on the drawn days. A day drawn $m$ times contributes its transitions $m$ times. For wallets as periods a wallet stays **one** period: its weight and its worsening count are the sums over the drawn days, so a repeated day is repeated inside that one period. The intervals are the 2.5% and 97.5% percentiles of the replicate PD30, by scenario, profile (A, B), origin state S2-S6 and estimator (empirical, $k = 3000$, wallets as periods).
#
# **Check.** The identity draw (each of the 30 intervals once, in order) reproduces the production daily matrices of the three estimators, and therefore their PD30.
#
# **How to read it.** Next to the wallet-bootstrap interval of the same estimator, without replacing it: the point, the wallet interval, the date-block interval for each $L$, and the ratio of the widths. A ratio above 1 means the wallet interval understates the uncertainty that comes from the common component. The empirical wallet interval is the one of Section 11.2; where that section's comparison leaves it empty (a transient row with no transitions) the ratio is left empty and only the block interval is reported. The $k = 3000$ wallet interval is the production credibility bootstrap of Section 16, which is that estimator when the rule of 17.3 kept $k = 3000$; if that bootstrap is not the $k = 3000$ one, the wallet columns are empty. The wallets-as-periods interval is the one of Section 17.4.
#
# **Limits, fixed beforehand.** With 30 intervals there are 10 blocks of 3 and 6 of 5, so the interval is indicative. A replicate cannot produce a day more adverse than the days that were observed. Where the events sit on one or two days, the replicate distribution is discrete. Trajectories are cut at the block joins; only one-day transitions are used, so the counts stay the transitions of the drawn days.
#
# **Output.** `date_block_ci_df`, exported in Section 18 as `markov_date_block_ci_not_for_prod.csv`.

# %%
DATE_BLOCK_LENGTHS = (1, 3, 5)  # fixed grid; L is not selected
DATE_BLOCK_REPLICATES = 500
DATE_BLOCK_SEED = 20261118  # own stream; the seeds of Sections 11, 16 and 17 are not consumed
DATE_BLOCK_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
DATE_BLOCK_COLUMNS = [
    "scenario", "profile", "state", "estimator", "block_length", "pd30_point", "pd30_block_low", "pd30_block_high",
    "pd30_wallet_low", "pd30_wallet_high", "width_ratio", "n_replicates",
]  # fmt: skip


def circular_block_indices(n_days: int, block_length: int, n_replicates: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block draw, shape (n_replicates, n_days).

    Each replicate concatenates blocks of ``block_length`` consecutive days, wrapping modulo ``n_days``, until ``n_days``
    intervals are filled (a trailing partial block is truncated). With 30 days and L in {1, 3, 5} the blocks fit exactly.
    L = 1 draws each day independently and uniformly from ``rng.integers``.
    """
    if block_length < 1 or n_days < 1 or n_replicates < 1:
        raise ValueError("n_days, block_length and n_replicates must be positive.")
    n_blocks = int(np.ceil(n_days / block_length))
    starts = rng.integers(0, n_days, size=(n_replicates, n_blocks))
    offsets = np.arange(block_length)
    drawn = (starts[..., None] + offsets) % n_days
    return np.asarray(drawn.reshape(n_replicates, n_blocks * block_length)[:, :n_days])


def identity_day_indices(n_days: int) -> np.ndarray:
    """The identity draw: each of the ``n_days`` intervals once, in order."""
    if n_days < 1:
        raise ValueError("n_days must be positive.")
    return np.arange(n_days, dtype=np.int64)


def aggregate_drawn_days(by_day: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Sum ``by_day`` (n_days, ...) over the drawn indices. A day drawn m times is added m times.

    ``indices`` of shape (n_days,) returns the summed array. Shape (n_replicates, n_days) returns a batch with the
    replicate axis first.
    """
    indices = np.asarray(indices)
    if indices.ndim == 1:
        return by_day[indices].sum(axis=0)
    if indices.ndim != 2 or indices.shape[1] != by_day.shape[0]:
        raise ValueError("indices must be (n_days,) or (n_replicates, n_days) with n_days equal to the first axis of by_day.")
    return by_day[indices].sum(axis=1)


def _production_day_tensors(scenario_label: str) -> dict[str, object]:
    """Per-day counts and per-wallet daily series of one scenario. Days 0..29 are the origin days t-30..t-1; nothing on or after t."""
    n_classes = len(ACTIVE_CLASSES)
    day_counts = np.zeros((N_CAL_DAYS, n_classes, N_STATES, N_STATES))
    wallet_w, wallet_worse = [], []
    for c_idx, name in enumerate(ACTIVE_CLASSES):
        subset = CLASS_TRANSITIONS[(scenario_label, name)]
        if not subset.empty:
            day = subset["day"].to_numpy(dtype=np.int64) - CAL_START_IDX
            if (day.min() < 0) or (day.max() >= N_CAL_DAYS):
                raise ValueError(f"{scenario_label} | {name}: a transition outside the production calibration window [t-30, t).")
            origin = subset["state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
            target = subset["next_state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
            flat = (day * N_STATES + origin) * N_STATES + target
            day_counts[:, c_idx] = np.bincount(flat, minlength=N_CAL_DAYS * N_STATES ** 2).reshape(N_CAL_DAYS, N_STATES, N_STATES)
        series_w, series_worse = CLASS_DAILY[(scenario_label, name)]
        wallet_w.append(series_w)
        wallet_worse.append(series_worse)
    daily_w = np.stack([series.sum(axis=0) if series.size else np.zeros((N_CAL_DAYS, N_TRANSIENT)) for series in wallet_w])  # (C, days, rows)
    daily_worse = np.stack([series.sum(axis=0) if series.size else np.zeros((N_CAL_DAYS, N_TRANSIENT)) for series in wallet_worse])
    counts = day_counts.sum(axis=0)
    reference_counts, reference_daily, reference_worse = scenario_class_arrays(scenario_label)
    assert np.array_equal(counts, reference_counts), "Day counts do not add up to N."
    assert np.array_equal(daily_w, reference_daily) and np.array_equal(daily_worse, reference_worse), "The daily series differ from Section 15."
    assert int(CAL_START_IDX + N_CAL_DAYS - 1) < T_IDX, "The last calibration interval is not before t."
    return {"counts": day_counts, "daily_w": np.swapaxes(daily_w, 0, 1), "daily_worse": np.swapaxes(daily_worse, 0, 1), "wallet_w": wallet_w, "wallet_worse": wallet_worse}


def _pad_wallet_series(per_class: list[np.ndarray]) -> np.ndarray:
    """Stack per-class (wallets, rows) arrays to (classes, max wallets, rows), zero-padded as ``wallet_period_arrays`` does."""
    rows = per_class[0].shape[-1] if per_class else N_TRANSIENT
    max_w = max(max((array.shape[0] for array in per_class), default=0), 1)
    padded = np.zeros((len(per_class), max_w, rows))
    for c_idx, array in enumerate(per_class):
        if array.shape[0]:
            padded[c_idx, : array.shape[0]] = array
    return padded


def _wallet_series_one(tensors: dict[str, object], indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-wallet totals on one draw: one period per wallet, a drawn day counted as many times as it was drawn."""
    multiplicity = np.bincount(np.asarray(indices, dtype=np.int64), minlength=N_CAL_DAYS).astype(np.float64)
    totals_w, totals_worse = [], []
    for series_w, series_worse in zip(tensors["wallet_w"], tensors["wallet_worse"]):
        if series_w.shape[0] == 0:
            totals_w.append(np.zeros((0, N_TRANSIENT)))
            totals_worse.append(np.zeros((0, N_TRANSIENT)))
            continue
        totals_w.append(np.einsum("wdr,d->wr", series_w, multiplicity))
        totals_worse.append(np.einsum("wdr,d->wr", series_worse, multiplicity))
    return _pad_wallet_series(totals_w), _pad_wallet_series(totals_worse)


def _estimator_matrices_one(counts: np.ndarray, daily_w: np.ndarray, daily_worse: np.ndarray, wallet_w: np.ndarray, wallet_worse: np.ndarray) -> dict[str, np.ndarray]:
    """Daily matrices (C, K, K) of the three estimators on one scenario draw. ``k = 3000`` is fixed; wallets re-estimate k."""
    empirical = fill_empty_rows(set_absorbing_rows(row_normalize(counts, np.nan)))
    common_k = credibility_estimate(counts, daily_w, daily_worse, k_override=np.full(N_TRANSIENT, K_CANDIDATE))["p_cred"]
    wallets = credibility_estimate(counts, wallet_w, wallet_worse)["p_cred"]
    return {"empirical": empirical, "k=3000": common_k, "BS_wallets": wallets}


def _pd30_of_matrices(matrices: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """PD30 (C, K) of each estimator, the S7 column of P^30."""
    return {name: project_horizon(matrix, HORIZON_DAYS)[..., S7_STATE_IDX] for name, matrix in matrices.items()}


def _draw_inputs(tensors: dict[str, object], indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts summed over the draw, and the daily series with the drawn days kept as periods (duplicates repeated).

    One draw, ``indices`` of shape (n_days,): counts (C, K, K), daily series (C, n_days, rows).
    A batch, shape (n_replicates, n_days): counts (n_replicates, C, K, K), daily series (n_replicates, C, n_days, rows).
    """
    counts = aggregate_drawn_days(tensors["counts"], indices)
    daily_w = tensors["daily_w"][indices]
    daily_worse = tensors["daily_worse"][indices]
    if indices.ndim == 1:
        daily_w = np.swapaxes(daily_w, 0, 1)  # (days, C, rows) -> (C, days, rows)
        daily_worse = np.swapaxes(daily_worse, 0, 1)
    else:
        daily_w = np.swapaxes(daily_w, 1, 2)  # (B, days, C, rows) -> (B, C, days, rows)
        daily_worse = np.swapaxes(daily_worse, 1, 2)
    return counts, daily_w, daily_worse


# Identity draw: each interval once reproduces the production matrices of the three estimators.
DATE_BLOCK_TENSORS = {scenario_label: _production_day_tensors(scenario_label) for scenario_label in SCENARIO_LABELS}
_identity = identity_day_indices(N_CAL_DAYS)
for _scenario_label, _tensors in DATE_BLOCK_TENSORS.items():
    _counts, _daily_w, _daily_worse = _draw_inputs(_tensors, _identity)
    _wallet_w, _wallet_worse = _wallet_series_one(_tensors, _identity)
    _reference_w, _reference_worse = wallet_period_arrays(_scenario_label)
    assert np.array_equal(_wallet_w, _reference_w) and np.array_equal(_wallet_worse, _reference_worse), "The identity draw does not reproduce the wallet series."
    _drawn = _estimator_matrices_one(_counts, _daily_w, _daily_worse, _wallet_w, _wallet_worse)
    _reference_counts = scenario_class_arrays(_scenario_label)[0]
    _empirical_reference = fill_empty_rows(set_absorbing_rows(row_normalize(_reference_counts, np.nan)))
    assert np.allclose(_drawn["empirical"], _empirical_reference, rtol=0.0, atol=0.0), "The identity draw does not reproduce the empirical matrix."
    assert np.allclose(_drawn["k=3000"], CANDIDATE_POINT[("k3000", _scenario_label)]["p_cred"], rtol=0.0, atol=1e-12), "The identity draw does not reproduce k = 3000."
    assert np.allclose(_drawn["BS_wallets"], CRED_WALLETS_POINT[_scenario_label]["p_cred"], rtol=0.0, atol=1e-12), "The identity draw does not reproduce wallets as periods."
    for _profile in PROFILE_KEYS:
        _c = CLASS_INDEX[_profile]
        _point = _pd30_of_matrices(_drawn)
        assert np.allclose(_point["empirical"][_c], empirical_P30[(_scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
        assert np.allclose(_point["k=3000"][_c], cred_P30[("k3000", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
        assert np.allclose(_point["BS_wallets"][_c], cred_P30[("wallets", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
print("Identity draw: each of the 30 intervals once reproduces the production matrices and the PD30 of the three estimators.")

# The k = 3000 wallet interval is the production credibility bootstrap only when that bootstrap fixed k at 3000.
DATE_BLOCK_K3000_WALLET_INTERVAL = SELECTED_K_SOURCE == "oos" and K_SELECTED == K_CANDIDATE
if not DATE_BLOCK_K3000_WALLET_INTERVAL:
    print(f"The production credibility bootstrap is k_source = '{SELECTED_K_SOURCE}', K_SELECTED = {K_SELECTED}: it is not the k = 3000 wallet interval, so those wallet bounds are left empty.")


def _wallet_pd30_interval(scenario_label: str, profile: str, state: str, estimator: str) -> tuple[float, float]:
    """Existing wallet-bootstrap PD30 interval, or (NaN, NaN) where the notebook does not report one."""
    if estimator == "empirical":
        if int(credibility_view.loc[(scenario_label, profile, state), "n"]) == 0:
            return np.nan, np.nan  # Section 16 leaves the interval empty: the row has no transitions
        table = bootstrap_s7_ci[(scenario_label, profile)]
        return float(table.loc[state, f"pd_{HORIZON_DAYS}d_ci_low"]), float(table.loc[state, f"pd_{HORIZON_DAYS}d_ci_high"])
    if estimator == "k=3000":
        if not DATE_BLOCK_K3000_WALLET_INTERVAL:
            return np.nan, np.nan
        row = credibility_view.loc[(scenario_label, profile, state)]
        return float(row["pd30_cred_lo"]), float(row["pd30_cred_hi"])
    row = credibility_wallets_view.loc[(scenario_label, profile, state)]
    return float(row["pd30_cred_lo"]), float(row["pd30_cred_hi"])


def _width_ratio(block_low: float, block_high: float, wallet_low: float, wallet_high: float) -> float:
    """Width of the date-block interval over the width of the wallet interval. Empty wallet interval or 0/0 stays NaN."""
    if not np.isfinite(wallet_low) or not np.isfinite(wallet_high):
        return np.nan
    wallet_width = wallet_high - wallet_low
    block_width = block_high - block_low
    if wallet_width > 0.0:
        return float(block_width / wallet_width)
    return np.inf if block_width > 0.0 else np.nan


# Draws first, from one stream, so the computation below does not change which days are drawn.
_date_block_rng = np.random.default_rng(DATE_BLOCK_SEED)
DATE_BLOCK_INDICES = {
    (block_length, scenario_label): circular_block_indices(N_CAL_DAYS, block_length, DATE_BLOCK_REPLICATES, _date_block_rng)
    for block_length in DATE_BLOCK_LENGTHS
    for scenario_label in SCENARIO_LABELS
}

_date_block_started = time.perf_counter()
_pd30_replicates: dict[tuple[int, str], dict[str, np.ndarray]] = {}
for _block_length in DATE_BLOCK_LENGTHS:
    for _scenario_label in SCENARIO_LABELS:
        _indices = DATE_BLOCK_INDICES[(_block_length, _scenario_label)]
        _tensors = DATE_BLOCK_TENSORS[_scenario_label]
        _counts, _daily_w, _daily_worse = _draw_inputs(_tensors, _indices)
        _replicates = {name: np.empty((DATE_BLOCK_REPLICATES, len(ACTIVE_CLASSES), N_STATES)) for name in DATE_BLOCK_ESTIMATORS}
        for _b in range(DATE_BLOCK_REPLICATES):
            _wallet_w, _wallet_worse = _wallet_series_one(_tensors, _indices[_b])
            _matrices = _estimator_matrices_one(_counts[_b], _daily_w[_b], _daily_worse[_b], _wallet_w, _wallet_worse)
            for _name, _pd30 in _pd30_of_matrices(_matrices).items():
                _replicates[_name][_b] = _pd30
        _pd30_replicates[(_block_length, _scenario_label)] = _replicates
        print(f"Date-block bootstrap L = {_block_length}, {_scenario_label}: {DATE_BLOCK_REPLICATES} replicates done.")
DATE_BLOCK_SECONDS = time.perf_counter() - _date_block_started

_low_q, _high_q = CI_PERCENTILES
date_block_rows = []
for _block_length in DATE_BLOCK_LENGTHS:
    for _scenario_label in SCENARIO_LABELS:
        _replicates = _pd30_replicates[(_block_length, _scenario_label)]
        for _profile in PROFILE_KEYS:
            _c = CLASS_INDEX[_profile]
            for _state in TRANSIENT_STATES:
                _i = STATE_INDEX[_state]
                for _estimator in DATE_BLOCK_ESTIMATORS:
                    _sample = _replicates[_estimator][:, _c, _i]
                    _block_low, _block_high = (float(q) for q in np.percentile(_sample, [_low_q, _high_q]))
                    _wallet_low, _wallet_high = _wallet_pd30_interval(_scenario_label, _profile, _state, _estimator)
                    if _estimator == "empirical":
                        _point = float(empirical_P30[(_scenario_label, _profile)].loc[_state, "S7"])
                    elif _estimator == "k=3000":
                        _point = float(cred_P30[("k3000", _scenario_label, _profile)].loc[_state, "S7"])
                    else:
                        _point = float(cred_P30[("wallets", _scenario_label, _profile)].loc[_state, "S7"])
                    date_block_rows.append(
                        {
                            "scenario": _scenario_label, "profile": _profile, "state": _state, "estimator": _estimator, "block_length": _block_length,
                            "pd30_point": _point, "pd30_block_low": _block_low, "pd30_block_high": _block_high,
                            "pd30_wallet_low": _wallet_low, "pd30_wallet_high": _wallet_high,
                            "width_ratio": _width_ratio(_block_low, _block_high, _wallet_low, _wallet_high), "n_replicates": DATE_BLOCK_REPLICATES,
                        }
                    )  # fmt: skip
date_block_ci_df = pd.DataFrame(date_block_rows)[DATE_BLOCK_COLUMNS]
assert date_block_ci_df["pd30_point"].between(0.0, 1.0).all() and (date_block_ci_df["pd30_block_low"] <= date_block_ci_df["pd30_block_high"]).all()
print(f"Date-block bootstrap: L in {list(DATE_BLOCK_LENGTHS)}, B = {DATE_BLOCK_REPLICATES}, {DATE_BLOCK_SECONDS:.1f} s.")
print("PD30 point, wallet interval and date-block intervals (percentiles 2.5-97.5). width_ratio = width(date-block) / width(wallet); above 1 the wallet interval is the narrower one:")
display(date_block_ci_df.round(6))
for _scenario_label in SCENARIO_LABELS:
    _ratios = date_block_ci_df.loc[date_block_ci_df["scenario"] == _scenario_label, "width_ratio"].to_numpy(dtype=float)
    _finite = _ratios[np.isfinite(_ratios)]
    print(
        f"  {_scenario_label}: width ratio median {np.median(_finite):.3f}, min { _finite.min():.3f}, max {_finite.max():.3f} "
        f"({len(_finite)} finite, {int(np.isnan(_ratios).sum())} undefined, {int(np.isinf(_ratios).sum())} infinite) over states, profiles, estimators and L"
    )
for (_scenario_label, _profile), _block in date_block_ci_df.groupby(["scenario", "profile"], sort=False):
    _points = _block.drop_duplicates(["state", "estimator"]).pivot(index="state", columns="estimator", values="pd30_point")
    _largest = _points.max().sort_values(ascending=False)
    print(f"  {_scenario_label} | {_profile}: largest PD30 by estimator: " + ", ".join(f"{name} {_points[name].idxmax()} = {_points[name].max():.6f}" for name in DATE_BLOCK_ESTIMATORS))

# %% [markdown]
# For each credibility estimator, the point PD30 by origin state with its wallet-bootstrap interval (thick bar) and the date-block intervals for each block length (thin bars). The vertical scale is symmetric logarithmic so that zeros and small values stay visible.

# %%
DATE_BLOCK_COLORS = {1: "#2a78d6", 3: "#eb6834", 5: "#2a9d6e"}
DATE_BLOCK_OFFSETS = {1: -0.27, 3: 0.0, 5: 0.27}
for estimator in ("k=3000", "BS_wallets"):
    fig, axes = plt.subplots(len(SCENARIO_KEYS), len(PROFILE_KEYS), figsize=(14, 9), sharey=True)
    positions = np.arange(len(TRANSIENT_STATES))
    for ax, (scenario_key, profile) in zip(axes.ravel(), SEGMENTS):
        block = date_block_ci_df.loc[
            (date_block_ci_df["scenario"] == SCENARIO_LABEL[scenario_key]) & (date_block_ci_df["profile"] == profile) & (date_block_ci_df["estimator"] == estimator)
        ]
        by_state = block.loc[block["block_length"] == DATE_BLOCK_LENGTHS[0]].set_index("state").reindex(TRANSIENT_STATES)
        ax.vlines(positions, by_state["pd30_wallet_low"], by_state["pd30_wallet_high"], color="black", alpha=0.3, linewidth=9, label="wallet bootstrap 95%")
        for length in DATE_BLOCK_LENGTHS:
            rows = block.loc[block["block_length"] == length].set_index("state").reindex(TRANSIENT_STATES)
            ax.vlines(positions + DATE_BLOCK_OFFSETS[length], rows["pd30_block_low"], rows["pd30_block_high"], color=DATE_BLOCK_COLORS[length], linewidth=2, label=f"date-block 95%, L = {length}")
        ax.plot(positions, by_state["pd30_point"], linestyle="none", marker="D", markersize=5, color="black", label="point estimate")
        ax.set_xticks(positions)
        ax.set_xticklabels(TRANSIENT_STATES)
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{SCENARIO_LABEL[scenario_key]} | {PROFILE_TITLES[profile]}")
        ax.set_xlabel("Origin state")
        ax.set_ylabel(f"{HORIZON_DAYS}-day PD (symlog)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle(f"PD30 intervals, wallet bootstrap against date-block bootstrap: estimator {estimator}", fontsize=14)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    plt.show()

# %% [markdown]
# **Reading of 17.8** (full run, $B = 500$, seed `DATE_BLOCK_SEED`; 11.8 s). The identity draw reproduces the production matrices. The $k = 3000$ wallet interval is the production credibility bootstrap (the rule of 17.3 kept $k = 3000$). The state with the largest PD30 is S6 for every segment and estimator, except baseline B empirical, which is 0 in every state. Wallet interval, then date-block intervals for $L = 1, 3, 5$, with the width ratio in parentheses.
#
# - **Baseline A, S6.** Empirical 0.186, wallet [0.090, 0.287]; block [0.066, 0.352] (1.46), [0.095, 0.315] (1.12), [0.106, 0.279] (0.88). $k = 3000$ 0.161, wallet [0.095, 0.242]; [0.062, 0.308] (1.67), [0.077, 0.277] (1.36), [0.081, 0.257] (1.19). Wallets as periods 0.160, wallet [0.091, 0.255]; [0.060, 0.320] (1.58), [0.077, 0.275] (1.21), [0.081, 0.257] (1.07).
# - **Baseline B, S6.** Empirical: the row has no transitions, so Section 16 leaves the wallet interval empty; the block interval is [0, 0] at every $L$ and the ratio is empty. $k = 3000$ 0.158, wallet [0.093, 0.238]; [0.059, 0.304] (1.70), [0.075, 0.277] (1.40), [0.078, 0.254] (1.22). Wallets as periods 0.156, wallet [0.088, 0.224]; [0.060, 0.295] (1.74), [0.076, 0.272] (1.45), [0.080, 0.254] (1.29). On S2-S5 the empirical point is also 0 and both intervals are [0, 0], so the ratio is undefined (12 cells). With the three empty S6 ratios, those are the 15 undefined cells of the baseline.
# - **Stress A, S6.** Empirical 0.485, wallet [0.449, 0.522]; [0.094, 0.805] (9.71), [0.041, 0.784] (10.13), [0.051, 0.768] (9.79). $k = 3000$ 0.452, wallet [0.418, 0.487]; [0.094, 0.780] (10.07), [0.041, 0.756] (10.49), [0.044, 0.743] (10.25). Wallets as periods 0.485, wallet [0.446, 0.522]; [0.095, 0.805] (9.45), [0.041, 0.783] (9.88), [0.045, 0.768] (9.62).
# - **Stress B, S6.** Empirical 0.762, wallet [0.588, 1.000]; [0.000, 0.960] (2.33), [0.000, 0.933] (2.26), [0.000, 0.927] (2.25). $k = 3000$ 0.428, wallet [0.393, 0.463]; [0.087, 0.758] (9.55), [0.040, 0.729] (9.82), [0.040, 0.717] (9.64). Wallets as periods 0.716, wallet [0.550, 0.911]; [0.087, 0.939] (2.36), [0.036, 0.911] (2.42), [0.039, 0.907] (2.41).
# - **The ratio over the whole grid.** Baseline: median 1.70, from 0.88 to 3.62 (75 finite ratios; the 15 undefined cells are the baseline B empirical rows above). One cell is below 1 (baseline A, empirical, S6, $L = 5$, 0.88). Stress: median 13.48, from 2.25 to 28.14, all 90 ratios finite and above 1. A ratio above 1 is the pre-registered sign that the wallet interval understates the uncertainty that comes from the common component. In stress the block intervals are several times the wallet intervals; the events of that window sit on few days, and with 10 blocks of length 3 and 6 of length 5 the interval stays indicative. $L$ is not chosen.

# %% [markdown]
# ### 17.9 Sensitivity: liquidation calls dated on the day before the window
#
# **Purpose.** The chain of production attaches a `liquidationCall` dated $d$ to the transition $d \to d+1$ and, after an `S7`, does not follow the wallet again. `assign_day_states` receives the first day of the window and ignores every `liquidationCall` whose origin day is earlier (Section 7, "Window start"). The rule is therefore applied at the end of the window (a wallet liquidated on $t-1$ is `S7` on $t$) but not at its start: a wallet liquidated on $t-31$ is transient on $t-30$ with its HF already restored, and its next liquidation is counted as a first arrival. This section measures how much the transition counts, the matrices and the PD30 change if the rule is also applied at the first day of the window. It is a descriptive sensitivity and changes nothing in production.
#
# **Treatments (two, fixed beforehand).**
#
# - **P, production.** Unchanged: the objects of Sections 10-17.
# - **X.** A wallet with a `liquidationCall` dated exactly $t-31$ is `S7` on the snapshot of $t-30$ and, by the rule that applies after an `S7`, is not followed inside the window: **all** its observations in $[t-30, t]$ leave $\mathbf{N}$. It is applied to the five collateral classes. Only the day $t-31$ is used: it is the only day whose event falls in the transition that ends on the first snapshot of the window; extending it to earlier calls would change the definition of a first arrival inside the window, which is not what is examined here.
#
# **What is reported, by scenario and class** (A and B one by one; the auxiliary classes individually in the export and in total in the tables): the number of affected wallets (those of the class with at least one transition) and their state on day 1 under production; the transitions that leave $\mathbf{N}$ by origin state; the arrivals at `S7` and at `S1` that stop being counted; the largest absolute difference in each row of $\mathbf{P}$ (empirical); and the PD30 by origin state S2-S6 under P and X for the three estimators of the notebook: the empirical one; credibility with the common $k = 3000$ fixed ($Z$ and the collective recomputed on X); and Bühlmann-Straub with wallets as periods (variance components re-estimated on X). The absolute difference is $\text{PD30}_X - \text{PD30}_P$ (signed) and the relative one is that difference over $\text{PD30}_P$ (empty when $\text{PD30}_P = 0$).
#
# **Reading rule (fixed beforehand).** A change is flagged as **material** when $|\text{PD30}_X - \text{PD30}_P|$ is larger than half the width of the production wallet-bootstrap interval of that state and estimator (the intervals of Sections 11.2, 16 and 17.4, the same ones as in 17.8). The intervals are not recomputed under X. Where the production notebook reports no interval (a row without transitions, or an auxiliary class) there is no reference width and the cell is not flagged: `interval_available` is `False`.
#
# **Checks in the cell.** (a) Treatment P rebuilt through this code path reproduces the production matrices and the PD30 of the three estimators. (b) With an empty set of affected wallets X is equal to P. (c) Every cell of $\mathbf{N}$ under X is at most the production cell, and the transitions removed all belong to affected wallets. (d) Every affected wallet has a `liquidationCall` dated exactly $t-31$, and no event used is dated $t$ or later.
#
# **Limits.** It looks at one edge of one window per scenario, it is in-sample, and it does not recompute the ECL, the backtests, $W$, $k$ or any interval. No random draws are made, so there is no seed.
#
# **Output.** `window_start_sensitivity_df`, exported in Section 18 as `markov_window_start_sensitivity_not_for_prod.csv`.

# %%
WINDOW_START_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
WINDOW_START_DAY = CAL_START_IDX - 1  # t - 31: the only day of the events moved to the transition into the first snapshot of the window
WINDOW_START_DAY1_COLUMNS = [f"day1_{state}" for state in TRANSIENT_STATES] + ["day1_none"]
WINDOW_START_COLUMNS = [
    "scenario", "class", "state", "estimator", "affected_wallets", "n_row_production", "removed_transitions", "removed_to_s7", "removed_to_s1",
    "max_abs_row_diff_empirical", "pd30_production", "pd30_variant", "diff_abs", "diff_rel", "interval_low", "interval_high", "half_width",
    "interval_available", "material",
]  # fmt: skip


def window_start_wallets(liquidations: pd.DataFrame, scenario_key: str, first_day: int) -> set[str]:
    """Borrowers of a scenario with a liquidationCall dated exactly the day before the first day of the window (``first_day - 1``)."""
    mask = liquidations["scenario"].eq(scenario_key) & liquidations["day"].eq(first_day - 1)
    return set(liquidations.loc[mask, "user_id"])


def drop_wallets(transitions: pd.DataFrame, wallets: set[str]) -> pd.DataFrame:
    """Transitions without the wallets in ``wallets``; an empty set returns every row."""
    return transitions.loc[~transitions["user_id"].isin(list(wallets))]


def removed_by_origin(removed: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    """Removed transitions by origin state (index ``states``): all of them and those that arrive at S7 and at S1."""
    origin, target = removed["state"], removed["next_state"]
    return pd.DataFrame(
        {
            "transitions": [int((origin == state).sum()) for state in states],
            "to_s7": [int(((origin == state) & (target == "S7")).sum()) for state in states],
            "to_s1": [int(((origin == state) & (target == "S1")).sum()) for state in states],
        },
        index=states,
    )


def day1_states(transitions: pd.DataFrame, wallets: set[str], first_day: int, states: list[str]) -> dict[str, int]:
    """State on ``first_day`` (origin of its transition that day) of the wallets in ``wallets``; ``none`` if it has no transition that day."""
    day_one = transitions.loc[transitions["day"].eq(first_day) & transitions["user_id"].isin(list(wallets))].drop_duplicates("user_id")
    counts = {state: int((day_one["state"] == state).sum()) for state in states}
    counts["none"] = len(wallets) - int(day_one["user_id"].nunique())
    return counts


def row_max_abs_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Largest absolute difference in each row of two matrices (last axis = columns)."""
    return np.abs(np.asarray(first, dtype=float) - np.asarray(second, dtype=float)).max(axis=-1)


def is_material(diff: float, low: float, high: float) -> bool:
    """True when |diff| is strictly larger than half the width of the interval [low, high]; False without a finite interval."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return False
    return bool(abs(diff) > 0.5 * (high - low))


def window_start_estimators(subsets: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Daily matrices (C, K, K) of the three estimators of 17.8 from the transitions of each active class of ONE scenario.

    Same builders as production: empirical matrix of Section 10, credibility with the common k fixed at ``K_CANDIDATE`` (Z and collective
    recomputed) and Bühlmann-Straub with wallets as periods (variance components re-estimated).
    """
    counts = np.stack([build_empirical_transition_matrices(subsets[name])[0].to_numpy() for name in ACTIVE_CLASSES])
    arrays = [wallet_day_arrays(subsets[name]) for name in ACTIVE_CLASSES]
    daily_w = np.stack([series_w.sum(axis=0) for series_w, _ in arrays])
    daily_worse = np.stack([series_worse.sum(axis=0) for _, series_worse in arrays])
    wallet_w = _pad_wallet_series([series_w.sum(axis=1) for series_w, _ in arrays])
    wallet_worse = _pad_wallet_series([series_worse.sum(axis=1) for _, series_worse in arrays])
    return _estimator_matrices_one(counts, daily_w, daily_worse, wallet_w, wallet_worse)


WINDOW_START_USED_EVENTS = liquidation_calls.loc[liquidation_calls["day"].eq(WINDOW_START_DAY)]
assert WINDOW_START_USED_EVENTS.empty or int(WINDOW_START_USED_EVENTS["day"].max()) < T_IDX, "An event dated t or later was selected."
window_start_rows, window_start_summary_rows, window_start_scenario_totals = [], [], []
for _scenario_key, _scenario_label in SCENARIO_KEYS:
    _wallets = window_start_wallets(liquidation_calls, _scenario_key, CAL_START_IDX)
    # (d) every selected wallet has a call dated exactly t - 31, read by date, and the events used end before t
    _expected_date = pd.Timestamp(DAY0_DATE[_scenario_key]) + pd.Timedelta(WINDOW_START_DAY, unit="D")
    _scenario_events = liquidation_calls.loc[liquidation_calls["scenario"].eq(_scenario_key)]
    _used = _scenario_events.loc[_scenario_events["user_id"].isin(list(_wallets)) & _scenario_events["date"].eq(_expected_date)]
    assert set(_used["user_id"]) == _wallets and (_used["day"] == WINDOW_START_DAY).all() and (_used["day"] < T_IDX).all(), f"{_scenario_label}: an affected wallet has no call dated t-31."
    window_start_scenario_totals.append({"scenario": _scenario_label, "wallets_with_call_t_minus_31": len(_wallets), "calls_t_minus_31": len(_used)})

    _production_subsets = {name: CLASS_TRANSITIONS[(_scenario_label, name)] for name in ACTIVE_CLASSES}
    _variant_subsets = {name: drop_wallets(subset, _wallets) for name, subset in _production_subsets.items()}
    _empty_subsets = {name: drop_wallets(subset, set()) for name, subset in _production_subsets.items()}

    # (a) treatment P through this code path is the production matrices and PD30 of the three estimators
    _p_matrices = window_start_estimators(_production_subsets)
    _reference_counts = scenario_class_arrays(_scenario_label)[0]
    assert np.array_equal(_p_matrices["empirical"], fill_empty_rows(set_absorbing_rows(row_normalize(_reference_counts, np.nan)))), f"{_scenario_label}: P does not reproduce the empirical matrices."
    assert np.allclose(_p_matrices["k=3000"], CANDIDATE_POINT[("k3000", _scenario_label)]["p_cred"], rtol=0.0, atol=1e-12), f"{_scenario_label}: P does not reproduce k = 3000."
    assert np.allclose(_p_matrices["BS_wallets"], CRED_WALLETS_POINT[_scenario_label]["p_cred"], rtol=0.0, atol=1e-12), f"{_scenario_label}: P does not reproduce wallets as periods."
    _p_pd30 = _pd30_of_matrices(_p_matrices)
    for _profile in PROFILE_KEYS:
        _c = CLASS_INDEX[_profile]
        assert np.allclose(_p_pd30["empirical"][_c], empirical_P30[(_scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
        assert np.allclose(_p_pd30["k=3000"][_c], cred_P30[("k3000", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
        assert np.allclose(_p_pd30["BS_wallets"][_c], cred_P30[("wallets", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)

    # (b) with an empty set X is P, exactly; and X is P when the scenario has no affected wallet
    _empty_matrices = window_start_estimators(_empty_subsets)
    assert all(np.array_equal(_empty_matrices[name], _p_matrices[name]) for name in WINDOW_START_ESTIMATORS), f"{_scenario_label}: an empty set of wallets changes the matrices."
    _x_matrices = window_start_estimators(_variant_subsets)
    if not _wallets:
        assert all(np.array_equal(_x_matrices[name], _p_matrices[name]) for name in WINDOW_START_ESTIMATORS), f"{_scenario_label}: X differs from P with no affected wallet."
    _x_pd30 = _pd30_of_matrices(_x_matrices)

    for _c, _name in enumerate(ACTIVE_CLASSES):
        _production = _production_subsets[_name]
        _variant = _variant_subsets[_name]
        _affected = set(_production["user_id"]) & _wallets
        _removed = _production.loc[_production["user_id"].isin(list(_affected))]
        # (c) the cells of N only go down and the transitions removed belong to affected wallets
        _counts_p = build_empirical_transition_matrices(_production)[0].to_numpy()
        _counts_x = build_empirical_transition_matrices(_variant)[0].to_numpy()
        assert (_counts_x <= _counts_p).all(), f"{_scenario_label} | {_name}: a cell of N grows under X."
        assert len(_production) - len(_variant) == len(_removed) and set(_removed["user_id"]) <= _affected and not (set(_variant["user_id"]) & _wallets)
        assert np.array_equal(_counts_p - _counts_x, build_empirical_transition_matrices(_removed)[0].to_numpy()), f"{_scenario_label} | {_name}: the removed transitions are not the difference of N."
        _by_origin = removed_by_origin(_removed, TRANSIENT_STATES)
        _row_diff = row_max_abs_difference(_p_matrices["empirical"][_c], _x_matrices["empirical"][_c])
        _day1 = day1_states(_production, _affected, CAL_START_IDX, TRANSIENT_STATES)
        window_start_summary_rows.append(
            {
                "scenario": _scenario_label, "class": _name, "role": CLASS_ROLE[_name], "affected_wallets": len(_affected),
                **{f"day1_{state}": _day1[state] for state in TRANSIENT_STATES}, "day1_none": _day1["none"],
                "transitions_production": len(_production), "removed_transitions": int(_by_origin["transitions"].sum()),
                "removed_to_s7": int(_by_origin["to_s7"].sum()), "removed_to_s1": int(_by_origin["to_s1"].sum()),
                "max_abs_row_diff_empirical": float(_row_diff.max()),
            }
        )  # fmt: skip
        for _state in TRANSIENT_STATES:
            _i = STATE_INDEX[_state]
            for _estimator in WINDOW_START_ESTIMATORS:
                _pd_p, _pd_x = float(_p_pd30[_estimator][_c, _i]), float(_x_pd30[_estimator][_c, _i])
                _low, _high = _wallet_pd30_interval(_scenario_label, _name, _state, _estimator) if _name in PROFILE_KEYS else (np.nan, np.nan)
                _diff = _pd_x - _pd_p
                window_start_rows.append(
                    {
                        "scenario": _scenario_label, "class": _name, "state": _state, "estimator": _estimator, "affected_wallets": len(_affected),
                        "n_row_production": int(_counts_p[_i].sum()), "removed_transitions": int(_by_origin.loc[_state, "transitions"]),
                        "removed_to_s7": int(_by_origin.loc[_state, "to_s7"]), "removed_to_s1": int(_by_origin.loc[_state, "to_s1"]),
                        "max_abs_row_diff_empirical": float(_row_diff[_i]), "pd30_production": _pd_p, "pd30_variant": _pd_x, "diff_abs": _diff,
                        "diff_rel": _diff / _pd_p if _pd_p > 0.0 else np.nan, "interval_low": _low, "interval_high": _high,
                        "half_width": 0.5 * (_high - _low), "interval_available": bool(np.isfinite(_low) and np.isfinite(_high)),
                        "material": is_material(_diff, _low, _high),
                    }
                )  # fmt: skip
window_start_sensitivity_df = pd.DataFrame(window_start_rows)[WINDOW_START_COLUMNS]
window_start_summary_df = pd.DataFrame(window_start_summary_rows)
assert window_start_sensitivity_df["pd30_variant"].between(0.0, 1.0).all() and window_start_sensitivity_df["pd30_production"].between(0.0, 1.0).all()
print("Checks passed: P through this code path reproduces the production matrices and PD30; an empty set gives X = P; N under X <= N under P and only affected wallets are removed; every affected wallet has a call dated t-31.")
print(f"Day used: {WINDOW_START_DAY} (t-31); events selected dated t-31, none dated t or later.")

print("\nWallets with a liquidationCall dated t-31, over all borrowers of the scenario:")
display(pd.DataFrame(window_start_scenario_totals).set_index("scenario"))

_aux_total = (
    window_start_summary_df.loc[window_start_summary_df["role"] == "auxiliary"]
    .groupby("scenario", sort=False)
    .agg({"affected_wallets": "sum", **{column: "sum" for column in WINDOW_START_DAY1_COLUMNS}, "transitions_production": "sum", "removed_transitions": "sum", "removed_to_s7": "sum", "removed_to_s1": "sum", "max_abs_row_diff_empirical": "max"})
    .reset_index()
    .assign(**{"class": "aux (total)", "role": "auxiliary"})
)
_summary_view = pd.concat([window_start_summary_df.loc[window_start_summary_df["role"] == "profile"], _aux_total], ignore_index=True)
_summary_view = _summary_view[["scenario", "class", "affected_wallets"] + WINDOW_START_DAY1_COLUMNS + ["transitions_production", "removed_transitions", "removed_to_s7", "removed_to_s1", "max_abs_row_diff_empirical"]]
print("\nAffected wallets (with a transition in the window) and their state on day 1 under production (none: no transition that day); transitions removed from N and the arrivals that stop being counted. The auxiliary classes are added up; the largest row difference is the maximum over them:")
display(_summary_view.assign(_aux=_summary_view["class"].eq("aux (total)")).sort_values(["scenario", "_aux", "class"], kind="mergesort").drop(columns="_aux").reset_index(drop=True))

print("\nTransitions removed from N by origin state, the arrivals that stop being counted, and the largest absolute difference in the row of the empirical P (classes A and B):")
display(
    window_start_sensitivity_df.loc[
        window_start_sensitivity_df["class"].isin(PROFILE_KEYS) & (window_start_sensitivity_df["estimator"] == "empirical"),
        ["scenario", "class", "state", "n_row_production", "removed_transitions", "removed_to_s7", "removed_to_s1", "max_abs_row_diff_empirical"],
    ].reset_index(drop=True)
)

print("\nPD30 under P (production) and X by origin state and estimator, with the production wallet interval and the flag of the reading rule (classes A and B):")
display(
    window_start_sensitivity_df.loc[
        window_start_sensitivity_df["class"].isin(PROFILE_KEYS),
        ["scenario", "class", "state", "estimator", "pd30_production", "pd30_variant", "diff_abs", "diff_rel", "interval_low", "interval_high", "half_width", "material"],
    ].round(6).reset_index(drop=True)
)
_auxiliary = window_start_sensitivity_df.loc[~window_start_sensitivity_df["class"].isin(PROFILE_KEYS)]
print("\nAuxiliary classes: largest |PD30_X - PD30_P| over classes and states (the notebook reports no production interval for them, so nothing is flagged):")
display(_auxiliary.assign(abs_diff=_auxiliary["diff_abs"].abs()).groupby(["scenario", "estimator"], sort=False)["abs_diff"].max().round(6).to_frame("max_abs_diff_pd30"))

_flagged = window_start_sensitivity_df.loc[window_start_sensitivity_df["material"]]
_with_interval = window_start_sensitivity_df.loc[window_start_sensitivity_df["interval_available"]]
print(f"\nMaterial flags (|PD30_X - PD30_P| > half the width of the production wallet interval): {len(_flagged)} of {len(_with_interval)} cells with an interval.")
for _, _row in _flagged.iterrows():
    print(f"  {_row['scenario']} | {_row['class']} | {_row['state']} | {_row['estimator']}: PD30 {_row['pd30_production']:.6f} -> {_row['pd30_variant']:.6f} (diff {_row['diff_abs']:+.6f}; half-width {_row['half_width']:.6f})")
print(f"Largest |PD30_X - PD30_P| in the table: {window_start_sensitivity_df['diff_abs'].abs().max():.6f}; transitions removed in total: {int(window_start_summary_df['removed_transitions'].sum()):,} of {int(window_start_summary_df['transitions_production'].sum()):,}.")

# %% [markdown]
# **Reading (full run of 2026-11-15; the figures are those of the tables above).**
#
# - **Baseline.** No borrower has a `liquidationCall` dated $t-31$ (2024-02-13): X is P and nothing changes.
# - **Stress, who is affected.** 229 borrowers have a call dated $t-31$ (2024-07-05). Of them, 98 are profile A wallets with a transition in the window, 20 are profile B wallets and 30 belong to the auxiliary classes. On day 1 production has the A wallets in `S5` (59), `S6` (28), `S3` (3) and `S4` (1), and 7 have no transition that day; the B wallets are in `S4` (15) and `S5` (5).
# - **Stress, what leaves $\mathbf{N}$.** Profile A loses 2,478 of its 113,869 transitions (2.2%), among them 39 arrivals at `S7`, all from `S6`, and 10 at `S1`. Profile B loses 598 of 10,632 (5.6%) and 2 arrivals at `S7`. The largest change in a row of the empirical $\mathbf{P}$ is 0.034 in A and 0.064 in B.
# - **Stress, PD30 of profile A.** With the three estimators the PD30 of `S2` to `S5` falls by 5% to 10% in relative terms (for example `S4` with $k = 3000$: 0.100 to 0.091) and that of `S6` rises by 2% to 3.5% (empirical: 0.485 to 0.501).
# - **Stress, PD30 of profile B.** With $k = 3000$ the pattern is the one of A (`S2` to `S5` down by 4% to 9%, `S6` up by 3%). With the empirical estimator and with wallets as periods every state moves up or stays, and the largest change of the table is `S6`: 0.762 to 0.847 and 0.716 to 0.789, on a row with very few transitions.
# - **Reading rule.** No cell is flagged: 0 of the 59 cells with an interval move by more than half the width of their production wallet interval. The closest one is `S4` of profile A with $k = 3000$, whose change (0.0095) is 98.5% of that half-width (0.0096); the production intervals of profile A in stress are narrow, so the margin is small.
# - **What it does not say.** The ECL is not recomputed. The wallets removed were liquidated the day before the window opens and several are liquidated again inside it, so production counts as first arrivals some events that are second liquidations of the same position. Whether the window should start by applying the rule is a decision about the definition of the cohort; nothing is changed here.

# %% [markdown]
# ### 17.10 Sensitivity: calibration windows ending one to three days before t
#
# **Question.** How much does the PD30 depend on the last days of the calibration window? In the stress scenario the last interval of the window, $t-1 \to t$, holds the `liquidationCall` events dated 2024-08-04, which are before the valuation instant; the question is what the PD30 would be if the window ended one to three days earlier.
#
# **Design (fixed beforehand).** For each end $s \in \{t-3, t-2, t-1, t\}$ the three estimators of the notebook are calibrated on the window $[s-30, s]$ with the labels up to $s$, in their production form (no pseudo-count), through `production_form_matrices(s)` of Section 17.7: the empirical matrix, credibility with the common $k = 3000$ and Bühlmann-Straub with wallets as periods. Nothing is re-implemented: it is the same chain and the same builders, applied to another origin. The case $s = t$ is production and is asserted to reproduce the production PD30 of the three estimators. Every input is dated at or before $s \le t$, so nothing after the valuation instant is read, and production is not changed. It is a sensitivity of the **window**, not of the last days alone: the shifted window drops its last days but adds earlier ones, so a change mixes both effects. For each segment and window the cell also reports the transitions into `S7` inside the window and how many of them have origin day $s-1$ (the last interval), counted from the same transitions that feed the matrices.
#
# **Output.** `shifted_window_pd_df`, exported in Section 18 as `markov_shifted_window_pd_not_for_prod.csv`; the cell prints the PD30 by segment, estimator and state against the window end, and the figure draws it for the credibility estimators.

# %%
SHIFTED_WINDOW_OFFSETS = (3, 2, 1, 0)  # days before t of the last day s of the window; 0 is production
SHIFTED_WINDOW_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
SHIFTED_WINDOW_COLUMNS = [
    "scenario", "profile", "estimator", "window_end_offset", "window_first_date", "window_last_date", "state", "pd30",
    "n_s7_arrivals_window", "n_s7_arrivals_last_interval",
]  # fmt: skip


def window_s7_arrivals(origin_day: int) -> np.ndarray:
    """Transitions into S7 of the window [s - 30, s] by scenario and class, shape (N_SCENARIOS, C, 2): all of them and those with origin day s - 1.

    Same transitions as ``production_form_matrices(origin_day)`` (``class_window_transitions`` and ``encode_class_transitions``) and the
    same rule as ``estimation_arrays`` (origin day below ``origin_day``); the totals are checked against the counts of that function.
    """
    coded = encode_class_transitions(class_window_transitions(origin_day - OOS_WINDOW, origin_day, origin_day))
    used = coded["day"] < origin_day
    assert not used.any() or int(coded["day"][used].max()) < origin_day <= T_IDX, "A transition from the origin day or later."
    arrival = used & (coded["target"] == S7_STATE_IDX)
    last_interval = arrival & (coded["day"] == origin_day - 1)
    out = np.zeros((N_SCENARIOS, N_CLASSES, 2), dtype=np.int64)
    np.add.at(out[..., 0], (coded["scenario"][arrival], coded["cls"][arrival]), 1)
    np.add.at(out[..., 1], (coded["scenario"][last_interval], coded["cls"][last_interval]), 1)
    counts_s = estimation_arrays(coded, origin_day)[0]
    assert np.array_equal(out[..., 0], counts_s[..., S7_STATE_IDX].sum(axis=-1).astype(np.int64)), "The arrivals at S7 differ from the counts of the estimation arrays."
    return out


shifted_window_rows = []
shifted_window_arrivals = {}
for _offset in SHIFTED_WINDOW_OFFSETS:
    _origin = T_IDX - _offset
    assert _origin <= T_IDX and _origin - OOS_WINDOW >= 0
    _pd30 = _pd30_of_matrices(production_form_matrices(_origin))
    _arrivals = window_s7_arrivals(_origin)
    shifted_window_arrivals[_offset] = _arrivals
    for _scenario_code, (_scenario_key, _scenario_label) in enumerate(SCENARIO_KEYS):
        _first_date = (DAY0_DATE[_scenario_key] + pd.Timedelta(_origin - OOS_WINDOW, unit="D")).strftime(DATE_FORMAT)
        _last_date = (DAY0_DATE[_scenario_key] + pd.Timedelta(_origin, unit="D")).strftime(DATE_FORMAT)
        for _profile in PROFILE_KEYS:
            _c = CLASS_INDEX[_profile]
            if _offset == 0:  # s = t is production: the PD30 of the three estimators and the arrivals of the production transitions
                assert np.allclose(_pd30["empirical"][_scenario_code, _c], empirical_P30[(_scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
                assert np.allclose(_pd30["k=3000"][_scenario_code, _c], cred_P30[("k3000", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
                assert np.allclose(_pd30["BS_wallets"][_scenario_code, _c], cred_P30[("wallets", _scenario_label, _profile)]["S7"].to_numpy(), rtol=0.0, atol=1e-12)
                _production = CLASS_TRANSITIONS[(_scenario_label, _profile)]
                assert int((_production["next_state"] == "S7").sum()) == int(_arrivals[_scenario_code, _c, 0]), f"{_scenario_label} | {_profile}: arrivals at S7 differ from production."
                assert int(((_production["next_state"] == "S7") & (_production["day"] == T_IDX - 1)).sum()) == int(_arrivals[_scenario_code, _c, 1])
            for _estimator in SHIFTED_WINDOW_ESTIMATORS:
                for _state in TRANSIENT_STATES:
                    shifted_window_rows.append(
                        {
                            "scenario": _scenario_label, "profile": _profile, "estimator": _estimator, "window_end_offset": _offset,
                            "window_first_date": _first_date, "window_last_date": _last_date, "state": _state,
                            "pd30": float(_pd30[_estimator][_scenario_code, _c, STATE_INDEX[_state]]),
                            "n_s7_arrivals_window": int(_arrivals[_scenario_code, _c, 0]), "n_s7_arrivals_last_interval": int(_arrivals[_scenario_code, _c, 1]),
                        }
                    )  # fmt: skip
shifted_window_pd_df = pd.DataFrame(shifted_window_rows)[SHIFTED_WINDOW_COLUMNS]
assert shifted_window_pd_df["pd30"].between(0.0, 1.0 + STOCHASTIC_TOLERANCE).all()
print("Checks passed: the window ending on t reproduces the production PD30 of the three estimators and the production arrivals at S7; no input is dated after the window end.")

_offset_labels = {offset: "t" if offset == 0 else f"t-{offset}" for offset in SHIFTED_WINDOW_OFFSETS}
_arrival_view = (
    shifted_window_pd_df.drop_duplicates(["scenario", "profile", "window_end_offset"])
    .assign(window_end=lambda frame: frame["window_end_offset"].map(_offset_labels))
    .loc[:, ["scenario", "profile", "window_end", "window_first_date", "window_last_date", "n_s7_arrivals_window", "n_s7_arrivals_last_interval"]]
    .reset_index(drop=True)
)  # fmt: skip
print("Transitions into S7 inside each window, and those of its last interval (origin day s-1):")
display(_arrival_view)

_pd_view = shifted_window_pd_df.pivot(index=["scenario", "profile", "estimator", "state"], columns="window_end_offset", values="pd30")
_pd_view = _pd_view.reindex(
    pd.MultiIndex.from_product([SCENARIO_LABELS, PROFILE_KEYS, SHIFTED_WINDOW_ESTIMATORS, TRANSIENT_STATES], names=["scenario", "profile", "estimator", "state"])
)[list(SHIFTED_WINDOW_OFFSETS)].rename(columns=_offset_labels)  # fmt: skip
_pd_view.columns.name = "window end"
print("PD30 by origin state for the window [s-30, s], s from t-3 to t (t is production):")
display(_pd_view.round(6))

# %%
SHIFTED_WINDOW_STATE_COLORS = dict(zip(TRANSIENT_STATES, ["#2a78d6", "#eb6834", "#2a9d6e", "#8c5bc7", "#c9a227"]))
SHIFTED_WINDOW_LINESTYLES = {"k=3000": "-", "BS_wallets": "--"}
_x_positions = np.arange(len(SHIFTED_WINDOW_OFFSETS))
fig, axes = plt.subplots(len(SCENARIO_KEYS), len(PROFILE_KEYS), figsize=(13, 9), sharex=True)
for ax, (scenario_key, profile) in zip(axes.ravel(), SEGMENTS):
    for estimator, linestyle in SHIFTED_WINDOW_LINESTYLES.items():
        for state in TRANSIENT_STATES:
            curve = shifted_window_pd_df.loc[
                (shifted_window_pd_df["scenario"] == SCENARIO_LABEL[scenario_key]) & (shifted_window_pd_df["profile"] == profile)
                & (shifted_window_pd_df["estimator"] == estimator) & (shifted_window_pd_df["state"] == state)
            ].set_index("window_end_offset").reindex(list(SHIFTED_WINDOW_OFFSETS))  # fmt: skip
            ax.plot(_x_positions, curve["pd30"], color=SHIFTED_WINDOW_STATE_COLORS[state], linestyle=linestyle, marker="o", markersize=4)
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xticks(_x_positions)
    ax.set_xticklabels([_offset_labels[offset] for offset in SHIFTED_WINDOW_OFFSETS])
    ax.set_title(f"{SCENARIO_LABEL[scenario_key]} | {PROFILE_TITLES[profile]}")
    ax.set_xlabel("End of the calibration window (days before t)")
    ax.set_ylabel(f"{HORIZON_DAYS}-day PD (symlog)")
_handles = [plt.Line2D([], [], color=SHIFTED_WINDOW_STATE_COLORS[state], label=f"origin {state}") for state in TRANSIENT_STATES]
_handles += [plt.Line2D([], [], color="black", linestyle=linestyle, label=estimator) for estimator, linestyle in SHIFTED_WINDOW_LINESTYLES.items()]
fig.legend(handles=_handles, loc="lower center", ncol=len(_handles), fontsize=9)
fig.suptitle("PD30 by origin state for calibration windows ending one to three days before t (t = production)", fontsize=14)
fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
plt.show()

# %% [markdown]
# **Reading of 17.10** (full run on the production data, run of 2026-11-15; the numbers change if the data change). Every window ends at or before $t$, so nothing here reads information after the valuation instant.
#
# - **Stress A.** The production window holds 171 transitions into `S7`, 118 of them in its last interval (the calls dated 2024-08-04). The window ending at $t-1$ drops that interval but starts one day earlier, with the interval of the calls dated 2024-07-05, the concentrated day of Section 17.7; it holds 134 arrivals (10 in its own last interval). With $k = 3000$ the PD30 falls by 28% to 41% in `S2`-`S5` (`S2`: 0.0109 to 0.0065; `S5`: 0.2085 to 0.1493) and barely moves in `S6` (0.452 to 0.442). The windows ending at $t-2$ and $t-3$ also give a lower PD30 in `S2`-`S5` (`S5`: 0.184 and 0.158) and an `S6` between 0.48 and 0.50. The wallets estimator moves the same way (`S5`: 0.233 to 0.153).
# - **Stress B** goes the other way: the windows ending before $t$ hold 22 to 24 arrivals against 13, and the PD30 of `S6` with $k = 3000$ rises from 0.428 to between 0.448 and 0.508.
# - **Baseline.** Every window holds 16 to 19 arrivals for A and at most one for B; the PD30 with $k = 3000$ moves by less than a quarter (`S6` of A between 0.140 and 0.163).
#
# The stress PD does not rest on 2024-08-04 alone: any 30-day window that ends near $t$ contains one or two days of mass liquidations, and the homogeneous chain spreads them over the whole month. The level of the stress PD is a property of the window (the limitation of Section 17.7), not a dating problem.

# %% [markdown]
# ### 17.11 Simple empirical benchmark
#
# **Question.** Does the 30-day PD of the chain forecast the arrivals at `S7` better than a frequency counted directly on the previous 30 days, with no matrix and no credibility? The benchmark answers it at the same pseudo-valuation as Section 17.7 ($s = t-30$) with the same cohort, the same outcome definitions and only information dated up to $s$. It is descriptive and selects nothing: the estimators of the chain stay side by side.
#
# **Reference (definition).** Take the wallets that are A or B on the snapshot of $t-60$ (day 0) and are not in `S7` on that day, by segment (scenario $\times$ profile). The labels that decide the wallet's profile are those of $[t-60, t-30]$, the same rule as the chain of 17.7 at $s$: they are dated up to $s$. Follow each wallet over $(t-60, t-30]$ with the rules of Section 8: its current spell either arrives at `S7` (first absorption by $HF \le 1$ or by a `liquidationCall`) or does not. A spell that ends in `S1`, leaves the filter or is still transient on $t-30$ counts as a non-event: the reference is the observed frequency of the first arrival at `S7` in 30 days, the quantity that the PD30 of the chain estimates. For each origin state $i \in \{S2, \dots, S6\}$ on $t-60$,
#
# $$
# \hat{p}_i = \frac{n_{i,S7}}{n_i},
# $$
#
# with $n_i$ the wallets of the segment that start in $i$ and $n_{i,S7}$ those that arrive at `S7`. **An empty state** ($n_i = 0$) takes the Jeffreys value $(n_{i,S7} + 0.5)/(n_i + 1) = 0.5$ (`first_arrival_frequency_by_state`, a pure function with its own test in `tests/test_benchmark_30d.py`); a state with wallets and no event keeps its observed 0.
#
# **Application.** Each wallet of the pre-registered cohort of 17.7 (A or B on $s = t-30$ by the labels up to $s$, in the filter, not in `S7`) gets the reference of its segment and its state on $s$. Its outcome is the one of 17.7 over $(s, s+30]$, that is up to the snapshot of $t$, under the chain definition (first absorption of the spell inside the filter) and under the followed definition of 9.6. Nothing dated after $s$ enters the reference, and the outcome stretch ends on $t$: **nothing dated after $t$ is read**.
#
# **Comparison.** For the benchmark and for the three estimators of 17.7 (the credibility ones, $k = 3000$ and Bühlmann-Straub with wallets as periods, are the two that are reported; the empirical matrix is shown as a reference), the PD30 of the wallet is $[\mathbf{P}^{30}]_{i_w, S7}$ with $\mathbf{P}$ calibrated on $[t-60, t-30]$ in its production form. The table gives the **expected** arrivals ($\sum_w p_w$) against the **observed** ones, and the **mean Brier score** $(p - y)^2$ (lower is better) and the **mean binary log score** $y \ln p + (1-y)\ln(1-p)$ (higher is better) **per wallet** with their standard errors, $\text{sd}/\sqrt{n}$. A probability of exactly 0 (a state without events in the reference, or an empty row of the empirical matrix) is floored at $10^{-9}$ for the log score only; the number of floored wallets is reported (`n_floored`). The paired difference is (estimator minus benchmark) wallet by wallet, with its own standard error. The wallets of a scenario share the shocks of the period, so the standard errors treat them as independent and are **indicative only** (as the interval of 17.7).
#
# **Limits.** One origin and two scenarios; the evaluated stretch $(t-30, t]$ is the production calibration window, so it is not independent of the choices of $W$ and $k$; the reference has few wallets in the thin segments (baseline B), where the Jeffreys value 0.5 for an empty state is far above any plausible PD and does not matter only because no wallet starts there. Nothing here selects an estimator.
#
# **Protocol of the final test (written here, not run).** At the valuation $t$, with the information up to $t$: (1) the reference frequency by segment and origin state is counted on the cohort of the snapshot of $t-30$ followed over $(t-30, t]$, with exactly the definition above; (2) it is applied, with no re-fitting, to the valuation cohort (wallets in the filter on $t$ and not in `S7` on $t$, state as observed on $t$); (3) the outcome is the first arrival at `S7` over $(t, t+30]$ under the chain and followed definitions, read from the out-of-time columns of the cohort export of Section 18; (4) the tables of this section are produced with the same functions: expected and observed arrivals and the Brier and log scores per wallet with their standard errors, for the benchmark and for the estimators of production, with the paired differences. The reference, the definitions and the scores are fixed by this section before the outcome stretch is read.
#
# **Output.** `benchmark_30d_df`, exported in Section 18 as `markov_benchmark_30d_not_for_prod.csv` in long format (`row_type` is `reference_frequency`, one row per scenario, profile and state, with `n_cohort` = wallets of the state on $t-60$, `n_events` = arrivals and `expected` = the frequency; `score`, one row per scope, outcome and method; or `paired_difference`, estimator minus benchmark). `scenario = profile = all` pools the four segments.

# %%
BENCHMARK_REFERENCE_FIRST_DAY = CAL30_ORIGIN - OOS_WINDOW  # t - 60: the cohort of the reference
BENCHMARK_REFERENCE_LAST_DAY = CAL30_ORIGIN  # t - 30: end of the stretch followed by the reference, the pseudo-valuation
BENCHMARK_METHODS = ["benchmark"] + CAL30_ESTIMATORS
BENCHMARK_SCORE_FLOOR = 1e-9  # probabilities below this are floored in the log score only
BENCHMARK_COLUMNS = [
    "scenario", "profile", "state", "outcome", "row_type", "method", "n_cohort", "n_events", "expected",
    "mean_log_score", "se_log_score", "mean_brier", "se_brier", "n_floored",
]  # fmt: skip


def first_arrival_frequency_by_state(origin_state, arrived, states: list[str], pseudo_count: float = 0.5) -> dict[str, dict[str, float]]:
    """Observed frequency of the first arrival at S7 by origin state; an empty state takes the Jeffreys value (n_S7 + c) / (n + 2c).

    ``origin_state`` is the state of each wallet on the origin day and ``arrived`` whether its spell reaches S7 inside the horizon
    (S1, a filter exit and a still-transient wallet are all ``False``). For a state with wallets the frequency is ``n_S7 / n`` (0 if
    there is no event); only an empty state is smoothed, with ``pseudo_count`` = 0.5 giving ``(n_S7 + 0.5) / (n + 1)``.
    Returns, for every state of ``states``, ``n``, ``n_events``, ``frequency`` and ``smoothed`` (1.0 for an empty state).
    """
    origin_state = np.asarray(origin_state, dtype=object)
    arrived = np.asarray(arrived, dtype=bool)
    if origin_state.shape != arrived.shape:
        raise ValueError("origin_state and arrived must have the same shape.")
    unknown = set(origin_state.tolist()) - set(states)
    if unknown:
        raise ValueError(f"States outside the reference states: {sorted(unknown)}.")
    out = {}
    for state in states:
        in_state = origin_state == state
        n, n_events = int(in_state.sum()), int((in_state & arrived).sum())
        empty = n == 0
        frequency = (n_events + pseudo_count) / (n + 2.0 * pseudo_count) if empty else n_events / n
        out[state] = {"n": n, "n_events": n_events, "frequency": float(frequency), "smoothed": float(empty)}
    return out


def reference_probabilities(frequency: dict[str, dict[str, float]], wallet_states) -> np.ndarray:
    """Reference probability of each wallet: the frequency of its origin state."""
    return np.array([frequency[state]["frequency"] for state in wallet_states], dtype=np.float64)


def binary_scores_per_wallet(p, y, floor: float = 1e-9) -> dict[str, float]:
    """Expected and observed events, mean binary log score and mean Brier score per wallet, with standard errors sd / sqrt(n).

    The log score y ln p + (1 - y) ln(1 - p) (higher is better) floors p to [floor, 1 - floor]; ``n_floored`` counts the wallets
    touched. The Brier score (p - y)^2 (lower is better) uses p as it is. ``y`` must be 0 or 1 and ``p`` inside [0, 1].
    """
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("p and y must be one-dimensional arrays of the same length.")
    if not np.isin(y, (0.0, 1.0)).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("y must be 0 or 1 and p inside [0, 1].")
    n = len(p)
    clipped = np.clip(p, floor, 1.0 - floor)
    log_score = y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped)
    brier = (p - y) ** 2
    se = (lambda values: float(values.std(ddof=1) / np.sqrt(n))) if n > 1 else (lambda values: float("nan"))
    return {
        "n": n, "n_events": float(y.sum()), "expected": float(p.sum()),
        "mean_log_score": float(log_score.mean()) if n else float("nan"), "se_log_score": se(log_score),
        "mean_brier": float(brier.mean()) if n else float("nan"), "se_brier": se(brier),
        "n_floored": int(((p < floor) | (p > 1.0 - floor)).sum()),
    }  # fmt: skip


def paired_score_difference(p_method, p_reference, y, floor: float = 1e-9) -> dict[str, float]:
    """Mean per-wallet difference (method minus reference) of the log score and of the Brier score, with paired standard errors."""
    p_method, p_reference, y = (np.asarray(values, dtype=np.float64) for values in (p_method, p_reference, y))
    if not (p_method.shape == p_reference.shape == y.shape) or y.ndim != 1:
        raise ValueError("The probabilities and the outcomes must be one-dimensional arrays of the same length.")
    n = len(y)

    def per_wallet(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clipped = np.clip(p, floor, 1.0 - floor)
        return y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped), (p - y) ** 2

    log_m, brier_m = per_wallet(p_method)
    log_r, brier_r = per_wallet(p_reference)
    diff_log, diff_brier = log_m - log_r, brier_m - brier_r
    se = (lambda values: float(values.std(ddof=1) / np.sqrt(n))) if n > 1 else (lambda values: float("nan"))
    return {
        "n": n, "n_events": float(y.sum()), "expected": float(p_method.sum() - p_reference.sum()),
        "mean_log_score": float(diff_log.mean()) if n else float("nan"), "se_log_score": se(diff_log),
        "mean_brier": float(diff_brier.mean()) if n else float("nan"), "se_brier": se(diff_brier),
        "n_floored": 0,
    }  # fmt: skip


def benchmark_reference_cohort(first_day: int, last_day: int) -> pd.DataFrame:
    """A and B wallets in the filter on ``first_day`` and not in S7 that day, with the arrival at S7 of their spell in (first_day, last_day].

    Labels, states and arrivals use only the days [first_day, last_day]; ``last_day`` is at most the pseudo-valuation t - 30, so no
    snapshot or event after it is read. Columns: ``scenario``, ``profile``, ``wid``, ``state`` (on ``first_day``) and ``arrived``.
    """
    assert first_day >= 0 and last_day <= CAL30_ORIGIN, "The reference may only use days up to the pseudo-valuation t - 30."
    window = selection_panel.loc[selection_panel["day"].between(first_day, last_day)]
    assert window.empty or int(window["day"].max()) <= CAL30_ORIGIN, "A panel day after the pseudo-valuation."
    pure, _ = drop_hybrid_wallets(window, first_day, last_day)  # labels of [first_day, last_day] only
    traj = run_chain(pure, first_day, last_day, full_summary=False)["traj"]
    events = traj["events"].loc[lambda frame: frame["landing"] <= last_day]
    assert events.empty or int(events["landing"].max()) <= last_day, "An arrival after the end of the reference stretch."
    first_obs = traj["obs"].loc[traj["obs"]["day"] == first_day].reset_index(drop=True)
    base = first_obs.loc[first_obs["state"] != "S7", ["scenario", "profile", "wid", "sid", "state"]].reset_index(drop=True)
    first_after = first_absorption(events, first_day + 1, last_day).reindex(base["sid"])
    base["arrived"] = first_after["type"].fillna("").astype(str).str.startswith("S7").to_numpy()
    return base.drop(columns="sid")


reference_cohort = benchmark_reference_cohort(BENCHMARK_REFERENCE_FIRST_DAY, BENCHMARK_REFERENCE_LAST_DAY)
reference_frequency = {}
benchmark_rows = []
for scenario_key, profile in SEGMENTS:
    block = reference_cohort.loc[(reference_cohort["scenario"] == scenario_key) & (reference_cohort["profile"] == profile)]
    frequency = first_arrival_frequency_by_state(block["state"].to_numpy(), block["arrived"].to_numpy(), TRANSIENT_STATES)
    reference_frequency[(scenario_key, profile)] = frequency
    for state in TRANSIENT_STATES:
        benchmark_rows.append(
            {
                "scenario": SCENARIO_LABEL[scenario_key], "profile": profile, "state": state, "outcome": "chain", "row_type": "reference_frequency",
                "method": "benchmark", "n_cohort": frequency[state]["n"], "n_events": frequency[state]["n_events"], "expected": frequency[state]["frequency"],
                "mean_log_score": np.nan, "se_log_score": np.nan, "mean_brier": np.nan, "se_brier": np.nan, "n_floored": 0,
            }
        )  # fmt: skip

print(f"Reference of the benchmark: cohort of the snapshot of t-{T_IDX - BENCHMARK_REFERENCE_FIRST_DAY}, followed over (t-{T_IDX - BENCHMARK_REFERENCE_FIRST_DAY}, t-{T_IDX - BENCHMARK_REFERENCE_LAST_DAY}] (labels of the same stretch).")
reference_view = pd.DataFrame([r for r in benchmark_rows if r["row_type"] == "reference_frequency"])
display(
    reference_view.pivot(index=["scenario", "profile"], columns="state", values="expected")[TRANSIENT_STATES].round(4)
    .join(reference_view.pivot(index=["scenario", "profile"], columns="state", values="n_cohort")[TRANSIENT_STATES].add_prefix("n "))
    .join(reference_view.pivot(index=["scenario", "profile"], columns="state", values="n_events")[TRANSIENT_STATES].add_prefix("events "))
)  # fmt: skip

# The pre-registered cohort of 17.7 at s = t - 30 and the PD30 of each method for each wallet.
benchmark_cohort = CAL30["cohort"]
assert CAL30["counts"]["first_arrival_only"] == 0, "The benchmark uses the pre-registered cohort of 17.7."
benchmark_wallets = []
for scenario_key, profile in SEGMENTS:
    block = benchmark_cohort.loc[(benchmark_cohort["scenario"] == scenario_key) & (benchmark_cohort["profile"] == profile)]
    wallet_states = block["state"].to_numpy()
    state_idx = block["state"].map(STATE_INDEX).to_numpy(dtype=np.int64)
    part = pd.DataFrame({"scenario": scenario_key, "profile": profile, "state": wallet_states})
    part["p_benchmark"] = reference_probabilities(reference_frequency[(scenario_key, profile)], wallet_states)
    for estimator in CAL30_ESTIMATORS:
        daily = CAL30["matrices"][estimator][SCENARIO_CODE[scenario_key], CLASS_CODE[profile]]
        part[f"p_{estimator}"] = project_horizon(daily, HORIZON_DAYS)[state_idx, S7_STATE_IDX]
    for outcome in CAL30_OUTCOMES:
        part[f"y_{outcome}"] = (block[f"{outcome}_event"] == "S7").to_numpy().astype(np.int64)
    benchmark_wallets.append(part)
    # The expected arrivals of the chain reproduce the 30-day table of 17.7 (a cross-check of the PD30 used here).
    for estimator in CAL30_ESTIMATORS:
        row = calibration_30d_df.loc[
            (calibration_30d_df["scenario"] == SCENARIO_LABEL[scenario_key]) & (calibration_30d_df["profile"] == profile) & (calibration_30d_df["estimator"] == estimator)
            & (calibration_30d_df["event"] == "S7") & (calibration_30d_df["outcome"] == "chain") & (calibration_30d_df["cohort_rule"] == "pre_registered") & (calibration_30d_df["tau"] == HORIZON_DAYS)
        ]  # fmt: skip
        assert len(row) == 1 and np.isclose(float(part[f"p_{estimator}"].sum()), float(row["expected"].iloc[0]), rtol=1e-9, atol=1e-9), "The PD30 does not reproduce the expected arrivals of 17.7."
benchmark_wallets_df = pd.concat(benchmark_wallets, ignore_index=True)

for outcome in CAL30_OUTCOMES:
    scopes = [(SCENARIO_LABEL[scenario_key], profile, (benchmark_wallets_df["scenario"] == scenario_key) & (benchmark_wallets_df["profile"] == profile)) for scenario_key, profile in SEGMENTS]
    scopes.append(("all", "all", pd.Series(True, index=benchmark_wallets_df.index)))
    for scenario_label, profile, mask in scopes:
        block = benchmark_wallets_df.loc[mask]
        y = block[f"y_{outcome}"].to_numpy()
        for method in BENCHMARK_METHODS:
            scores = binary_scores_per_wallet(block[f"p_{method}"].to_numpy(), y, BENCHMARK_SCORE_FLOOR)
            benchmark_rows.append({"scenario": scenario_label, "profile": profile, "state": "all", "outcome": outcome, "row_type": "score", "method": method,
                                   "n_cohort": scores["n"], "n_events": scores["n_events"], **{key: scores[key] for key in ("expected", "mean_log_score", "se_log_score", "mean_brier", "se_brier", "n_floored")}})  # fmt: skip
        for method in CAL30_ESTIMATORS:
            diff = paired_score_difference(block[f"p_{method}"].to_numpy(), block["p_benchmark"].to_numpy(), y, BENCHMARK_SCORE_FLOOR)
            benchmark_rows.append({"scenario": scenario_label, "profile": profile, "state": "all", "outcome": outcome, "row_type": "paired_difference", "method": method,
                                   "n_cohort": diff["n"], "n_events": diff["n_events"], **{key: diff[key] for key in ("expected", "mean_log_score", "se_log_score", "mean_brier", "se_brier", "n_floored")}})  # fmt: skip
benchmark_30d_df = pd.DataFrame(benchmark_rows)[BENCHMARK_COLUMNS]
assert not benchmark_30d_df.duplicated(["scenario", "profile", "state", "outcome", "row_type", "method"]).any()

benchmark_view = benchmark_30d_df.loc[benchmark_30d_df["row_type"] == "score"].copy()
benchmark_view["method"] = pd.Categorical(benchmark_view["method"], BENCHMARK_METHODS, ordered=True)
for outcome in CAL30_OUTCOMES:
    print(f"Benchmark against the chain at 30 days, arrivals at S7 over (t-30, t], outcome = {outcome} (log score: higher is better; Brier: lower is better; standard errors indicative):")
    display(
        benchmark_view.loc[benchmark_view["outcome"] == outcome]
        .sort_values(["scenario", "profile", "method"])
        .set_index(["scenario", "profile", "method"])[["n_cohort", "n_events", "expected", "mean_brier", "se_brier", "mean_log_score", "se_log_score", "n_floored"]]
        .round(4)
    )  # fmt: skip
print("Paired difference, estimator minus benchmark, per wallet (negative Brier and positive log score favour the estimator), outcome = chain:")
display(
    benchmark_30d_df.loc[(benchmark_30d_df["row_type"] == "paired_difference") & (benchmark_30d_df["outcome"] == "chain")]
    .set_index(["scenario", "profile", "method"])[["mean_brier", "se_brier", "mean_log_score", "se_log_score"]].round(4)
)  # fmt: skip

# %% [markdown]
# **Reading of 17.11.** The tables above compare, on the same wallets and the same outcomes as 17.7, the PD30 of the chain with a frequency counted on the previous 30 days (`expected` against `n_events`; `mean_brier` and `mean_log_score` per wallet with standard errors; the paired rows give estimator minus benchmark). A difference smaller than about two standard errors is not distinguishable from zero here, and the standard errors ignore the common shocks of the period. The benchmark is a bar for the chain to clear, not a competing model: if a matrix that estimates a whole chain does not forecast the 30-day arrivals better than a frequency, the extra structure has to be justified by the other uses of the matrix (the PD at each state at the valuation, the credibility across classes). The figures of a full run are read in the log of the run; they are not written here because the numbers change with the data.

# %% [markdown]
# # Part G. Export and summary
#
# ## 18. Export of segment parameters, wallet cohorts and credibility results (not for production)
#
# One export step writes eleven files to `data/02_interim/` (to `data/sample/02_interim/` in a sample run). The previous `notebook_export_*` files are left untouched.
#
# **1. `markov_segment_params_not_for_prod.csv`.** One row per `(scenario, profile, current_state)`: the transition counts `n_S1..n_S7` (Section 10.2), the full row of $\mathbf{P}^{30}$ (`p30_S1..p30_S7`, from the Section 10 matrices), the 30-day PD `pd30_point` with its wallet-bootstrap interval `pd30_ci_low` / `pd30_ci_high` (Section 11.2), `min_debt_usd`, `row_depth` (the number of transitions behind the row) and `row_empty`. Rows of `S1` and `S7` are identity by definition. A transient state without observed transitions has no estimate: `row_empty` is `True` and its `p30_*` and `pd30_*` are left empty (the cell prints a warning that lists them).
#
# **2. `markov_wallet_cohorts_not_for_prod.csv`.** One row per wallet and cohort (`cohort`):
#
# - `day1`: the wallets observed on $t-30$ (no late entrants), with the state, Health Factor, EAD (`total_debt_usd`) and collateral of that day, and the calibration outcome at $t$: `final_state`, `event_date`, `exit_reason`. This is the cohort of the in-sample backtest.
# - `valuation`: the wallets observed on $t$, with their state **as observed that day** (no forward fill). `is_late_entrant` marks wallets whose spell did not start on $t-30$ (they entered later, or re-entered after a repayment). For the out-of-time backtest each row also carries `oot_outcome` (`S7`, `S1`, `transient` or `censored`) and `oot_event_date`, from the days $(t, t+30]$ with the rules of Section 8: the first absorption wins; a wallet still in the filter on $t+30$ is `transient`; one that left the filter and never came back is `censored`; a wallet already in `S7` on $t$ keeps `S7` with `oot_event_date = t`.
#
# Collateral is split by asset group (`eth_core_usd` includes the ETH liquid staking tokens, `wbtc_usd`, `uni_usd`, `link_usd`, `stable_usd`) and summarised by the collateral-weighted `lt_w` and `lb_w`. For every `S7` entry linked to a row, `s7_trigger` gives its trigger (`hf` or `liquidation_call`), `hf_at_s7_entry` the Health Factor of the entry day, and `days_s7_to_liquidation` the days from the first snapshot with $HF \le 1$ to the first `liquidationCall`. If the entry was triggered by a `liquidationCall` and the snapshot $HF$ of that day is above 1 (the liquidation already restored it), `hf_at_s7_entry` takes the $HF$ of the previous day's snapshot and `hf_at_s7_entry_prev_day` is `True`. A `liquidationCall` entry has no snapshot with $HF \le 1$ (crossing and liquidation fall in the same daily interval), so its `days_s7_to_liquidation` is 0; for an `hf` entry it is `NaN` when no liquidation follows within the window. **Use of the trigger downstream:** the previous-day $HF$ of a `liquidation_call` entry is above 1 by construction, so the LGD module should treat those entries with $HF_{entry} = 1$ (the Health Factor at the moment of the liquidation) and keep the observed $HF$ for `hf` entries.
#
# **Four columns appended at the end of file 2 (Section 9.6, the day-1 cohort followed outside the profile filter).** The existing columns and the row order are unchanged. `followed_final_state` (text): the state of the wallet at the end of its follow-up; for the day-1 wallets that left the filter (`exit_reason = censored_filter_exit`) it is the followed outcome up to the snapshot of $t$: `S7`, `S1`, the Health Factor state of an open wallet on $t$ (`S2`-`S6`), `hf_le_1_dust` (open with $HF \le 1$ and a debt below the minimum), `open_debt_below_1` (open with a debt below USD 1) or `unobserved` (gone from the snapshots without a `repay`); for the other day-1 wallets it repeats `final_state`. `followed_event_date` (text, `YYYY-MM-DD`): the date of the arrival at `S7` or `S1`, the date of $t$ for an open wallet, or the date of the last snapshot seen for `unobserved`; for the other day-1 wallets it repeats `event_date`. `followed_s7_trigger` (text): `hf` or `liquidation_call` when `followed_final_state = S7`, empty otherwise (for the day-1 wallets that did not leave the filter it repeats `s7_trigger`). `filter_exit_cause` (text): for the leavers, the first reason that applies at the first snapshot outside the filter (`out_of_snapshot`, `debt_below_min`, `debt_not_100pct_stable`, `other_profile_label`, `collateral_mix`); empty for the other day-1 wallets. All four are empty on the rows of the `valuation` cohort. `validate_followed_columns` checks them before the write and after the round trip.
#
# **3. `markov_credibility_not_for_prod.csv`.** One row per `(scenario, class, state)` with the class in `ACTIVE_CLASSES` (A, B and the auxiliary classes; `role` is `profile` or `auxiliary`) and the origin state S2-S6: the exposure `n` (transitions from the state), the Bühlmann-Straub variance components of the row (`epv`, `vhm`, `vhm_nonpositive`), the credibility constant `k` with its source `k_source` (`SELECTED_K_SOURCE`, Sections 16-17: `bs` or `oos`) and the credibility factor `z`; the daily row of the empirical matrix of the class (`p_emp_S1..p_emp_S7`, empty where `n` is 0), of the collective (`p_col_S1..p_col_S7`, the same for every class of the scenario) and of the credibility matrix (`p_cred_S1..p_cred_S7`); and the 30-day PD of the empirical and of the credibility matrix (`pd30_emp`, `pd30_cred`) with the 95% wallet-bootstrap interval of the latter (`pd30_cred_lo`, `pd30_cred_hi`, the bootstrap that re-estimates $k$). It is written by a separate cell after the two files above, which are not touched; `validate_credibility_table` checks the column set, that the probabilities are in $[0, 1]$ and that the rows sum to 1, before and after the exact round trip.
#
# Before writing, the cell checks the tables; after writing, both files are read back to confirm an exact round trip, and $\mathbf{N}$, $\mathbf{P}^{30}$, the intervals and the `exit_reason` counts are recomputed from the files and compared with the values in memory.

# %%
SEGMENT_COLUMNS = (
    ["scenario", "profile", "current_state"]
    + [f"n_{state}" for state in STATE_ORDER]
    + [f"p30_{state}" for state in STATE_ORDER]
    + ["pd30_point", "pd30_ci_low", "pd30_ci_high", "min_debt_usd", "row_depth", "row_empty"]
)
COHORT_COLUMNS = [
    "scenario", "profile", "user_id", "cohort", "date", "state", "health_factor", "total_debt_usd",
    "total_collateral_usd", "eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd", "lt_w", "lb_w",
    "is_late_entrant", "final_state", "event_date", "exit_reason", "s7_trigger", "hf_at_s7_entry",
    "hf_at_s7_entry_prev_day", "days_s7_to_liquidation", "oot_outcome", "oot_event_date",
    "lb_eth_core", "lb_wbtc", "lb_uni", "lb_link", "lb_stable",
]  # fmt: skip
LB_GROUP_COLUMNS = ["eth_core", "wbtc", "uni", "link", "stable"]  # the collateral groups of the cohort export (the A and B wallets hold no other group)


def build_segment_params_table() -> pd.DataFrame:
    """Stack N, P^30 and the bootstrap interval of every regime, profile and origin state."""
    rows = []
    for scenario_key, scenario_label in SCENARIO_KEYS:
        for profile in PROFILE_KEYS:
            counts_n = empirical_N[(scenario_label, profile)]
            horizon_p = empirical_P30[(scenario_label, profile)]
            ci_table = bootstrap_s7_ci[(scenario_label, profile)]
            for state in STATE_ORDER:
                row_depth = int(counts_n.loc[state].sum())
                row_empty = state in TRANSIENT_STATES and row_depth == 0  # identity row in P, not estimated
                estimated = not row_empty
                row = {"scenario": scenario_label, "profile": profile, "current_state": state}
                row.update({f"n_{target}": int(counts_n.loc[state, target]) for target in STATE_ORDER})
                row.update({f"p30_{target}": horizon_p.loc[state, target] if estimated else np.nan for target in STATE_ORDER})
                row["pd30_point"] = horizon_p.loc[state, "S7"] if estimated else np.nan
                row["pd30_ci_low"] = ci_table.loc[state, f"pd_{HORIZON_DAYS}d_ci_low"] if estimated else np.nan
                row["pd30_ci_high"] = ci_table.loc[state, f"pd_{HORIZON_DAYS}d_ci_high"] if estimated else np.nan
                row["min_debt_usd"] = MIN_DEBT_USD
                row["row_depth"] = row_depth
                row["row_empty"] = row_empty
                rows.append(row)
    return pd.DataFrame(rows)[SEGMENT_COLUMNS]


def s7_entry_details(wid: np.ndarray, landing: np.ndarray, trigger: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Health Factor at S7 entry, its previous-day flag, and days to the first liquidationCall.

    ``landing`` is the day on which the wallet is in S7. If the entry comes from a liquidationCall and the
    snapshot HF of that day is above 1 (or the wallet is absent from it), the HF of the previous day's
    snapshot is used and flagged. An S7_hf entry counts the days from its snapshot to the first
    liquidationCall on or after it (NaN if none); an S7_liquidation_call entry is 0 days by construction.
    """
    entry_key = wid * DAY_STRIDE + landing
    hf_landing, _ = lookup_snapshot(UD_HF, entry_key)
    hf_previous, _ = lookup_snapshot(UD_HF, entry_key - 1)
    use_landing = (trigger == "S7_hf") | (np.isfinite(hf_landing) & (hf_landing <= LIQUIDATION_HF_THRESHOLD))
    hf_entry = np.where(use_landing, hf_landing, hf_previous)

    days_to_liquidation = np.full(len(wid), np.nan)
    if len(LIQ_EVENT_KEYS):
        position = np.searchsorted(LIQ_EVENT_KEYS, entry_key, side="left")
        candidate = LIQ_EVENT_KEYS[np.minimum(position, len(LIQ_EVENT_KEYS) - 1)]
        found = (position < len(LIQ_EVENT_KEYS)) & (candidate // DAY_STRIDE == wid)
        days_to_liquidation = np.where(found, candidate % DAY_STRIDE - landing, np.nan)
    days_to_liquidation = np.where(trigger == "S7_liquidation_call", 0.0, days_to_liquidation)
    return hf_entry, ~use_landing, days_to_liquidation


def oot_outcomes(trajectories: dict[str, pd.DataFrame], valuation: pd.DataFrame) -> pd.DataFrame:
    """Out-of-time outcome of the valuation wallets over the days (t, t+30]; same rules as the calibration."""
    obs = trajectories["obs"]
    first_hit = first_absorption(trajectories["events"], T_IDX + 1, LAST_IDX).reindex(valuation["sid"])
    seen_at_end = set(obs.loc[obs["day"] == LAST_IDX, "sid"])
    after_t = obs.loc[obs["day"] > T_IDX].groupby("sid")["day"].max()
    last_day_after_t = after_t.reindex(valuation["sid"]).fillna(T_IDX)
    already_s7 = (valuation["state"] == "S7").to_numpy()
    hit = first_hit["type"].notna().to_numpy()
    at_end = valuation["sid"].isin(seen_at_end).to_numpy()
    hit_type = first_hit["type"].to_numpy(dtype=object)

    outcome = np.select(
        [already_s7, hit & np.isin(hit_type, ["S7_hf", "S7_liquidation_call"]), hit, at_end],
        ["S7", "S7", "S1", "transient"],
        default="censored",
    )
    event_day = np.select(
        [already_s7, hit, at_end],
        [np.full(len(valuation), T_IDX), first_hit["landing"].fillna(T_IDX).to_numpy(), np.full(len(valuation), LAST_IDX)],
        default=last_day_after_t.to_numpy(),
    ).astype("int64")
    trigger = np.where(already_s7, valuation["s7_trigger"].to_numpy(dtype=object), np.where(hit, hit_type, ""))
    trigger = np.where(outcome == "S7", trigger, "")
    return pd.DataFrame(
        {"oot_outcome": outcome, "oot_day": event_day, "oot_trigger": trigger}, index=valuation.index
    )


def to_date_string(scenario: pd.Series, day: pd.Series) -> pd.Series:
    """Calendar date (YYYY-MM-DD) of a day index; NaN stays empty."""
    dates = scenario.map(DAY0_DATE) + pd.to_timedelta(day, unit="D")
    return dates.dt.strftime(DATE_FORMAT)


def build_wallet_cohorts_table(chain_result: dict) -> pd.DataFrame:
    """One row per wallet and cohort (day1, valuation) with state, exposure, collateral and outcomes."""
    obs = chain_result["traj"]["obs"]
    summary = chain_result["summary"]
    base_columns = [
        "scenario", "profile", "user_id", "wid", "sid", "day", "state", "s7_trigger", "health_factor", "total_debt_usd",
        "total_collateral_usd", "eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd", "lt_w", "lb_w",
    ]  # fmt: skip
    late = summary["is_late_entrant"]

    day1 = obs.loc[obs["day"] == CAL_START_IDX, base_columns].copy()
    day1["cohort"] = "day1"
    day1 = day1.join(summary[["final_state", "event_day", "exit_reason", "landing", "type"]], on="sid")
    day1["is_late_entrant"] = False
    day1["s7_landing"] = np.where(day1["final_state"] == "S7", day1["landing"], np.nan)
    day1["s7_entry_trigger"] = np.where(day1["final_state"] == "S7", day1["type"], "")

    valuation = obs.loc[obs["day"] == T_IDX, base_columns].copy()
    valuation["cohort"] = "valuation"
    valuation["is_late_entrant"] = late.reindex(valuation["sid"]).to_numpy()
    prior = summary.reindex(valuation["sid"])
    n_prior_s7 = int((prior["type"].isin(["S7_hf", "S7_liquidation_call"]) & (prior["landing"] < T_IDX)).sum())
    print(
        f"Valuation wallets observed on t that had already entered S7 earlier in the window (re-observed, state as observed): {n_prior_s7:,}; "
        f"valuation rows that belong to a spell opened after a repayment: {int((prior['spell'] > 0).sum()):,}"
    )
    oot = oot_outcomes(chain_result["traj"], valuation)
    valuation = valuation.join(oot)
    valuation["s7_landing"] = np.where(valuation["oot_outcome"] == "S7", valuation["oot_day"], np.nan)
    valuation["s7_entry_trigger"] = valuation["oot_trigger"]

    cohorts = pd.concat([day1, valuation], ignore_index=True)
    has_s7 = cohorts["s7_landing"].notna().to_numpy()
    cohorts["hf_at_s7_entry"] = np.nan
    cohorts["hf_at_s7_entry_prev_day"] = False
    cohorts["days_s7_to_liquidation"] = np.nan
    if has_s7.any():
        wid = cohorts.loc[has_s7, "wid"].to_numpy().astype("int64")
        landing = cohorts.loc[has_s7, "s7_landing"].to_numpy().astype("int64")
        trigger = cohorts.loc[has_s7, "s7_entry_trigger"].to_numpy(dtype=object)
        hf_entry, previous_day, days = s7_entry_details(wid, landing, trigger)
        cohorts.loc[has_s7, "hf_at_s7_entry"] = hf_entry
        cohorts.loc[has_s7, "hf_at_s7_entry_prev_day"] = previous_day
        cohorts.loc[has_s7, "days_s7_to_liquidation"] = days
    # Exported trigger: "hf" (HF <= 1 in the snapshot) or "liquidation_call" (only the event shows the S7); a
    # liquidation_call entry carries the previous-day HF in hf_at_s7_entry, so LGD can use HF_entry = 1 for it.
    cohorts["s7_trigger"] = np.where(has_s7, cohorts["s7_entry_trigger"], "")
    cohorts["s7_trigger"] = cohorts["s7_trigger"].replace({"S7_hf": "hf", "S7_liquidation_call": "liquidation_call", "": np.nan})

    # Liquidation bonus of each collateral group (collateral-weighted, from the valuation of Section 3); empty where the wallet holds none of the group.
    group_usd = cohorts[[f"{group}_usd" for group in LB_GROUP_COLUMNS]].to_numpy(dtype=float)
    cohort_keys = cohorts["wid"].astype("int64").to_numpy() * DAY_STRIDE + cohorts["day"].astype("int64").to_numpy()
    group_lb_usd = user_day.set_index("key").loc[cohort_keys, [f"{group}_lbusd" for group in LB_GROUP_COLUMNS]].to_numpy(dtype=float)
    holds = group_usd > 0
    lb_by_group = np.where(holds, group_lb_usd / np.where(holds, group_usd, 1.0), np.nan)
    rebuilt_lb = np.nansum(group_usd * lb_by_group, axis=1) / cohorts["total_collateral_usd"].to_numpy(dtype=float)
    assert np.abs(rebuilt_lb - cohorts["lb_w"].to_numpy(dtype=float)).max() <= 1e-9, "The group bonuses do not re-average to lb_w."
    for position, group in enumerate(LB_GROUP_COLUMNS):
        cohorts[f"lb_{group}"] = lb_by_group[:, position]

    cohorts["date"] = to_date_string(cohorts["scenario"], cohorts["day"])
    cohorts["event_date"] = to_date_string(cohorts["scenario"], cohorts["event_day"])
    cohorts["oot_event_date"] = to_date_string(cohorts["scenario"], cohorts["oot_day"])
    cohorts["scenario"] = cohorts["scenario"].map(SCENARIO_LABEL)
    cohorts.loc[cohorts["cohort"] == "valuation", ["final_state", "exit_reason"]] = np.nan
    cohorts.loc[cohorts["cohort"] == "day1", ["oot_outcome"]] = np.nan
    return cohorts[COHORT_COLUMNS].sort_values(["scenario", "profile", "cohort", "user_id"], kind="mergesort").reset_index(drop=True)


def validate_cohorts_table(cohorts: pd.DataFrame) -> None:
    """Consistency checks of the cohort table before writing."""
    assert not cohorts.duplicated(["scenario", "user_id", "cohort"]).any(), "A wallet appears twice in a cohort."
    assert cohorts["state"].isin(TRANSIENT_STATES + ["S7"]).all(), "A cohort row has a state outside S2-S7."
    assert (cohorts.loc[cohorts["cohort"] == "day1", "is_late_entrant"] == False).all()  # noqa: E712
    groups = cohorts[["eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd"]].sum(axis=1)
    assert np.allclose(groups, cohorts["total_collateral_usd"], rtol=1e-9, atol=1e-6), "Collateral groups do not add up."
    assert np.isfinite(cohorts[["health_factor", "total_debt_usd", "lt_w", "lb_w"]]).all().all()
    for group in LB_GROUP_COLUMNS:
        holds = cohorts[f"{group}_usd"] > 0
        assert cohorts.loc[holds, f"lb_{group}"].between(0.0, 1.0).all() and cohorts.loc[~holds, f"lb_{group}"].isna().all(), f"lb_{group}: a bonus outside [0, 1] or defined without collateral."
    day1 = cohorts.loc[cohorts["cohort"] == "day1"]
    assert day1["exit_reason"].isin(EXIT_REASONS).all() and day1["final_state"].isin(STATE_ORDER).all()
    valuation = cohorts.loc[cohorts["cohort"] == "valuation"]
    assert valuation["oot_outcome"].isin(["S7", "S1", "transient", "censored"]).all()
    s7_rows = cohorts["s7_trigger"].notna()
    assert cohorts.loc[s7_rows, "hf_at_s7_entry"].notna().sum() > 0 or not s7_rows.any()
    assert cohorts.loc[~s7_rows, "hf_at_s7_entry"].isna().all()
    assert cohorts.loc[s7_rows & ~cohorts["hf_at_s7_entry_prev_day"].astype(bool), "hf_at_s7_entry"].le(LIQUIDATION_HF_THRESHOLD).all(), (
        "An S7 entry without the previous-day flag has HF > 1."
    )


def attach_followed_columns(cohorts: pd.DataFrame, followed: pd.DataFrame) -> pd.DataFrame:
    """Append the four followed columns of Section 9.6 at the end of the cohort table (day-1 rows by scenario and wallet; valuation rows stay empty)."""
    keys = ["scenario", "user_id", "cohort"]
    assert not followed.duplicated(keys).any(), "Duplicated wallets in the followed table."
    out = cohorts.merge(followed[keys + FOLLOWED_COLUMNS], on=keys, how="left", validate="many_to_one")
    assert len(out) == len(cohorts) and (out[keys].to_numpy() == cohorts[keys].to_numpy()).all(), "The merge changed the rows or their order."
    return out[list(cohorts.columns) + FOLLOWED_COLUMNS]


def validate_followed_columns(cohorts: pd.DataFrame) -> None:
    """Checks of the four followed columns: day-1 rows filled, valuation rows empty, production outcome repeated outside the leavers."""
    day1 = cohorts["cohort"] == "day1"
    assert cohorts.loc[~day1, FOLLOWED_COLUMNS].isna().all().all(), "A valuation row has a followed column."
    rows = cohorts.loc[day1]
    assert rows["followed_final_state"].isin(FOLLOWED_STATES).all() and rows["followed_event_date"].notna().all()
    leaver = rows["exit_reason"] == "censored_filter_exit"
    assert rows.loc[leaver, "filter_exit_cause"].isin(EXIT_CAUSES).all() and rows.loc[~leaver, "filter_exit_cause"].isna().all()
    assert (rows.loc[~leaver, "followed_final_state"] == rows.loc[~leaver, "final_state"]).all(), "A non-leaver does not repeat the production state."
    assert (rows.loc[~leaver, "followed_event_date"] == rows.loc[~leaver, "event_date"]).all(), "A non-leaver does not repeat the production date."
    is_s7 = rows["followed_final_state"] == "S7"
    assert rows.loc[is_s7, "followed_s7_trigger"].isin(["hf", "liquidation_call"]).all() and rows.loc[~is_s7, "followed_s7_trigger"].isna().all()
    assert (rows.loc[~leaver & is_s7, "followed_s7_trigger"] == rows.loc[~leaver & is_s7, "s7_trigger"]).all(), "A non-leaver changes the production trigger."
    assert (rows.loc[leaver, "followed_event_date"] > rows.loc[leaver, "date"]).all(), "A followed event not after the first day."
    assert (rows.loc[leaver, "followed_event_date"] >= rows.loc[leaver, "event_date"]).all(), "A followed event before the last observation in the filter."


def write_csv_exact(table: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write a table to CSV and return it read back with exact float parsing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_csv(output_path, index=False)
        return pd.read_csv(output_path, float_precision="round_trip")
    except OSError as exc:
        raise OSError(f"Failed to write or reload {output_path.resolve()}: {exc}") from exc


segment_params_df = build_segment_params_table()
empty_rows = segment_params_df.loc[segment_params_df["row_empty"], ["scenario", "profile", "current_state"]]
thin_rows = segment_params_df.loc[
    segment_params_df["current_state"].isin(TRANSIENT_STATES) & ~segment_params_df["row_empty"] & (segment_params_df["row_depth"] < MIN_ROW_DEPTH),
    ["scenario", "profile", "current_state", "row_depth"],
]
if len(empty_rows):
    print("WARNING: transient rows without observed transitions (identity in P, p30_* / pd30_* left empty, row_empty = True):")
    print(empty_rows.to_string(index=False))
if len(thin_rows):
    print(f"Note: transient rows with fewer than {MIN_ROW_DEPTH} transitions (read them with the bootstrap interval):")
    print(thin_rows.to_string(index=False))
cohorts_df = build_wallet_cohorts_table(chain)
validate_cohorts_table(cohorts_df)
cohorts_df = attach_followed_columns(cohorts_df, followed_export_df)  # Section 9.6: four columns appended at the end; the existing ones and the row order are untouched
assert list(cohorts_df.columns) == COHORT_COLUMNS + FOLLOWED_COLUMNS
validate_followed_columns(cohorts_df)

segment_reloaded = write_csv_exact(segment_params_df, SEGMENT_EXPORT_PATH)
cohorts_reloaded = write_csv_exact(cohorts_df, COHORT_EXPORT_PATH)

# --- round trip: files versus tables ------------------------------------------------------------------
pd.testing.assert_frame_equal(segment_reloaded, segment_params_df, check_dtype=False, rtol=0, atol=0)
pd.testing.assert_frame_equal(cohorts_reloaded, cohorts_df, check_dtype=False, rtol=0, atol=0)

# --- round trip: N, P^30, interval and exit_reason recomputed from the files ------------------------
max_gap = 0.0
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        block = segment_reloaded.loc[
            (segment_reloaded["scenario"] == scenario_label) & (segment_reloaded["profile"] == profile)
        ].set_index("current_state").loc[STATE_ORDER]
        counts_file = block[[f"n_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
        assert np.array_equal(counts_file, empirical_N[(scenario_label, profile)].to_numpy(dtype=float)), "N differs after reload."

        p_file = fill_empty_rows(set_absorbing_rows(row_normalize(counts_file, np.nan)))
        assert np.allclose(p_file, empirical_P[(scenario_label, profile)].to_numpy(), atol=ROUND_TRIP_TOLERANCE, rtol=0)
        p30_file = project_horizon(p_file, HORIZON_DAYS)
        p30_exported = block[[f"p30_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
        observed = ~np.isnan(p30_exported).any(axis=1)
        assert observed[[STATE_INDEX[s] for s in ABSORBING_STATES]].all()
        gap = float(np.abs(p30_exported[observed] - p30_file[observed]).max())
        assert np.allclose(p30_exported[observed].sum(axis=1), 1.0, atol=ROUND_TRIP_TOLERANCE), "A P^30 row does not sum to 1."
        ci = bootstrap_s7_ci[(scenario_label, profile)]
        for column, source in (("pd30_ci_low", f"pd_{HORIZON_DAYS}d_ci_low"), ("pd30_ci_high", f"pd_{HORIZON_DAYS}d_ci_high")):
            gap = max(gap, float(np.abs(block[column].to_numpy()[observed] - ci[source].to_numpy()[observed]).max()))
        gap = max(gap, float(np.abs(block["pd30_point"].to_numpy()[observed] - p30_file[observed, S7_STATE_IDX]).max()))
        max_gap = max(max_gap, gap)
        assert gap <= ROUND_TRIP_TOLERANCE, f"{scenario_label} | {profile}: round-trip gap {gap:.2e}."

exit_memory = (
    wallet_summary.loc[wallet_summary["first_day"] == CAL_START_IDX]
    .assign(scenario=lambda frame: frame["scenario"].map(SCENARIO_LABEL))
    .groupby(["scenario", "profile", "exit_reason"])
    .size()
)
exit_file = cohorts_reloaded.loc[cohorts_reloaded["cohort"] == "day1"].groupby(["scenario", "profile", "exit_reason"]).size()
pd.testing.assert_series_equal(exit_memory.sort_index(), exit_file.sort_index(), check_names=False)

print("Exports written (manual notebook export, NOT for production):")
print(f"  segment params: {repo_relative(SEGMENT_EXPORT_PATH)}  ({len(segment_params_df)} rows)")
print(f"  wallet cohorts: {repo_relative(COHORT_EXPORT_PATH)}  ({len(cohorts_df):,} rows)")
print(f"  round trip OK: max |gap| in P^30 and intervals = {max_gap:.2e}; exit_reason counts identical")
print("\nSegment parameters (first rows):")
display(segment_params_df.head(14).round(6))
print("Wallet cohorts: rows per scenario, profile and cohort")
display(cohorts_df.groupby(["scenario", "profile", "cohort"]).size().unstack("cohort"))
print("Out-of-time outcome of the valuation cohort")
display(
    cohorts_df.loc[cohorts_df["cohort"] == "valuation"]
    .groupby(["scenario", "profile", "oot_outcome"])
    .size()
    .unstack("oot_outcome", fill_value=0)
)
print("S7 entries by trigger: Health Factor at entry, previous-day flag and days to liquidation")
display(
    cohorts_df.loc[cohorts_df["s7_trigger"].notna()]
    .groupby(["cohort", "s7_trigger"])
    .agg(
        n=("user_id", "size"),
        hf_entry_median=("hf_at_s7_entry", "median"),
        prev_day_flag=("hf_at_s7_entry_prev_day", "sum"),
        days_to_liq_median=("days_s7_to_liquidation", "median"),
        n_without_liquidation=("days_s7_to_liquidation", lambda s: int(s.isna().sum())),
    )
)

# %%
# --- 3. markov_credibility_not_for_prod.csv (Section 16); written after the two files above, which it does not touch ---------------
CREDIBILITY_COLUMNS = (
    ["scenario", "class", "role", "state", "n", "epv", "vhm", "vhm_nonpositive", "k", "k_source", "z"]
    + [f"p_emp_{state}" for state in STATE_ORDER]
    + [f"p_col_{state}" for state in STATE_ORDER]
    + [f"p_cred_{state}" for state in STATE_ORDER]
    + ["pd30_emp", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]
)


def build_credibility_export_table() -> pd.DataFrame:
    """Export table of Section 16: one row per (scenario, class, origin state S2-S6), with ``k_source`` = ``SELECTED_K_SOURCE``."""
    assert (credibility_table["k_source"] == SELECTED_K_SOURCE).all(), "credibility_table was built with another k source: rebuild it (Sections 16-17)."
    return credibility_table[CREDIBILITY_COLUMNS].reset_index(drop=True)


def validate_credibility_table(table: pd.DataFrame) -> None:
    """Consistency checks of the credibility export: column set, key, probabilities in [0, 1] and rows that sum to 1."""
    assert list(table.columns) == CREDIBILITY_COLUMNS, "Columns of the credibility export differ from CREDIBILITY_COLUMNS."
    assert not table.duplicated(["scenario", "class", "state"]).any(), "Duplicated (scenario, class, state)."
    assert set(table["state"]) == set(TRANSIENT_STATES) and table["role"].isin(["profile", "auxiliary"]).all()
    assert set(table["class"]) <= set(CREDIBILITY_CLASSES) and set(table["scenario"]) <= set(SCENARIO_LABELS)
    for prefix in ("p_col", "p_cred"):
        values = table[[f"{prefix}_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
        assert np.isfinite(values).all() and ((values >= 0.0) & (values <= 1.0)).all(), f"{prefix}: probabilities outside [0, 1]."
        assert np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE), f"{prefix}: a row does not sum to 1."
    empirical = table[[f"p_emp_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
    observed = (table["n"] > 0).to_numpy()
    assert np.isnan(empirical[~observed]).all(), "p_emp must be empty where the class has no transitions from the state."
    assert ((empirical[observed] >= 0.0) & (empirical[observed] <= 1.0)).all(), "p_emp: probabilities outside [0, 1]."
    assert np.allclose(empirical[observed].sum(axis=1), 1.0, rtol=0.0, atol=STOCHASTIC_TOLERANCE), "p_emp: a row does not sum to 1."
    assert table["z"].between(0.0, 1.0).all() and (table.loc[~observed, "z"] == 0.0).all(), "Z outside [0, 1] or positive without exposure."
    assert table["k"].notna().all() and (table["k"] >= 0.0).all(), "k must be >= 0 (inf allowed)."
    assert (table["k"].isin([np.inf]) | ~table["vhm_nonpositive"] | (table["k_source"] != "bs")).all(), "A non-positive VHM must give k = inf."
    for column in ("pd30_cred", "pd30_cred_lo", "pd30_cred_hi"):
        assert table[column].between(0.0, 1.0 + STOCHASTIC_TOLERANCE).all(), f"{column} outside [0, 1]."
    assert (table["pd30_cred_lo"] <= table["pd30_cred_hi"]).all()
    assert table["pd30_emp"].isna().equals(~pd.Series(observed, index=table.index)), "pd30_emp must be empty exactly where n = 0."
    assert table["pd30_emp"].dropna().between(0.0, 1.0).all()
    assert len(table) == len(table["scenario"].unique()) * len(table["class"].unique()) * len(TRANSIENT_STATES)


credibility_export_df = build_credibility_export_table()
validate_credibility_table(credibility_export_df)
credibility_reloaded = write_csv_exact(credibility_export_df, CREDIBILITY_EXPORT_PATH)
pd.testing.assert_frame_equal(credibility_reloaded, credibility_export_df, check_dtype=False, rtol=0, atol=0)
validate_credibility_table(credibility_reloaded)

print(f"  credibility: {repo_relative(CREDIBILITY_EXPORT_PATH)}  ({len(credibility_export_df)} rows; k source '{SELECTED_K_SOURCE}'; exact round trip OK)")
print("Credibility export (first rows):")
display(credibility_export_df.head(10).round(6))

# %% [markdown]
# **4. `markov_credibility_wallets_not_for_prod.csv` (sensitivity, Section 17.4).** Exactly the schema of file 3 (`CREDIBILITY_COLUMNS`, same key and same rows) for the Bühlmann-Straub estimator with **wallets as periods** (row-specific $k$, $Z$-weighted collective, wallet bootstrap that re-estimates $k$ with the same definition), with `k_source = "bs_wallets"`. It is a sensitivity of the estimator, not the production estimate: the production decision is the pre-registered one of 17.3 and file 3 carries it. The file is written by the next cell, after file 3, which it does not touch (the cell re-reads file 3 and checks it against the table in memory); it is validated with the same function and an exact round trip, plus the rule that a non-positive VHM gives $k = \infty$.

# %%
# --- 4. markov_credibility_wallets_not_for_prod.csv (Section 17.4); written after the three files above, which it does not touch ---------
CREDIBILITY_WALLETS_EXPORT_PATH = INTERIM_DATA_DIR / "markov_credibility_wallets_not_for_prod.csv"

credibility_wallets_export_df = credibility_wallets_table[CREDIBILITY_COLUMNS].reset_index(drop=True)
assert (credibility_wallets_export_df["k_source"] == "bs_wallets").all(), "The sensitivity export must carry k_source = 'bs_wallets'."
assert credibility_wallets_export_df[["scenario", "class", "state"]].equals(credibility_export_df[["scenario", "class", "state"]]), "Same rows as the production export."


def validate_credibility_wallets_table(table: pd.DataFrame) -> None:
    """The checks of ``validate_credibility_table`` plus the non-positive-VHM rule, which that function only applies to k_source == 'bs'."""
    validate_credibility_table(table)
    assert (table["k_source"] == "bs_wallets").all()
    assert (table["k"].isin([np.inf]) | ~table["vhm_nonpositive"]).all(), "A non-positive VHM must give k = inf."


validate_credibility_wallets_table(credibility_wallets_export_df)
credibility_wallets_reloaded = write_csv_exact(credibility_wallets_export_df, CREDIBILITY_WALLETS_EXPORT_PATH)
pd.testing.assert_frame_equal(credibility_wallets_reloaded, credibility_wallets_export_df, check_dtype=False, rtol=0, atol=0)
validate_credibility_wallets_table(credibility_wallets_reloaded)
# the production file is the one written above, unchanged
pd.testing.assert_frame_equal(pd.read_csv(CREDIBILITY_EXPORT_PATH, float_precision="round_trip"), credibility_export_df, check_dtype=False, rtol=0, atol=0)

print(f"  credibility (wallets as periods, sensitivity): {repo_relative(CREDIBILITY_WALLETS_EXPORT_PATH)}  ({len(credibility_wallets_export_df)} rows; k source 'bs_wallets'; exact round trip OK)")
print("Sensitivity export (first rows):")
display(credibility_wallets_export_df.head(10).round(6))

# %% [markdown]
# **5. `markov_liquidation_observations_not_for_prod.csv` and 6. `markov_liquidation_daily_risk_not_for_prod.csv` (Section 9.4).** The `liquidationCall` events dated in $[t-60, t-1]$ of each scenario, valued with the oracle price of the event date. File 5 has one row per wallet, day and collateral group (`scenario`, `date`, `user_id`, `group`, `n_calls`, `collateral_symbols`, `seized_usd`, `covered_usd`, `has_before`, `has_after`, `debt_before`, `collateral_before`, `hf_before`, `debt_after`, `collateral_after`, `uncovered_flag`, `uncovered_usd`, `loss_rate`, `profile_ab_before`): the amounts seized and covered, and the wallet's position in the snapshots of $d$ and $d+1$. File 6 has one row per scenario, calendar day of $[t-60, t-1]$ and collateral group (`scenario`, `date`, `group`, `wallets_at_risk`, `wallets_liquidated`). Both are observations, not estimates: they feed the severity modules of notebooks 03 and 04. Nothing dated $t$ or later is in them (asserted in Section 9.4).

# %%
# --- 5 and 6. liquidation observations and daily risk (Section 9.4); written after the four files above, which they do not touch ---------------
for table, path in ((liquidation_observations_df, LIQUIDATION_OBS_EXPORT_PATH), (liquidation_daily_risk_df, LIQUIDATION_RISK_EXPORT_PATH)):
    reloaded = write_csv_exact(table, path)
    pd.testing.assert_frame_equal(reloaded, table, check_dtype=False, rtol=0, atol=0)
assert list(liquidation_observations_df.columns) == LIQUIDATION_OBS_COLUMNS
assert list(liquidation_daily_risk_df.columns) == ["scenario", "date", "group", "wallets_at_risk", "wallets_liquidated"]
print(f"  liquidation observations: {repo_relative(LIQUIDATION_OBS_EXPORT_PATH)}  ({len(liquidation_observations_df):,} rows; exact round trip OK)")
print(f"  liquidation daily risk: {repo_relative(LIQUIDATION_RISK_EXPORT_PATH)}  ({len(liquidation_daily_risk_df):,} rows; exact round trip OK)")

# %% [markdown]
# **7. `markov_partial_liquidations_not_for_prod.csv` (Section 9.5).** One row per scenario, wallet and day with a `liquidationCall` dated in $[t-60, t-1]$ (the collateral groups of file 5 added up). Columns (`PARTIAL_LIQ_COLUMNS`): the key (`scenario`, `date`, `user_id`); the day's calls (`n_calls`, `n_groups`, `seized_usd`, `covered_usd`); the snapshots of $d$ and $d+1$ (`has_before`, `has_after`, `debt_before`, `collateral_before`, `hf_before`, `debt_after`, `collateral_after`, `hf_after`, `lb_w_after`) and `profile_ab_before`; `covered_share` (= `covered_usd` / `debt_before`); `position_after` (`closed`, `open_cd_ge_1_plus_lb`, `open_cd_between_1_and_1_plus_lb`, `open_cd_lt_1`, or `no_snapshot_before` where the wallet has no snapshot on $d$), `still_eligible_after` (open with $HF \le 1$ on $d+1$); `uncovered_flag`, `uncovered_usd` (the rule of Section 9.4 at wallet level) and `uncovered_before` (`collateral_before` $<$ `debt_before`); and the sequence of the wallet's liquidation dates inside the window (`n_liq_dates_wallet`, `liq_date_rank`, `next_liq_date`, `days_to_next_liq`, `followed_by_liq`, `days_to_window_end`). The follow-up fields are right-truncated at $t-1$. It is a description of the observed positions, not an estimate; `validate_partial_liquidation_table` checks it before the write and after the exact round trip, and the written file is compared with the table of file 5.

# %%
# --- 7. markov_partial_liquidations_not_for_prod.csv (Section 9.5); written after the six files above, which it does not touch -----------------
PARTIAL_LIQ_EXPORT_PATH = INTERIM_DATA_DIR / "markov_partial_liquidations_not_for_prod.csv"

validate_partial_liquidation_table(partial_liquidations_df, PARTIAL_LIQ_VALUATION_DATES)
partial_liquidations_reloaded = write_csv_exact(partial_liquidations_df, PARTIAL_LIQ_EXPORT_PATH)
pd.testing.assert_frame_equal(partial_liquidations_reloaded, partial_liquidations_df, check_dtype=False, rtol=0, atol=0)
validate_partial_liquidation_table(partial_liquidations_reloaded, PARTIAL_LIQ_VALUATION_DATES)
# the wallet-days of the file are exactly the (scenario, date, wallet) triples of file 5, and the calls and USD add up to it
observation_keys = liquidation_observations_df[["scenario", "date", "user_id"]].drop_duplicates()
assert len(observation_keys) == len(partial_liquidations_reloaded), "Wallet-days of file 7 differ from file 5."
by_wallet_day = liquidation_observations_df.groupby(["scenario", "date", "user_id"], sort=False)[["n_calls", "covered_usd", "seized_usd"]].sum()
file7_by_wallet_day = partial_liquidations_reloaded.set_index(["scenario", "date", "user_id"])[["n_calls", "covered_usd", "seized_usd"]]
pd.testing.assert_frame_equal(file7_by_wallet_day.sort_index(), by_wallet_day.sort_index(), check_dtype=False, rtol=1e-12, atol=1e-6)
print(f"  partial liquidations: {repo_relative(PARTIAL_LIQ_EXPORT_PATH)}  ({len(partial_liquidations_reloaded):,} rows; exact round trip OK)")

# %% [markdown]
# **8. `markov_event_scores_not_for_prod.csv` (Section 17.6).** Long format, one row per scope, event and estimator (`row_type = score`) or pair of estimators (`row_type = paired_difference`). Columns (`EVENT_SCORE_COLUMNS`): `scenario` and `profile` (`all` for the aggregate of the four segments), `event` (`S7`, `S1`), `row_type`, `estimator` (`empirical`, `k=3000`, `BS_wallets`, or "first minus second" for a pair), `n_transitions` (evaluation transitions of 17.2), `n_events` (observed arrivals at the event among them), `expected` (sum of the predicted probabilities; for a pair, the difference), `mean_log_score` and `mean_brier` (mean per transition; for a pair, the difference) and `se_log_score` and `se_brier` (standard errors of those means from the paired wallet bootstrap of 17.6). It is a description of the one-day evaluation of 17.2 for the two events, not an estimate used downstream.
#
# **9. `markov_calibration_30d_not_for_prod.csv` (Section 17.7).** One row per scenario, profile, estimator, event, outcome definition (`chain`: first absorption inside the filter with censoring; `followed`: the rules of Section 9.6), cohort rule and day `tau` = 1..30 after the origin $s = t-30$. Columns (`CAL30_COLUMNS`): `cohort_rule` (`pre_registered`: wallets in the filter on $s$ and not in `S7`, including re-entrants; `first_arrival_only`: the same cohort without the re-entrants), `expected` (sum over the cohort of $[\mathbf{P}^{\tau}]_{i,E}$ with the estimator calibrated on $[t-60, t-30]$ in production form), `observed` (cumulative first arrivals up to day $\tau$), `n_cohort` (on every row); at $\tau = 30$ also `interval_low` and `interval_high` (5%-95% of the Poisson-binomial under independence, indicative only) and `interval_status` (`inside` or `outside`; empty for $\tau < 30$). The expected values do not depend on the outcome definition, so they repeat within a cohort rule. It reads nothing after the snapshot of $t$.
#
# **10. `markov_date_block_ci_not_for_prod.csv` (Section 17.8).** One row per scenario, profile (A, B), origin state S2-S6, estimator (`empirical`, `k=3000`, `BS_wallets`) and block length $L \in \{1, 3, 5\}$. Columns (`DATE_BLOCK_COLUMNS`): `pd30_point` (the production point estimate), `pd30_block_low` and `pd30_block_high` (2.5% and 97.5% of the date-block replicates), `pd30_wallet_low` and `pd30_wallet_high` (the existing wallet-bootstrap interval of that estimator; empty where the notebook does not report one), `width_ratio` (block width over wallet width; empty when the wallet interval is empty or both widths are 0) and `n_replicates`. It is a sensitivity of the intervals of the production window $[t-30, t)$. Nothing dated $t$ or later enters it.
#
# **11. `markov_window_start_sensitivity_not_for_prod.csv` (Section 17.9).** One row per scenario, collateral class (A, B, WBTC, AAVE, GOV as active), origin state S2-S6 and estimator (`empirical`, `k=3000`, `BS_wallets`). Columns (`WINDOW_START_COLUMNS`): `affected_wallets` (wallets of the class with a transition and a `liquidationCall` dated $t-31$), `n_row_production` (transitions from the state under P), `removed_transitions`, `removed_to_s7` and `removed_to_s1` (those that leave $\mathbf{N}$ under X from that origin state, and how many of them arrive at `S7` and at `S1`), `max_abs_row_diff_empirical` (largest absolute difference in that row of the empirical $\mathbf{P}$), `pd30_production`, `pd30_variant`, `diff_abs` (variant minus production, signed), `diff_rel` (over the production value; empty when it is 0), `interval_low`, `interval_high` and `half_width` (the production wallet-bootstrap interval of that estimator and half its width; empty for the auxiliary classes and for rows without an interval), `interval_available` and `material` (the reading rule of 17.9; `False` where there is no interval). A sensitivity of the production PD30; nothing dated $t$ or later enters it.

# %%
# --- 8, 9, 10 and 11. event scores (17.6), calibration at 30 days (17.7), date-block intervals (17.8) and window-start sensitivity (17.9); written after the seven files above, which they do not touch ---------------
EVENT_SCORES_EXPORT_PATH = INTERIM_DATA_DIR / "markov_event_scores_not_for_prod.csv"
CALIBRATION_30D_EXPORT_PATH = INTERIM_DATA_DIR / "markov_calibration_30d_not_for_prod.csv"
DATE_BLOCK_EXPORT_PATH = INTERIM_DATA_DIR / "markov_date_block_ci_not_for_prod.csv"
WINDOW_START_EXPORT_PATH = INTERIM_DATA_DIR / "markov_window_start_sensitivity_not_for_prod.csv"


def validate_event_scores(table: pd.DataFrame) -> None:
    """Schema, uniqueness, common event counts and the arithmetic of the paired differences of the 17.6 export."""
    assert list(table.columns) == EVENT_SCORE_COLUMNS, "Unexpected columns in the event-score file."
    assert not table.duplicated(["scenario", "profile", "event", "row_type", "estimator"]).any(), "Duplicated key in the event-score file."
    assert set(table["row_type"]) == {"score", "paired_difference"} and set(table["event"]) == set(EVENT_NAMES)
    scores = table.loc[table["row_type"] == "score"].set_index(["scenario", "profile", "event", "estimator"])
    assert (scores["n_events"].groupby(level=[0, 1, 2]).nunique() == 1).all(), "The event count differs between estimators."
    assert (scores["n_events"] <= scores["n_transitions"]).all() and (scores["expected"] >= 0.0).all() and (scores["mean_log_score"].dropna() <= 0.0).all()
    for first, second in EVENT_PAIRS:
        pair = table.loc[(table["row_type"] == "paired_difference") & (table["estimator"] == f"{first} minus {second}")].set_index(["scenario", "profile", "event"])
        for column in ("expected", "mean_log_score", "mean_brier"):
            gap = scores.xs(first, level="estimator")[column] - scores.xs(second, level="estimator")[column]
            assert np.allclose(pair[column].to_numpy(), gap.reindex(pair.index).to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True), f"Paired difference of {column} is not the difference of the scores."


def validate_calibration_30d(table: pd.DataFrame) -> None:
    """Schema, complete curves, monotone cumulative counts, the interval at tau = 30 and the independence of the expected values from the outcome."""
    assert list(table.columns) == CAL30_COLUMNS, "Unexpected columns in the 30-day calibration file."
    keys = ["scenario", "profile", "estimator", "event", "outcome", "cohort_rule"]
    assert not table.duplicated(keys + ["tau"]).any(), "Duplicated key in the 30-day calibration file."
    assert (table.groupby(keys)["tau"].apply(lambda tau: list(tau) == list(range(1, HORIZON_DAYS + 1)))).all(), "Incomplete curve."
    assert set(table["outcome"]) == set(CAL30_OUTCOMES) and set(table["estimator"]) == set(CAL30_ESTIMATORS) and set(table["event"]) == set(EVENT_NAMES)
    assert set(table["cohort_rule"]) == set(CAL30_COHORT_RULES), "The export must carry both cohort rules."
    for _, curve in table.groupby(keys):
        assert (np.diff(curve["expected"].to_numpy()) >= -1e-12).all() and (np.diff(curve["observed"].to_numpy()) >= 0).all(), "A cumulative curve decreases."
        assert curve["n_cohort"].nunique() == 1, "n_cohort changes along a curve."
    assert (table["expected"] <= table["n_cohort"] + 1e-9).all() and (table["observed"] <= table["n_cohort"]).all(), "More arrivals than wallets."
    last = table["tau"] == HORIZON_DAYS
    assert table.loc[last, ["interval_low", "interval_high", "interval_status"]].notna().all().all() and table.loc[~last, ["interval_low", "interval_high", "interval_status"]].isna().all().all()
    assert (table.loc[last, "interval_low"] <= table.loc[last, "interval_high"]).all()
    inside = (table.loc[last, "observed"] >= table.loc[last, "interval_low"]) & (table.loc[last, "observed"] <= table.loc[last, "interval_high"])
    assert (inside == (table.loc[last, "interval_status"] == "inside")).all(), "interval_status is inconsistent with the bounds."
    by_outcome = table.pivot_table(index=["scenario", "profile", "estimator", "event", "cohort_rule", "tau"], columns="outcome", values="expected")
    assert np.allclose(by_outcome["chain"], by_outcome["followed"], rtol=0.0, atol=1e-12), "The expected curve depends on the outcome definition."


validate_event_scores(event_scores_df)
event_scores_reloaded = write_csv_exact(event_scores_df, EVENT_SCORES_EXPORT_PATH)
pd.testing.assert_frame_equal(event_scores_reloaded, event_scores_df, check_dtype=False, rtol=0, atol=0)
validate_event_scores(event_scores_reloaded)
validate_calibration_30d(calibration_30d_df)
calibration_30d_reloaded = write_csv_exact(calibration_30d_df, CALIBRATION_30D_EXPORT_PATH)
pd.testing.assert_frame_equal(calibration_30d_reloaded, calibration_30d_df, check_dtype=False, rtol=0, atol=0)
validate_calibration_30d(calibration_30d_reloaded)
print(f"  event scores: {repo_relative(EVENT_SCORES_EXPORT_PATH)}  ({len(event_scores_reloaded)} rows; exact round trip OK)")
print(f"  calibration at 30 days: {repo_relative(CALIBRATION_30D_EXPORT_PATH)}  ({len(calibration_30d_reloaded):,} rows; exact round trip OK)")


def validate_date_block_ci(table: pd.DataFrame) -> None:
    """Schema, complete grid, interval order and the width ratio of the 17.8 export. No date in the file is on or after t: it has none."""
    assert list(table.columns) == DATE_BLOCK_COLUMNS, "Unexpected columns in the date-block file."
    keys = ["scenario", "profile", "state", "estimator", "block_length"]
    assert not table.duplicated(keys).any(), "Duplicated key in the date-block file."
    assert set(table["block_length"]) == set(DATE_BLOCK_LENGTHS) and set(table["estimator"]) == set(DATE_BLOCK_ESTIMATORS)
    assert set(table["state"]) == set(TRANSIENT_STATES) and set(table["profile"]) == set(PROFILE_KEYS) and set(table["scenario"]) == set(SCENARIO_LABELS)
    assert len(table) == len(SCENARIO_LABELS) * len(PROFILE_KEYS) * len(TRANSIENT_STATES) * len(DATE_BLOCK_ESTIMATORS) * len(DATE_BLOCK_LENGTHS)
    assert (table["n_replicates"] == DATE_BLOCK_REPLICATES).all()
    assert table["pd30_point"].between(0.0, 1.0).all() and table[["pd30_block_low", "pd30_block_high"]].apply(lambda col: col.between(0.0, 1.0)).all().all()
    assert (table["pd30_block_low"] <= table["pd30_block_high"]).all()
    has_wallet = table["pd30_wallet_low"].notna() & table["pd30_wallet_high"].notna()
    assert (table.loc[has_wallet, "pd30_wallet_low"] <= table.loc[has_wallet, "pd30_wallet_high"]).all()
    assert table.loc[~has_wallet, "width_ratio"].isna().all(), "A width ratio where the wallet interval is missing."
    wallet_width = table["pd30_wallet_high"] - table["pd30_wallet_low"]
    block_width = table["pd30_block_high"] - table["pd30_block_low"]
    comparable = has_wallet & (wallet_width > 0.0)
    assert np.allclose(table.loc[comparable, "width_ratio"], (block_width / wallet_width)[comparable], rtol=0.0, atol=1e-12)


validate_date_block_ci(date_block_ci_df)
date_block_reloaded = write_csv_exact(date_block_ci_df, DATE_BLOCK_EXPORT_PATH)
pd.testing.assert_frame_equal(date_block_reloaded, date_block_ci_df, check_dtype=False, rtol=0, atol=0)
validate_date_block_ci(date_block_reloaded)
print(f"  date-block intervals: {repo_relative(DATE_BLOCK_EXPORT_PATH)}  ({len(date_block_reloaded)} rows; exact round trip OK)")


def validate_window_start_sensitivity(table: pd.DataFrame) -> None:
    """Schema, complete grid, counts that fit inside the production row, the arithmetic of the differences and the reading rule of the 17.9 export."""
    assert list(table.columns) == WINDOW_START_COLUMNS, "Unexpected columns in the window-start file."
    assert not table.duplicated(["scenario", "class", "state", "estimator"]).any(), "Duplicated key in the window-start file."
    assert set(table["estimator"]) == set(WINDOW_START_ESTIMATORS) and set(table["state"]) == set(TRANSIENT_STATES) and set(table["scenario"]) == set(SCENARIO_LABELS)
    assert set(table["class"]) == set(ACTIVE_CLASSES) and len(table) == len(SCENARIO_LABELS) * len(ACTIVE_CLASSES) * len(TRANSIENT_STATES) * len(WINDOW_START_ESTIMATORS)
    assert (table["removed_transitions"] <= table["n_row_production"]).all() and (table["removed_to_s7"] + table["removed_to_s1"] <= table["removed_transitions"]).all()
    assert (table[["removed_transitions", "removed_to_s7", "removed_to_s1", "affected_wallets"]] >= 0).all().all()
    assert table[["pd30_production", "pd30_variant"]].apply(lambda col: col.between(0.0, 1.0)).all().all()
    assert np.allclose(table["diff_abs"], table["pd30_variant"] - table["pd30_production"], rtol=0.0, atol=1e-12)
    positive = table["pd30_production"] > 0.0
    assert np.allclose(table.loc[positive, "diff_rel"], (table["diff_abs"] / table["pd30_production"])[positive], rtol=0.0, atol=1e-12) and table.loc[~positive, "diff_rel"].isna().all()
    available = table["interval_low"].notna() & table["interval_high"].notna()
    assert (available == table["interval_available"].astype(bool)).all() and (table.loc[available, "interval_low"] <= table.loc[available, "interval_high"]).all()
    assert np.allclose(table.loc[available, "half_width"], 0.5 * (table["interval_high"] - table["interval_low"])[available], rtol=0.0, atol=1e-12)
    expected = [is_material(d, lo, hi) for d, lo, hi in zip(table["diff_abs"], table["interval_low"], table["interval_high"])]
    assert list(table["material"].astype(bool)) == expected, "The material flag does not follow the reading rule."


validate_window_start_sensitivity(window_start_sensitivity_df)
window_start_reloaded = write_csv_exact(window_start_sensitivity_df, WINDOW_START_EXPORT_PATH)
pd.testing.assert_frame_equal(window_start_reloaded, window_start_sensitivity_df, check_dtype=False, rtol=0, atol=0)
validate_window_start_sensitivity(window_start_reloaded)
print(f"  window-start sensitivity: {repo_relative(WINDOW_START_EXPORT_PATH)}  ({len(window_start_reloaded)} rows; exact round trip OK)")

# %% [markdown]
# **12. `markov_pd30_replicates_not_for_prod.csv` (Sections 16, 17.4 and 17.8).** The bootstrap replicates of the PD30 behind the intervals already exported, in long format, so that a later module can carry each replicate through the rest of the chain (an interval of the ECL computed replicate by replicate) instead of combining the bounds of its factors. Columns (`PD30_REPLICATES_COLUMNS`): `scenario`, `profile` (A and B), `estimator` (`k=3000`, `BS_wallets`), `interval` (`wallet`: the wallet bootstrap of Sections 16 and 17.4; `date_block`: the circular date-block bootstrap of Section 17.8), `block_length` (0 for the wallet rows, 1, 3 or 5 for the date-block rows), `replicate` (0 to $B-1$), `state` (origin state S2-S6) and `pd30` (the S7 column of $\mathbf{P}^{30}$ of that replicate). The wallet rows of $k = 3000$ are written only when the production credibility bootstrap is the one that fixes $k = 3000$ (`DATE_BLOCK_K3000_WALLET_INTERVAL`); otherwise they are omitted and the cell says so. **Consistency check, before the write:** for every combination of scenario, profile, estimator, interval, block length and state, the percentiles 2.5 and 97.5 of the replicates reproduce, within $10^{-12}$, the bound already exported (`pd30_cred_lo` and `pd30_cred_hi` of the credibility files, `pd30_block_low` and `pd30_block_high` of the date-block file); no replicate is missing or non-finite. The replicates are those already in memory: no random draw is made here and the other files are not touched. It reads nothing after $t$ (the replicates resample the calibration window $[t-30, t)$).

# %%
# --- 12. markov_pd30_replicates_not_for_prod.csv (Sections 16, 17.4 and 17.8); written after the eleven files above, which it does not touch -----
PD30_REPLICATES_EXPORT_PATH = INTERIM_DATA_DIR / "markov_pd30_replicates_not_for_prod.csv"
PD30_REPLICATES_COLUMNS = ["scenario", "profile", "estimator", "interval", "block_length", "replicate", "state", "pd30"]
PD30_REPLICATES_ESTIMATORS = ("k=3000", "BS_wallets")
PD30_REPLICATES_INTERVALS = ("wallet", "date_block")
PD30_REPLICATES_BOUND_TOLERANCE = 1e-12
PD30_REPLICATES_STATE_IDX = [STATE_INDEX[state] for state in TRANSIENT_STATES]


def exported_pd30_bounds(scenario_label: str, profile: str, estimator: str, interval: str, block_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of S2-S6 already exported for one group of replicates (credibility views or date-block table)."""
    if interval == "wallet":
        view = credibility_view if estimator == "k=3000" else credibility_wallets_view
        low = [float(view.loc[(scenario_label, profile, state), "pd30_cred_lo"]) for state in TRANSIENT_STATES]
        high = [float(view.loc[(scenario_label, profile, state), "pd30_cred_hi"]) for state in TRANSIENT_STATES]
        return np.array(low), np.array(high)
    rows = date_block_ci_df.loc[
        (date_block_ci_df["scenario"] == scenario_label) & (date_block_ci_df["profile"] == profile)
        & (date_block_ci_df["estimator"] == estimator) & (date_block_ci_df["block_length"] == block_length)
    ].set_index("state").loc[TRANSIENT_STATES]  # fmt: skip
    return rows["pd30_block_low"].to_numpy(dtype=float), rows["pd30_block_high"].to_numpy(dtype=float)


def pd30_replicate_frame(scenario_label: str, profile: str, estimator: str, interval: str, block_length: int, replicates: np.ndarray) -> pd.DataFrame:
    """Long table of one group of replicates (B, K) restricted to S2-S6, after checking that its percentiles are the exported bounds."""
    sample = np.asarray(replicates, dtype=float)[:, PD30_REPLICATES_STATE_IDX]
    assert np.isfinite(sample).all(), f"{scenario_label} | {profile} | {estimator} | {interval} | {block_length}: a non-finite PD30 replicate."
    low, high = np.percentile(sample, CI_PERCENTILES, axis=0)
    exported_low, exported_high = exported_pd30_bounds(scenario_label, profile, estimator, interval, block_length)
    assert np.allclose(low, exported_low, rtol=0.0, atol=PD30_REPLICATES_BOUND_TOLERANCE) and np.allclose(high, exported_high, rtol=0.0, atol=PD30_REPLICATES_BOUND_TOLERANCE), (
        f"{scenario_label} | {profile} | {estimator} | {interval} | {block_length}: the percentiles of the replicates are not the exported bounds."
    )
    n_replicates = sample.shape[0]
    return pd.DataFrame(
        {
            "scenario": scenario_label, "profile": profile, "estimator": estimator, "interval": interval, "block_length": block_length,
            "replicate": np.repeat(np.arange(n_replicates), len(TRANSIENT_STATES)), "state": np.tile(TRANSIENT_STATES, n_replicates), "pd30": sample.ravel(),
        }
    )[PD30_REPLICATES_COLUMNS]  # fmt: skip


def validate_pd30_replicates(table: pd.DataFrame, expected_rows: int) -> None:
    """Schema, key, values in [0, 1] (up to the stochastic tolerance), interval / block-length coherence and the row count of the replicates export."""
    assert list(table.columns) == PD30_REPLICATES_COLUMNS, "Unexpected columns in the PD30 replicates file."
    assert not table.duplicated(["scenario", "profile", "estimator", "interval", "block_length", "replicate", "state"]).any(), "Duplicated key in the PD30 replicates file."
    assert set(table["scenario"]) == set(SCENARIO_LABELS) and set(table["profile"]) == set(PROFILE_KEYS) and set(table["state"]) == set(TRANSIENT_STATES)
    assert set(table["estimator"]) <= set(PD30_REPLICATES_ESTIMATORS) and set(table["interval"]) <= set(PD30_REPLICATES_INTERVALS)
    assert (table.loc[table["interval"] == "wallet", "block_length"] == 0).all() and table.loc[table["interval"] == "date_block", "block_length"].isin(DATE_BLOCK_LENGTHS).all()
    assert table["replicate"].min() == 0 and table["pd30"].notna().all() and table["pd30"].between(0.0, 1.0 + STOCHASTIC_TOLERANCE).all()
    assert len(table) == expected_rows, "Unexpected number of rows in the PD30 replicates file."


pd30_replicate_parts, pd30_replicate_checks = [], 0
if not DATE_BLOCK_K3000_WALLET_INTERVAL:
    print(f"The wallet rows of k = 3000 are omitted: the production credibility bootstrap is k_source = '{SELECTED_K_SOURCE}', K_SELECTED = {K_SELECTED}, not the k = 3000 wallet interval.")
for _scenario_label in SCENARIO_LABELS:
    for _profile in PROFILE_KEYS:
        _c = CLASS_INDEX[_profile]
        for _estimator in PD30_REPLICATES_ESTIMATORS:
            _groups = []
            if _estimator == "BS_wallets":
                _groups.append(("wallet", 0, CRED_WALLETS_BOOT[_scenario_label]["pd30"][:, _c]))
            elif DATE_BLOCK_K3000_WALLET_INTERVAL:
                _groups.append(("wallet", 0, CRED_BOOT[_scenario_label]["pd30"][:, _c]))
            _groups += [("date_block", _length, _pd30_replicates[(_length, _scenario_label)][_estimator][:, _c]) for _length in DATE_BLOCK_LENGTHS]
            for _interval, _length, _replicates in _groups:
                pd30_replicate_parts.append(pd30_replicate_frame(_scenario_label, _profile, _estimator, _interval, _length, _replicates))
                pd30_replicate_checks += len(TRANSIENT_STATES)
pd30_replicates_df = pd.concat(pd30_replicate_parts, ignore_index=True)
pd30_replicates_expected_rows = sum(len(part) for part in pd30_replicate_parts)

validate_pd30_replicates(pd30_replicates_df, pd30_replicates_expected_rows)
pd30_replicates_reloaded = write_csv_exact(pd30_replicates_df, PD30_REPLICATES_EXPORT_PATH)
pd.testing.assert_frame_equal(pd30_replicates_reloaded, pd30_replicates_df, check_dtype=False, rtol=0, atol=0)
validate_pd30_replicates(pd30_replicates_reloaded, pd30_replicates_expected_rows)
print(f"Consistency check passed in {pd30_replicate_checks} cells (scenario, profile, estimator, interval, block length, state): the percentiles {CI_PERCENTILES} of the replicates are the exported bounds (tolerance {PD30_REPLICATES_BOUND_TOLERANCE:g}).")
print(f"  PD30 replicates: {repo_relative(PD30_REPLICATES_EXPORT_PATH)}  ({len(pd30_replicates_reloaded):,} rows; exact round trip OK)")

# %% [markdown]
# **13. `markov_shifted_window_pd_not_for_prod.csv` (Section 17.10).** One row per scenario, profile (A, B), estimator (`empirical`, `k=3000`, `BS_wallets`), window end and origin state S2-S6. Columns (`SHIFTED_WINDOW_COLUMNS`): `window_end_offset` (days before $t$ of the last day $s$ of the calibration window $[s-30, s]$: 3, 2, 1 or 0, where 0 is production), `window_first_date` and `window_last_date` (calendar dates of $s-30$ and $s$, `YYYY-MM-DD`), `pd30` (the PD30 of the estimator in its production form, with the labels up to $s$) and, for the segment and window, `n_s7_arrivals_window` (transitions into `S7` with origin day in $[s-30, s-1]$) and `n_s7_arrivals_last_interval` (those with origin day $s-1$); the two counts repeat on the rows of the segment. A sensitivity to the last days of the window; every input is dated at or before $s \le t$.

# %%
# --- 13. markov_shifted_window_pd_not_for_prod.csv (Section 17.10); written after the file above, which it does not touch -----------------------
SHIFTED_WINDOW_EXPORT_PATH = INTERIM_DATA_DIR / "markov_shifted_window_pd_not_for_prod.csv"


def validate_shifted_window(table: pd.DataFrame) -> None:
    """Schema, complete grid, dates, PD30 in [0, 1] (up to the stochastic tolerance) and arrival counts of the 17.10 export."""
    assert list(table.columns) == SHIFTED_WINDOW_COLUMNS, "Unexpected columns in the shifted-window file."
    keys = ["scenario", "profile", "estimator", "window_end_offset", "state"]
    assert not table.duplicated(keys).any(), "Duplicated key in the shifted-window file."
    assert set(table["scenario"]) == set(SCENARIO_LABELS) and set(table["profile"]) == set(PROFILE_KEYS) and set(table["state"]) == set(TRANSIENT_STATES)
    assert set(table["estimator"]) == set(SHIFTED_WINDOW_ESTIMATORS) and set(table["window_end_offset"]) == set(SHIFTED_WINDOW_OFFSETS)
    assert len(table) == len(SCENARIO_LABELS) * len(PROFILE_KEYS) * len(SHIFTED_WINDOW_ESTIMATORS) * len(SHIFTED_WINDOW_OFFSETS) * len(TRANSIENT_STATES)
    assert table["pd30"].notna().all() and table["pd30"].between(0.0, 1.0 + STOCHASTIC_TOLERANCE).all()
    assert (table["n_s7_arrivals_last_interval"] <= table["n_s7_arrivals_window"]).all() and (table["n_s7_arrivals_last_interval"] >= 0).all()
    first, last = pd.to_datetime(table["window_first_date"], format=DATE_FORMAT), pd.to_datetime(table["window_last_date"], format=DATE_FORMAT)
    assert ((last - first) == pd.Timedelta(OOS_WINDOW, unit="D")).all(), "A window is not 30 days long."
    scenario_valuation = table["scenario"].map({label: VALUATION_DATE[key] for key, label in SCENARIO_KEYS})
    assert (last == scenario_valuation - pd.to_timedelta(table["window_end_offset"], unit="D")).all(), "A window ends on a date other than t minus its offset."
    assert (table.groupby(["scenario", "profile", "window_end_offset"])[["n_s7_arrivals_window", "n_s7_arrivals_last_interval"]].nunique() == 1).all().all(), "The counts of a segment and window must repeat on its rows."


validate_shifted_window(shifted_window_pd_df)
shifted_window_reloaded = write_csv_exact(shifted_window_pd_df, SHIFTED_WINDOW_EXPORT_PATH)
pd.testing.assert_frame_equal(shifted_window_reloaded, shifted_window_pd_df, check_dtype=False, rtol=0, atol=0)
validate_shifted_window(shifted_window_reloaded)
print(f"  shifted windows: {repo_relative(SHIFTED_WINDOW_EXPORT_PATH)}  ({len(shifted_window_reloaded)} rows; exact round trip OK)")

# %% [markdown]
# **14. `markov_benchmark_30d_not_for_prod.csv` (Section 17.11).** The empirical benchmark against the PD30 of the chain at the pseudo-valuation $t-30$, in long format (`BENCHMARK_COLUMNS`). `row_type = reference_frequency`: one row per scenario, profile and origin state S2-S6 with `n_cohort` (wallets of the state on $t-60$), `n_events` (first arrivals at `S7` over $(t-60, t-30]$) and `expected` (the frequency; 0.5 for an empty state). `row_type = score`: one row per scope (`all` pools the four segments), outcome (`chain` or `followed`, the definitions of 17.7) and `method` (`benchmark`, `empirical`, `k=3000`, `BS_wallets`) with the expected and observed arrivals over $(t-30, t]$ (`expected`, `n_events`) and the mean binary log score and Brier score per wallet with their standard errors (`n_floored` counts the probabilities floored at $10^{-9}$ in the log score). `row_type = paired_difference`: the estimator minus the benchmark, wallet by wallet. A descriptive export; it reads nothing after $t$.

# %%
# --- 14. markov_benchmark_30d_not_for_prod.csv (Section 17.11); written after the file above, which it does not touch ------------------------------
BENCHMARK_EXPORT_PATH = INTERIM_DATA_DIR / "markov_benchmark_30d_not_for_prod.csv"


def validate_benchmark_30d(table: pd.DataFrame) -> None:
    """Schema, key, probabilities and counts of the 17.11 export."""
    assert list(table.columns) == BENCHMARK_COLUMNS, "Unexpected columns in the benchmark file."
    assert not table.duplicated(["scenario", "profile", "state", "outcome", "row_type", "method"]).any(), "Duplicated key in the benchmark file."
    assert set(table["row_type"]) == {"reference_frequency", "score", "paired_difference"}
    reference = table.loc[table["row_type"] == "reference_frequency"]
    assert len(reference) == len(SEGMENTS) * len(TRANSIENT_STATES) and reference["expected"].between(0.0, 1.0).all()
    assert (reference["n_events"] <= reference["n_cohort"]).all() and (reference["n_cohort"] >= 0).all()
    scores = table.loc[table["row_type"] == "score"]
    assert set(scores["method"]) == set(BENCHMARK_METHODS) and set(scores["outcome"]) == set(CAL30_OUTCOMES)
    assert len(scores) == (len(SEGMENTS) + 1) * len(BENCHMARK_METHODS) * len(CAL30_OUTCOMES)
    assert scores["expected"].between(0.0, scores["n_cohort"].max() + 1.0).all() and (scores["mean_brier"].dropna().between(0.0, 1.0)).all()
    assert (scores["mean_log_score"].dropna() <= 0.0).all(), "A mean log score above 0."
    parts = scores.loc[scores["scenario"] != "all"].groupby(["outcome", "method"])[["n_cohort", "n_events"]].sum()
    pooled = scores.loc[scores["scenario"] == "all"].set_index(["outcome", "method"])[["n_cohort", "n_events"]]
    assert (parts.sort_index() == pooled.sort_index()).all().all(), "The pooled scope is not the sum of the four segments."


validate_benchmark_30d(benchmark_30d_df)
benchmark_30d_reloaded = write_csv_exact(benchmark_30d_df, BENCHMARK_EXPORT_PATH)
pd.testing.assert_frame_equal(benchmark_30d_reloaded, benchmark_30d_df, check_dtype=False, rtol=0, atol=0)
validate_benchmark_30d(benchmark_30d_reloaded)
print(f"  benchmark at 30 days: {repo_relative(BENCHMARK_EXPORT_PATH)}  ({len(benchmark_30d_reloaded)} rows; exact round trip OK)")

# %% [markdown]
# ## 19. Results summary
#
# What the notebook delivers, section by section (no new numbers: the figures are in the tables above and in the exports).
#
# - **Panel and trajectories (Parts B-C).** The pure A and B wallets of each scenario, their daily states and the exit reason of every spell (`S1_repay`, `S7_hf`, `S7_liquidation_call`, `censored_filter_exit`, `censored_window_end`). Sections 9 and 9.1 report the sample sizes, the informative-censoring check and the `S7` outcomes that $\mathbf{N}$ does not see; Section 9.3 splits the arrivals at `S7` (liquidation or eligibility for liquidation) into only $HF \le 1$, only `liquidationCall` and both, and reconciles the counts; Section 9.4 describes the liquidation calls dated before $t$ (collateral seized, debt covered, snapshots around the event) and Section 9.5 the partial liquidations (share of the debt covered, position left open on $d+1$, repeated liquidations, where the uncovered debt appears). Section 9.6 follows the day-1 wallets that leave the profile filter up to $t$ with the snapshots of all borrowers (exit cause, followed outcome, `S7` and `S1` rates of leavers against stayers). Sections 2.6 and 6.1 fix the timeline of the valuation and check that no day after $t$ enters the labels.
# - **Matrices (Section 10).** Four daily matrices $\mathbf{P}$ (baseline and stress, profiles A and B) with their count matrices $\mathbf{N}$. The `S1` and `S7` rows are the identity by definition; an origin state with fewer than `MIN_ROW_DEPTH` transitions is flagged as thin, and one without transitions has no estimate.
# - **PD (Section 11).** $\text{PD}_i = [\mathbf{P}^{30}]_{i,S7}$ by origin state with the 95% wallet-bootstrap interval. Read the thin rows together with their interval. Section 11.3 audits the data behind every row (events, rule of three, share of bootstrap replicates with PD = 0, concentration in the top wallets, transitions needed for a $\pm 50\%$ interval).
# - **Auxiliary credibility classes (Sections 6.1, 9.2 and the end of 11.2).** The WBTC, AAVE and GOV classes (panel, chains, class sizes against the pre-registered minimum of 50 wallets on $t$, and the AAVE-into-GOV rule) and the objects `CLASS_TRANSITIONS` and `CLASS_WALLET_COUNTS` for the five classes. They enter only the credibility part (Sections 15-17) and its export; the A and B exports of Section 18 are unchanged.
# - **Calibration window (Section 12).** The sub-window comparison (days 1-15 versus 16-30, and rolling 10-day windows) shows whether the PD by state moves inside the 30-day window. The out-of-sample selection compares the window lengths of `WINDOW_GRID` by the one-day-ahead log score over the origins $t-30, \dots, t-1$ and applies the 1-SE rule to pick one $W^*$; Section 12.3 shows its impact on the PD. `CALIBRATION_DAYS` stays 30 unless the window decision is revised, and the 30 extra days of history never enter the production matrices: they serve this selection, the out-of-sample evaluations of Section 17 and the description of the liquidation calls dated before $t$ (Sections 9.4 and 9.5).
# - **Robustness (Part E).** Section 13 shows how the PD moves when the intermediate cut points are shifted by $\pm 0.05$ and Section 14 when the minimum debt rises to USD 1,000: they tell whether those choices matter for the thesis.
# - **Credibility across collateral classes (Part F, Sections 15-17).** The daily worsening series of every class, origin state and day, the Bühlmann-Straub variance components of each row and scenario (EPV, VHM, $k$, $Z$), the credibility matrices of the five classes with the collective of the scenario, the 30-day PD of the credibility matrix against the empirical one with a wallet bootstrap that re-estimates $k$, the rule when the variance of the hypothetical means is not positive, the out-of-sample evaluation and the pre-registered rule for the common $k$, and the extensions reported in 17.4 (extended grid of $k$, Bühlmann-Straub with wallets as periods, the case of every row), which do not change the result of 17.3. Section 17.5 shows the daily and 30-day credibility matrices of $k = 3000$ and of wallets as periods for the four segments, and their difference with the empirical matrices; the two estimators are reported side by side and neither is selected here. Sections 17.6, 17.7 and 17.8 are descriptive and select nothing: the scores of the arrivals at `S7` and `S1` at one day for the empirical, $k = 3000$ and wallets-as-periods estimators, the comparison of expected and observed arrivals at 30 days from the origin $t-30$, and the date-block bootstrap of the production PD30 intervals next to the wallet-bootstrap intervals. Section 17.9 is the sensitivity of the transition counts, the matrices and the PD30 to treating the wallets with a `liquidationCall` dated $t-31$ as `S7` on the first day of the window, reported against the production wallet intervals; it changes nothing in production. Profiles A and B are the segments of the thesis; the auxiliary classes only inform the variance components and the collective and appear in an annex.
# - **Exports (Section 18).** `markov_segment_params_not_for_prod.csv`, `markov_wallet_cohorts_not_for_prod.csv` (with the liquidation bonus of each collateral group and the four followed columns of Section 9.6) and `markov_credibility_not_for_prod.csv`, checked by an exact round trip. `markov_credibility_wallets_not_for_prod.csv` holds the second credibility estimator, wallets as periods (Section 17.4), with the same schema and `k_source = "bs_wallets"`; the two are reported at the same level. `markov_liquidation_observations_not_for_prod.csv` and `markov_liquidation_daily_risk_not_for_prod.csv` hold the liquidation calls dated in $[t-60, t-1]$ (Section 9.4), and `markov_partial_liquidations_not_for_prod.csv` the same calls by wallet and day with the position left open on $d+1$ and the later liquidation dates (Section 9.5). `markov_event_scores_not_for_prod.csv` (Section 17.6), `markov_calibration_30d_not_for_prod.csv` (Section 17.7) and `markov_date_block_ci_not_for_prod.csv` (Section 17.8) are descriptive: event-specific scores of the three estimators at one day, expected against observed arrivals at 30 days from the origin $t-30$ under both cohort rules, and the date-block intervals of the production PD30. `markov_window_start_sensitivity_not_for_prod.csv` (Section 17.9) holds the PD30 and the removed transitions under the window-start treatment next to production, with the reading-rule flag. A sample run writes under `data/sample/02_interim/` and its figures are not estimates (the sample is stratified, not representative).
#
# Open points: the out-of-time backtest (the final test) uses the `oot_*` columns of the cohort export; the choice between the two credibility estimators is left to temporal evaluations at valuation dates before $t$; the `S7` outcomes without an entry transition (Sections 9.1 and 9.3) should be reported apart in the in-sample backtest.

# %% [markdown]
# ## 20. Pilot: positions and events by profile
#
# What the pilot of each profile has to work with at the valuation date: how many positions are identified and how many events are observed, by scenario and profile, **with information up to $t$ only**. Nothing is estimated and no existing number changes; the section reuses the objects of Sections 4-9 and writes two descriptive exports.
#
# **1. Funnel on the snapshot of $t$** (00:00 UTC of the valuation date, all borrowers of the snapshot). Each step keeps a subset of the previous one:
#
# 1. *Borrowers with debt*: `total_debt_usd` $> 0$ on $t$.
# 2. *Debt 100% in USD stablecoins and at least `MIN_DEBT_USD`* (USD 100): the debt rule and the minimum debt of Sections 4-5.
# 3. *Class by collateral dominance* (`credibility_class` of Section 4): at least 85% of the collateral in one class and the rest only in the allowed groups, with positive collateral and every position priced. The classes are A (ETH and ETH liquid staking tokens), B (UNI + LINK), `WBTC`, `AAVE` and `GOV`; the wallets without a class $\ge$ 85% (including those without collateral) are counted apart. The step-3 counts of the five classes plus the unclassified add up to step 2.
# 4. *Hybrid wallets excluded* (A and B only): the profile of a wallet is the set of labels it shows in $[t-30, t]$ (Section 6) and a wallet that is A on some days and B on others is dropped. The count is of the wallets that are A (or B) on $t$ and hybrid in the window.
# 5. *Panel A / B*: pure wallets observed in the filter on $t$ (`pure_panel`, Section 6). Check: step 3 minus step 4 equals step 5.
#
# **2. Wallets and EAD on $t$.** The pure A and B wallets observed on $t$ with their `total_debt_usd` (the EAD of the ECL) and their state on $t$ as observed. The wallets already in `S7` on $t$ (by $HF \le 1$ or by a `liquidationCall` dated $t-1$, which lands on the snapshot of $t$) are reported apart from the transient ones, which are the wallets that carry a PD.
#
# **3. Arrivals at `S7` in the production calibration window $[t-30, t]$**, split into only $HF \le 1$ (`only_hf`), only `liquidationCall` (`only_liq`) and both, as in Section 9.3 (`kind = transition_in_N`: the transitions counted in $\mathbf{N}$; `first_observation_is_S7`: spells that start in `S7` and have no entry transition). On a full run the `transition_in_N` counts reproduce those of 9.3: baseline A 5 / 14 / 0, baseline B 0 / 0 / 0, stress A 1 / 170 / 0 and stress B 0 / 13 / 0.
#
# **4. Liquidations executed and dated in $[t-60, t-1]$** (Sections 9.4 and 9.5; **nothing dated $t$ or later**, and the snapshots used are those of $d$ and $d+1 \le t$): calls, wallet-days, distinct wallets and USD covered (oracle price of the event date); and the wallet-days with debt above USD 1 and collateral below the debt on the next snapshot, with that uncovered USD. "A" and "B" are the wallets with that profile flag on the snapshot of the event day $d$ (the rule of `profile_ab_before`, which does not apply the minimum debt); `all` is every wallet, with no profile filter. On a full run the uncovered USD of `all` reproduce Section 9.5: USD 217 in the baseline and USD 104,501 under stress. The liquidation window is the 60 days of the loaded history, longer than the calibration window, so it is not a count of the events of $\mathbf{N}$.
#
# **Assumptions.** The wallet is the unit of every count. The profile of a wallet is that of its labels in $[t-30, t]$ (Section 6) and every flag depends on the day alone (Section 4). An event dated $d$ is attached to the interval $d \to d+1$ (Section 7), so the events dated $t$ are not counted anywhere here.
#
# **Output.** `pilot_counts_df`, exported as `markov_pilot_counts_not_for_prod.csv` in long format (`scenario`, `segment` = `all`, `A` or `B`, `block`, `metric`, `value`; the block names carry the reference day or window), and `s7_trigger_split_df`, exported as `markov_s7_trigger_split_not_for_prod.csv` (the composition of Section 9.3 for the profiles A and B).

# %%
PILOT_COUNT_COLUMNS = ["scenario", "segment", "block", "metric", "value"]
PILOT_SEGMENTS = ["all"] + PROFILE_KEYS
PILOT_COUNTS_EXPORT_PATH = INTERIM_DATA_DIR / "markov_pilot_counts_not_for_prod.csv"
S7_TRIGGER_SPLIT_EXPORT_PATH = INTERIM_DATA_DIR / "markov_s7_trigger_split_not_for_prod.csv"
S7_TRIGGER_SPLIT_COLUMNS = ["scenario", "profile", "kind", "group", "n", "share", "median_debt_usd"]
PILOT_EXPECTED_S7_SPLIT = {  # full run, Section 9.3: (only_hf, only_liq, both) of the transitions counted in N
    ("baseline", "A"): (5, 14, 0), ("baseline", "B"): (0, 0, 0), ("stress", "A"): (1, 170, 0), ("stress", "B"): (0, 13, 0),
}
PILOT_EXPECTED_UNCOVERED_USD = {"baseline": 216.6, "stress": 104500.6}  # full run, Section 9.5 (all wallets)

pilot_rows = []


def add_pilot(scenario_key: str, segment: str, block: str, metric: str, value: float) -> None:
    pilot_rows.append({"scenario": SCENARIO_LABEL[scenario_key], "segment": segment, "block": block, "metric": metric, "value": float(value)})


# (1) Funnel on the snapshot of t, and (2) wallets and EAD on t.
for scenario_key, scenario_label in SCENARIO_KEYS:
    snapshot_t = user_day.loc[(user_day["scenario"] == scenario_key) & (user_day["day"] == T_IDX)]
    assert snapshot_t["wid"].is_unique and snapshot_t["date"].eq(VALUATION_DATE[scenario_key]).all(), "The funnel must use the snapshot of t only."
    with_debt = snapshot_t["total_debt_usd"] > 0
    debt_rule = with_debt & (snapshot_t["total_debt_usd"] >= MIN_DEBT_USD) & (snapshot_t["stable_debt_usd"] >= snapshot_t["total_debt_usd"] * (1.0 - STABLE_DEBT_TOLERANCE))
    labelled = snapshot_t.loc[debt_rule, "credibility_class"]
    add_pilot(scenario_key, "all", "funnel_snapshot_t", "1_borrowers_with_debt", with_debt.sum())
    add_pilot(scenario_key, "all", "funnel_snapshot_t", "2_stable_debt_and_min_debt", debt_rule.sum())
    for credibility_class in CREDIBILITY_CLASSES:
        add_pilot(scenario_key, "all", "funnel_snapshot_t", f"3_class_{credibility_class}", (labelled == credibility_class).sum())
    add_pilot(scenario_key, "all", "funnel_snapshot_t", "3_no_class_ge_85pct", (labelled == "").sum())
    assert int(debt_rule.sum()) == int((labelled != "").sum()) + int((labelled == "").sum()), "The classes do not add up to step 2."

    t_panel = pure_panel.loc[(pure_panel["scenario"] == scenario_key) & (pure_panel["day"] == T_IDX)]
    t_states = day_states.loc[(day_states["scenario"] == scenario_key) & (day_states["day"] == T_IDX)]
    assert len(t_states) == len(t_panel) and t_states["wid"].is_unique, "The states on t do not match the pure panel."
    for profile in PROFILE_KEYS:
        class_wids = snapshot_t.loc[debt_rule & (snapshot_t["credibility_class"] == profile), "wid"]
        hybrid = int((wallet_profile.reindex(class_wids.to_numpy()).to_numpy() == "A,B").sum())
        panel_t = t_panel.loc[t_panel["profile"] == profile]
        add_pilot(scenario_key, profile, "funnel_snapshot_t", "3_class_wallets", len(class_wids))
        add_pilot(scenario_key, profile, "funnel_snapshot_t", "4_hybrid_excluded", hybrid)
        add_pilot(scenario_key, profile, "funnel_snapshot_t", "5_panel_wallets", panel_t["wid"].nunique())
        assert len(class_wids) - hybrid == panel_t["wid"].nunique(), f"{scenario_key} | {profile}: class wallets minus hybrids differ from the panel on t."

        state_t = t_states.loc[t_states["profile"] == profile]
        in_s7 = state_t["state"] == "S7"
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "wallets", len(state_t))
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "ead_usd", state_t["total_debt_usd"].sum())
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "wallets_transient", (~in_s7).sum())
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "ead_usd_transient", state_t.loc[~in_s7, "total_debt_usd"].sum())
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "wallets_already_s7", in_s7.sum())
        add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", "ead_usd_already_s7", state_t.loc[in_s7, "total_debt_usd"].sum())
        for state in TRANSIENT_STATES:
            add_pilot(scenario_key, profile, "wallets_ead_snapshot_t", f"wallets_state_{state}", (state_t["state"] == state).sum())

# (3) Arrivals at S7 in [t-30, t], by trigger (Section 9.3).
pilot_split_rows = []
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        arrivals_class = s7_arrivals_by_class[(scenario_key, profile)]
        for kind in ("transition_in_N", "first_observation_is_S7"):
            part = arrivals_class.loc[arrivals_class["kind"] == kind]
            for group in S7_ARRIVAL_GROUPS:
                add_pilot(scenario_key, profile, "s7_arrivals_window_t30_t", f"{kind}__{group}", (part["group"] == group).sum())
            add_pilot(scenario_key, profile, "s7_arrivals_window_t30_t", f"{kind}__total", len(part))
        composition = s7_composition.loc[(s7_composition["scenario"] == scenario_key) & (s7_composition["class"] == profile)]
        pilot_split_rows.append(composition.assign(scenario=scenario_label).rename(columns={"class": "profile"}))
s7_trigger_split_df = pd.concat(pilot_split_rows, ignore_index=True)[S7_TRIGGER_SPLIT_COLUMNS]

# (4) Liquidations executed and dated in [t-60, t-1], and the debt left uncovered on the next snapshot (Sections 9.4 and 9.5).
for scenario_key, scenario_label in SCENARIO_KEYS:
    valuation = VALUATION_DATE[scenario_key]
    wallet_days = partial_liquidations_df.loc[partial_liquidations_df["scenario"] == scenario_label].copy()
    wallet_days["date"] = pd.to_datetime(wallet_days["date"])
    assert wallet_days.empty or (wallet_days["date"].max() <= valuation - ONE_DAY and wallet_days["date"].min() >= valuation - pd.Timedelta(HISTORY_DAYS, unit="D")), "A liquidation outside [t-60, t-1]."
    flags = user_day.loc[(user_day["scenario"] == scenario_key) & (user_day["date"] < valuation), ["user_id", "date", "is_profile_a", "is_profile_b"]]
    flags = flags.assign(user_id=flags["user_id"].str.lower())
    wallet_days = wallet_days.merge(flags, on=["user_id", "date"], how="left", validate="one_to_one")
    wallet_days["is_profile_a"] = wallet_days["is_profile_a"].eq(True)
    wallet_days["is_profile_b"] = wallet_days["is_profile_b"].eq(True)
    assert int((wallet_days["is_profile_a"] | wallet_days["is_profile_b"]).sum()) == int(wallet_days["profile_ab_before"].sum()), "The A and B flags differ from profile_ab_before."
    for segment in PILOT_SEGMENTS:
        rows = wallet_days if segment == "all" else wallet_days.loc[wallet_days[f"is_profile_{segment.lower()}"]]
        uncovered = rows.loc[rows["has_before"] & rows["has_after"] & rows["uncovered_flag"]]
        block = "liquidations_t60_to_t1"
        add_pilot(scenario_key, segment, block, "liquidation_calls", rows["n_calls"].sum())
        add_pilot(scenario_key, segment, block, "wallet_days", len(rows))
        add_pilot(scenario_key, segment, block, "wallets", rows["user_id"].nunique())
        add_pilot(scenario_key, segment, block, "covered_usd", rows["covered_usd"].sum())
        add_pilot(scenario_key, segment, block, "wallet_days_with_both_snapshots", (rows["has_before"] & rows["has_after"]).sum())
        add_pilot(scenario_key, segment, block, "wallet_days_uncovered_next_day", len(uncovered))
        add_pilot(scenario_key, segment, block, "uncovered_usd", uncovered["uncovered_usd"].sum())

pilot_counts_df = pd.DataFrame(pilot_rows)[PILOT_COUNT_COLUMNS]
assert not pilot_counts_df.duplicated(["scenario", "segment", "block", "metric"]).any() and np.isfinite(pilot_counts_df["value"]).all()

# Display, one table per block.
pilot_view = pilot_counts_df.assign(column=lambda frame: frame["scenario"] + " | " + frame["segment"])
column_order = [f"{SCENARIO_LABEL[scenario_key]} | {segment}" for scenario_key, _ in SCENARIO_KEYS for segment in PILOT_SEGMENTS]
for block_name, block in pilot_view.groupby("block", sort=False):
    wide = block.pivot(index="metric", columns="column", values="value").reindex(columns=[column for column in column_order if column in set(block["column"])])
    wide = wide.reindex(block["metric"].drop_duplicates())
    print(f"{block_name}:")
    display(wide.round(1))

# Checks against the earlier sections (the figures of the full run are asserted as printed flags, not as errors).
for scenario_key, scenario_label in SCENARIO_KEYS:
    for profile in PROFILE_KEYS:
        got = tuple(int(pilot_counts_df.loc[(pilot_counts_df["scenario"] == scenario_label) & (pilot_counts_df["segment"] == profile) & (pilot_counts_df["metric"] == f"transition_in_N__{group}"), "value"].iloc[0]) for group in S7_ARRIVAL_GROUPS)
        direct = tuple(int(s7_composition.loc[(s7_composition["scenario"] == scenario_key) & (s7_composition["class"] == profile) & (s7_composition["kind"] == "transition_in_N") & (s7_composition["group"] == group), "n"].iloc[0]) for group in S7_ARRIVAL_GROUPS)
        assert got == direct, f"{scenario_key} | {profile}: the pilot split differs from Section 9.3."
        if not IS_SAMPLE_RUN:
            print(f"  S7 arrivals (only HF / only liquidationCall / both), {scenario_key} {profile}: {got}  reproduces Section 9.3: {got == PILOT_EXPECTED_S7_SPLIT[(scenario_key, profile)]}")
    uncovered_usd = float(pilot_counts_df.loc[(pilot_counts_df["scenario"] == scenario_label) & (pilot_counts_df["segment"] == "all") & (pilot_counts_df["metric"] == "uncovered_usd"), "value"].iloc[0])
    section_95 = float(partial_liquidations_df.loc[(partial_liquidations_df["scenario"] == scenario_label) & partial_liquidations_df["has_before"] & partial_liquidations_df["has_after"] & partial_liquidations_df["uncovered_flag"], "uncovered_usd"].sum())
    assert np.isclose(uncovered_usd, section_95, rtol=1e-9, atol=1e-6), f"{scenario_label}: the uncovered USD differ from Section 9.5."
    if not IS_SAMPLE_RUN:
        print(f"  uncovered USD on the next snapshot, {scenario_key}, all wallets: {uncovered_usd:,.1f}  reproduces Section 9.5: {abs(uncovered_usd - PILOT_EXPECTED_UNCOVERED_USD[scenario_key]) < 1.0}")


def validate_pilot_exports(counts: pd.DataFrame, split: pd.DataFrame) -> None:
    """Schema, keys and consistency of the two pilot exports."""
    assert list(counts.columns) == PILOT_COUNT_COLUMNS and list(split.columns) == S7_TRIGGER_SPLIT_COLUMNS, "Unexpected columns in a pilot export."
    assert not counts.duplicated(["scenario", "segment", "block", "metric"]).any() and not split.duplicated(["scenario", "profile", "kind", "group"]).any()
    assert set(counts["scenario"]) == set(SCENARIO_LABELS) and set(counts["segment"]) == set(PILOT_SEGMENTS) and (counts["value"] >= 0).all()
    assert set(split["scenario"]) == set(SCENARIO_LABELS) and set(split["profile"]) == set(PROFILE_KEYS) and set(split["group"]) == set(S7_ARRIVAL_GROUPS + ["total"])
    assert len(split) == len(SCENARIO_LABELS) * len(PROFILE_KEYS) * 2 * (len(S7_ARRIVAL_GROUPS) + 1)
    total = split.loc[split["group"] == "total"].set_index(["scenario", "profile", "kind"])["n"]
    parts = split.loc[split["group"] != "total"].groupby(["scenario", "profile", "kind"])["n"].sum()
    assert (total.sort_index() == parts.sort_index()).all(), "The S7 groups do not add up to the total."


validate_pilot_exports(pilot_counts_df, s7_trigger_split_df)
pilot_counts_reloaded = write_csv_exact(pilot_counts_df, PILOT_COUNTS_EXPORT_PATH)
s7_trigger_split_reloaded = write_csv_exact(s7_trigger_split_df, S7_TRIGGER_SPLIT_EXPORT_PATH)
pd.testing.assert_frame_equal(pilot_counts_reloaded, pilot_counts_df, check_dtype=False, rtol=0, atol=0)
pd.testing.assert_frame_equal(s7_trigger_split_reloaded, s7_trigger_split_df, check_dtype=False, rtol=0, atol=0)
validate_pilot_exports(pilot_counts_reloaded, s7_trigger_split_reloaded)
print(f"  pilot counts: {repo_relative(PILOT_COUNTS_EXPORT_PATH)}  ({len(pilot_counts_reloaded)} rows; exact round trip OK)")
print(f"  S7 trigger split: {repo_relative(S7_TRIGGER_SPLIT_EXPORT_PATH)}  ({len(s7_trigger_split_reloaded)} rows; exact round trip OK)")
