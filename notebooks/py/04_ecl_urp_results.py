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
# # Expected Credit Loss and User Risk Premium: integrated results on the Aave v3 valuation cohorts
#
# ## 0. Purpose and assumptions
#
# **Purpose.** One table per scenario $\times$ profile that follows the whole actuarial chain, step by step, so that the economic sense of the numbers can be judged before any premium is built on them:
#
# $$\text{number of wallets} \;\to\; \text{initial distribution by state} \;\to\; \mathbf{P} \;\to\; \mathbf{P}^{30} \;\to\; \text{PD by state} \;\to\; \text{LGD} \;\to\; \text{ECL}.$$
#
# The exercise follows the actuarial logic of **frequency and severity**: the frequency is the probability that a wallet reaches a liquidation event within 30 days (the PD of a Markov chain over Health Factor states) and the severity is the loss rate if it does (the LGD). It is **not** an IFRS 9 implementation and not an accounting validation: nothing here is a provision, a staging of exposures or a statement about bad debt. Two readings are fixed once and used throughout. (i) `S7` is a **composite event**, "liquidation or eligibility for liquidation" (a snapshot with $HF \le 1$ or a `liquidationCall` on the wallet in the snapshot interval), so the PD is the 30-day probability of **first arrival** at `S7`, not the probability that the protocol ends with bad debt. (ii) The LGD is a **loss measure under a conservative tail severity with explicit assumptions** (a 99% tail of the one-day collateral loss, comonotonic across assets, with the liquidation threshold and bonus of the wallet); it is not the expected loss conditional on liquidation. The output $\mathrm{ECL}/\mathrm{EAD}$ is a **30-day** loss rate. The User Risk Premium (URP) is a later application of it: this notebook does not annualise the 30-day rate into a premium.
#
# The notebook has two parts.
#
# - **Part 1 (Sections 1-5): the PD side.** It loads the exports of notebooks 02 and 03, validates them, describes the valuation cohort (the wallets observed at $t$) and the market risk of its collateral by profile, for `S2`-`S6` and by Health Factor band (Section 2.1, written to `data/02_interim/ecl_profile_market_risk_not_for_prod.csv` and `data/02_interim/ecl_profile_market_risk_by_state_not_for_prod.csv`), shows the daily $\mathbf{P}$ with the depth of every cell, the 30-day $\mathbf{P}^{30}$ and the PD by state with its bootstrap interval (Section 4.1), and the **credibility PD** (Section 4.2): the Buhlmann-Straub estimator across collateral classes of notebook 02 (its Sections 15-17) in its **two estimators, which are reported at the same level**: the common constant $k$ (Section 4.2) and the wallets as the periods of the decomposition (Section 4.2.1). Both are validated here (rows sum to 1, $\mathbf{P}_{cred}^{30}$ reproduces the exported PD) and compared with the empirical one. Section 5 runs the **in-sample backtest** on the day-1 cohort with the three matrices, with the wallets that left the profile filter **followed** to $t$ as the reference comparison. The end of Section 5 adds the **30-day calibration from an origin before $t$** (notebook 02, Section 17.7, `markov_calibration_30d_not_for_prod.csv`): each estimator is fitted on $[t-60, t-30]$ and compared with the arrivals over $(t-30, t]$. It evaluates the method at an earlier date, selects nothing, and is skipped if the file is absent.
# - **Part 2 (Sections 6-9, the Appendix and Section 10): LGD and ECL for the three retained LGD alternatives.** **LGD3** is the main specification: the LGD averaged over the tail of the conditional one-day loss of a GARCH-EVT model (notebook 03, Section 19), i.e. the ES of the loss given the volatility state of the valuation date. **LGD2** is the same tail average under the unconditional loss distribution (the comparison without conditioning) and **LGD1** the reference: the ES 99% price shock plugged into the LGD formula. A fourth column, **LGD1-cond** (the conditional ES price shock plugged into the LGD formula), exists only to decompose the step from LGD1 to LGD3. The main results (Sections 7-8) cross the **three PD estimators** (empirical, credibility with common $k$, credibility with the wallets as periods) with the three LGDs; neither credibility estimator is presented as the selected one, and every table of the main flow is shown for both. Section 7 also shows the LGD weighted by EAD $\times$ PD next to the EAD-weighted one and, apart from the prospective totals, the wallets that are already in `S7` at $t$ (Section 7.2). The discarded variants and the sensitivities are in the **Appendix** (A.9: per-asset liquidation bonus; A.10: exploratory severity conditional on liquidation; A.11 and A.12: two **extensions** that change no number of the main flow, an asymmetric GJR variance for UNI and a counterfactual with the collateral parameters of profile A applied to profile B, exported apart to `data/02_interim/ecl_gjr_uni_not_for_prod.csv` and `data/02_interim/ecl_common_params_not_for_prod.csv`). Section 10 exports **all 19 variants of the previous flow** (the retained LGD1 and LGD2 and the discarded ones) to `data/02_interim/ecl_variants_not_for_prod.csv` (unchanged), the main results to `data/02_interim/ecl_main_not_for_prod.csv` (the rows of the empirical and of the common-$k$ estimator come first, then those of `credibility_wallets`) and the LGD3-$\tau$ results to `data/02_interim/ecl_lgd3_tau_not_for_prod.csv`. Section 8.5 ends with a **sensitivity of ECL/EAD to the date-block bounds of the PD** (notebook 02, Section 17.8): for both credibility estimators and LGD1, LGD2 and LGD3 it recomputes the `S2`-`S6` loss rate at the wallet bounds and at the date-block bounds for $L = 1, 3, 5$, and writes it apart to `data/02_interim/ecl_date_block_bounds_not_for_prod.csv` (skipped if the file is absent; no table above it and no existing export changes). Section 8.5.1 follows it with an **interval of the ECL computed replicate by replicate** from the PD replicates of notebook 02 (`data/02_interim/markov_pd30_replicates_not_for_prod.csv`), written apart to `data/02_interim/ecl_replicate_ci_not_for_prod.csv` (skipped if the file is absent), and Appendix A.13 is a sensitivity to **calibration windows that end one to three days before $t$**, with the portfolio fixed at $t$ (`data/02_interim/markov_shifted_window_pd_not_for_prod.csv`), written apart to `data/02_interim/ecl_shifted_window_not_for_prod.csv` (skipped if the file is absent); neither changes a table or an export of the main flow. A sensitivity of LGD2 and LGD3 to the GPD shape $\xi$ (notebook 03 Section 19.9) is in Section 8.6; it is not exported and is skipped if its file is absent.
#
# **Assumptions (all inherited from the fixed methodological decisions of the project; none is re-litigated here).**
#
# 1. **Horizon $K = 30$ days.** $\mathrm{PD}_i = [\mathbf{P}^{30}]_{i,S7}$ is the probability that a wallet that starts in state $i$ at $t$ **arrives at `S7` for the first time** within the next 30 days (first passage: `S7` is absorbing).
# 2. **`S1` (observed repayment) and `S7` (liquidation event) are absorbing.** `S7` is a **composite, technical event** ("liquidation or eligibility for liquidation": $HF \le 1$ on a snapshot, or a `liquidationCall` in the interval that ends on the snapshot), not an economic default: the matrix estimates the probability of the event, and the LGD says what the event costs the protocol under the stated severity assumptions. That keeps $\text{EAD} \times \text{PD} \times \text{LGD}$ coherent as frequency times severity; it is not the probability of bad debt.
# 3. **Calibration window $[t-30, t]$.** $\mathbf{N}$, $\mathbf{P}$ and $\mathbf{P}^{30}$ come from notebook 02 (the `n_S*` columns of `markov_segment_params_not_for_prod.csv`), the credibility rows from `markov_credibility_not_for_prod.csv` and `markov_credibility_wallets_not_for_prod.csv`; the EVT shocks and the GARCH-EVT conditional quantiles come from notebook 03. **No datum of the out-of-time window $(t, t+30]$ is used in this notebook**: the `oot_*` columns of the cohort file are ignored on purpose (they belong to the out-of-time backtest). A `liquidationCall` dated $d$ is attached to the transition $d \to d+1$, so on the snapshot of $t$ the wallets in `S7` because of a call are those liquidated on $t-1$; the calls dated $t$ itself (in stress, 5 August, the crash day) belong to the out-of-time window.
# 4. **Base panel:** users-days with total debt $\ge$ USD 100 (`min_debt_usd = 100`).
# 5. **Profiles:** A ($\ge 85\%$ ETH/LST collateral) and B ($\ge 85\%$ UNI + LINK), stablecoin debt only.
# 6. **Valuation cohort** = wallets observed at $t$ (EAD = their total debt at $t$). **In-sample backtest cohort** = wallets observed on day $t-30$, without late entrants.
# 7. **LGD side (Part 2):** shocks are per asset, weighted by each wallet's collateral composition, with **comonotonic** dependence (all assets fall at once by their own expected shortfall); stablecoin collateral is not shocked (parity), LSTs take the ETH shock; the LGD is a 1-day severity measure, a **recovery shortfall under a stylised liquidation** (one liquidation of the whole position, at the prices of the shock, from $HF = 1$; the loss is that of the liquidity providers of the debt reserve, and the introduction of Part 2 gives the rules and the scope of the simplification) evaluated at the liquidation trigger (the 30-day path to the trigger is already inside the PD), and is a **conservative tail severity, not the expected loss conditional on liquidation**: it assumes that the liquidation takes place at $HF_{entry}$ and that the collateral then loses its 99% tail shock. The loss is measured in units of the **debt stablecoin**, whose parity is kept in the base variants; Appendix A.2 (the variants `S_depeg_debt_*`) adds a sensitivity to a move of that stablecoin between the trigger and the liquidation.
# 8. **Three PD estimators.** *Empirical*: the row-normalised counts of the segment (Section 4.1). *Credibility*: each transient row is a Z-weighted mix of the empirical row and the collective of the five collateral classes (A, B, WBTC, AAVE, GOV), with $Z = n/(n+k)$ (Section 4.2); it keeps the same chain (S1 and S7 absorbing, K = 30), so only the transient rows change. There are **two credibility estimators and both are main estimators**: with a **common $k$** for the five rows (`pd_estimator = "credibility"`, file `markov_credibility_not_for_prod.csv`) and with the **wallets as the periods** of the Buhlmann-Straub decomposition, a row-specific $k$ (`pd_estimator = "credibility_wallets"`, file `markov_credibility_wallets_not_for_prod.csv`). Fixed in advance; not re-litigated here.
# 9. **Dev-sample caveat.** Runs on `data/sample/` (a stratified sample, not representative) only check the code and the assertions; **no figure printed by a sample run is an estimate**. The full run is launched by the user, and the interpretation texts below are written to be read against that run.

# %% [markdown]
# ---
# # Part 1: the PD side
#
# ## 1. Load and validate the inputs
#
# Six files from `data/02_interim/` are read in this section (the older `notebook_export_*` Markov files are not used); more are read where they are used and validated there: `markov_credibility_not_for_prod.csv` and `markov_credibility_wallets_not_for_prod.csv` (notebook 02, Sections 15-17, exported in Section 18; the two credibility estimators) in Section 4.2, and `evt_garch_params_not_for_prod.csv` (notebook 03, Section 24.4) in Section 6.4. **Optional inputs of the Appendix** (a clear message is printed and the subsection is skipped if they are absent): the columns `lb_eth_core, lb_wbtc, lb_uni, lb_link, lb_stable` of the cohort file (the collateral-weighted liquidation bonus of each collateral group; Appendix A.9) and `evt_conditional_severity_nodes_not_for_prod.csv` with `evt_conditional_severity_summary_not_for_prod.csv` (notebook 03; Appendix A.10) and `evt_gjr_uni_nodes_not_for_prod.csv` (notebook 03, Sections 19.11 and 24.9; Appendix A.11). **Optional inputs of Sections 5 and 8.5** (a clear message is printed and the subsection is skipped if they are absent): `markov_calibration_30d_not_for_prod.csv` (notebook 02, Section 17.7) and `markov_date_block_ci_not_for_prod.csv` (notebook 02, Section 17.8). The cohort file may also carry four **optional trailing columns** (`followed_final_state`, `followed_event_date`, `followed_s7_trigger`, `filter_exit_cause`, appended at the end by a later task): the loader accepts them, checks that they are the last columns of the file when present, and this notebook does not use them.
#
# - `markov_segment_params_not_for_prod.csv` (notebook 02, Section 18): per scenario $\times$ profile $\times$ origin state, the counts $n_{S1..S7}$, the full row of $\mathbf{P}^{30}$, the 30-day PD with its wallet-bootstrap interval, and the row depth. Only the base rows (`min_debt_usd = 100`) are used for the main tables.
# - `markov_wallet_cohorts_not_for_prod.csv` (notebook 02, Section 18): one row per wallet and cohort.
# - `evt_shock_grid_not_for_prod.csv`, `evt_breakeven_not_for_prod.csv` and `notebook_export_evt_shocks_not_for_prod.csv` (notebook 03): ES price shocks by asset, level and horizon; break-even shocks with the Aave LT/LB; the ES 99% base shocks.
# - `evt_tail_shock_nodes_not_for_prod.csv` (notebook 03, Section 24.3): the price shock of every asset at the tail nodes $u_j$ of each level, horizon and `method`: the unconditional nodes (`closed_form`, `monte_carlo`) are the input of the tail-averaged LGD (LGD2, and the `*t` variants of the Appendix), and the `garch_evt` nodes (GARCH-EVT conditional shocks, $p = 0.99$, $h = 1$) the input of LGD3. The file must be filtered by `method`.
#
# **Validation.** From the counts the daily matrix is rebuilt: each transient row is normalised by its sum, the rows of `S1` and `S7` are the identity (absorbing by definition), and a transient row without observed transitions is also the identity (it cannot be estimated). Then $\mathbf{P}^{30}$ is recomputed and compared with the exported `p30_*` columns (absolute tolerance $10^{-10}$), and the PD (column `S7`) with `pd30_point`. For an empty row the export leaves `p30_*` and `pd30_*` empty; the rebuilt identity row gives PD $= 0$, which is **not an estimate**: the cell is flagged and the point PD is used as 0 with a degenerate interval.

# %%
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

sys.path.append(os.path.abspath(".."))

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (10, 5),
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.frameon": True,
        "axes.spines.top": False,
    }
)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 80)

REPO_ROOT = Path("..").resolve()  # the notebooks run from notebooks/


def repo_relative(path: Path) -> str:
    """Path relative to the repository root, for messages (the outputs carry no machine-specific prefix)."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else Path(path).as_posix()


INTERIM_DATA_DIR = Path(os.environ.get("ECL_INTERIM_DATA_DIR", "../data/02_interim"))
SEGMENT_PARAMS_PATH = INTERIM_DATA_DIR / "markov_segment_params_not_for_prod.csv"
COHORTS_PATH = INTERIM_DATA_DIR / "markov_wallet_cohorts_not_for_prod.csv"
SHOCK_GRID_PATH = INTERIM_DATA_DIR / "evt_shock_grid_not_for_prod.csv"
BREAKEVEN_PATH = INTERIM_DATA_DIR / "evt_breakeven_not_for_prod.csv"
BASE_SHOCKS_PATH = INTERIM_DATA_DIR / "notebook_export_evt_shocks_not_for_prod.csv"
TAIL_NODES_PATH = INTERIM_DATA_DIR / "evt_tail_shock_nodes_not_for_prod.csv"
CREDIBILITY_PATH = INTERIM_DATA_DIR / "markov_credibility_not_for_prod.csv"  # credibility estimator with a common k, read and validated in Section 4.2
CREDIBILITY_WALLETS_PATH = INTERIM_DATA_DIR / "markov_credibility_wallets_not_for_prod.csv"  # second credibility estimator (wallets as periods), read in Section 4.2.1
GARCH_PARAMS_PATH = INTERIM_DATA_DIR / "evt_garch_params_not_for_prod.csv"  # read and validated in Section 6.4
XI_NODES_PATH = INTERIM_DATA_DIR / "evt_xi_sensitivity_nodes_not_for_prod.csv"  # optional, read in Section 8.6 if it exists
ECL_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_variants_not_for_prod.csv"
ECL_MAIN_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_main_not_for_prod.csv"
ECL_LGD3_TAU_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_lgd3_tau_not_for_prod.csv"
COND_SEVERITY_NODES_PATH = INTERIM_DATA_DIR / "evt_conditional_severity_nodes_not_for_prod.csv"  # optional, read in Appendix A.10 if it exists
COND_SEVERITY_SUMMARY_PATH = INTERIM_DATA_DIR / "evt_conditional_severity_summary_not_for_prod.csv"  # optional, read in Appendix A.10 if it exists
PARTIAL_LIQ_PATH = INTERIM_DATA_DIR / "markov_partial_liquidations_not_for_prod.csv"  # optional, read in the introduction of Part 2 if it exists
GJR_UNI_NODES_PATH = INTERIM_DATA_DIR / "evt_gjr_uni_nodes_not_for_prod.csv"  # optional, read in Appendix A.11 if it exists
ECL_GJR_UNI_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_gjr_uni_not_for_prod.csv"  # written by Appendix A.11
ECL_COMMON_PARAMS_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_common_params_not_for_prod.csv"  # written by Appendix A.12
CALIBRATION_30D_PATH = INTERIM_DATA_DIR / "markov_calibration_30d_not_for_prod.csv"  # optional, read at the end of Section 5 if it exists
DATE_BLOCK_CI_PATH = INTERIM_DATA_DIR / "markov_date_block_ci_not_for_prod.csv"  # optional, read at the end of Section 8.5 if it exists
ECL_DATE_BLOCK_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_date_block_bounds_not_for_prod.csv"  # written at the end of Section 8.5
REPLICATES_PATH = INTERIM_DATA_DIR / "markov_pd30_replicates_not_for_prod.csv"  # optional, read in Section 8.5.1 if it exists
ECL_REPLICATE_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_replicate_ci_not_for_prod.csv"  # written at the end of Section 8.5.1
SHIFTED_WINDOW_PATH = INTERIM_DATA_DIR / "markov_shifted_window_pd_not_for_prod.csv"  # optional, read in Appendix A.13 if it exists
ECL_SHIFTED_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_shifted_window_not_for_prod.csv"  # written at the end of Appendix A.13

SCENARIOS = ["baseline_mar2024", "stress_aug2024"]
PROFILES = ["A", "B"]
SEGMENTS = [(scenario, profile) for scenario in SCENARIOS for profile in PROFILES]
VALUATION_DATE = {"baseline_mar2024": "2024-03-15", "stress_aug2024": "2024-08-05"}
DAY1_DATE = {"baseline_mar2024": "2024-02-14", "stress_aug2024": "2024-07-06"}

STATE_ORDER = [f"S{i}" for i in range(1, 8)]
TRANSIENT_STATES = STATE_ORDER[1:6]  # S2..S6
ABSORBING_STATES = ["S1", "S7"]
STATE_INDEX = {state: idx for idx, state in enumerate(STATE_ORDER)}
N_STATES = len(STATE_ORDER)
S1_IDX, S7_IDX = STATE_INDEX["S1"], STATE_INDEX["S7"]
ABSORBING_IDX = [STATE_INDEX[state] for state in ABSORBING_STATES]

HORIZON_DAYS = 30
BASE_MIN_DEBT_USD = 100.0
STOCHASTIC_TOLERANCE = 1e-9
P30_TOLERANCE = 1e-10
MIN_ROW_DEPTH = 30  # same threshold as notebook 02 (thin origin states)
MIN_S7_EVENTS = 5  # an origin state with fewer observed S7 transitions is flagged


def segment_name(segment: tuple[str, str]) -> str:
    """Short label of a (scenario, profile) segment, e.g. ``baseline | A``."""
    return f"{segment[0].split('_')[0]} | {segment[1]}"


SEGMENT_LABELS = [segment_name(segment) for segment in SEGMENTS]

REQUIRED_SEGMENT_COLUMNS = (
    ["scenario", "profile", "current_state"]
    + [f"n_{state}" for state in STATE_ORDER]
    + [f"p30_{state}" for state in STATE_ORDER]
    + ["pd30_point", "pd30_ci_low", "pd30_ci_high", "min_debt_usd", "row_depth", "row_empty"]
)
REQUIRED_COHORT_COLUMNS = [
    "scenario", "profile", "user_id", "cohort", "date", "state", "health_factor", "total_debt_usd",
    "total_collateral_usd", "eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd", "lt_w", "lb_w",
    "is_late_entrant", "final_state", "event_date", "exit_reason", "s7_trigger", "hf_at_s7_entry",
    "hf_at_s7_entry_prev_day", "days_s7_to_liquidation", "oot_outcome", "oot_event_date",
]  # fmt: skip
OPTIONAL_COHORT_COLUMNS = ["followed_final_state", "followed_event_date", "followed_s7_trigger", "filter_exit_cause"]  # appended at the END of the file by a later task; accepted, not used here
REQUIRED_TAIL_NODE_COLUMNS = ["scenario", "asset", "confidence_level", "horizon_days", "method", "node", "u", "price_shock"]


def daily_matrix_from_counts(counts: np.ndarray) -> np.ndarray:
    """Row-stochastic daily matrix from a (K, K) count matrix.

    Each transient row is normalised by its sum. The rows of S1 and S7 (absorbing by definition) and the
    transient rows without any observed transition (not estimable) are identity rows.
    """
    totals = counts.sum(axis=1, keepdims=True)
    safe_totals = np.where(totals > 0, totals, 1.0)
    daily = np.where(totals > 0, counts / safe_totals, np.eye(N_STATES))
    for idx in ABSORBING_IDX:
        daily[idx, :] = 0.0
        daily[idx, idx] = 1.0
    return daily


def load_markov_segments(params: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """Rebuild N, daily P, P^30 and the PD table of every segment, checking them against the export."""
    segments: dict[tuple[str, str], dict] = {}
    for segment in SEGMENTS:
        block = params.loc[(params["scenario"] == segment[0]) & (params["profile"] == segment[1])]
        assert len(block) == N_STATES and block["current_state"].is_unique, f"{segment}: expected one row per state."
        block = block.set_index("current_state").loc[STATE_ORDER]

        counts = block[[f"n_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
        assert np.isfinite(counts).all() and (counts >= 0).all(), f"{segment}: invalid counts."
        assert counts[ABSORBING_IDX].sum() == 0, f"{segment}: counts on an absorbing row."
        row_depth = counts.sum(axis=1)
        assert np.array_equal(row_depth, block["row_depth"].to_numpy(dtype=float)), f"{segment}: row_depth mismatch."
        row_empty = pd.Series((row_depth == 0) & np.isin(STATE_ORDER, TRANSIENT_STATES), index=STATE_ORDER)
        assert np.array_equal(row_empty.to_numpy(), block["row_empty"].astype(bool).to_numpy()), f"{segment}: row_empty mismatch."

        daily = daily_matrix_from_counts(counts)
        assert np.allclose(daily.sum(axis=1), 1.0, atol=STOCHASTIC_TOLERANCE), f"{segment}: rows of P do not sum to 1."
        assert (daily >= 0).all()
        horizon = np.linalg.matrix_power(daily, HORIZON_DAYS)
        assert np.allclose(horizon.sum(axis=1), 1.0, atol=STOCHASTIC_TOLERANCE), f"{segment}: rows of P^30 do not sum to 1."

        exported = block[[f"p30_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)
        estimated = ~row_empty.to_numpy()
        assert np.isfinite(exported[estimated]).all(), f"{segment}: missing p30 on an estimated row."
        assert np.isnan(exported[~estimated]).all(), f"{segment}: p30 present on an empty row."
        gap_p30 = float(np.abs(exported[estimated] - horizon[estimated]).max())
        assert gap_p30 <= P30_TOLERANCE, f"{segment}: P^30 differs from the export by {gap_p30:.2e}."

        pd_point = block["pd30_point"].to_numpy(dtype=float)
        gap_pd = float(np.abs(pd_point[estimated] - horizon[estimated, S7_IDX]).max())
        assert gap_pd <= P30_TOLERANCE, f"{segment}: PD differs from column S7 of P^30 by {gap_pd:.2e}."
        ci_low = block["pd30_ci_low"].to_numpy(dtype=float)
        ci_high = block["pd30_ci_high"].to_numpy(dtype=float)
        assert np.isfinite(ci_low[estimated]).all() and np.isfinite(ci_high[estimated]).all()
        assert (pd_point[estimated] >= -STOCHASTIC_TOLERANCE).all() and (pd_point[estimated] <= 1 + STOCHASTIC_TOLERANCE).all()
        assert (ci_low[estimated] <= pd_point[estimated] + 1e-12).all(), f"{segment}: CI low above the point estimate."
        assert (pd_point[estimated] <= ci_high[estimated] + 1e-12).all(), f"{segment}: CI high below the point estimate."

        pd_table = pd.DataFrame(
            {
                "pd30": horizon[:, S7_IDX],  # empty rows: identity row -> 0 (not an estimate)
                "ci_low": np.where(estimated, ci_low, 0.0),
                "ci_high": np.where(estimated, ci_high, 0.0),
                "estimated": estimated,
                "row_depth": row_depth.astype(int),
                "n_to_S7": counts[:, S7_IDX].astype(int),
            },
            index=pd.Index(STATE_ORDER, name="current_state"),
        )
        segments[segment] = {
            "N": pd.DataFrame(counts.astype(int), index=STATE_ORDER, columns=STATE_ORDER),
            "P": pd.DataFrame(daily, index=STATE_ORDER, columns=STATE_ORDER),
            "P30": pd.DataFrame(horizon, index=STATE_ORDER, columns=STATE_ORDER),
            "pd": pd_table,
            "row_empty": row_empty,
            "gap_p30": gap_p30,
            "gap_pd": gap_pd,
        }
    return segments


segment_params_all = pd.read_csv(SEGMENT_PARAMS_PATH)
cohorts_all = pd.read_csv(COHORTS_PATH)
shock_grid = pd.read_csv(SHOCK_GRID_PATH)
breakeven = pd.read_csv(BREAKEVEN_PATH)
base_shocks = pd.read_csv(BASE_SHOCKS_PATH)
tail_shock_nodes = pd.read_csv(TAIL_NODES_PATH)

assert set(REQUIRED_SEGMENT_COLUMNS) <= set(segment_params_all.columns), "Segment export lacks required columns."
assert set(REQUIRED_COHORT_COLUMNS) <= set(cohorts_all.columns), "Cohort export lacks required columns."
present_optional_cohort = [column for column in OPTIONAL_COHORT_COLUMNS if column in cohorts_all.columns]  # optional trailing columns: validated for position only
if present_optional_cohort:
    assert list(cohorts_all.columns[-len(present_optional_cohort):]) == present_optional_cohort, "Optional cohort columns must be the trailing columns, in their documented order."
print(f"optional trailing cohort columns present (accepted, not used in this notebook): {present_optional_cohort or 'none'}")
assert set(REQUIRED_TAIL_NODE_COLUMNS) <= set(tail_shock_nodes.columns), "Tail node export lacks required columns."

min_debt_levels = [float(level) for level in sorted(segment_params_all["min_debt_usd"].unique())]
segment_params = segment_params_all.loc[np.isclose(segment_params_all["min_debt_usd"], BASE_MIN_DEBT_USD)]
print(f"min_debt_usd levels in the segment export: {min_debt_levels} -> base rows used: {len(segment_params)}")
print(f"rows with another minimum debt (sensitivity, not used here): {len(segment_params_all) - len(segment_params)}")
print(f"wallet cohorts: {len(cohorts_all):,} rows; cohorts = {sorted(cohorts_all['cohort'].unique())}")

markov = load_markov_segments(segment_params)

validation_rows = []
for segment, entry in markov.items():
    validation_rows.append(
        {
            "segment": segment_name(segment),
            "min |row sum - 1| (P)": float(np.abs(entry["P"].sum(axis=1) - 1).max()),
            "max |P^30 - export|": entry["gap_p30"],
            "max |PD - pd30_point|": entry["gap_pd"],
            "empty transient rows": ", ".join(entry["row_empty"].index[entry["row_empty"]]) or "-",
        }
    )
display(pd.DataFrame(validation_rows).set_index("segment"))
print("All input assertions passed (rows stochastic, P^30 equals the export within 1e-10, PD equals column S7).")
for segment, entry in markov.items():
    if entry["row_empty"].any():
        empties = list(entry["row_empty"].index[entry["row_empty"]])
        print(f"WARNING {segment_name(segment)}: origin state(s) {empties} have no observed transition; their PD is a placeholder 0, not an estimate.")

# %% [markdown]
# ## 2. Valuation cohort: wallets observed at $t$
#
# The valuation cohort is the portfolio whose expected loss is measured: every wallet with debt in the panel on the valuation date ($t$ = 2024-03-15 for the baseline and 2024-08-05 for the stress scenario). The **state** is the one observed that day (HF bands: `S2` $HF > 2$, `S3` $1.5 < HF \le 2$, `S4` $1.25 < HF \le 1.5$, `S5` $1.10 \le HF \le 1.25$, `S6` $1 < HF < 1.10$), and **EAD is the total debt in USD at $t$**.
#
# Wallets already in `S7` at $t$ (HF $\le 1$ on the snapshot of $t$, or a liquidation call dated $t-1$, i.e. in the interval that ends on that snapshot) are **already inside a liquidation event at valuation**: they are not part of the forward-looking risk of the chain (their PD is 1 by definition) and are reported on a separate line here and in their own table in Section 7.2. `late` counts the wallets that were not in the panel on day $t-30$ (late entrants and re-entries); they belong to the valuation cohort but not to the in-sample backtest.

# %%
valuation = cohorts_all.loc[cohorts_all["cohort"] == "valuation"].copy().reset_index(drop=True)
COLLATERAL_GROUPS = ["eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd"]

assert valuation["state"].isin(TRANSIENT_STATES + ["S7"]).all(), "Valuation cohort has a state outside S2-S7."
assert not valuation.duplicated(["scenario", "user_id"]).any(), "A wallet appears twice in a scenario."
for scenario in SCENARIOS:
    assert set(valuation.loc[valuation["scenario"] == scenario, "date"]) == {VALUATION_DATE[scenario]}, "Unexpected valuation date."
assert np.isfinite(valuation[["health_factor", "total_debt_usd", "total_collateral_usd", "lt_w", "lb_w"]]).all().all()
assert (valuation["total_debt_usd"] > 0).all() and (valuation["total_collateral_usd"] > 0).all()
assert (valuation["total_debt_usd"] >= BASE_MIN_DEBT_USD - 1e-6).all(), "A valuation wallet is below the minimum debt of the panel."
assert np.allclose(valuation[COLLATERAL_GROUPS].sum(axis=1), valuation["total_collateral_usd"], rtol=1e-9, atol=1e-6)
assert (valuation[COLLATERAL_GROUPS] >= 0).all().all()
assert valuation["lt_w"].between(0, 1).all() and valuation["lb_w"].between(0, 0.5).all()
# HF = C * LT_w / D (the exported lt_w reproduces the exported HF)
assert np.allclose(
    valuation["health_factor"], valuation["total_collateral_usd"] * valuation["lt_w"] / valuation["total_debt_usd"], rtol=1e-9
), "HF does not equal C * LT_w / D."


def valuation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """n, share of wallets, EAD and share of EAD by state of one segment, with the S7-at-valuation line apart."""
    n_total, ead_total = len(frame), frame["total_debt_usd"].sum()

    def line(label: str, rows: pd.DataFrame) -> dict:
        return {
            "line": label,
            "n": len(rows),
            "% wallets": 100 * len(rows) / n_total,
            "EAD (USD)": rows["total_debt_usd"].sum(),
            "% EAD": 100 * rows["total_debt_usd"].sum() / ead_total,
            "late entrants": int(rows["is_late_entrant"].sum()),
            "median HF": rows["health_factor"].median() if len(rows) else np.nan,
        }

    lines = [line(state, frame.loc[frame["state"] == state]) for state in TRANSIENT_STATES]
    lines.append(line("S2-S6 (at risk)", frame.loc[frame["state"].isin(TRANSIENT_STATES)]))
    lines.append(line("S7 at valuation (already in a liquidation event)", frame.loc[frame["state"] == "S7"]))
    lines.append(line("Total", frame))
    return pd.DataFrame(lines).set_index("line")


valuation_tables = {}
for segment in SEGMENTS:
    rows = valuation.loc[(valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])]
    valuation_tables[segment] = valuation_summary(rows)
    print(f"\n{segment[0]} | profile {segment[1]}  (valuation date {VALUATION_DATE[segment[0]]})")
    display(
        valuation_tables[segment].style.format(
            {"EAD (USD)": "{:,.0f}", "% wallets": "{:.1f}", "% EAD": "{:.1f}", "median HF": "{:.2f}"}
        )
    )

n_by_segment = valuation.groupby(["scenario", "profile"]).size()
print("\nValuation cohort size (wallets with debt at t):")
display(n_by_segment.rename("n wallets").to_frame().assign(**{"EAD (USD)": valuation.groupby(["scenario", "profile"])["total_debt_usd"].sum().map("{:,.0f}".format)}))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
bar_width = 0.2
for k, segment in enumerate(SEGMENTS):
    table = valuation_tables[segment]
    axes[0].bar(np.arange(6) + k * bar_width, table.loc[TRANSIENT_STATES + ["S7 at valuation (already in a liquidation event)"], "% wallets"], bar_width, label=segment_name(segment))
    axes[1].bar(np.arange(6) + k * bar_width, table.loc[TRANSIENT_STATES + ["S7 at valuation (already in a liquidation event)"], "% EAD"], bar_width, label=segment_name(segment))
for ax, title in zip(axes, ["Share of wallets (%)", "Share of EAD (%)"]):
    ax.set_xticks(np.arange(6) + 1.5 * bar_width)
    ax.set_xticklabels(TRANSIENT_STATES + ["S7"])
    ax.set_title(title + " by state at valuation")
    ax.set_xlabel("State at t")
axes[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2.1 Market risk of the collateral by profile
#
# The profiles differ by what they hold as collateral, so their exposure to the market is different even before the Markov chain acts. This subsection shows, for the prospective portfolio ($S2$-$S6$ at $t$), the **weight of every collateral group** and the market-risk figures of notebook 03 for the asset behind each group:
#
# - **Weight**: for each wallet the share of its collateral held in the group (ETH core = WETH and the ETH liquid staking tokens, WBTC, UNI, LINK, stablecoins), averaged **weighted by EAD** (the debt at $t$), so a group weighs what it weighs in the debt that is at risk.
# - $\sigma_{t+1}$: the **one-day conditional volatility** of the GARCH(1,1) forecast for the day after $t$ (daily log-loss units, `sigma_next`), $\sigma_{LR}$ the **long-run** volatility of the same model (`sigma_lr_daily`) and their ratio: above 1 the market is more volatile than its average at the valuation date, below 1 it is calmer.
# - **ES 99%** of the one-day price shock: the unconditional one (EVT on the two-year window; the base export of notebook 03, `es_price_shock`) and the **conditional** one (GARCH-EVT, `es99_price_shock_cond`, the shock that feeds LGD3).
#
# Stablecoins carry no market shock in this model (shock 0, $\sigma = 0$) and the LSTs take the ETH figures. The **profile aggregate** is the weighted average of the figures of the groups with the same weights. It is a **weighted average of the marginal risks**: it ignores the diversification between the assets (the correlation is not used), so it overstates the risk of a basket whose assets do not move together, and it is a summary of the exposure, not an input of the ECL.
#
# **By Health Factor band.** The hypotheses of Section 9 compare positions in the same initial Health Factor band, so the same figures are also computed for the wallets of each origin state `S2`-`S6` at $t$ (EAD weights inside the band; a band without wallets, `S6` of B in the baseline, is left out) and written apart to `data/02_interim/ecl_profile_market_risk_by_state_not_for_prod.csv`. The aggregate is linear in the EAD-weighted shares, so the EAD-weighted mean of the bands reproduces the `S2`-`S6` aggregate exactly (checked).
#
# **Reading.** The ratio $\sigma_{t+1}/\sigma_{LR}$ is the observable that separates the two valuation dates at the asset level: below 1 for ETH (0.85), BTC (0.93) and LINK (0.84) in the baseline, and above 1 in the stress scenario (ETH 1.27, BTC 1.19, UNI 1.11, LINK 1.13). Profile A is almost entirely ETH core, so its aggregate is the ETH row; profile B is almost entirely UNI and LINK (LINK 91% and UNI 8% in the baseline, LINK 76% and UNI 23% in stress), so its aggregate follows those two. **By band** (last table), B is the profile with more market risk by the conditional volatility on both dates and in every band: $\sigma_{t+1}$ is 3.71%-4.11% for B against 2.99%-3.00% for A on 2024-03-15, and 4.58%-4.90% against 3.96%-3.97% on 2024-08-05. The tail shock does not rank the profiles the same way on both dates. On 2024-03-15 the conditional ES 99% of B is above that of A in every band (10.98%-11.85% against 10.43%-10.44%); on 2024-08-05 it is below it in every band (13.07%-13.47% against 13.87%-13.91%), mainly because the volatility of ETH moved from below to well above its long-run level (ratio 0.85 to 1.27), more than that of UNI (1.00 to 1.11) and LINK (0.84 to 1.13). The unconditional ES 99% of B is above that of A on both dates. The composition of B changes with the band (UNI is 30% of the collateral of `S3` on 2024-03-15 and 57% of that of `S5` on 2024-08-05, LINK almost all the rest), so its figures move from band to band; those of A do not.

# %%
RISK_ASSET_OF_GROUP = {"eth_core_usd": "ETH", "wbtc_usd": "BTC", "uni_usd": "UNI", "link_usd": "LINK", "stable_usd": None}
GROUP_LABELS = {
    "eth_core_usd": "ETH core (WETH + LSTs)",
    "wbtc_usd": "WBTC",
    "uni_usd": "UNI",
    "link_usd": "LINK",
    "stable_usd": "Stablecoins",
}
MARKET_RISK_COLUMNS = ["weight_ead", "sigma_next", "sigma_lr_daily", "sigma_ratio", "es99_uncond", "es99_cond"]
RAW_DATA_DIR = Path(os.environ.get("ECL_RAW_DATA_DIR", "../data/01_raw"))  # only the protocol parameters and the positions of t are read here
PROFILE_MARKET_RISK_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_profile_market_risk_not_for_prod.csv"  # written by Section 2.1
PROFILE_MARKET_RISK_BY_STATE_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_profile_market_risk_by_state_not_for_prod.csv"  # written by Section 2.1
PROTOCOL_PARAMS_EXPORT_PATH = INTERIM_DATA_DIR / "ecl_protocol_params_at_t_not_for_prod.csv"  # written by Section 2.3
HF_ONCHAIN_CHECK_PATH = INTERIM_DATA_DIR / "hf_onchain_check_not_for_prod.csv"  # optional, summarised in Section 2.4 if it exists

garch_at_t = pd.read_csv(GARCH_PARAMS_PATH)
assert {"scenario", "asset", "sigma_next", "sigma_lr_daily", "es99_price_shock_cond"} <= set(garch_at_t.columns), "GARCH export lacks required columns."
garch_at_t = garch_at_t.set_index(["scenario", "asset"])
base_es_at_t = base_shocks.loc[np.isclose(base_shocks["confidence_level"], 0.99)].set_index(["scenario", "asset"])["es_price_shock"]


def ead_weighted_collateral_shares(frame: pd.DataFrame) -> pd.Series:
    """EAD-weighted average of each wallet's collateral share by group (sums to 1)."""
    shares = frame[COLLATERAL_GROUPS].div(frame["total_collateral_usd"], axis=0)
    return shares.mul(frame["total_debt_usd"], axis=0).sum() / frame["total_debt_usd"].sum()


def market_risk_table(scenario: str, weights: pd.Series) -> pd.DataFrame:
    """Weights and market-risk figures by collateral group, plus the weighted average (the profile aggregate)."""
    rows = []
    for group in COLLATERAL_GROUPS:
        asset = RISK_ASSET_OF_GROUP[group]
        if asset is None:
            sigma_next = sigma_lr = es_uncond = es_cond = 0.0
        else:
            sigma_next = float(garch_at_t.loc[(scenario, asset), "sigma_next"])
            sigma_lr = float(garch_at_t.loc[(scenario, asset), "sigma_lr_daily"])
            es_uncond = float(base_es_at_t.loc[(scenario, asset)])
            es_cond = float(garch_at_t.loc[(scenario, asset), "es99_price_shock_cond"])
        rows.append(
            {
                "group": group,
                "weight_ead": float(weights[group]),
                "sigma_next": sigma_next,
                "sigma_lr_daily": sigma_lr,
                "sigma_ratio": sigma_next / sigma_lr if sigma_lr > 0 else np.nan,
                "es99_uncond": es_uncond,
                "es99_cond": es_cond,
            }
        )
    table = pd.DataFrame(rows).set_index("group")
    aggregate = {column: float((table["weight_ead"] * table[column]).sum()) for column in ["sigma_next", "sigma_lr_daily", "es99_uncond", "es99_cond"]}
    aggregate["weight_ead"] = float(table["weight_ead"].sum())
    aggregate["sigma_ratio"] = aggregate["sigma_next"] / aggregate["sigma_lr_daily"]
    table.loc["PROFILE_AGGREGATE"] = aggregate
    return table[MARKET_RISK_COLUMNS]


profile_risk_tables = []
for segment in SEGMENTS:
    at_risk = valuation.loc[(valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & valuation["state"].isin(TRANSIENT_STATES)]
    weights = ead_weighted_collateral_shares(at_risk)
    assert np.isclose(weights.sum(), 1.0, atol=1e-9) and (weights >= -1e-12).all(), f"{segment}: collateral weights do not form a distribution."
    table = market_risk_table(segment[0], weights)
    assert np.isclose(table.loc["PROFILE_AGGREGATE", "weight_ead"], 1.0, atol=1e-9)
    table.insert(0, "n_wallets", len(at_risk))
    profile_risk_tables.append(table.reset_index().assign(scenario=segment[0], profile=segment[1]))
    print(f"\n{segment[0]} | profile {segment[1]}: collateral at t of the S2-S6 wallets (n = {len(at_risk):,}, weights by EAD)")
    display(
        table.drop(columns="n_wallets")
        .rename(index=GROUP_LABELS)
        .style.format({"weight_ead": "{:.1%}", "sigma_next": "{:.2%}", "sigma_lr_daily": "{:.2%}", "sigma_ratio": "{:.2f}", "es99_uncond": "{:.1%}", "es99_cond": "{:.1%}"}, na_rep="-")
    )

profile_market_risk = pd.concat(profile_risk_tables, ignore_index=True)[["scenario", "profile", "group", "n_wallets", *MARKET_RISK_COLUMNS]]
INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
profile_market_risk.to_csv(PROFILE_MARKET_RISK_EXPORT_PATH, index=False)
print(f"\nWritten {repo_relative(PROFILE_MARKET_RISK_EXPORT_PATH)} ({len(profile_market_risk)} rows).")

# the same figures by HF band (origin state), so that the profiles are compared at the same Health Factor
BAND_AGGREGATE_COLUMNS = ["sigma_next", "sigma_lr_daily", "es99_uncond", "es99_cond"]
band_rows = []
for segment in SEGMENTS:
    for band in TRANSIENT_STATES:
        in_band = valuation.loc[(valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & (valuation["state"] == band)]
        if in_band.empty:
            continue  # e.g. baseline B has no wallet in S6
        band_weights = ead_weighted_collateral_shares(in_band)
        band_table = market_risk_table(segment[0], band_weights)
        aggregate = band_table.loc["PROFILE_AGGREGATE"]
        band_rows.append(
            {
                "scenario": segment[0], "profile": segment[1], "state": band, "n_wallets": len(in_band), "ead_usd": float(in_band["total_debt_usd"].sum()),
                **{f"weight_{group.removesuffix('_usd')}": float(band_table.loc[group, "weight_ead"]) for group in COLLATERAL_GROUPS},
                **{column: float(aggregate[column]) for column in ["sigma_next", "sigma_lr_daily", "sigma_ratio", "es99_uncond", "es99_cond"]},
            }
        )  # fmt: skip
profile_market_risk_by_state = pd.DataFrame(band_rows)
for segment in SEGMENTS:  # the aggregates are linear in the EAD-weighted shares, so the EAD-weighted average of the bands is the S2-S6 aggregate
    seg_bands = profile_market_risk_by_state.loc[(profile_market_risk_by_state["scenario"] == segment[0]) & (profile_market_risk_by_state["profile"] == segment[1])]
    seg_total = profile_market_risk.loc[(profile_market_risk["scenario"] == segment[0]) & (profile_market_risk["profile"] == segment[1]) & (profile_market_risk["group"] == "PROFILE_AGGREGATE")].iloc[0]
    assert int(seg_bands["n_wallets"].sum()) == int(seg_total["n_wallets"]), f"{segment}: wallets by band do not add up to S2-S6."
    for column in BAND_AGGREGATE_COLUMNS:
        band_average = float((seg_bands["ead_usd"] * seg_bands[column]).sum() / seg_bands["ead_usd"].sum())
        assert abs(band_average - float(seg_total[column])) < 1e-12, f"{segment}: EAD-weighted average of {column} over the bands differs from the S2-S6 aggregate."
profile_market_risk_by_state.to_csv(PROFILE_MARKET_RISK_BY_STATE_EXPORT_PATH, index=False)
print(f"Written {repo_relative(PROFILE_MARKET_RISK_BY_STATE_EXPORT_PATH)} ({len(profile_market_risk_by_state)} rows).")

by_state_view = profile_market_risk_by_state.pivot(index=["scenario", "state"], columns="profile", values=["sigma_next", "es99_cond", "es99_uncond"])
by_state_view = by_state_view.reindex(pd.MultiIndex.from_product([SCENARIOS, TRANSIENT_STATES], names=["scenario", "state"]))
by_state_view.columns = [f"{'sigma_{t+1}' if metric == 'sigma_next' else 'cond. ES99' if metric == 'es99_cond' else 'uncond. ES99'} {profile}" for metric, profile in by_state_view.columns]
print("\nMarket risk of the collateral by HF band (origin state) and profile (EAD-weighted collateral of the wallets in each band):")
display(
    by_state_view.style.format(
        {column: ("{:.2%}" if column.startswith("sigma") else "{:.1%}") for column in by_state_view.columns}, na_rep="-"
    )
)

# %% [markdown]
# ## 2.2 Health Factor at $t$ by profile
#
# The distribution of the Health Factor of the wallets at risk (states $S2$-$S6$) on the valuation date, **by number of wallets** (not weighted by debt): the quantiles show how far the typical wallet of each profile is from the liquidation threshold ($HF = 1$) at $t$. The wallets already in $S7$ at $t$ are not part of it (Section 7.2).

# %%
HF_QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
hf_rows = []
for segment in SEGMENTS:
    at_risk = valuation.loc[(valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & valuation["state"].isin(TRANSIENT_STATES)]
    quantiles = at_risk["health_factor"].quantile(HF_QUANTILES)
    hf_rows.append({"segment": segment_name(segment), "n": len(at_risk), **{f"q{int(100 * q)}": float(v) for q, v in quantiles.items()}})
hf_by_profile = pd.DataFrame(hf_rows).set_index("segment")
assert (hf_by_profile[[f"q{int(100 * q)}" for q in HF_QUANTILES]].to_numpy() > 1.0).all(), "A wallet at risk has HF <= 1 at t."
assert (np.diff(hf_by_profile[[f"q{int(100 * q)}" for q in HF_QUANTILES]].to_numpy(), axis=1) >= 0).all()
display(hf_by_profile.style.format({"n": "{:,.0f}", **{f"q{int(100 * q)}": "{:.2f}" for q in HF_QUANTILES}}))

# %% [markdown]
# ## 2.3 Protocol parameters at $t$
#
# Loan-to-value, liquidation threshold and liquidation bonus of the reserves that make up each profile, read on $t$ from `src.utils.protocol_params` (the single source of the reserve parameters; none is a constant of this notebook). **LTV is the limit up to which a wallet can *borrow* against that collateral, whereas LT is the threshold used in the Health Factor** ($HF = \sum_i C_i \, LT_i / D$): a wallet is liquidatable when its debt exceeds the LT-weighted collateral, not the LTV-weighted one, and LB is the bonus the liquidator receives on the collateral seized. Profile A holds the ETH core reserves (WETH and the ETH liquid staking tokens listed at $t$); profile B holds UNI and LINK.
#
# **eMode.** The reserve column `emode_id` is the category the reserve belongs to; the category parameters (`emode_*`) replace the reserve ones only for a wallet that has activated that category. The last table counts, from the positions of $t$, the wallets of each profile that have an eMode category on.

# %%
from src.utils.protocol_params import load_emode_categories, load_reserve_params  # noqa: E402

PROFILE_RESERVES = {
    "A": ["WETH", "wstETH", "rETH", "cbETH", "weETH", "osETH", "ETHx"],  # the ETH core group of notebook 02 that is listed on t
    "B": ["UNI", "LINK"],
}
PARAM_COLUMNS = ["scenario", "profile", "symbol", "emode_id", "ltv", "liquidation_threshold", "liquidation_bonus", "emode_ltv", "emode_lt", "emode_lb", "usage_as_collateral_enabled"]

param_frames = []
for scenario in SCENARIOS:
    reserves_t = load_reserve_params(scenario, VALUATION_DATE[scenario], raw_dir=RAW_DATA_DIR)
    emodes_t = load_emode_categories(scenario, VALUATION_DATE[scenario], raw_dir=RAW_DATA_DIR)
    assert set(reserves_t["date"]) == {VALUATION_DATE[scenario]} and set(emodes_t["date"]) == {VALUATION_DATE[scenario]}, f"{scenario}: parameters are not those of t."
    emodes_t = emodes_t.rename(columns={"ltv": "emode_ltv", "liquidation_threshold": "emode_lt", "liquidation_bonus": "emode_lb"})[["emode_id", "emode_ltv", "emode_lt", "emode_lb"]]
    merged = reserves_t.merge(emodes_t, on="emode_id", how="left", validate="many_to_one")  # emode_id 0 (no category) has no category row: NaN
    for profile in PROFILES:
        rows = merged.loc[merged["symbol"].isin(PROFILE_RESERVES[profile])].copy()
        assert len(rows) > 0 and rows["usage_as_collateral_enabled"].all(), f"{scenario} | {profile}: a profile reserve is not usable as collateral."
        assert (rows["ltv"] <= rows["liquidation_threshold"]).all()
        rows["scenario"], rows["profile"] = scenario, profile
        param_frames.append(rows[PARAM_COLUMNS])
protocol_params_at_t = pd.concat(param_frames, ignore_index=True)
display(
    protocol_params_at_t.set_index(["scenario", "profile", "symbol"]).style.format(
        {c: "{:.1%}" for c in ["ltv", "liquidation_threshold", "liquidation_bonus", "emode_ltv", "emode_lt", "emode_lb"]}, na_rep="-"
    )
)

emode_rows = []
for scenario in SCENARIOS:
    positions_t = pd.read_csv(RAW_DATA_DIR / scenario / "thegraph_daily" / f"positions_{VALUATION_DATE[scenario]}.csv.gz", usecols=["user_id", "emode_category_id"])
    emode_of_user = positions_t.groupby("user_id")["emode_category_id"].max()
    for profile in PROFILES:
        wallets = valuation.loc[(valuation["scenario"] == scenario) & (valuation["profile"] == profile), "user_id"]
        categories = emode_of_user.reindex(wallets)
        assert categories.notna().all(), f"{scenario} | {profile}: a valuation wallet is not in the positions of t."
        emode_rows.append({"scenario": scenario, "profile": profile, "wallets": len(wallets), "with an eMode category on": int((categories > 0).sum())})
display(pd.DataFrame(emode_rows).set_index(["scenario", "profile"]))

protocol_params_at_t.to_csv(PROTOCOL_PARAMS_EXPORT_PATH, index=False)
print(f"Written {repo_relative(PROTOCOL_PARAMS_EXPORT_PATH)} ({len(protocol_params_at_t)} rows).")

# %% [markdown]
# ## 2.4 On-chain check of the Health Factor
#
# The Health Factor of the cohort is rebuilt from the daily positions and the reserve parameters. `scripts/verify_hf_onchain.py` compares it, for a sample of wallets of each scenario $\times$ profile, with the value that the Aave pool contract itself returns (`getUserAccountData`) at the block of $t$. If its export exists, the summary below shows, by segment, the number of wallets checked, the median and the maximum of the absolute relative difference of the HF and how many are within 0.1%; the script is not run by the notebook, and if the export is absent a note is printed and the notebook goes on.

# %%
if HF_ONCHAIN_CHECK_PATH.is_file():
    hf_check = pd.read_csv(HF_ONCHAIN_CHECK_PATH)
    assert {"scenario", "profile", "hf_rel_diff"} <= set(hf_check.columns), "The on-chain check export lacks required columns."
    hf_check["abs_hf_rel_diff"] = hf_check["hf_rel_diff"].abs()
    hf_check_summary = hf_check.groupby(["scenario", "profile"]).agg(
        n=("abs_hf_rel_diff", "size"),
        median_abs_rel_diff=("abs_hf_rel_diff", "median"),
        max_abs_rel_diff=("abs_hf_rel_diff", "max"),
        n_within_0_1pct=("abs_hf_rel_diff", lambda s: int((s < 1e-3).sum())),
    )
    display(hf_check_summary.style.format({"median_abs_rel_diff": "{:.2e}", "max_abs_rel_diff": "{:.2e}"}))
    print(f"Source: {repo_relative(HF_ONCHAIN_CHECK_PATH)} ({len(hf_check)} wallets).")
else:
    print(f"Note: {repo_relative(HF_ONCHAIN_CHECK_PATH)} does not exist; run scripts/verify_hf_onchain.py to produce it. The summary is skipped.")

# %% [markdown]
# ## 3. Daily transition matrix $\mathbf{P}$ with the depth of every cell
#
# $\mathbf{P}$ is the row-normalised count matrix $\mathbf{N}$ of notebook 02, one per scenario $\times$ profile. Each cell below is shown as `p (N)`: the daily probability and the number of observed transitions behind it. **The reliability of the tail of the matrix is the depth of the cells into `S6` and `S7`**: the PD is dominated by the few transitions that reach those states, so the second table lists, for every origin state, the count that goes to `S6`, the count that goes to `S7`, and the row depth, with a flag when the row is thin (fewer than 30 transitions), when fewer than 5 transitions reach `S7`, or when the row is empty. Rows of `S1` and `S7` are the identity by definition (no transitions are counted there).

# %%
def annotated_matrix(daily: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Daily P as text ``p (N)`` per cell; absorbing rows show ``-`` instead of N."""
    text = pd.DataFrame(index=daily.index, columns=daily.columns, dtype=object)
    for row in daily.index:
        for col in daily.columns:
            n_cell = "-" if row in ABSORBING_STATES else f"{int(counts.loc[row, col]):,}"
            text.loc[row, col] = f"{daily.loc[row, col]:.4f} ({n_cell})"
    return text


depth_rows = []
for segment, entry in markov.items():
    print(f"\n{segment[0]} | profile {segment[1]}: daily P as `p (N)`")
    display(annotated_matrix(entry["P"], entry["N"]).style.set_properties(subset=["S6", "S7"], **{"background-color": "#fdebd0"}))
    for state in TRANSIENT_STATES:
        n_row = int(entry["N"].loc[state].sum())
        n_s6, n_s7 = int(entry["N"].loc[state, "S6"]), int(entry["N"].loc[state, "S7"])
        flags = []
        if n_row == 0:
            flags.append("EMPTY row")
        else:
            if n_row < MIN_ROW_DEPTH:
                flags.append(f"thin (<{MIN_ROW_DEPTH})")
            if n_s7 == 0:
                flags.append("no S7 transition")
            elif n_s7 < MIN_S7_EVENTS:
                flags.append(f"few S7 transitions (<{MIN_S7_EVENTS})")
        depth_rows.append(
            {"segment": segment_name(segment), "origin": state, "row depth": n_row, "N -> S6": n_s6, "N -> S7": n_s7,
             "daily P -> S7": entry["P"].loc[state, "S7"], "flag": "; ".join(flags) or "ok"}
        )  # fmt: skip
depth_table = pd.DataFrame(depth_rows)
print("\nDepth of the cells into S6 and S7 (origin states S2-S6):")
display(depth_table.set_index(["segment", "origin"]).style.format({"daily P -> S7": "{:.5f}"}))

fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for ax, segment in zip(axes.ravel(), SEGMENTS):
    entry = markov[segment]
    x = np.arange(len(TRANSIENT_STATES))
    to_s6 = entry["N"].loc[TRANSIENT_STATES, "S6"].to_numpy()
    to_s7 = entry["N"].loc[TRANSIENT_STATES, "S7"].to_numpy()
    ax.bar(x - 0.2, to_s6, 0.4, label="N -> S6", color="#e69f00")
    ax.bar(x + 0.2, to_s7, 0.4, label="N -> S7", color="#c0392b")
    for xi, v6, v7 in zip(x, to_s6, to_s7):
        ax.text(xi - 0.2, v6, str(v6), ha="center", va="bottom", fontsize=8)
        ax.text(xi + 0.2, v7, str(v7), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(TRANSIENT_STATES)
    ax.set_title(segment_name(segment))
    ax.set_ylim(0, max(int(to_s6.max()), int(to_s7.max()), 1) * 1.15)
    ax.set_ylabel("observed transitions")
axes[0, 0].legend()
plt.suptitle("Observed transitions into S6 and S7 by origin state (calibration window)", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. $\mathbf{P}^{30}$ and the 30-day PD by state
#
# ### 4.1 Empirical PD with bootstrap intervals
#
# $\mathbf{P}^{30}$ is the matrix power of the daily matrix of Section 3 (time-homogeneous chain over the 30 days). $\mathrm{PD}_i = [\mathbf{P}^{30}]_{i,S7}$ is the probability of arriving at `S7` (liquidation or eligibility for liquidation) for the first time within 30 days, for a wallet that starts in state $i$. The interval is the 2.5%-97.5% percentile interval of the wallet-level (cluster) bootstrap of notebook 02 (B = 500). This empirical `PD_i` is one of the three estimators attached to the wallets of the valuation cohort in Part 2; the other two are the credibility PDs of Sections 4.2 and 4.2.1.

# %%
for segment, entry in markov.items():
    print(f"\n{segment[0]} | profile {segment[1]}: P^30")
    display(entry["P30"].round(4))

pd_long = []
for segment, entry in markov.items():
    for state in TRANSIENT_STATES:
        row = entry["pd"].loc[state]
        pd_long.append(
            {"segment": segment_name(segment), "state": state, "PD30": row["pd30"], "CI low": row["ci_low"], "CI high": row["ci_high"],
             "N -> S7 (daily)": int(row["n_to_S7"]), "row depth": int(row["row_depth"]), "estimated": bool(row["estimated"])}
        )  # fmt: skip
pd_long = pd.DataFrame(pd_long)
pd_text = pd_long.assign(
    cell=lambda f: np.where(
        f["estimated"],
        f["PD30"].map("{:.4f}".format) + " [" + f["CI low"].map("{:.4f}".format) + ", " + f["CI high"].map("{:.4f}".format) + "]",
        "n/a (empty row)",
    )
).pivot(index="state", columns="segment", values="cell")[SEGMENT_LABELS]
print("\n30-day PD by starting state with the 95% wallet-bootstrap interval:")
display(pd_text)

fig, ax = plt.subplots(figsize=(11, 5))
offsets = np.linspace(-0.27, 0.27, len(SEGMENTS))
colors = ["#1f77b4", "#7fb8e6", "#c0392b", "#e69f98"]
for offset, color, segment in zip(offsets, colors, SEGMENTS):
    table = markov[segment]["pd"].loc[TRANSIENT_STATES]
    x = np.arange(len(TRANSIENT_STATES)) + offset
    ax.errorbar(
        x, table["pd30"], yerr=[table["pd30"] - table["ci_low"], table["ci_high"] - table["pd30"]],
        fmt="o", capsize=3, color=color, label=segment_name(segment),
    )  # fmt: skip
ax.set_xticks(np.arange(len(TRANSIENT_STATES)))
ax.set_xticklabels(TRANSIENT_STATES)
ax.set_xlabel("Starting state")
ax.set_ylabel("PD30 = P^30[state, S7]")
ax.set_title("30-day probability of a liquidation event (95% bootstrap interval)")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4.2 Credibility PD: Buhlmann-Straub across collateral classes
#
# **Why.** The empirical matrix of a segment is thin exactly where the PD is decided: the baseline matrix of profile B has no transition into `S7` and an empty `S6` row (PD = 0 in every state, a rare-event problem of the sample, not evidence of safety), and the `S6` row of B in stress rests on a handful of transitions (its interval is almost the whole unit interval). Notebook 02 (Sections 15-17) replaces every transient row by a **credibility-weighted row**
#
# $$\hat{\mathbf p}^{cred}_i \;=\; Z_i\,\hat{\mathbf p}_i + (1 - Z_i)\,\mathbf p^{col}_i, \qquad Z_i = \frac{n_i}{n_i + k_i} \;\;\Longleftrightarrow\;\; \hat{\mathbf p}^{cred}_i = \frac{\mathbf N_{i\cdot} + k_i\,\mathbf p^{col}_i}{n_i + k_i},$$
#
# where $n_i$ is the number of observed transitions out of state $i$ (the exposure), $\mathbf p^{col}_i$ is the **collective** row: the $Z$-weighted average of the empirical rows of the five collateral classes (A, B, WBTC, AAVE, GOV), and $k_i$ is the credibility constant of the row. Notebook 02 reports **two estimators of $k$ and both are main estimators**: a **common $k$** for the five transient rows (the out-of-sample value of its Section 17.5, `k_source = "oos"`), and the Buhlmann-Straub ratio $k_i = \mathrm{EPV}_i/\mathrm{VHM}_i$ with **the wallet as the period** of the variance decomposition (its Section 17.4, `k_source = "bs_wallets"`; EPV: expected process variance; VHM: variance of the hypothetical means). When the VHM is not positive the wallets estimator gives $k_i = \infty$ and $Z_i = 0$ (the row is the collective); a row without observed transitions has $n_i = 0$, hence $Z_i = 0$ with either estimator. The second form shows that the estimator is the empirical one with $k_i$ **pseudo-transitions** distributed as the collective. $\mathbf{P}_{cred}$ keeps `S1` and `S7` absorbing, so $\mathbf{P}_{cred}^{30}$ and $\mathrm{PD}^{cred}_i = [\mathbf{P}_{cred}^{30}]_{i,S7}$ are computed exactly as in Section 4.1. The interval of the credibility PD is the wallet-cluster bootstrap of notebook 02, which **re-estimates $k$ in every replicate** under the rule of each estimator (so it includes the uncertainty of the shrinkage).
#
# **What this section does.** Nothing is re-estimated. It loads `markov_credibility_not_for_prod.csv` (the **common-$k$** estimator; Section 4.2.1 does the same for the wallets estimator), validates it (columns, A and B present in both scenarios, probabilities in $[0,1]$, rows summing to 1, $Z = n/(n+k)$, the mixing identity above, the exposure equal to the row depth of Section 3), **rebuilds $\mathbf{P}_{cred}$ for A and B** from the `p_cred_*` columns, recomputes $[\mathbf{P}_{cred}^{30}]_{i,S7}$ and asserts that it equals the exported `pd30_cred` (tolerance $10^{-10}$), and cross-checks the empirical columns against Section 3-4.1. Then it tabulates $k$ and $Z$ by row, and compares the empirical and the credibility estimators (daily $P_{i \to S7}$, and $\mathrm{PD}_{30}$ with its interval). The $k$ is a property of the (scenario, state) row and is common to the classes of a scenario; $Z$ depends on the class through $n$.

# %%
CREDIBILITY_TOLERANCE = 1e-9
REQUIRED_CREDIBILITY_COLUMNS = (
    ["scenario", "class", "role", "state", "n", "epv", "vhm", "vhm_nonpositive", "k", "k_source", "z"]
    + [f"{prefix}_{state}" for prefix in ("p_emp", "p_col", "p_cred") for state in STATE_ORDER]
    + ["pd30_emp", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]
)  # fmt: skip
TRANSIENT_IDX = [STATE_INDEX[state] for state in TRANSIENT_STATES]


def credibility_rows(block: pd.DataFrame, prefix: str) -> np.ndarray:
    """The ``prefix_S1..prefix_S7`` columns of a block of S2..S6 rows, shape (5, 7)."""
    return block[[f"{prefix}_{state}" for state in STATE_ORDER]].to_numpy(dtype=float)


def load_credibility_segments(
    table: pd.DataFrame, markov_segments: dict[tuple[str, str], dict], k_sources: frozenset[str] = frozenset({"bs", "oos"})
) -> dict[tuple[str, str], dict]:
    """Validate the credibility export and rebuild P_cred, P_cred^30 and the PD table of every segment (A and B).

    ``k_sources`` are the accepted values of the ``k_source`` column (the common-k file; the wallets file passes ``bs_wallets``).
    """
    assert set(table["scenario"]) == set(SCENARIOS), "Credibility export: unexpected scenarios."
    assert not table.duplicated(["scenario", "class", "state"]).any(), "Credibility export: duplicated (scenario, class, state)."
    assert set(table["state"]) == set(TRANSIENT_STATES), "Credibility export: states must be S2-S6."
    assert set(table["k_source"]) <= set(k_sources), "Credibility export: unknown k_source."
    for scenario in SCENARIOS:
        block = table.loc[table["scenario"] == scenario]
        assert set(PROFILES) <= set(block["class"]), f"{scenario}: the credibility export lacks profile A or B."
        assert (block.loc[block["class"].isin(PROFILES), "role"] == "profile").all(), f"{scenario}: A and B must have role = profile."
        assert (block.groupby("class").size() == len(TRANSIENT_STATES)).all(), f"{scenario}: a class without the five rows S2-S6."
        # k is a property of the (scenario, state) row: the same for every class
        assert (block.groupby("state")["k"].nunique(dropna=False) == 1).all(), f"{scenario}: k differs across classes within a state."

    segments: dict[tuple[str, str], dict] = {}
    for segment in SEGMENTS:
        block = table.loc[(table["scenario"] == segment[0]) & (table["class"] == segment[1])].set_index("state").loc[TRANSIENT_STATES]
        n, k, z = block["n"].to_numpy(dtype=float), block["k"].to_numpy(dtype=float), block["z"].to_numpy(dtype=float)
        estimated = n > 0

        # exposure = depth of the empirical row of Section 3; the empty rows are the same
        depth = markov_segments[segment]["N"].loc[TRANSIENT_STATES].sum(axis=1).to_numpy(dtype=float)
        assert np.array_equal(n, depth), f"{segment}: the credibility exposure n differs from the row depth of Section 3."
        assert np.array_equal(~estimated, markov_segments[segment]["row_empty"].loc[TRANSIENT_STATES].to_numpy()), f"{segment}: empty rows differ."

        # Z in [0, 1] and Z = n / (n + k) (k = inf means VHM <= 0, Z = 0)
        assert np.isfinite(z).all() and (z >= 0).all() and (z <= 1).all(), f"{segment}: Z outside [0, 1]."
        denominator = n + np.where(np.isfinite(k), k, 0.0)
        z_expected = np.where(np.isfinite(k) & (denominator > 0), n / np.where(denominator > 0, denominator, 1.0), 0.0)
        assert np.abs(z - z_expected).max() <= CREDIBILITY_TOLERANCE, f"{segment}: Z differs from n / (n + k)."
        assert (z[~estimated] == 0).all(), f"{segment}: Z > 0 on a row without transitions."
        # VHM <= 0 forces Z = 0 only when k is the Buhlmann-Straub estimate; with the out-of-sample k the flag is informative
        estimated_k = block["k_source"].isin(["bs", "bs_wallets"]).to_numpy()
        vhm_nonpositive = block["vhm_nonpositive"].to_numpy(dtype=bool)
        assert (z[estimated_k & vhm_nonpositive] == 0).all(), f"{segment}: Z > 0 on a row with VHM <= 0."

        # the probability rows: finite, in [0, 1], summing to 1 (the empirical row only where n > 0)
        p_emp, p_col, p_cred = (credibility_rows(block, prefix) for prefix in ("p_emp", "p_col", "p_cred"))
        assert np.isfinite(p_col).all() and np.isfinite(p_cred).all(), f"{segment}: missing probabilities in p_col or p_cred."
        assert np.isfinite(p_emp[estimated]).all() and np.isnan(p_emp[~estimated]).all(), f"{segment}: p_emp must be empty exactly where n = 0."
        for name, rows in (("p_emp", p_emp[estimated]), ("p_col", p_col), ("p_cred", p_cred)):
            assert (rows >= -CREDIBILITY_TOLERANCE).all() and (rows <= 1 + CREDIBILITY_TOLERANCE).all(), f"{segment}: {name} outside [0, 1]."
            assert np.allclose(rows.sum(axis=1), 1.0, atol=CREDIBILITY_TOLERANCE, rtol=0.0), f"{segment}: rows of {name} do not sum to 1."
        gap_mix = float(np.abs(z[:, None] * np.nan_to_num(p_emp) + (1.0 - z[:, None]) * p_col - p_cred).max())
        assert gap_mix <= CREDIBILITY_TOLERANCE, f"{segment}: p_cred != Z p_emp + (1 - Z) p_col ({gap_mix:.2e})."

        # the empirical columns of the export are the matrix of Sections 3-4.1
        gap_emp_rows = float(np.abs(p_emp[estimated] - markov_segments[segment]["P"].loc[TRANSIENT_STATES].to_numpy()[estimated]).max())
        assert gap_emp_rows <= P30_TOLERANCE, f"{segment}: p_emp differs from the daily matrix of Section 3 ({gap_emp_rows:.2e})."
        pd_emp = block["pd30_emp"].to_numpy(dtype=float)
        assert np.isnan(pd_emp[~estimated]).all() and np.isfinite(pd_emp[estimated]).all(), f"{segment}: pd30_emp must be empty exactly where n = 0."
        gap_pd_emp = float(np.abs(pd_emp[estimated] - markov_segments[segment]["pd"].loc[TRANSIENT_STATES, "pd30"].to_numpy()[estimated]).max())
        assert gap_pd_emp <= P30_TOLERANCE, f"{segment}: pd30_emp differs from the PD of Section 4.1 ({gap_pd_emp:.2e})."

        # rebuild P_cred (S1 and S7 absorbing), its 30th power, and compare with pd30_cred
        daily = np.eye(N_STATES)
        daily[TRANSIENT_IDX, :] = p_cred
        assert np.allclose(daily.sum(axis=1), 1.0, atol=STOCHASTIC_TOLERANCE) and (daily >= -1e-15).all()
        horizon = np.linalg.matrix_power(daily, HORIZON_DAYS)
        assert np.allclose(horizon.sum(axis=1), 1.0, atol=STOCHASTIC_TOLERANCE), f"{segment}: rows of P_cred^30 do not sum to 1."
        pd_cred = block["pd30_cred"].to_numpy(dtype=float)
        gap_pd = float(np.abs(horizon[TRANSIENT_IDX, S7_IDX] - pd_cred).max())
        assert gap_pd <= P30_TOLERANCE, f"{segment}: P_cred^30[i, S7] differs from pd30_cred by {gap_pd:.2e}."
        lo, hi = block["pd30_cred_lo"].to_numpy(dtype=float), block["pd30_cred_hi"].to_numpy(dtype=float)
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo >= -1e-12).all() and (hi <= 1 + 1e-12).all() and (lo <= hi + 1e-12).all()
        assert (pd_cred >= -1e-12).all() and (pd_cred <= 1 + 1e-12).all()

        segments[segment] = {
            "table": block[["n", "epv", "vhm", "vhm_nonpositive", "k", "z", "pd30_emp", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]],
            "P": pd.DataFrame(daily, index=STATE_ORDER, columns=STATE_ORDER),
            "P30": pd.DataFrame(horizon, index=STATE_ORDER, columns=STATE_ORDER),
            "gaps": {"rows": float(np.abs(p_cred.sum(axis=1) - 1.0).max()), "z": float(np.abs(z - z_expected).max()), "mix": gap_mix,
                     "pd": gap_pd, "emp_rows": gap_emp_rows, "pd_emp": gap_pd_emp},
            "outside_interval": int(((pd_cred < lo - 1e-12) | (pd_cred > hi + 1e-12)).sum()),
        }  # fmt: skip
    return segments


credibility_all = pd.read_csv(CREDIBILITY_PATH)
assert set(REQUIRED_CREDIBILITY_COLUMNS) <= set(credibility_all.columns), "Credibility export lacks required columns."
credibility = load_credibility_segments(credibility_all, markov)
print(
    f"Credibility export: {len(credibility_all)} rows, classes {sorted(credibility_all['class'].unique())}, "
    f"k_source = {sorted(credibility_all['k_source'].unique())}; A and B present in both scenarios."
)

credibility_validation = pd.DataFrame(
    {
        segment_name(segment): {
            "max |row sum - 1| (P_cred)": entry["gaps"]["rows"],
            "max |Z - n / (n + k)|": entry["gaps"]["z"],
            "max |p_cred - (Z p_emp + (1 - Z) p_col)|": entry["gaps"]["mix"],
            "max |P_cred^30[i, S7] - pd30_cred|": entry["gaps"]["pd"],
            "max |p_emp - P of Section 3|": entry["gaps"]["emp_rows"],
            "max |pd30_emp - PD of Section 4.1|": entry["gaps"]["pd_emp"],
            "pd30_cred outside its bootstrap interval (rows)": entry["outside_interval"],
        }
        for segment, entry in credibility.items()
    }
).T
credibility_validation["pd30_cred outside its bootstrap interval (rows)"] = credibility_validation["pd30_cred outside its bootstrap interval (rows)"].astype(int)
display(credibility_validation.style.format("{:.2e}", subset=credibility_validation.columns[:-1]))
print(f"All credibility assertions passed (P_cred rows sum to 1, P_cred^30[i, S7] equals pd30_cred within {P30_TOLERANCE:g}, empirical columns equal Sections 3-4.1).")

# k and Z by row ---------------------------------------------------------------------------------------------
k_rows = []
for scenario in SCENARIOS:
    block = credibility_all.loc[(credibility_all["scenario"] == scenario) & (credibility_all["class"] == "A")].set_index("state").loc[TRANSIENT_STATES]
    for state in TRANSIENT_STATES:
        row = block.loc[state]
        k_rows.append(
            {"scenario": scenario.split("_")[0], "state": state, "EPV": row["epv"], "VHM": row["vhm"],
             "k": "inf (VHM <= 0)" if not np.isfinite(row["k"]) else f"{row['k']:,.1f}", "k source": row["k_source"]}
        )  # fmt: skip
print("\nCredibility constant k by row (common to the five classes of a scenario; VHM <= 0 gives k = infinity and Z = 0):")
display(pd.DataFrame(k_rows).set_index(["scenario", "state"]).style.format({"EPV": "{:.5f}", "VHM": "{:.2e}"}))

z_table = pd.concat(
    {
        "n (transitions out of the state)": pd.DataFrame({segment_name(s): credibility[s]["table"]["n"].astype(int) for s in SEGMENTS}),
        "Z (weight of the empirical row)": pd.DataFrame({segment_name(s): credibility[s]["table"]["z"] for s in SEGMENTS}),
    },
    axis=1,
)
print("\nExposure n and credibility factor Z of the profiles A and B, by row:")
display(z_table.style.format({column: "{:.3f}" for column in z_table.columns if column[0].startswith("Z")}))

# P_emp versus P_cred and PD30 empirical versus credibility ---------------------------------------------------
comparison_rows = []
for segment in SEGMENTS:
    entry, emp = credibility[segment], markov[segment]
    for state in TRANSIENT_STATES:
        row = entry["table"].loc[state]
        emp_pd = emp["pd"].loc[state]
        emp_text = (
            f"{emp_pd['pd30']:.4f} [{emp_pd['ci_low']:.4f}, {emp_pd['ci_high']:.4f}]" if bool(emp_pd["estimated"]) else "n/a (empty row)"
        )
        comparison_rows.append(
            {"segment": segment_name(segment), "state": state, "n": int(row["n"]), "Z": row["z"],
             "daily P(S7) empirical": float(emp["P"].loc[state, "S7"]) if bool(emp_pd["estimated"]) else np.nan,
             "daily P(S7) credibility": float(entry["P"].loc[state, "S7"]),
             "PD30 empirical [95% CI]": emp_text,
             "PD30 credibility [95% CI]": f"{row['pd30_cred']:.4f} [{row['pd30_cred_lo']:.4f}, {row['pd30_cred_hi']:.4f}]",
             "PD30 cred - emp": row["pd30_cred"] - (emp_pd["pd30"] if bool(emp_pd["estimated"]) else 0.0)}
        )  # fmt: skip
cred_comparison = pd.DataFrame(comparison_rows).set_index(["segment", "state"])
print("\nEmpirical versus credibility estimator: daily probability into S7 (column S7 of P) and 30-day PD with its 95% interval")
print("(an empty empirical row is a placeholder 0, not an estimate: its difference is taken against 0):")
display(cred_comparison.style.format({"Z": "{:.3f}", "daily P(S7) empirical": "{:.5f}", "daily P(S7) credibility": "{:.5f}", "PD30 cred - emp": "{:+.4f}"}, na_rep="n/a"))

for scenario in SCENARIOS:
    b_cred = credibility[(scenario, "B")]["table"]["pd30_cred"]
    b_emp = markov[(scenario, "B")]["pd"].loc[TRANSIENT_STATES, "pd30"]
    print(f"  {scenario} | B: PD30 = 0 in {int((b_emp == 0).sum())}/5 states with the empirical estimator; with credibility PD30 > 0 in {int((b_cred > 0).sum())}/5 states.")

fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for ax, segment in zip(axes.ravel(), SEGMENTS):
    x = np.arange(len(TRANSIENT_STATES))
    emp_table, cred_table = markov[segment]["pd"].loc[TRANSIENT_STATES], credibility[segment]["table"]
    shown = emp_table["estimated"].to_numpy()
    ax.errorbar(
        x[shown] - 0.12, emp_table["pd30"][shown], yerr=[(emp_table["pd30"] - emp_table["ci_low"])[shown], (emp_table["ci_high"] - emp_table["pd30"])[shown]],
        fmt="o", capsize=3, color="#7f8c8d", label="empirical (wallet bootstrap)",
    )  # fmt: skip
    ax.scatter(x[~shown] - 0.12, np.zeros(int((~shown).sum())), marker="x", color="#7f8c8d", label="empirical: empty row (placeholder 0)")
    ax.errorbar(
        x + 0.12, cred_table["pd30_cred"], yerr=[cred_table["pd30_cred"] - cred_table["pd30_cred_lo"], cred_table["pd30_cred_hi"] - cred_table["pd30_cred"]],
        fmt="s", capsize=3, color="#c0392b", label="credibility (bootstrap that re-estimates k)",
    )  # fmt: skip
    ax.set_xticks(x)
    ax.set_xticklabels(TRANSIENT_STATES)
    ax.set_title(segment_name(segment))
    ax.set_ylabel("PD30")
    ax.set_ylim(-0.02, 1.02)
axes[0, 0].legend(fontsize=8, loc="upper left")
for ax in axes[1]:
    ax.set_xlabel("Starting state")
plt.suptitle("30-day PD by state: empirical versus credibility, with 95% intervals", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# #### 4.2.1 Credibility with the wallets as the periods
#
# Notebook 02 (Section 17.4) re-estimates the credibility PD with **the wallet as the period** of the Buhlmann-Straub decomposition and exports it apart as `markov_credibility_wallets_not_for_prod.csv`: the schema of the common-$k$ file, the same rows, `k_source = "bs_wallets"`, a row-specific $k$ (a non-positive VHM gives $k = \infty$ and $Z = 0$) and a wallet bootstrap that re-estimates $k$ in every replicate. It is the **second main credibility estimator**, at the same level as the common-$k$ estimator of Section 4.2: both are used in every table of Sections 7, 8 and 10, and neither is presented as the selected one (`pd_estimator = "credibility"` is the common-$k$ one, `"credibility_wallets"` the wallets one).
#
# **What this subsection does.** It loads the file and validates it like the common-$k$ file (columns, A and B in both scenarios, probabilities in $[0,1]$, rows summing to 1, $Z = n/(n+k)$, the mixing identity, the exposure equal to the row depth of Section 3, the empirical columns equal to Sections 3-4.1, and $[\mathbf{P}_{cred,w}^{30}]_{i,S7}$ reproducing the exported `pd30_cred` within $10^{-10}$); it checks that it has the same rows as the common-$k$ file and, for A and B, the same exposures, and tabulates the **PD30 by state under the three estimators** (empirical, credibility with common $k$, credibility with wallets as periods), with the 95% intervals, the $k$ and the $Z$ of each credibility estimator.

# %%
CREDIBILITY_WALLETS_K_SOURCES = frozenset({"bs_wallets"})
assert CREDIBILITY_WALLETS_PATH.exists(), f"{CREDIBILITY_WALLETS_PATH.name} (notebook 02, Section 17.4) is required: it is the second credibility estimator."
credibility_wallets_all = pd.read_csv(CREDIBILITY_WALLETS_PATH)
assert set(REQUIRED_CREDIBILITY_COLUMNS) <= set(credibility_wallets_all.columns), "Wallets credibility export lacks required columns."
assert set(credibility_wallets_all["k_source"]) == CREDIBILITY_WALLETS_K_SOURCES, "Wallets credibility export: k_source must be 'bs_wallets'."
assert (credibility_wallets_all["k"].isin([np.inf]) | ~credibility_wallets_all["vhm_nonpositive"].astype(bool)).all(), "A non-positive VHM must give k = inf."
# same rows and same exposures as the common-k file
pairing_key = ["scenario", "class", "state"]
paired = credibility_all[pairing_key + ["n"]].merge(
    credibility_wallets_all[pairing_key + ["n"]], on=pairing_key, how="outer", suffixes=("", "_wallets"), validate="one_to_one", indicator=True
)
assert (paired["_merge"] == "both").all(), "The wallets credibility export does not have the rows of the common-k export."
on_profiles = paired["class"].isin(PROFILES)  # the classes used by this notebook (the loader also ties their exposure to Section 3)
assert np.array_equal(paired.loc[on_profiles, "n"].to_numpy(dtype=float), paired.loc[on_profiles, "n_wallets"].to_numpy(dtype=float)), "The exposures n of A and B differ from the common-k export."
credibility_wallets = load_credibility_segments(credibility_wallets_all, markov, k_sources=CREDIBILITY_WALLETS_K_SOURCES)
print(
    f"Wallets credibility export: {len(credibility_wallets_all)} rows, classes {sorted(credibility_wallets_all['class'].unique())}, "
    f"k_source = {sorted(credibility_wallets_all['k_source'].unique())}; same rows as the common-k export and the same exposures for A and B; A and B present in both scenarios."
)
wallets_validation = pd.DataFrame(
    {
        segment_name(segment): {
            "max |row sum - 1| (P_cred,w)": entry["gaps"]["rows"],
            "max |Z - n / (n + k)|": entry["gaps"]["z"],
            "max |p_cred - (Z p_emp + (1 - Z) p_col)|": entry["gaps"]["mix"],
            "max |P_cred,w^30[i, S7] - pd30_cred|": entry["gaps"]["pd"],
            "max |p_emp - P of Section 3|": entry["gaps"]["emp_rows"],
            "max |pd30_emp - PD of Section 4.1|": entry["gaps"]["pd_emp"],
        }
        for segment, entry in credibility_wallets.items()
    }
).T
display(wallets_validation.style.format("{:.2e}"))
print(f"All wallets-credibility assertions passed (rows sum to 1, P_cred,w^30[i, S7] equals pd30_cred within {P30_TOLERANCE:g}, empirical columns equal Sections 3-4.1).")

def interval_text(point: float, low: float, high: float) -> str:
    """``point [low, high]`` with four decimals."""
    return f"{point:.4f} [{low:.4f}, {high:.4f}]"

def k_text(k: float) -> str:
    """Credibility constant as text (``inf`` = non-positive VHM, Z = 0)."""
    return "inf" if not np.isfinite(k) else f"{k:,.0f}"

three_pd_rows = []
for segment in SEGMENTS:
    for state in TRANSIENT_STATES:
        emp_pd = markov[segment]["pd"].loc[state]
        prod_row, walt_row = credibility[segment]["table"].loc[state], credibility_wallets[segment]["table"].loc[state]
        three_pd_rows.append(
            {"segment": segment_name(segment), "state": state, "n": int(prod_row["n"]),
             "PD30 empirical [95% CI]": interval_text(emp_pd["pd30"], emp_pd["ci_low"], emp_pd["ci_high"]) if bool(emp_pd["estimated"]) else "n/a (empty row)",
             "PD30 credibility, common k [95% CI]": interval_text(prod_row["pd30_cred"], prod_row["pd30_cred_lo"], prod_row["pd30_cred_hi"]),
             "PD30 credibility, wallets [95% CI]": interval_text(walt_row["pd30_cred"], walt_row["pd30_cred_lo"], walt_row["pd30_cred_hi"]),
             "k common": k_text(prod_row["k"]), "k wallets": k_text(walt_row["k"]), "Z common": prod_row["z"], "Z wallets": walt_row["z"],
             "wallets - common k": walt_row["pd30_cred"] - prod_row["pd30_cred"]}
        )  # fmt: skip
three_pd_table = pd.DataFrame(three_pd_rows).set_index(["segment", "state"])
print("\nPD30 by starting state under the three estimators (an empty empirical row is a placeholder 0, not an estimate):")
display(three_pd_table.style.format({"Z common": "{:.3f}", "Z wallets": "{:.3f}", "wallets - common k": "{:+.4f}"}))

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for ax, segment in zip(axes.ravel(), SEGMENTS):
    x = np.arange(len(TRANSIENT_STATES))
    emp_table = markov[segment]["pd"].loc[TRANSIENT_STATES]
    shown = emp_table["estimated"].to_numpy()
    ax.errorbar(
        x[shown] - 0.2, emp_table["pd30"][shown], yerr=[(emp_table["pd30"] - emp_table["ci_low"])[shown], (emp_table["ci_high"] - emp_table["pd30"])[shown]],
        fmt="o", capsize=3, color="#7f8c8d", label="empirical (wallet bootstrap)",
    )  # fmt: skip
    ax.scatter(x[~shown] - 0.2, np.zeros(int((~shown).sum())), marker="x", color="#7f8c8d", label="empirical: empty row (placeholder 0)")
    for offset, source, fmt, color, label in (
        (0.0, credibility, "s", "#c0392b", "credibility, common k"),
        (0.2, credibility_wallets, "D", "#1f77b4", "credibility, wallets as periods"),
    ):
        cred_table = source[segment]["table"]
        ax.errorbar(
            x + offset, cred_table["pd30_cred"], yerr=[cred_table["pd30_cred"] - cred_table["pd30_cred_lo"], cred_table["pd30_cred_hi"] - cred_table["pd30_cred"]],
            fmt=fmt, capsize=3, color=color, label=label,
        )  # fmt: skip
    ax.set_xticks(x)
    ax.set_xticklabels(TRANSIENT_STATES)
    ax.set_title(segment_name(segment))
    ax.set_ylabel("PD30")
    ax.set_ylim(-0.02, 1.02)
axes[0, 0].legend(fontsize=8, loc="upper left")
for ax in axes[1]:
    ax.set_xlabel("Starting state")
plt.suptitle("30-day PD by state: empirical, credibility with common k and credibility with wallets as periods (95% intervals)", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. In-sample backtest on the day-1 cohort
#
# **In-sample, by construction.** $\mathbf{P}$ was estimated on the 30 daily transitions of $[t-30, t]$, and the wallets of the day-1 cohort (observed on $t-30$, no late entrants) are the ones that generate most of those transitions. This is therefore a *consistency* check of the 30-day projection against its own calibration data, not a validation: it can only reveal that the Markov and time-homogeneity assumptions are wrong, never that the model predicts well out of sample. The out-of-time backtest ($t \to t+30$) is a later task and does not use this section. **Timing convention:** a wallet "lands on $t$" when its first `S7` appears on the snapshot of $t$, i.e. a snapshot with $HF \le 1$ or a `liquidationCall` dated $t-1$ (an event dated $d$ is attached to the transition $d \to d+1$); in stress that is the calls of 4 August, not those of the crash day (5 August, dated $t$), which fall in the out-of-time window.
#
# **Design.**
#
# - Cohort: wallets with `cohort = day1` (all `is_late_entrant = False`). Wallets that are already in `S7` on day 1 are not at risk and are reported on a separate line (they are excluded from every count below).
# - Expected: $E[s] = \sum_i n_i \, [\mathbf{P}^{30}]_{i,s}$ with the starting counts $n_i$ of the cohort. In particular the expected number of liquidation events is $\sum_i n_i \, \mathrm{PD}_i$. The headline table gives the expected counts with **the three** matrices: the empirical $\mathbf{P}$, the credibility $\mathbf{P}_{cred}$ with common $k$ (Section 4.2, `P_cred`) and the credibility $\mathbf{P}_{cred,w}$ with the wallets as periods (Section 4.2.1, `P_cred,w`); the per-state distribution tables keep the empirical matrix.
# - Observed: `final_state` at $t$ (`S1` if the repay was observed, `S7` if a liquidation event was observed, otherwise the transient state at $t$). Wallets with `exit_reason = censored_window_end` are still in the filter at $t$ and **their state at $t$ is observed**; they are valid observations of the 30-day distribution.
# - **Censored wallets** are those with `exit_reason = censored_filter_exit`: they left the profile filter with debt still open before $t$, so their state at $t$ is not observed inside the filter (their `final_state` is the last state seen). They are reported on their own line and treated in **three ways**: (1) *including* them (kept in their last observed state: no absorption was seen for them), (2) *excluding* them (dropped from the expected and the observed) and (3) **followed**: their outcome is read from the snapshots of every borrower up to $t$, whatever their profile (notebook 02, Section 9.6; the third comparison, below the other two). **The followed comparison is the reference for the day-1 cohort** and (1) and (2) stay as context; this order was fixed before computing (2026-11-14) and does not depend on which comparison fits better.
# - Significance: with independent wallets, the number of events is Poisson-binomial with probabilities $\mathrm{PD}_i$; the table gives the exact tail probability $P(X \ge \text{observed})$ and $P(X \le \text{observed})$. Independence is a strong assumption in stress (a common price shock), so these probabilities are indicative.
#
# **What each treatment of the leavers does, and why the followed one is the reference.** *Including* the leavers in their last state counts no absorption for them after the exit, so the observed count can only be too low by the events that happened between the exit and $t$ (it is a count of the events seen *inside the filter*, not a bound for any other period). *Excluding* them conditions the cohort on staying in the filter, which is informative if the exit is: whether the exit is informative is exactly what is not known. A high Health Factor at the exit does **not** show that the exit is harmless (it only describes the last state seen), so it is not used as evidence. The evidence is the **followed outcome** of the leavers up to $t$, the third comparison below, which is the **reference** for the day-1 cohort; the other two are context. The order was fixed before the three were computed and does not depend on which one fits better.
#
# **Limits of the followed comparison.** The matrix is estimated with the transitions inside the filter, so the followed comparison evaluates the model **together with** the assumption that leaving the filter does not inform about the outcome; it does not test that assumption separately. It is still an in-sample exercise. A wallet that is open on $t$ may have an event after $t$, which is not counted.

# %%
def poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    """Exact pmf of a sum of independent Bernoulli(p_i) (dynamic programming)."""
    pmf = np.zeros(len(probabilities) + 1)
    pmf[0] = 1.0
    for k, p in enumerate(probabilities, start=1):
        pmf[1 : k + 1] = pmf[1 : k + 1] * (1.0 - p) + pmf[0:k] * p
        pmf[0] *= 1.0 - p
    return pmf


def tail_probabilities(probabilities: np.ndarray, observed: int) -> tuple[float, float]:
    """P(X >= observed) and P(X <= observed) of a Poisson-binomial sum."""
    pmf = poisson_binomial_pmf(probabilities)
    assert abs(pmf.sum() - 1.0) < 1e-9 and abs((pmf * np.arange(len(pmf))).sum() - probabilities.sum()) < 1e-6
    return float(pmf[observed:].sum()), float(pmf[: observed + 1].sum())


day1 = cohorts_all.loc[cohorts_all["cohort"] == "day1"].copy().reset_index(drop=True)
assert not day1["is_late_entrant"].any(), "The day-1 cohort contains late entrants."
assert day1["final_state"].isin(STATE_ORDER).all() and day1["state"].isin(TRANSIENT_STATES + ["S7"]).all()
for scenario in SCENARIOS:
    assert set(day1.loc[day1["scenario"] == scenario, "date"]) == {DAY1_DATE[scenario]}, "Unexpected day-1 date."
# exit_reason and final_state are consistent
assert (day1.loc[day1["exit_reason"] == "S1_repay", "final_state"] == "S1").all()
assert day1.loc[day1["exit_reason"].isin(["S7_hf", "S7_liquidation_call"]), "final_state"].eq("S7").all()
assert day1.loc[day1["exit_reason"].str.startswith("censored"), "final_state"].isin(TRANSIENT_STATES).all()
day1["censored_exit"] = day1["exit_reason"].eq("censored_filter_exit")


def distribution_comparison(frame: pd.DataFrame, p30: pd.DataFrame) -> pd.DataFrame:
    """Expected (sum_i n_i P^30[i, s]) versus observed final state, for the wallets of ``frame`` (not in S7)."""
    start = frame["state"].value_counts().reindex(STATE_ORDER, fill_value=0).to_numpy(dtype=float)
    expected = start @ p30.to_numpy()
    observed = frame["final_state"].value_counts().reindex(STATE_ORDER, fill_value=0).to_numpy(dtype=float)
    assert abs(expected.sum() - len(frame)) < 1e-6 and observed.sum() == len(frame), "Totals do not match the cohort size."
    out = pd.DataFrame({"expected": expected, "observed": observed}, index=STATE_ORDER)
    out["difference"] = out["observed"] - out["expected"]
    out["difference %"] = np.where(out["expected"] > 1e-9, 100 * out["difference"] / out["expected"].where(out["expected"] > 1e-9), np.nan)
    return out


backtest_tables: dict[tuple[str, str], dict] = {}
headline_rows = []
informativeness_rows = []
for segment in SEGMENTS:
    p30 = markov[segment]["P30"]
    p30_cred = credibility[segment]["P30"]
    p30_credw = credibility_wallets[segment]["P30"]
    pd_state = markov[segment]["pd"]["pd30"]
    rows = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1])]
    already_s7 = rows.loc[rows["state"] == "S7"]
    at_risk = rows.loc[rows["state"] != "S7"]
    kept = at_risk.loc[~at_risk["censored_exit"]]
    censored = at_risk.loc[at_risk["censored_exit"]]

    incl = distribution_comparison(at_risk, p30)
    excl = distribution_comparison(kept, p30)
    table = pd.concat({"including censored (last state)": incl, "excluding censored": excl}, axis=1)
    table.loc["Total"] = table.sum(numeric_only=True)
    for version in ("including censored (last state)", "excluding censored"):
        total_expected, total_difference = table.loc["Total", (version, "expected")], table.loc["Total", (version, "difference")]
        assert abs(total_difference) < 1e-6 and abs(total_expected - table.loc["Total", (version, "observed")]) < 1e-6
        table.loc["Total", (version, "difference %")] = np.nan
    backtest_tables[segment] = {"table": table, "n_at_risk": len(at_risk), "n_censored": len(censored), "n_already_s7": len(already_s7)}

    print(f"\n{segment[0]} | profile {segment[1]}: IN-SAMPLE backtest, day-1 cohort ({DAY1_DATE[segment[0]]} -> {VALUATION_DATE[segment[0]]})")
    print(
        f"  wallets at risk (not in S7 on day 1): {len(at_risk):,}   already in S7 on day 1 (excluded): {len(already_s7)}   "
        f"censored by filter exit: {len(censored):,} ({100 * len(censored) / max(len(at_risk), 1):.1f}%)"
    )
    display(table.round(2))

    for target, label in (("S7", "liquidation events (S7)"), ("S1", "repayments (S1)")):
        for version, frame in (("including censored", at_risk), ("excluding censored", kept)):
            probabilities = frame["state"].map(p30[target]).to_numpy(dtype=float)
            probabilities_cred = frame["state"].map(p30_cred[target]).to_numpy(dtype=float)
            observed = int((frame["final_state"] == target).sum())
            p_upper, p_lower = tail_probabilities(probabilities, observed)
            p_upper_cred, p_lower_cred = tail_probabilities(probabilities_cred, observed)
            probabilities_credw = frame["state"].map(p30_credw[target]).to_numpy(dtype=float)
            p_upper_credw, p_lower_credw = tail_probabilities(probabilities_credw, observed)
            headline_rows.append(
                {"segment": segment_name(segment), "outcome": label, "cohort": version, "n": len(frame),
                 "expected (P_emp)": probabilities.sum(), "expected (P_cred)": probabilities_cred.sum(), "observed": observed,
                 "obs / exp (P_emp)": observed / probabilities.sum() if probabilities.sum() > 0 else np.nan,
                 "obs / exp (P_cred)": observed / probabilities_cred.sum() if probabilities_cred.sum() > 0 else np.nan,
                 "P(X >= obs) (P_emp)": p_upper, "P(X >= obs) (P_cred)": p_upper_cred,
                 "P(X <= obs) (P_emp)": p_lower, "P(X <= obs) (P_cred)": p_lower_cred,
                 "expected (P_cred,w)": probabilities_credw.sum(),
                 "obs / exp (P_cred,w)": observed / probabilities_credw.sum() if probabilities_credw.sum() > 0 else np.nan,
                 "P(X >= obs) (P_cred,w)": p_upper_credw, "P(X <= obs) (P_cred,w)": p_lower_credw}
            )  # fmt: skip

    start_share = lambda f: f["state"].value_counts(normalize=True).reindex(TRANSIENT_STATES, fill_value=0)  # noqa: E731
    last_state_rank = censored["final_state"].map({s: i for i, s in enumerate(STATE_ORDER)})
    start_rank = censored["state"].map({s: i for i, s in enumerate(STATE_ORDER)})
    informativeness_rows.append(
        {
            "segment": segment_name(segment), "censored (n)": len(censored), "censored (%)": 100 * len(censored) / max(len(at_risk), 1),
            "mean PD30 of start state: censored": censored["state"].map(pd_state).mean(),
            "mean PD30 of start state: not censored": kept["state"].map(pd_state).mean(),
            "expected S7 events hidden in censored": censored["state"].map(pd_state).sum(),
            "last state riskier than start (%)": 100 * float((last_state_rank > start_rank).mean()) if len(censored) else np.nan,
            "last state safer than start (%)": 100 * float((last_state_rank < start_rank).mean()) if len(censored) else np.nan,
            "start in S5-S6: censored (%)": 100 * start_share(censored).loc[["S5", "S6"]].sum() if len(censored) else np.nan,
            "start in S5-S6: not censored (%)": 100 * start_share(kept).loc[["S5", "S6"]].sum(),
        }
    )  # fmt: skip

headline = pd.DataFrame(headline_rows)
print("\nHeadline: expected versus observed absorptions, in-sample, with the empirical (P_emp), the common-k credibility (P_cred) and the wallets credibility (P_cred,w) matrix (exact Poisson-binomial tail probabilities)")
display(
    headline.set_index(["segment", "outcome", "cohort"]).style.format(
        {"expected (P_emp)": "{:.1f}", "expected (P_cred)": "{:.1f}", "obs / exp (P_emp)": "{:.2f}", "obs / exp (P_cred)": "{:.2f}",
         "P(X >= obs) (P_emp)": "{:.3g}", "P(X >= obs) (P_cred)": "{:.3g}", "P(X <= obs) (P_emp)": "{:.3g}", "P(X <= obs) (P_cred)": "{:.3g}",
         "expected (P_cred,w)": "{:.1f}", "obs / exp (P_cred,w)": "{:.2f}", "P(X >= obs) (P_cred,w)": "{:.3g}", "P(X <= obs) (P_cred,w)": "{:.3g}"}
    )
)

reconciliation_rows = []
for segment in SEGMENTS:
    params = segment_params.loc[(segment_params["scenario"] == segment[0]) & (segment_params["profile"] == segment[1])]
    rows = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1]) & (day1["state"] != "S7")]
    for outcome in ("S7", "S1"):
        in_matrix, in_cohort = int(params[f"n_{outcome}"].sum()), int((rows["final_state"] == outcome).sum())
        reconciliation_rows.append(
            {"segment": segment_name(segment), "outcome": outcome, "transitions into the state in N (all wallets)": in_matrix,
             "day-1 wallets that end in the state": in_cohort, "consistent (N >= cohort)": in_matrix >= in_cohort}
        )  # fmt: skip
reconciliation = pd.DataFrame(reconciliation_rows).set_index(["segment", "outcome"])
print("\nReconciliation: every absorption of a day-1 wallet must be one of the transitions counted in N of its segment")
display(reconciliation)
for (segment_label, outcome), row in reconciliation.iterrows():
    if not row["consistent (N >= cohort)"]:
        print(
            f"WARNING {segment_label}: {row.iloc[1]} day-1 wallet(s) end in {outcome} but N holds {row.iloc[0]} such transitions "
            "(the origin-day profile of that wallet probably differs from its day-1 profile); its expected count is 0 by construction."
        )

print(
    "\nWhere do the wallets that left the profile filter start and stop? (descriptive: a high HF at the exit does not show that the exit is harmless; "
    "the evidence is the followed outcome below and notebook 02, Section 9.6)"
)
display(pd.DataFrame(informativeness_rows).set_index("segment").round(3).T)

timing_rows = []
for segment in SEGMENTS:
    events = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1]) & (day1["state"] != "S7") & (day1["final_state"] == "S7")]
    days_before_t = (pd.Timestamp(VALUATION_DATE[segment[0]]) - pd.to_datetime(events["event_date"])).dt.days
    timing_rows.append(
        {"segment": segment_name(segment), "observed S7 events": len(events),
         "landing on the snapshot of t (event dated t-1) (%)": 100 * float((days_before_t == 0).mean()) if len(events) else np.nan,
         "landing in the last 3 days (%)": 100 * float((days_before_t <= 2).mean()) if len(events) else np.nan,
         "landing in the first 15 days (%)": 100 * float((days_before_t >= 15).mean()) if len(events) else np.nan}
    )  # fmt: skip
print("\nWhen do the observed S7 events of the day-1 cohort land? (time-homogeneity check, descriptive)")
display(pd.DataFrame(timing_rows).set_index("segment").round(1))
print(
    "A landing 'on t' is a landing on the snapshot of t (HF <= 1 on that snapshot, or a liquidationCall dated t-1: an event dated d is attached to the transition d -> d+1). "
    "The liquidationCalls dated t itself (in stress, 5 August, the crash day) are out of time and are not in this table. Share of the observed S7 events that land on the snapshot of t: "
    + "; ".join(f"{row['segment']}: {row['landing on the snapshot of t (event dated t-1) (%)']:.1f}% of {int(row['observed S7 events'])}" for row in timing_rows)
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, target, label in zip(axes, ["S7", "S1"], ["Liquidation events (S7)", "Observed repayments (S1)"]):
    sub = headline.loc[(headline["outcome"].str.contains(target)) & (headline["cohort"] == "including censored")]
    x = np.arange(len(SEGMENTS))
    ax.bar(x - 0.3, sub["expected (P_emp)"], 0.2, label="expected, empirical P: sum n_i P^30[i,.]", color="#7f8c8d")
    ax.bar(x - 0.1, sub["expected (P_cred)"], 0.2, label="expected, credibility P_cred (common k)", color="#e8a838")
    ax.bar(x + 0.1, sub["expected (P_cred,w)"], 0.2, label="expected, credibility P_cred,w (wallets as periods)", color="#1f77b4")
    ax.bar(x + 0.3, sub["observed"], 0.2, label="observed by t (censored kept)", color="#c0392b" if target == "S7" else "#2e86c1")
    ax.set_xticks(x)
    ax.set_xticklabels(SEGMENT_LABELS)
    ax.set_title(label + ": in-sample, day-1 cohort")
    ax.set_ylabel("wallets")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# #### The followed comparison (reference for the day-1 cohort)
#
# Notebook 02 (Section 9.6) follows the day-1 wallets that leave the profile filter **through the snapshots of every borrower**, whatever their profile, from the day after their last observation in the filter up to the snapshot of $t$. The outcome followed is the first that happens: `S7` (a `liquidationCall` dated $d$, arriving on $d+1$, or $HF \le 1$ on a snapshot with total debt of at least USD 100), `S1` (a `repay` dated $d$ with total debt of at most USD 1 on the snapshot of $d+1$, or with the wallet absent from it: the production rule) or, if none happens, **open on $t$**. The columns `followed_final_state`, `followed_event_date`, `followed_s7_trigger` and `filter_exit_cause` of the cohort file carry it for the day-1 rows; for the wallets that did not leave the filter they repeat the production outcome (asserted), and for the leavers `followed_final_state` is `S7`, `S1`, the HF state on $t$, or one of three labels that are **neither an absorption nor a state**: `hf_le_1_dust` (open on $t$ with $HF \le 1$ but total debt below USD 100, the minimum of the panel), `open_debt_below_1` (open on $t$ with debt below USD 1) and `unobserved` (it disappears from the snapshots without a `repay`).
#
# **This is the third comparison, and it is the reference for the day-1 cohort.** Same cohort and **same expected counts** as the first one (the wallets at risk on day 1, the three matrices); the observed count is the followed outcome up to the snapshot of $t$. A leaver that is open on $t$, with `hf_le_1_dust` or `open_debt_below_1`, is **not absorbed** (not an `S7` and not an `S1`): it is counted with the wallets that have no absorption and shown on its own line. As a sensitivity, the `S7` count with `hf_le_1_dust` added is also shown. The order (followed first, the two others as context) was **fixed before computing** (2026-11-14, pre-registration of the follow-up) and does not depend on which of the three comparisons fits better. The Poisson-binomial tail probabilities are kept for the followed counts. If the columns are absent the comparison is skipped with a message.
#
# **Limits.** (i) The matrix is estimated with the transitions **inside the filter**, so the followed comparison evaluates the model together with the assumption that leaving the filter does not inform about the outcome; it does not test that assumption separately. (ii) It is still **in-sample**: the cohort generates most of the transitions that estimate $\mathbf{P}$. (iii) A wallet that is open on $t$ may have an event after $t$ (outside this exercise, in the out-of-time window).

# %%
FOLLOWED_SPECIAL_LABELS = ["hf_le_1_dust", "open_debt_below_1", "unobserved"]  # leaver outcomes that are neither an absorption nor an HF state
FOLLOWED_CATEGORIES = ["S7", "S1", "open on t, in S2-S6", "open on t, HF <= 1 with debt < USD 100", "open on t, debt < USD 1", "unobserved"]
_FOLLOWED_SPECIAL_CATEGORY = dict(zip(FOLLOWED_SPECIAL_LABELS, FOLLOWED_CATEGORIES[3:]))


def classify_followed(followed_final_state: pd.Series) -> pd.Series:
    """Category of the followed outcome: absorbed in S7 or S1, open on t in S2-S6, or one of the three special labels (not absorbed)."""
    valid = set(STATE_ORDER) | set(FOLLOWED_SPECIAL_LABELS)
    assert followed_final_state.notna().all() and followed_final_state.isin(valid).all(), "Unexpected followed_final_state."
    return followed_final_state.map(lambda value: value if value in ("S7", "S1") else _FOLLOWED_SPECIAL_CATEGORY.get(value, FOLLOWED_CATEGORIES[2]))


def followed_distribution_comparison(frame: pd.DataFrame, p30: pd.DataFrame) -> pd.DataFrame:
    """Expected (sum_i n_i P^30[i, s]) versus the followed outcome of the wallets of ``frame`` (all at risk on day 1); the three special labels have expected 0."""
    start = frame["state"].value_counts().reindex(STATE_ORDER, fill_value=0).to_numpy(dtype=float)
    expected = np.append(start @ p30.to_numpy(), np.zeros(len(FOLLOWED_SPECIAL_LABELS)))
    observed = frame["followed_final_state"].value_counts().reindex(STATE_ORDER + FOLLOWED_SPECIAL_LABELS, fill_value=0).to_numpy(dtype=float)
    assert abs(expected.sum() - len(frame)) < 1e-6 and observed.sum() == len(frame), "Totals do not match the cohort size."
    index = STATE_ORDER + [f"{label} (not a state)" for label in FOLLOWED_SPECIAL_LABELS]
    out = pd.DataFrame({"expected": expected, "observed (followed)": observed}, index=index)
    out["difference"] = out["observed (followed)"] - out["expected"]
    return out


followed_available = set(OPTIONAL_COHORT_COLUMNS) <= set(day1.columns) and bool(day1["followed_final_state"].notna().all())
if not followed_available:
    print(f"The followed comparison is skipped: the cohort file lacks the columns {OPTIONAL_COHORT_COLUMNS} (or has empty values on the day-1 rows); notebook 02 (Section 9.6) writes them.")
else:
    day1["followed_category"] = classify_followed(day1["followed_final_state"])
    # ---- validation of the followed columns ---------------------------------------------------------------------------
    stayed = ~day1["censored_exit"]
    assert (day1.loc[stayed, "followed_final_state"] == day1.loc[stayed, "final_state"]).all(), "For the wallets that did not leave the filter the followed outcome must repeat the production one."
    assert (day1["filter_exit_cause"].notna() == day1["censored_exit"]).all(), "filter_exit_cause must be present exactly for the wallets that leave the filter."
    absorbed_followed = day1["followed_category"].isin(["S7", "S1"])
    followed_dates = pd.to_datetime(day1["followed_event_date"], errors="coerce")
    valuation_ts = day1["scenario"].map(lambda s: pd.Timestamp(VALUATION_DATE[s]))
    assert followed_dates[absorbed_followed].notna().all(), "An absorbed wallet has no event date."
    assert (followed_dates[absorbed_followed] <= valuation_ts[absorbed_followed]).all(), "A followed absorption is dated after the snapshot of t."  # arrival date d+1 <= t, i.e. the event is dated at most t-1
    assert (followed_dates.dropna() <= valuation_ts[followed_dates.notna()]).all(), "A followed date is after t."
    both = stayed & absorbed_followed & day1["event_date"].notna()
    assert (pd.to_datetime(day1.loc[both, "event_date"]) == followed_dates[both]).all(), "For the wallets that stayed, the followed event date must equal the production one."
    assert day1.loc[day1["followed_category"] == "S7", "followed_s7_trigger"].notna().all() and day1.loc[day1["followed_category"] != "S7", "followed_s7_trigger"].isna().all(), "followed_s7_trigger must be present exactly for the followed S7."
    assert (day1.loc[day1["followed_category"].isin(FOLLOWED_CATEGORIES[3:]), "censored_exit"]).all(), "A special label must belong to a wallet that left the filter."
    print("Followed columns validated: they repeat the production outcome for the wallets that stayed, every absorption is dated at most t (event dated at most t - 1), filter_exit_cause is present exactly for the leavers.")

    # ---- expected versus followed, three matrices, Poisson-binomial tails ----------------------------------------------
    followed_rows = []
    followed_lines = []
    followed_distributions = {}
    for segment in SEGMENTS:
        p30_by_matrix = {"P_emp": markov[segment]["P30"], "P_cred": credibility[segment]["P30"], "P_cred,w": credibility_wallets[segment]["P30"]}
        rows_seg = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1])]
        at_risk_seg = rows_seg.loc[rows_seg["state"] != "S7"]
        leavers_seg = at_risk_seg.loc[at_risk_seg["censored_exit"]]
        for target, label in (("S7", "liquidation events (S7)"), ("S1", "repayments (S1)")):
            observed = int((at_risk_seg["followed_final_state"] == target).sum())
            record = {"segment": segment_name(segment), "outcome": label, "n": len(at_risk_seg), "observed (followed)": observed}
            for name, p30 in p30_by_matrix.items():
                probabilities = at_risk_seg["state"].map(p30[target]).to_numpy(dtype=float)
                p_upper, p_lower = tail_probabilities(probabilities, observed)
                record.update({f"expected ({name})": probabilities.sum(), f"obs / exp ({name})": observed / probabilities.sum() if probabilities.sum() > 0 else np.nan,
                               f"P(X >= obs) ({name})": p_upper, f"P(X <= obs) ({name})": p_lower})  # fmt: skip
            followed_rows.append(record)
        followed_distributions[segment] = followed_distribution_comparison(at_risk_seg, p30_by_matrix["P_emp"])
        categories = at_risk_seg["followed_category"].value_counts().reindex(FOLLOWED_CATEGORIES, fill_value=0)
        leavers_categories = leavers_seg["followed_category"].value_counts().reindex(FOLLOWED_CATEGORIES, fill_value=0)
        followed_lines.append(
            {"segment": segment_name(segment), "wallets at risk": len(at_risk_seg), "leavers": len(leavers_seg),
             **{f"all: {c}": int(categories[c]) for c in FOLLOWED_CATEGORIES}, **{f"leavers: {c}": int(leavers_categories[c]) for c in FOLLOWED_CATEGORIES},
             "S7 by liquidationCall": int(((at_risk_seg["followed_category"] == "S7") & (at_risk_seg["followed_s7_trigger"] == "liquidation_call")).sum()),
             "S7 by HF <= 1": int(((at_risk_seg["followed_category"] == "S7") & (at_risk_seg["followed_s7_trigger"] == "hf")).sum()),
             "sensitivity: S7 + HF <= 1 with debt < USD 100": int(categories["S7"] + categories[FOLLOWED_CATEGORIES[3]])}
        )  # fmt: skip
    followed_headline = pd.DataFrame(followed_rows)
    tail_format = {f"P(X {op} obs) ({n})": "{:.3g}" for op in (">=", "<=") for n in ("P_emp", "P_cred", "P_cred,w")}
    print("\nFOLLOWED comparison (reference): expected versus the followed outcome up to the snapshot of t, same cohort and expected counts as the first comparison, three matrices, exact Poisson-binomial tails")
    display(
        followed_headline.set_index(["segment", "outcome"]).style.format(
            {**{f"expected ({n})": "{:.1f}" for n in ("P_emp", "P_cred", "P_cred,w")}, **{f"obs / exp ({n})": "{:.2f}" for n in ("P_emp", "P_cred", "P_cred,w")}, **tail_format}
        )
    )

    # the three comparisons side by side: observed and observed / expected for S7 and S1
    side_rows = []
    for _, frow in followed_headline.iterrows():
        context = headline.loc[(headline["segment"] == frow["segment"]) & (headline["outcome"] == frow["outcome"])].set_index("cohort")
        record = {"segment": frow["segment"], "outcome": frow["outcome"]}
        for name in ("P_emp", "P_cred", "P_cred,w"):
            record[f"followed (reference): obs / exp ({name})"] = frow[f"obs / exp ({name})"]
            record[f"including censored: obs / exp ({name})"] = context.loc["including censored", f"obs / exp ({name})"]
            record[f"excluding censored: obs / exp ({name})"] = context.loc["excluding censored", f"obs / exp ({name})"]
        record["observed: followed / including / excluding"] = f"{int(frow['observed (followed)'])} / {int(context.loc['including censored', 'observed'])} / {int(context.loc['excluding censored', 'observed'])}"
        side_rows.append(record)
    print("\nThe three comparisons side by side (observed / expected; the followed one is the reference, the other two are context):")
    display(pd.DataFrame(side_rows).set_index(["segment", "outcome"]).style.format({c: "{:.2f}" for c in pd.DataFrame(side_rows).columns if "obs / exp" in c}, na_rep="-"))
    # consistency: the followed observed counts equal the production ones for the wallets that stayed, and differ only through the leavers
    for record_followed in followed_rows:
        context = headline.loc[(headline["segment"] == record_followed["segment"]) & (headline["outcome"] == record_followed["outcome"])].set_index("cohort")
        assert record_followed["observed (followed)"] >= context.loc["including censored", "observed"], "Following the leavers cannot lower the number of absorptions."
        assert record_followed["observed (followed)"] >= context.loc["excluding censored", "observed"]

    followed_lines_table = pd.DataFrame(followed_lines).set_index("segment")
    print("\nWhat happens to the leavers, and the wallets that are open on t without being absorbed (own lines: 'HF <= 1 with debt < USD 100' and 'debt < USD 1'):")
    display(followed_lines_table.T)
    for segment in SEGMENTS:
        print(f"\n{segment_name(segment)}: expected (empirical matrix) versus the followed outcome by state")
        display(followed_distributions[segment].round(2))

# %% [markdown]
# **Reading of the in-sample backtest.** The tables above give the facts; this is how they read.
#
# 1. **Baseline, profile A: consistent for liquidations, optimistic for repayments (followed comparison, the reference).** The expected number of liquidation events is close to the observed one (15.8 expected against 15 observed; $P(X \ge 15) = 0.61$ and $P(X \le 15) = 0.49$ with the empirical matrix), while the expected number of repayments is above the observed one (344 against 285; $P(X \le 285) = 0.0003$). Baseline B has 1 event against 0.65 expected with the common-$k$ credibility matrix (0.00 with the empirical one) and 21 repayments against 28 (empirical) and 34 expected.
# 2. **Stress: the homogeneous chain over-predicts liquidations by a factor of about two** (followed comparison, empirical matrix; A: 277 expected against 136 observed; B: 33 against 13; the credibility matrices give 248 and 276 expected for A and 18 and 30 for B), and the observed distribution at $t$ is shifted towards `S5`-`S6` (A: 201 wallets in `S6` observed against 48 expected). The timing table explains why: roughly 80% of the observed `S7` events of the stress day-1 cohort land on the snapshot of $t$ (events dated $t-1$, i.e. 4 August, or a snapshot with $HF \le 1$), so the calibration sample is dominated by the last day of the window, whereas $\mathbf{P}^{30}$ applies that hazard from day 1. This is the time-inhomogeneity that notebook 02 rejected in stress. Because of the causal convention, the liquidations dated $t$ (5 August, the crash day) are not part of the window. The exact tail probabilities are essentially zero but rest on independence between wallets, so they only say that the discrepancy is not noise.
# 3. **Repayments are over-predicted in all four segments** (followed comparison, empirical matrix: observed / expected between 0.69 and 0.84, i.e. the model expects roughly 19% to 45% more repayments than observed; with the credibility matrices 0.48 to 0.82). A plausible reading, **not tested here**, is duration dependence: the pooled daily repayment probability includes the short spells of late entrants and of re-borrowers, which repay faster than the surviving wallets of day 1.
# 4. **The leavers of the filter do not drive the gap.** 4.5% (baseline A and B), 3.5% (stress A) and 4.1% (stress B) of the cohort leave the profile filter with debt open (114, 12, 128 and 14 wallets). Following them through the snapshots of every borrower adds 0 liquidation events in the baseline and 4 in stress A (136 followed against 132 counted inside the filter), and 10, 0, 7 and 0 repayments (baseline A 285 against 275). So the observed / expected ratio of `S7` moves from 0.95 (including them, which is also the followed ratio, because no baseline leaver is absorbed in `S7`) to 1.01 (excluding them) in baseline A, and in stress A from 0.48 and 0.50 to 0.49 (followed); the distance to the expected counts is far larger than any of the three treatments. **Not absorbed:** 4, 1, 4 and 1 of those leavers are open on $t$ with $HF \le 1$ and less than USD 100 of debt (dust, own line in the table above, 10 in all); counting them as `S7` would raise the observed counts to 19, 2, 140 and 14 (a sensitivity, not the reference), and none is open with debt below USD 1 or unobserved. The followed outcome is itself limited (see the limits above): it removes the censoring of the filter, not the in-sample character of the exercise.
# 5. **Baseline B has an unexplained observed event.** One day-1 wallet of profile B ends in `S7` (a `liquidationCall` on 2024-03-06) while the count matrix of profile B holds no `S7` transition, so its expected count is exactly 0. The reconciliation table flags it: the wallet's origin-day profile in the transition table probably differs from its day-1 profile. It should be looked at in notebook 02; it does not affect any ECL figure with the empirical PD (PD of profile B is 0 in every state). With the credibility matrix of Section 4.2 the row of B is no longer degenerate and the same event has a positive expected count in the headline table above.
# 6. **Credibility matrices.** The headline table repeats the expected counts with $\mathbf{P}_{cred}$ (common $k$) and $\mathbf{P}_{cred,w}$ (wallets as periods), which are reported at the same level. Two structural facts hold whatever the sample. (i) Credibility shrinks each row towards the collective of the five classes, so it moves the expected counts of A only slightly (A has the data: $Z$ is large in the rows that carry the `S7` hazard) and those of B the most: where the empirical matrix expects exactly 0 liquidations (baseline B) the one observed event has an exact tail probability of 0 under $\mathbf{P}_{emp}$ and a positive one under either credibility matrix, so item 5 stops being a statistical inconsistency (it remains a classification question for notebook 02). (ii) Neither can repair the stress over-prediction of item 2: that gap is a time-inhomogeneity (the hazard is concentrated at the end of the window) and credibility shrinks across collateral classes, not across days. Read the exact figures against the full run, for each estimator.
# 7. **Scope.** This is a consistency check with the calibration sample, in-sample by construction, and its reference comparison follows the leavers of the filter up to $t$ but still uses a matrix estimated inside the filter and does not see events after $t$ of the wallets that remain open. It supports the baseline PD as an order of magnitude; in stress it shows that the homogeneous 30-day projection does not reproduce the timing of the events. It says nothing about predictive power, which is the question of the out-of-time backtest.

# %% [markdown]
# #### Calibration at 30 days from an origin before t (notebook 02, Section 17.7)
#
# **What it is.** Notebook 02 calibrates each of the three estimators on $[t-60, t-30]$ only, in its production form (no pseudo-count, labels up to the origin $s = t-30$), and compares the expected arrivals over $(s, s+30]$ — up to the snapshot of $t$ — with the observed ones. The cohort is the wallets that are A or B on the snapshot of $s$ and not in `S7`. The file carries two cohort rules: `pre_registered` (the main one, which keeps a wallet that re-entered the filter) and `first_arrival_only` (the same cohort without those re-entrants, a sensitivity). It also carries two outcomes: `chain` (the first absorption inside the profile filter, with the censoring of the chain) and `followed` (the wallet is followed outside the filter, with the rules of notebook 02, Section 9.6). The expected count at day $\tau$ is $\sum_w [\mathbf{P}^{\tau}]_{i_w, E}$. At $\tau = 30$ the file also carries the 5%-95% interval of the Poisson-binomial count under independence, and whether the observed count falls inside it.
#
# **How it differs from the in-sample backtest above.** There the matrix is estimated on the same 30 days whose outcomes it is compared with. Here the matrix comes from the previous 30 days, so the comparison is out of sample in time for the matrix. The stretch $(t-30, t]$ is still the production calibration window, and it is the window used to choose $W = 30$ and $k = 3{,}000$, so this comparison is not independent evidence for those choices. It evaluates the method at an earlier date, not the production matrix at $t$. A homogeneous chain is an approximation. The interval assumes independent wallets and is indicative: the wallets of a scenario share the market shocks, so the interval is narrower than the uncertainty of the count. Nothing here selects an estimator. The table and the figure use the pre-registered cohort; `first_arrival_only` is checked as a value of the file and is not displayed. The cell reads no `oot_*` column, no snapshot after $t$ and no event dated $t$ or later: $\tau$ runs from 1 to 30 after $s = t-30$, and the cell stops if a row goes past day 30.

# %%
CALIBRATION_30D_COLUMNS = [
    "scenario", "profile", "estimator", "event", "outcome", "cohort_rule", "tau", "expected", "observed", "n_cohort",
    "interval_low", "interval_high", "interval_status",
]  # fmt: skip
CALIBRATION_30D_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
CALIBRATION_30D_EVENTS = ("S7", "S1")
CALIBRATION_30D_OUTCOMES = ("chain", "followed")
CALIBRATION_30D_COHORT_RULES = ("pre_registered", "first_arrival_only")
CALIBRATION_HORIZON = 30
CALIBRATION_30D_KEY = ["scenario", "profile", "estimator", "event", "outcome", "cohort_rule", "tau"]


def validate_calibration_30d(table: pd.DataFrame) -> None:
    """Columns, value sets and horizon of the 30-day calibration export (notebook 02, Section 17.7).

    ``tau`` is a day 1..30 after the origin. The Poisson-binomial interval is present only at day 30, and
    ``interval_status`` is ``inside`` exactly when the observed count lies between the two ends. The expected
    count and the observed count do not depend on, respectively, the outcome definition and the estimator.
    """
    assert list(table.columns) == CALIBRATION_30D_COLUMNS, "Calibration export: unexpected columns."
    assert table[CALIBRATION_30D_KEY].notna().all().all() and not table.duplicated(CALIBRATION_30D_KEY).any(), "Calibration export: missing or duplicated key."
    assert set(table["estimator"]) == set(CALIBRATION_30D_ESTIMATORS), "Calibration export: unexpected estimator."
    assert set(table["event"]) == set(CALIBRATION_30D_EVENTS), "Calibration export: unexpected event."
    assert set(table["outcome"]) == set(CALIBRATION_30D_OUTCOMES), "Calibration export: unexpected outcome."
    assert set(table["cohort_rule"]) == set(CALIBRATION_30D_COHORT_RULES), "Calibration export: unexpected cohort rule."
    assert table["tau"].between(1, CALIBRATION_HORIZON).all() and int(table["tau"].max()) <= CALIBRATION_HORIZON, "Calibration export: tau outside 1..30."
    days = table.groupby(["scenario", "profile", "estimator", "event", "outcome", "cohort_rule"], sort=False)["tau"].nunique()
    assert (days == CALIBRATION_HORIZON).all(), "A series does not have one row per day 1..30."
    outcomes = table.groupby(["scenario", "profile", "estimator", "event", "cohort_rule", "tau"], sort=False)["outcome"].nunique()
    assert (outcomes == len(CALIBRATION_30D_OUTCOMES)).all(), "An outcome is missing for a key."
    assert np.isfinite(table["expected"]).all() and (table["observed"] >= 0).all() and (table["n_cohort"] > 0).all(), "Invalid expected count, observed count or cohort size."
    assert (table["observed"] == table["observed"].round()).all() and (table["n_cohort"] == table["n_cohort"].round()).all(), "Counts must be whole numbers."
    same_expected = table.groupby(["scenario", "profile", "estimator", "event", "cohort_rule", "tau"], sort=False)["expected"].nunique()
    assert (same_expected == 1).all(), "The expected count depends on the outcome definition."
    same_observed = table.groupby(["scenario", "profile", "event", "outcome", "cohort_rule", "tau"], sort=False)["observed"].nunique()
    assert (same_observed == 1).all(), "The observed count depends on the estimator."
    same_size = table.groupby(["scenario", "profile", "cohort_rule", "event", "tau"], sort=False)["n_cohort"].nunique()
    assert (same_size == 1).all(), "The cohort size depends on the estimator."
    early = table["tau"] < CALIBRATION_HORIZON
    assert table.loc[early, ["interval_low", "interval_high", "interval_status"]].isna().all().all(), "The interval must be empty before tau = 30."
    last = table.loc[~early]
    assert last[["interval_low", "interval_high", "interval_status"]].notna().all().all(), "The interval must be filled at tau = 30."
    assert last["interval_status"].isin(["inside", "outside"]).all() and (last["interval_low"] <= last["interval_high"]).all(), "Invalid interval."
    inside = (last["observed"] >= last["interval_low"]) & (last["observed"] <= last["interval_high"])
    assert (last["interval_status"].eq("inside") == inside).all(), "interval_status disagrees with the interval."


def calibration_horizon_table(table: pd.DataFrame, cohort_rule: str = "pre_registered", tau: int = CALIBRATION_HORIZON) -> pd.DataFrame:
    """One row per event, scenario, profile and estimator at day ``tau``, with the chain and the followed counts side by side.

    The expected count and the interval are read from the chain rows and asserted equal to the followed rows.
    ``chain`` and ``followed`` are the interval status of each outcome (``inside`` or ``outside``).
    """
    assert cohort_rule in CALIBRATION_30D_COHORT_RULES, "Unknown cohort rule."
    assert 1 <= int(tau) <= CALIBRATION_HORIZON, "tau outside 1..30."
    block = table.loc[(table["cohort_rule"] == cohort_rule) & (table["tau"] == tau)]
    keys = ["event", "scenario", "profile", "estimator"]
    chain = block.loc[block["outcome"] == "chain"].set_index(keys).sort_index()
    followed = block.loc[block["outcome"] == "followed"].set_index(keys).sort_index()
    assert len(chain) > 0 and chain.index.equals(followed.index), "Chain and followed rows do not match."
    assert not chain.index.duplicated().any(), "Duplicated horizon key."
    assert np.allclose(chain["expected"].to_numpy(dtype=float), followed["expected"].to_numpy(dtype=float), rtol=0.0, atol=0.0, equal_nan=True), "Expected counts differ by outcome."
    assert np.array_equal(chain["n_cohort"].to_numpy(), followed["n_cohort"].to_numpy()), "Cohort size differs by outcome."
    if int(tau) == CALIBRATION_HORIZON:
        assert chain[["interval_low", "interval_high", "interval_status"]].notna().all().all(), "The horizon row has no interval."
        assert np.allclose(chain["interval_low"].to_numpy(dtype=float), followed["interval_low"].to_numpy(dtype=float), rtol=0.0, atol=0.0)
        assert np.allclose(chain["interval_high"].to_numpy(dtype=float), followed["interval_high"].to_numpy(dtype=float), rtol=0.0, atol=0.0)
    out = pd.DataFrame(
        {
            "n_cohort": chain["n_cohort"].astype(int),
            "expected": chain["expected"].to_numpy(dtype=float),
            "interval_low": chain["interval_low"].to_numpy(dtype=float),
            "interval_high": chain["interval_high"].to_numpy(dtype=float),
            "observed_chain": chain["observed"].astype(int),
            "observed_followed": followed["observed"].astype(int),
            "chain": chain["interval_status"].astype(str),
            "followed": followed["interval_status"].astype(str),
        },
        index=chain.index,
    )
    scenarios = list(dict.fromkeys(table.loc[table["cohort_rule"] == cohort_rule, "scenario"]))
    profiles = list(dict.fromkeys(table.loc[table["cohort_rule"] == cohort_rule, "profile"]))
    order = pd.MultiIndex.from_product([CALIBRATION_30D_EVENTS, scenarios, profiles, CALIBRATION_30D_ESTIMATORS], names=keys)
    missing, extra = order.difference(out.index), out.index.difference(order)
    assert len(missing) == 0 and len(extra) == 0, f"Horizon table keys differ from the file (missing {list(missing)[:3]}, extra {list(extra)[:3]})."
    return out.loc[order]


CAL30_PLOT_COLORS = {"empirical": "#7f8c8d", "k=3000": "#e8a838", "BS_wallets": "#1f77b4"}
CAL30_PLOT_LABELS = {"empirical": "expected, empirical", "k=3000": "expected, credibility k = 3,000", "BS_wallets": "expected, credibility, wallets as periods"}

calibration_30d = pd.read_csv(CALIBRATION_30D_PATH) if CALIBRATION_30D_PATH.exists() else None
if calibration_30d is None:
    print(f"The 30-day calibration is skipped: {CALIBRATION_30D_PATH.name} not found (notebook 02, Section 17.7, writes it).")
else:
    validate_calibration_30d(calibration_30d)
    assert set(calibration_30d["scenario"]) == set(SCENARIOS) and set(calibration_30d["profile"]) == set(PROFILES), "Calibration export: unexpected scenario or profile."
    print(
        f"Calibration file: {len(calibration_30d):,} rows, tau 1..{int(calibration_30d['tau'].max())}, "
        f"estimators {list(CALIBRATION_30D_ESTIMATORS)}, interval filled only at tau = 30. "
        "The table and the figure use the pre-registered cohort; first_arrival_only stays in the file as a sensitivity and is not displayed."
    )
    horizon = calibration_horizon_table(calibration_30d)
    print("Expected and observed arrivals at tau = 30, pre-registered cohort (interval: 5%-95% of the Poisson-binomial under independence, indicative only):")
    display(horizon.style.format({"expected": "{:.1f}", "interval_low": "{:.0f}", "interval_high": "{:.0f}"}))

    # The reading below quotes these counts. If the data change, the cell says so and keeps running: the reading is then out of date.
    baseline_rows = horizon.xs(SCENARIOS[0], level="scenario")
    outside_baseline = baseline_rows.index[(baseline_rows["chain"] == "outside") | (baseline_rows["followed"] == "outside")]
    stress_rows = horizon.xs(SCENARIOS[1], level="scenario")
    stress_a_s7 = horizon.xs(("S7", SCENARIOS[1], "A"), level=["event", "scenario", "profile"])
    at_25 = calibration_30d.loc[
        (calibration_30d["cohort_rule"] == "pre_registered") & (calibration_30d["scenario"] == SCENARIOS[1]) & (calibration_30d["profile"] == "A")
        & (calibration_30d["estimator"] == "empirical") & (calibration_30d["event"] == "S7") & (calibration_30d["outcome"] == "chain") & (calibration_30d["tau"] == 25),
        "observed",
    ]
    day1_stress_a = day1.loc[(day1["scenario"] == SCENARIOS[1]) & (day1["profile"] == "A") & (day1["state"] != "S7")]
    reading_checks = {
        "baseline: outside only for S1 of profile B with the two credibility estimators": list(outside_baseline) == [("S1", "B", "k=3000"), ("S1", "B", "BS_wallets")],
        "stress: every count below its interval": bool(
            (stress_rows["observed_chain"] < stress_rows["interval_low"]).all() and (stress_rows["observed_followed"] < stress_rows["interval_low"]).all()
        ),
        "stress A, S7: 94 observed in the chain": bool((stress_a_s7["observed_chain"] == 94).all()),
        "stress A, S7: 7 observed in the chain at tau = 25": int(at_25.iloc[0]) == 7,
        "stress A, day-1 chain of production: 132 S7 inside the filter": int((day1_stress_a["final_state"] == "S7").sum()) == 132,
    }
    stale = [name for name, holds in reading_checks.items() if not holds]
    if stale:
        print("WARNING: the reading below was written for another run and is out of date for: " + "; ".join(stale) + ".")
    else:
        print("The counts quoted in the reading below match this run.")

    pre_s7 = calibration_30d.loc[(calibration_30d["cohort_rule"] == "pre_registered") & (calibration_30d["event"] == "S7")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, segment in zip(axes.ravel(), SEGMENTS):
        block = pre_s7.loc[(pre_s7["scenario"] == segment[0]) & (pre_s7["profile"] == segment[1])]
        for estimator in CALIBRATION_30D_ESTIMATORS:
            curve = block.loc[(block["estimator"] == estimator) & (block["outcome"] == "chain")].sort_values("tau")
            ax.plot(curve["tau"], curve["expected"], color=CAL30_PLOT_COLORS[estimator], label=CAL30_PLOT_LABELS[estimator])
        for outcome, style in (("chain", "-"), ("followed", "--")):
            curve = block.loc[(block["estimator"] == "empirical") & (block["outcome"] == outcome)].sort_values("tau")
            ax.step(curve["tau"], curve["observed"], where="post", color="#c0392b", linestyle=style, label=f"observed, {outcome}")
        ax.set_title(f"{segment_name(segment)}  (n = {int(block['n_cohort'].iloc[0]):,})")
        ax.set_xlabel(r"day $\tau$ after $s = t-30$")
        ax.set_ylabel("cumulative arrivals at S7")
        ax.set_xlim(1, CALIBRATION_HORIZON)
        ax.set_xticks([1, 10, 20, 30])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Calibration at 30 days from s = t-30: cumulative arrivals at S7 (pre-registered cohort)", fontsize=12)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **Reading of the 30-day calibration (full run; pre-registered cohort).** Order of the estimators: empirical, $k = 3{,}000$, wallets as periods. "Outside" means outside the 5%-95% interval. The inside or outside call is the same for the chain count and the followed count in every row.
#
# - **Baseline: the counts fall inside, except `S1` of profile B with the two credibility estimators.** Profile A (2,521 wallets), `S7`: 14.4, 13.9 and 14.3 expected, intervals [9, 21], [8, 20] and [9, 21], 15 observed in the chain and 15 followed, all inside. Profile B (264), `S7`: 2.0, 1.6 and 1.9 expected, intervals [0, 5], [0, 4] and [0, 4], 1 and 1 observed, inside. Profile B, `S1`: 28.4, 30.9 and 31.5 expected, intervals [20, 37], [23, 40] and [23, 40]. The empirical count is inside (21 in the chain, 22 followed). The two credibility counts are outside and below the interval: 21 and 22 against a lower end of 23, short by 2 and by 1.
# - **Stress: the counts fall outside, below the expectation, for the three estimators.** Profile A (3,580), `S7`: 287.5, 290.8 and 291.5 expected (about 288 to 292), intervals [263, 312], [266, 316] and [267, 317], **94** observed in the chain and 97 followed. The chain count sits 169, 172 and 173 below the lower end. Profile B (320), `S7`: 42.4, 29.9 and 41.0 expected, intervals [33, 52], [22, 38] and [32, 50], 11 and 11 observed, 22, 11 and 21 below the lower end. `S1` falls outside in the same direction. Stress A: 281 in the chain and 287 followed against 339.8, 331.8 and 339.6 expected (lower ends 311, 304 and 311). Stress B: 13 and 13 against 30.3, 33.6 and 31.0 (lower ends 22, 25 and 23).
# - **Where the stress count sits.** On the curve in this file the chain count of stress A is 7 at $\tau = 25$ and 94 at $\tau = 30$ (empirical expected 238.9 and 287.5), so 87 of the 94 arrivals fall in the last five days. Notebook 02 (Section 17.7) reports that the stress calibration window $[t-60, t-30]$ has 64 of its 138 arrivals at `S7` on one day (2024-07-06) and that 70 of the cohort's arrivals land on the snapshot of $t$. A homogeneous chain turns the arrivals of that one day into a constant daily hazard, and the cohort then goes through a quiet stretch and the arrivals of the snapshot of $t$.
# - **Reconciliation with the in-sample table above.** The day-1 cohort of production counts 132 `S7` inside the filter in stress A (the "including censored" count of this section); this cohort counts 94. The 38 of difference are day-1 wallets that were already in `S7` on $t-30$ because of a liquidation dated $t-31$, which the production chain treats as transient on day 1 because it ignores events dated before its first day (notebook 02, Section 17.7, reconciliation).
# - **Scope of this reading.** The followed count adds 3 `S7` and 17 `S1` to the chain count and changes no inside or outside call. One origin, and the stretch that is scored is the production calibration window. Nothing here selects an estimator, and the matrix at $t$ is not the one being compared.

# %% [markdown]
# ---
# # Part 2: LGD and ECL for the three retained alternatives, LGD1, LGD2 and LGD3
#
# The main flow keeps three ways of measuring the severity at a liquidation event under a conservative tail assumption: **LGD1** (internal code `V1`, the reference), **LGD2** (`V1t`, the unconditional comparison) and **LGD3** (`V7t`, the **main specification**). They share the exposure and differ only in how the 1-day price shock enters the LGD formula: LGD1 and LGD2 use the unconditional (static) loss distribution of notebook 03, LGD3 its GARCH-EVT conditional version for the day after $t$. A fourth column, **LGD1-cond** (`V1c`), is not a candidate: it is the LGD1 formula evaluated at the conditional ES price shock and exists only to split the step from LGD1 to LGD3 into its two effects (Section 8.3). The other variants that were studied (V0, V1nb, V2, V3, V3b, V4, their tail-averaged twins and the de-peg sensitivities) are collected in the **Appendix**. Section 10.1 exports the **19 variants** of the previous flow under their internal codes (`ecl_variants_not_for_prod.csv`, unchanged) and, in a second file, the main results (`ecl_main_not_for_prod.csv`). The tables and plots of the main flow use the display names of `VARIANT_LABELS`.
#
# Every number below still depends on choices that are open (the ES level, the comonotonic aggregation, the LT and LB weighting). The alternatives share:
#
# - $\mathrm{EAD}_w$ = `total_debt_usd` at $t$; $\mathrm{PD}_w$ = the 30-day PD of the state of wallet $w$ at $t$, for the wallets in `S2`-`S6`, under **three estimators**: the empirical one (Section 4.1) and the two credibility ones (Section 4.2: common $k$; Section 4.2.1: wallets as periods), which are both main estimators. Wallets already in `S7` at $t$ have $\mathrm{PD}_w = 1$ and are reported apart from the prospective totals (Section 7.2).
# - $\mathrm{ECL}_w = \mathrm{EAD}_w \cdot \mathrm{PD}_w \cdot \mathrm{LGD}_w$.
# - Collateral shares $s_k$ (value of collateral group $k$ over total collateral): `eth_core_usd` (ETH and ETH LSTs) $\to$ ETH shock; `wbtc_usd` $\to$ BTC shock; `uni_usd` $\to$ UNI shock; `link_usd` $\to$ LINK shock; `stable_usd` $\to$ 0 (parity). **LST shock = ETH shock** (decision). **Comonotonic shocks**: all assets fall simultaneously, each by its own expected shortfall (a conservative, explicit assumption that replaces copulas).
# - The LT and LB of each wallet are the collateral-weighted `lt_w` and `lb_w` exported by notebook 02 (from `src.utils.protocol_params`, day by day); this weighting is an assumption still to be confirmed.
#
# | Alternative | Definition |
# |---|---|
# | **LGD1** (`V1`) | $\mathrm{LGD} = \max\!\big(0,\, 1 - \tfrac{HF_{entry}}{LT_w}\, \tfrac{\sum_k s_k (1-\text{shock}_k)}{1+LB_w}\big)$ with $HF_{entry} = 1$ and the **ES 99% price shock** $\mathbb{E}[1-e^{-X}\mid X>\mathrm{VaR}_{99\%}]$ of a 1-day loss $X$, evaluated in the LGD formula (plug-in) |
# | **LGD2** (`V1t`) | The same shock, $HF_{entry}$ and parameters as LGD1, but the LGD is **averaged over the comonotonic tail** $u \in (0.99, 1)$ instead of evaluated at the mean tail shock: $\frac{1}{1-p}\int_p^1 \mathrm{LGD}_w\big(s_1(u), \dots, s_K(u)\big)\,du = ES_p(\mathrm{LGD}_w)$, the **ES of the loss** |
# | **LGD3** (`V7t`) | LGD2 on the **conditional** quantiles of the one-day loss of the day after $t$ (GARCH(1,1) with the tail of the standardised residuals fitted by POT/GPD, McNeil and Frey 2000; notebook 03, Section 19): the price shock at node $u$ is $\tilde s_k(u) = 1 - \exp\{-[\mu_{t+1,k} + \sigma_{t+1,k}\, z_k(u)]\}$, with $z_k(u)$ the residual quantile and $(\mu_{t+1,k}, \sigma_{t+1,k})$ the one-step forecast made with the information at 00:00 UTC of $t$; then $\mathrm{LGD}^{(3)}_w = \frac{1}{1-p}\int_p^1 \mathrm{LGD}_w\big(\tilde s_1(u), \dots, \tilde s_K(u)\big)\,du$. Same $HF_{entry}$, $LT_w$, $LB_w$, comonotonic coupling and LST rule as LGD2 |
# | *LGD1-cond* (`V1c`, decomposition only) | LGD1 formula at the **conditional ES price shock** $\bar s_k = \frac{1}{1-p}\int_p^1 \tilde s_k(u)\,du$ (the mean of the nodes of LGD3) |
#
# **Whose loss the LGD measures, and which liquidation it assumes.** In this order:
#
# - **(a) Whose loss.** The loss is that of the **liquidity providers of the debt reserve**: debt that is left without collateral behind it. It is not the borrower's loss (the borrower gives up the collateral seized, bonus included) and it is not the liquidator's bonus.
# - **(b) Name.** The formula is a **recovery shortfall under a stylised liquidation**: one liquidation of the whole position, at the prices of the shock, starting from $HF = 1$. Reading it as a loss of the liquidity providers needs the mechanism that turns that shortfall into residual debt, which is the next point.
# - **(c) Mechanism, with the protocol rules in force on the two valuation dates.** On 2024-03-15 the instances of Aave v3 run version 3.0.2 (BGD, 15 May 2023: <https://governance.aave.com/t/bgd-upgrade-of-aave-v3-periphery-to-3-0-1-across-networks/10744/14>) and on 2024-08-05 version 3.1, activated on 27 July 2024 by proposal 132 (<https://vote.onaave.com/proposal/?proposalId=132>; date in the v3.2 thread, <https://governance.aave.com/t/bgd-aave-v3-2-liquid-emodes/19037>). In both, a liquidation call covers at most 50% of the debt (close factor), and 100% when $HF \le 0.95$; the constants and their use are in `LiquidationLogic.sol` of `aave-v3-core` (<https://github.com/aave/aave-v3-core/blob/master/contracts/protocol/libraries/logic/LiquidationLogic.sol>, branch `master`, which corresponds to v3.0.x; for v3.1 the code is in `aave-v3-origin`, tag `v3.1.0`, with the same constants and the same logic: <https://github.com/aave-dao/aave-v3-origin/blob/v3.1.0/src/core/contracts/protocol/libraries/logic/LiquidationLogic.sol>). The 50% was applied **per debt reserve**, not to the whole position (the v3.3 thread: "The 50% close factor has always been applied on a per reserve basis", <https://governance.aave.com/t/bgd-aave-v3-3-feat-umbrella/20129>). A call takes **one collateral asset and one debt asset**. **When the collateral does not reach**, the debt covered is cut to what the collateral pays with the bonus (`debtAmountNeeded` is the collateral value divided by the bonus). **The protocol fee is taken from the bonus** (same file, in both versions). What is left is debt without collateral: before v3.3 it **stayed in the account and kept accruing interest, with no automatic write-off**: "certain liquidation scenarios can leave accounts with residual bad debt (outstanding debt without collateral), which continues to accrue interest" (v3.3 thread), and its cover depended on governance ("the system depends on subjective governance for slashing", same thread, about the Safety Module). **So "loss of the liquidity providers" is an economic reading (debt of the reserve without collateral behind it), not an accounting entry of 2024.** As context for the v4 analogy: v3.3, executed on 24 February 2025 (proposal 252, <https://vote.onaave.com/proposal/?proposalId=252>), burns that debt and records it as a **deficit** ("the bad debt created, called deficit, is accounted", v3.3 thread); in v4 the Spoke reports the deficit to the Hub, and the loss is "borne by its suppliers" (ARFC "Umbrella on Aave v4", <https://governance.aave.com/t/arfc-umbrella-on-aave-v4-coverage-framework-and-initial-market-parametrization/25623>), unless the deficit is eliminated with Umbrella capital (`eliminateDeficit`, same ARFC). And, without comment: at the v4 launch, Chaos Labs reported that it evaluated a Risk Premium in two Hubs and decided against introducing it at launch (<https://governance.aave.com/t/arfc-aave-v4-activation-on-ethereum-mainnet/24293>).
# - **(d) Scope of the simplification.** The sequence of liquidations does not change the loss if all the calls happen at the same prices and exhaust the position. It can change it if the prices move between calls, if the liquidator chooses which collateral to take, or if the position stays open. That the break-even does not depend on the amount liquidated does **not** show that the final loss is independent of the sequence, and it is not used as a justification: the single full liquidation is an assumption, delimited by what follows.
# - **(e) What the data before $t$ show.** The next cell loads the partial liquidations observed before $t$ (notebook 02, Section 9.5; optional file) and summarises them; the reading is below it. It bounds the scope of the simplification with events before $t$ at daily resolution; it is not a validation of the LGD.
# - **(f) Daily shock from $HF = 1$.** The 1-day ES shock is applied from $HF = 1$, which is a **conservative convention**: the interval between the trigger and the execution is usually far shorter than a day, and part of the day's fall may have caused the crossing of $HF = 1$, so applying the whole shock again from $HF = 1$ may count part of the deterioration twice. With the 30-day PD this is coherent in one respect: the PD already contains the price path up to the trigger, and a 30-day shock in the LGD would count it twice. No variant is added for this.
#
# **Plug-in (LGD1) versus tail-averaged (LGD2) LGD.** With $c_w = HF_{entry}/(LT_w(1+LB_w))$ and the portfolio shock $S_w = \sum_k s_k\,\text{shock}_k$, the LGD1 formula is a stop-loss on the shock: $\mathrm{LGD}_w = c_w\,(S_w - s^*_w)^+$ with priority $s^*_w = 1 - 1/c_w$. LGD1 plugs the **mean** tail shock into that convex payoff; by Jensen's inequality $\mathbb{E}[(S_w - s^*_w)^+ \mid \text{tail}] \ge (\mathbb{E}[S_w \mid \text{tail}] - s^*_w)^+$, and the gap is largest exactly where LGD1 is zero: a mean shock just below the break-even although part of the tail lies beyond it. LGD2 averages the LGD over the tail nodes $u_j$ of notebook 03 (Section 24.3), with every asset at the same quantile $u$ (comonotonic). Because the LGD is non-decreasing in $u$, the result is the ES of the loss, $ES_p(\mathrm{LGD}_w)$, and the comonotonic coupling remains the conservative bound. Two caveats: most of the tail-averaged LGD comes from quantiles beyond $u = 0.999$, an extrapolation of the GPD beyond the 730 observations (notebook 03 reports the share), and every wallet gets a positive LGD, because a GPD with $\xi > 0$ has no upper bound.
#
# **From LGD1 to LGD3: two effects and two paths.** (a) The *second Jensen* effect: plugging the mean tail shock into a convex payoff understates the average payoff (LGD1 $\to$ LGD2 under the unconditional law, LGD1-cond $\to$ LGD3 under the conditional one). (b) The *point-in-time* effect: the conditional law is scaled by the volatility forecast of the valuation date, $\sigma_{t+1}$, instead of the volatility averaged over the 730-day window (LGD1 $\to$ LGD1-cond at the plug-in level, LGD2 $\to$ LGD3 at the tail-average level, where the step also contains the Jensen effect under the conditional law). Both paths add up to the same total, $\mathrm{LGD3} - \mathrm{LGD1}$; Section 8.3 reports them side by side. **Caveat of LGD3:** $\sigma_{t+1}$ is the volatility of the day after $t$, whereas the PD covers 30 days; Section 8.4 (LGD3-$\tau$) prices the loss at the volatility of each day $\tau$ of the horizon and weights the days by the first-passage distribution of the chain.

# %%
POSITION_AFTER_LABELS = {
    "closed": "closed", "open_cd_ge_1_plus_lb": "open, C/D >= 1 + LB", "open_cd_between_1_and_1_plus_lb": "open, 1 <= C/D < 1 + LB", "open_cd_lt_1": "open, C/D < 1",
}  # position of the wallet on d+1 (notebook 02, Section 9.5); the export also has "no_snapshot_before", outside the population of the measures
PARTIAL_LIQ_REQUIRED_COLUMNS = ["scenario", "date", "user_id", "n_calls", "has_before", "covered_usd", "covered_share", "position_after", "uncovered_flag", "uncovered_before", "uncovered_usd", "profile_ab_before"]


def summarise_partial_liquidations(table: pd.DataFrame) -> pd.DataFrame:
    """Per scenario and population (all wallets, profiles A-B on d): wallet-days, covered share, calls, position on d+1 and uncovered debt on d+1.

    The share of the position categories is over the wallet-days with the snapshot of d (``has_before``); ``uncovered_usd = debt_after - collateral_after`` of the export.
    """
    assert set(PARTIAL_LIQ_REQUIRED_COLUMNS) <= set(table.columns), "Partial liquidation export lacks required columns."
    rows = []
    for scenario, block in table.groupby("scenario", sort=False):
        for population, part in (("all wallets", block), ("profiles A-B", block.loc[block["profile_ab_before"].astype(bool)])):
            with_before = part.loc[part["has_before"].astype(bool)]
            share = with_before["covered_share"].dropna()
            uncovered = with_before.loc[with_before["uncovered_flag"].astype(bool)]
            record = {
                "scenario": scenario, "population": population, "wallet-days": len(part), "with the snapshot of d": len(with_before),
                "median covered share (%)": 100 * float(share.median()) if len(share) else np.nan,
                "covered share p25 / p75 (%)": f"{100 * share.quantile(0.25):.1f} / {100 * share.quantile(0.75):.1f}" if len(share) else "-",
                "single call (%)": 100 * float((part["n_calls"] == 1).mean()) if len(part) else np.nan,
            }
            for position, label in POSITION_AFTER_LABELS.items():
                record[f"d+1: {label} (%)"] = 100 * float((with_before["position_after"] == position).mean()) if len(with_before) else np.nan
            record["uncovered on d+1 (wallet-days)"] = len(uncovered)
            record["of them already uncovered on d (wallet-days)"] = int(uncovered["uncovered_before"].astype(bool).sum())
            record["uncovered on d+1 (USD)"] = float(uncovered["uncovered_usd"].sum())
            record["share of it in the 3 largest wallet-days (%)"] = 100 * float(uncovered["uncovered_usd"].nlargest(3).sum() / uncovered["uncovered_usd"].sum()) if len(uncovered) else np.nan
            record["uncovered / debt covered by the calls (%)"] = 100 * float(uncovered["uncovered_usd"].sum() / with_before["covered_usd"].sum()) if len(with_before) else np.nan
            rows.append(record)
    return pd.DataFrame(rows).set_index(["scenario", "population"])


partial_liquidations = pd.read_csv(PARTIAL_LIQ_PATH) if PARTIAL_LIQ_PATH.exists() else None
if partial_liquidations is None:
    print(f"{PARTIAL_LIQ_PATH.name} not found: the summary of the partial liquidations before t is skipped (notebook 02, Section 9.5 exports it).")
else:
    assert set(PARTIAL_LIQ_REQUIRED_COLUMNS) <= set(partial_liquidations.columns), "Partial liquidation export lacks required columns."
    assert set(partial_liquidations["scenario"]) <= set(SCENARIOS) and not partial_liquidations.duplicated(["scenario", "date", "user_id"]).any()
    liquidation_dates = pd.to_datetime(partial_liquidations["date"])
    valuation_timestamp = partial_liquidations["scenario"].map(lambda s: pd.Timestamp(VALUATION_DATE[s]))
    assert (liquidation_dates < valuation_timestamp).all(), "A liquidation event of the partial liquidation table is dated t or later."  # events dated at most t - 1: the snapshot of d + 1 is at most t
    assert (liquidation_dates >= valuation_timestamp - pd.Timedelta(60, unit="D")).all(), "A liquidation event is dated before t - 60."
    partial_summary = summarise_partial_liquidations(partial_liquidations)
    print("Liquidation calls dated before t (at most t - 1), by scenario: covered share, calls and position on d+1, from the snapshots of d and d+1 (daily resolution)")
    display(
        partial_summary.T.style.format(
            {**{c: "{:.1f}" for c in partial_summary.columns if c.endswith("(%)")}, "uncovered on d+1 (USD)": "{:,.0f}", "wallet-days": "{:,.0f}", "with the snapshot of d": "{:,.0f}", "uncovered on d+1 (wallet-days)": "{:,.0f}"},
            na_rep="-",
        )
    )

# %% [markdown]
# **Reading of (e) (full-data run; wallet-days with a `liquidationCall` dated in $[t-60, t-1]$, all wallets).** The observed liquidations are **mostly partial and leave the position open and covered**: the median covered share is 50.0% (baseline) and 49.9% (stress) of the debt (the close factor), 92% of the wallet-days have a single call, and on $d+1$ the position is closed in 5.4% of the wallet-days of the baseline (10 of 184) and 6.2% of those of stress (55 of 891), open with $C/D \ge 1 + LB$ in 92.4% (170) and 92.6% (825), and open with $1 \le C/D < 1 + LB$ in none; only 2.2% (4) and 1.2% (11) are open with $C/D < 1$. The stylised single full liquidation of the LGD is therefore **not** what is observed. **Uncovered debt on the next daily snapshot is rare and concentrated**: 4 wallet-days and USD 217 in the baseline, 11 wallet-days and USD 104,501 in stress, of which the 3 largest wallet-days hold 99.4% (8 of those 11 wallet-days were already below $C/D = 1$ on $d$); that is 0.17% of the debt covered by the calls in stress and 0.002% in the baseline. Restricted to profiles A and B on $d$ the picture is the same (stress: 508 wallet-days, 2 uncovered, USD 55). **What this supports and what it does not.** It bounds the scope of the simplification with events before $t$ at daily resolution: when a call happens, most of the time it leaves a covered position and the loss on the next snapshot is small. It is **not a validation of the LGD**, which is a tail severity and not a rate of observed shortfall; the residual debt beyond the next snapshot is **not measured** (a position left open can deteriorate later, or be liquidated again); and the two snapshots, a day apart, cannot separate the liquidation from repayments, new borrowing or price moves in between.

# %%
# display names of the retained alternatives (V1c is the decomposition column); the exports keep the internal codes
VARIANT_LABELS = {"V1": "LGD1", "V1t": "LGD2", "V7t": "LGD3", "V1c": "LGD1-cond"}
MAIN_VARIANTS = ["V1", "V1t", "V7t"]  # internal codes of the three candidates, in display order
DECOMPOSITION_VARIANT = "V1c"
NEW_VARIANTS = ["V7t", "V1c"]  # not part of VARIANT_ORDER: they never enter the 19-variant export of Section 10
UNCONDITIONAL_VARIANTS = ["V1", "V1t"]  # computed in Section 6.3 from the unconditional nodes of notebook 03
PD_ESTIMATORS = {"empirical": "pd_point", "credibility": "pd_cred", "credibility_wallets": "pd_cred_wallets"}  # estimator -> column of the valuation frame; credibility = common k, credibility_wallets = wallets as periods
PD_BOUND_COLUMNS = {
    "empirical": ("pd_low", "pd_point", "pd_high"),
    "credibility": ("pd_cred_low", "pd_cred", "pd_cred_high"),
    "credibility_wallets": ("pd_cred_wallets_low", "pd_cred_wallets", "pd_cred_wallets_high"),
}
CREDIBILITY_ESTIMATORS = ["credibility", "credibility_wallets"]  # the two main credibility estimators, shown side by side everywhere
CREDIBILITY_SEGMENTS = {"credibility": credibility, "credibility_wallets": credibility_wallets}  # estimator -> validated segments of Sections 4.2 and 4.2.1
ESTIMATOR_LABELS = {"empirical": "empirical", "credibility": "credibility, common k", "credibility_wallets": "credibility, wallets as periods"}  # display names

# %% [markdown]
# ## 6. LGD1, LGD2 and LGD3 by wallet
#
# ### 6.1 Shocks and break-even table
#
# The shocks are the ES **price** shocks ($1 - e^{-L}$ conditioned on the tail, `es_price_shock`) of notebook 03, at ES 99% and one day (closed form, checked against the notebook-03 base export). The break-even table gives, for a wallet entirely in one asset, the shock at which a liquidation at $HF_{entry}=1$ starts to lose money: $1 - LT$ without bonus and $1 - LT(1+LB)$ with bonus. If the ES is below the break-even shock with bonus, the LGD1 of that asset is exactly 0.
#
# LGD2 uses, for the same specification, the price shock of every asset at the tail nodes $u_j$ of notebook 03 (`tail_node_matrix`, one column per node, with the stablecoins at 0 and the LSTs at the ETH shock). The mean over the nodes must reproduce the ES price shock within `TAIL_NODE_TOLERANCE`, and the shocks must not decrease along the tail. LGD3 uses the `garch_evt` nodes of the same file (selected with the `method` argument of `tail_node_matrix`; Section 6.4). The other shock specifications, used only by the discarded variants (ES 99.5%, ES 99.9%, horizons of 3 and 5 days), are validated and tabulated in Appendix A.1.

# %%
GROUP_ASSET = {"eth_core_usd": "ETH", "wbtc_usd": "BTC", "uni_usd": "UNI", "link_usd": "LINK", "stable_usd": None}
# eth_core_usd contains WETH and the ETH liquid staking tokens: LST shock = ETH shock (decision).
assert GROUP_ASSET["eth_core_usd"] == "ETH" and GROUP_ASSET["stable_usd"] is None
assert list(GROUP_ASSET) == COLLATERAL_GROUPS

SHOCK_SPECS = {
    "ES99_h1": (0.99, 1, "closed_form"),
    "ES995_h1": (0.995, 1, "closed_form"),
    "ES999_h1": (0.999, 1, "closed_form"),
    "ES99_h3": (0.99, 3, "monte_carlo"),
    "ES99_h5": (0.99, 5, "monte_carlo"),
}

MAIN_SHOCK_SPECS = ["ES99_h1"]  # LGD1 and LGD2; the other specifications only feed the discarded variants of the Appendix


def asset_shocks(scenario: str, spec: str) -> pd.Series:
    """ES price shock of every asset (ETH, BTC, UNI, LINK) for a scenario and a shock specification."""
    confidence, horizon, method = SHOCK_SPECS[spec]
    rows = shock_grid.loc[
        (shock_grid["scenario"] == scenario)
        & np.isclose(shock_grid["confidence_level"], confidence)
        & (shock_grid["horizon_days"] == horizon)
        & (shock_grid["method"] == method)
    ]
    assert len(rows) == 4 and rows["asset"].is_unique, f"{scenario}/{spec}: expected one row per asset, got {len(rows)}."
    shocks = rows.set_index("asset")["es_price_shock"].astype(float)
    assert shocks.between(0, 1).all() and set(shocks.index) == {"ETH", "BTC", "UNI", "LINK"}
    return shocks


def group_shock_vector(scenario: str, spec: str, stable_shock: float = 0.0) -> np.ndarray:
    """Shock of the five collateral groups (ETH core/LST, WBTC, UNI, LINK, stable) in COLLATERAL_GROUPS order."""
    shocks = asset_shocks(scenario, spec)
    vector = np.array([shocks[GROUP_ASSET[group]] if GROUP_ASSET[group] else stable_shock for group in COLLATERAL_GROUPS])
    return vector


# consistency: the ES 99% closed-form one-day shocks equal the base export of notebook 03
for scenario in SCENARIOS:
    exported = base_shocks.loc[(base_shocks["scenario"] == scenario) & np.isclose(base_shocks["confidence_level"], 0.99)].set_index("asset")["es_price_shock"]
    gap = float((exported - asset_shocks(scenario, "ES99_h1")).abs().max())
    assert gap < 1e-12, f"{scenario}: ES99 h=1 shocks differ from the notebook-03 base export ({gap:.2e})."
    # the Monte Carlo ES at h=1 should agree with the closed form (sampling error only)
    mc_h1 = shock_grid.loc[(shock_grid["scenario"] == scenario) & (shock_grid["method"] == "monte_carlo") & np.isclose(shock_grid["confidence_level"], 0.99) & (shock_grid["horizon_days"] == 1)].set_index("asset")["es_price_shock"]
    assert (mc_h1 / asset_shocks(scenario, "ES99_h1") - 1).abs().max() < 0.01, "MC h=1 differs from the closed form by more than 1%."
    # stable shock is zero and the LST uses the ETH shock in every base vector
    vector = group_shock_vector(scenario, "ES99_h1")
    assert vector[COLLATERAL_GROUPS.index("stable_usd")] == 0.0
    assert vector[COLLATERAL_GROUPS.index("eth_core_usd")] == asset_shocks(scenario, "ES99_h1")["ETH"]
print("ES99 h=1 closed-form shocks equal the notebook-03 base export; stable shock = 0; LST (eth_core) shock = ETH shock.")

TAIL_NODE_TOLERANCE = 1e-4  # same tolerance as notebook 03 (node mean versus ES price shock)


def tail_node_matrix(scenario: str, spec: str, method: str | None = None) -> np.ndarray:
    """Price shock of the five collateral groups at the tail nodes of a specification, shape (5, n_nodes); stablecoins at 0.

    The file mixes the unconditional nodes (``closed_form``, ``monte_carlo``) and the GARCH-EVT conditional nodes (``garch_evt``): the rows are always
    filtered by ``method``, that of the specification unless ``method`` overrides it (LGD3 uses ``method="garch_evt"`` with the confidence level and horizon of ES99_h1).
    """
    confidence, horizon, spec_method = SHOCK_SPECS[spec]
    method = spec_method if method is None else method
    rows = tail_shock_nodes.loc[
        (tail_shock_nodes["scenario"] == scenario)
        & np.isclose(tail_shock_nodes["confidence_level"], confidence)
        & (tail_shock_nodes["horizon_days"] == horizon)
        & (tail_shock_nodes["method"] == method)
    ]
    by_asset = rows.pivot(index="node", columns="asset", values="price_shock").sort_index()
    assert set(by_asset.columns) == {"ETH", "BTC", "UNI", "LINK"} and by_asset.notna().all().all(), f"{scenario}/{spec}: incomplete tail nodes."
    n_nodes = len(by_asset)
    return np.vstack([by_asset[GROUP_ASSET[group]].to_numpy() if GROUP_ASSET[group] else np.zeros(n_nodes) for group in COLLATERAL_GROUPS])


def build_tail_nodes(specs: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Tail-node shocks of the given specifications per scenario (shape (5, n_nodes)), checked against the ES price shocks."""
    nodes = {spec: {scenario: tail_node_matrix(scenario, spec) for scenario in SCENARIOS} for spec in specs}
    for spec, by_scenario in nodes.items():
        for scenario, matrix in by_scenario.items():
            gap = float(np.abs(matrix.mean(axis=1) - group_shock_vector(scenario, spec)).max())
            assert gap <= TAIL_NODE_TOLERANCE, f"{scenario}/{spec}: node mean differs from the ES price shock by {gap:.2e}."
            assert (np.diff(matrix, axis=1) >= -1e-12).all(), f"{scenario}/{spec}: tail shocks decrease along the nodes."
            assert (matrix[COLLATERAL_GROUPS.index("stable_usd")] == 0.0).all()
    n_nodes = {matrix.shape[1] for by_scenario in nodes.values() for matrix in by_scenario.values()}
    assert len(n_nodes) == 1, "All specifications and scenarios must share the same number of tail nodes."
    print(
        f"Tail nodes ({', '.join(specs)}): {n_nodes.pop()} per specification; node means equal the ES price shocks within {TAIL_NODE_TOLERANCE:g} "
        "and the shocks are non-decreasing along the tail."
    )
    return nodes


tail_nodes_by_spec = build_tail_nodes(MAIN_SHOCK_SPECS)


def shock_summary(specs: list[str]) -> pd.DataFrame:
    """ES price shock of every asset for the given specifications and both scenarios (fraction of the price lost)."""
    rows = []
    for scenario in SCENARIOS:
        for spec in specs:
            confidence, horizon, method = SHOCK_SPECS[spec]
            shocks = asset_shocks(scenario, spec)
            flag = shock_grid.loc[
                (shock_grid["scenario"] == scenario) & np.isclose(shock_grid["confidence_level"], confidence)
                & (shock_grid["horizon_days"] == horizon) & (shock_grid["method"] == method), "out_of_sample_flag"
            ].any()  # fmt: skip
            rows.append({"scenario": scenario, "spec": spec, "method": method, **shocks.to_dict(), "out-of-sample": bool(flag)})
    return pd.DataFrame(rows).set_index(["scenario", "spec"])[["method", "ETH", "BTC", "UNI", "LINK", "out-of-sample"]]


print("\nES price shocks used by LGD1 and LGD2 (fraction of the price lost):")
display(shock_summary(MAIN_SHOCK_SPECS).style.format({a: "{:.4f}" for a in ["ETH", "BTC", "UNI", "LINK"]}))

breakeven_check = breakeven.copy()
assert np.allclose(breakeven_check["breakeven_no_bonus"], 1 - breakeven_check["lt"], atol=1e-12)
assert np.allclose(breakeven_check["breakeven_with_bonus"], 1 - breakeven_check["lt"] * (1 + breakeven_check["lb"]), atol=1e-12)
breakeven_check["ES99 h=1 shock"] = [asset_shocks(s, "ES99_h1")[a] for s, a in zip(breakeven_check["scenario"], breakeven_check["asset"])]
breakeven_check["ES99 > break-even (no bonus)?"] = breakeven_check["ES99 h=1 shock"] > breakeven_check["breakeven_no_bonus"]
breakeven_check["ES99 > break-even (bonus)?"] = breakeven_check["ES99 h=1 shock"] > breakeven_check["breakeven_with_bonus"]
print("\nBreak-even shocks (Aave LT/LB) versus the ES99 shock: LGD1 > 0 at HF_entry = 1 only where ES99 > break-even with bonus")
display(breakeven_check.set_index(["scenario", "aave_symbol"]).drop(columns=["asset"]).round(4))

# %% [markdown]
# ### 6.2 LGD functions, with unit checks
#
# The functions below compute the **recovery shortfall under a stylised liquidation**: one liquidation of the whole position, at the prices of the shock, starting from $HF = 1$. The introduction of Part 2 says whose loss that is (the liquidity providers of the debt reserve), the rules that turn the shortfall into residual debt, and where the simplification stops. `lgd_at_entry` is LGD1 (its `bonus` switch and its `debt_move` argument are used only by the variants of the Appendix; their defaults leave LGD1 unchanged). `collateral_retention_nodes` gives the collateral retention at every tail node (with all assets at the same $u$) and `lgd_tail_average` is LGD2: `lgd_at_entry` at every node, averaged over the nodes. All return values in $[0, 1]$.
#
# The unit checks tie the code to the break-even table, on synthetic wallets entirely in one asset. LGD1 is positive exactly when the ES shock exceeds `breakeven_with_bonus`. LGD2 is positive for every symbol and never below LGD1 (Jensen); when every node is set to the mean shock, LGD2 equals LGD1 exactly; and with $HF_{entry} = 0.5$, where $s^* < 0$ and the LGD is linear over the whole tail, LGD2 equals LGD1 within the node tolerance. The checks of the bonus switch and of the debt move are in Appendix A.3.

# %%
def collateral_retention(frame: pd.DataFrame, shock_vectors: dict[str, np.ndarray]) -> np.ndarray:
    """Sum_k s_k (1 - shock_k): share of the collateral value that survives a comonotonic shock."""
    shares = frame[COLLATERAL_GROUPS].to_numpy(dtype=float) / frame[["total_collateral_usd"]].to_numpy(dtype=float)
    shock_matrix = np.vstack(frame["scenario"].map(shock_vectors).to_list())
    return (shares * (1.0 - shock_matrix)).sum(axis=1)


def lgd_at_entry(
    hf_entry: np.ndarray, lt_w: np.ndarray, lb_w: np.ndarray, retention: np.ndarray, bonus: bool = True, debt_move: float = 0.0
) -> np.ndarray:
    """V1: max(0, 1 - (HF_entry / LT_w) * retention / (1 + LB_w)); ``bonus=False`` drops the (1 + LB_w) factor.

    ``debt_move`` is the move u of the debt stablecoin relative to USD between trigger and liquidation: the
    retention in debt units becomes retention / (1 + u). The default 0 leaves the result unchanged.
    """
    assert debt_move > -1.0, "debt_move must be above -100%."
    return np.maximum(0.0, 1.0 - (hf_entry / lt_w) * retention / (((1.0 + lb_w) if bonus else 1.0) * (1.0 + debt_move)))


def collateral_retention_nodes(frame: pd.DataFrame, node_matrices: dict[str, np.ndarray]) -> np.ndarray:
    """Sum_k s_k (1 - shock_k(u_j)) at every tail node u_j (comonotonic: one u for all assets), shape (n, n_nodes)."""
    assert set(frame["scenario"]) <= set(node_matrices), "A scenario of the frame has no tail nodes."
    shares = frame[COLLATERAL_GROUPS].to_numpy(dtype=float) / frame[["total_collateral_usd"]].to_numpy(dtype=float)
    n_nodes = {matrix.shape[1] for matrix in node_matrices.values()}
    assert len(n_nodes) == 1, "All scenarios must share the same number of tail nodes."
    retention_nodes = np.empty((len(frame), n_nodes.pop()))
    for scenario, matrix in node_matrices.items():
        mask = (frame["scenario"] == scenario).to_numpy()
        retention_nodes[mask] = shares[mask] @ (1.0 - matrix)
    return retention_nodes


def lgd_tail_average(hf_entry: np.ndarray, lt_w: np.ndarray, lb_w: np.ndarray, retention_nodes: np.ndarray) -> np.ndarray:
    """``*t`` variants: ``lgd_at_entry`` at every tail node, averaged over the nodes (= ES_p of the LGD)."""
    return lgd_at_entry(hf_entry[:, None], lt_w[:, None], lb_w[:, None], retention_nodes).mean(axis=1)


unit_rows = []
for _, row in breakeven.iterrows():
    shock = asset_shocks(row["scenario"], "ES99_h1")[row["asset"]]
    single_retention = np.array([1.0 - shock])
    lgd_bonus = lgd_at_entry(np.array([1.0]), np.array([row["lt"]]), np.array([row["lb"]]), single_retention)[0]
    assert (lgd_bonus > 0) == (shock > row["breakeven_with_bonus"]), f"LGD1 sign mismatch for {row['scenario']}/{row['aave_symbol']}."
    assert abs(lgd_bonus - max(0.0, 1.0 - (1.0 / row["lt"]) * (1.0 - shock) / (1.0 + row["lb"]))) < 1e-15
    unit_rows.append({"scenario": row["scenario"], "asset": row["aave_symbol"], "ES99 shock": shock, "LGD1 (V1)": lgd_bonus})
print("Unit checks passed: LGD1 > 0 iff ES99 > break-even with bonus.")

# LGD2: Jensen (LGD2 >= LGD1), collapse to LGD1 when every node equals the mean shock, and the linear region
ASSET_GROUP = {asset: group for group, asset in GROUP_ASSET.items() if asset}
for record, (_, row) in zip(unit_rows, breakeven.iterrows()):
    nodes = tail_nodes_by_spec["ES99_h1"][row["scenario"]][COLLATERAL_GROUPS.index(ASSET_GROUP[row["asset"]])]
    one = (np.array([1.0]), np.array([row["lt"]]), np.array([row["lb"]]))
    slack = TAIL_NODE_TOLERANCE / (row["lt"] * (1.0 + row["lb"]))
    lgd_tail = lgd_tail_average(*one, (1.0 - nodes)[None, :])[0]
    assert lgd_tail > 0.0, f"{row['scenario']}/{row['aave_symbol']}: LGD2 must be positive (unbounded GPD tail)."
    assert lgd_tail >= record["LGD1 (V1)"] - slack, f"{row['scenario']}/{row['aave_symbol']}: LGD2 below LGD1 (Jensen)."
    collapsed = np.full((1, len(nodes)), 1.0 - nodes.mean())
    assert abs(lgd_tail_average(*one, collapsed)[0] - lgd_at_entry(*one, np.array([1.0 - nodes.mean()]))[0]) < 1e-12, "Collapsed nodes must give LGD1."
    low_hf = (np.array([0.5]), np.array([row["lt"]]), np.array([row["lb"]]))  # s* < 0: the LGD is linear over the whole tail
    gap_linear = abs(lgd_tail_average(*low_hf, (1.0 - nodes)[None, :])[0] - lgd_at_entry(*low_hf, np.array([1.0 - record["ES99 shock"]]))[0])
    assert gap_linear <= 0.5 * slack + 1e-12, f"{row['scenario']}/{row['aave_symbol']}: LGD2 differs from LGD1 in the linear region ({gap_linear:.2e})."
    record["LGD2 (V1t)"] = lgd_tail
print("Unit checks passed: single-asset LGD2 > 0 and LGD2 >= LGD1; collapsed nodes give LGD1; in the linear region (HF_entry = 0.5) LGD2 = LGD1 within the node tolerance.")
display(pd.DataFrame(unit_rows).set_index(["scenario", "asset"]).style.format("{:.4f}"))

# %% [markdown]
# ### 6.3 LGD1 and LGD2 of every wallet
#
# Every wallet is given its PD under the three estimators (`pd_point`, `pd_low`, `pd_high` for the empirical one of Section 4.1; `pd_cred`, `pd_cred_low`, `pd_cred_high` for the credibility one with common $k$ of Section 4.2; `pd_cred_wallets`, `pd_cred_wallets_low`, `pd_cred_wallets_high` for the credibility one with wallets as periods of Section 4.2.1; all are 1 for the wallets already in `S7`). Wallets in `S2`-`S6` take $HF_{entry} = 1$. Wallets already in `S7` at $t$ take their own entry, $HF_{entry} = \min(1, HF_{observed})$ (the entry has already happened, so no distribution is needed). LGD2 uses the same $HF_{entry}$, $LT_w$ and $LB_w$ as LGD1, with the LGD averaged over the tail nodes. Assertions: $0 \le \mathrm{LGD}_w \le 1$, no missing value, and LGD2 at least as large as LGD1 (Jensen) up to the node tolerance. The tables give the EAD-weighted mean LGD and the share of wallets with $\mathrm{LGD} > 0$ by scenario $\times$ profile $\times$ state.

# %%
# ---- PD of every wallet --------------------------------------------------------------------------------
pd_lookup = pd.concat(
    {segment: entry["pd"][["pd30", "ci_low", "ci_high", "estimated"]] for segment, entry in markov.items()},
    names=["scenario", "profile"],
).reset_index().rename(columns={"current_state": "state", "pd30": "pd_point", "ci_low": "pd_low", "ci_high": "pd_high"})
valuation = valuation.merge(pd_lookup, on=["scenario", "profile", "state"], how="left", validate="many_to_one")
assert valuation[["pd_point", "pd_low", "pd_high"]].notna().all().all()
is_s7 = (valuation["state"] == "S7").to_numpy()
assert (valuation.loc[is_s7, ["pd_point", "pd_low", "pd_high"]] == 1.0).all().all(), "PD of S7 at valuation must be 1."
n_unestimated = int((~valuation["estimated"].astype(bool)).sum())
print(f"Valuation wallets whose state has no estimated PD (empty row, PD placeholder 0): {n_unestimated}")

# ---- credibility PD of every wallet (Section 4.2); the wallets already in S7 at t have PD = 1 -------------------------
cred_lookup = pd.concat(
    {segment: entry["table"][["z", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]] for segment, entry in credibility.items()},
    names=["scenario", "profile"],
).reset_index().rename(columns={"z": "z_cred", "pd30_cred": "pd_cred", "pd30_cred_lo": "pd_cred_low", "pd30_cred_hi": "pd_cred_high"})
valuation = valuation.merge(cred_lookup, on=["scenario", "profile", "state"], how="left", validate="many_to_one")
cred_columns = ["pd_cred", "pd_cred_low", "pd_cred_high"]
assert valuation.loc[~is_s7, cred_columns].notna().all().all(), "A wallet in S2-S6 has no credibility PD."
valuation.loc[is_s7, cred_columns] = 1.0
assert valuation[cred_columns].notna().all().all() and (valuation[cred_columns] >= 0).all().all() and (valuation[cred_columns] <= 1).all().all()
credw_lookup = pd.concat(
    {segment: entry["table"][["z", "pd30_cred", "pd30_cred_lo", "pd30_cred_hi"]] for segment, entry in credibility_wallets.items()},
    names=["scenario", "profile"],
).reset_index().rename(columns={"z": "z_cred_wallets", "pd30_cred": "pd_cred_wallets", "pd30_cred_lo": "pd_cred_wallets_low", "pd30_cred_hi": "pd_cred_wallets_high"})
valuation = valuation.merge(credw_lookup, on=["scenario", "profile", "state"], how="left", validate="many_to_one")
credw_columns = ["pd_cred_wallets", "pd_cred_wallets_low", "pd_cred_wallets_high"]
assert valuation.loc[~is_s7, credw_columns].notna().all().all(), "A wallet in S2-S6 has no PD with the wallets estimator."
valuation.loc[is_s7, credw_columns] = 1.0
assert valuation[credw_columns].notna().all().all() and (valuation[credw_columns] >= 0).all().all() and (valuation[credw_columns] <= 1).all().all()
print(
    f"Credibility PD attached to {len(valuation):,} valuation wallets (S7 at valuation: PD = 1); mean PD over S2-S6: empirical {valuation.loc[~is_s7, 'pd_point'].mean():.4f}, "
    f"credibility (common k) {valuation.loc[~is_s7, 'pd_cred'].mean():.4f}, credibility (wallets as periods) {valuation.loc[~is_s7, 'pd_cred_wallets'].mean():.4f}."
)

# ---- LGD1 (V1) and LGD2 (V1t) of every wallet ------------------------------------------------------------
shock_by_spec = {spec: {scenario: group_shock_vector(scenario, spec) for scenario in SCENARIOS} for spec in MAIN_SHOCK_SPECS}
retention = {spec: collateral_retention(valuation, vectors) for spec, vectors in shock_by_spec.items()}
assert all((r > 0).all() and (r <= 1 + 1e-12).all() for r in retention.values())

lt_w, lb_w = valuation["lt_w"].to_numpy(), valuation["lb_w"].to_numpy()
hf_entry_v1 = np.where(is_s7, np.minimum(1.0, valuation["health_factor"].to_numpy()), 1.0)

lgd: dict[str, np.ndarray] = {}
lgd["V1"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES99_h1"])  # LGD1: plug-in of the ES99 shock
retention_nodes = collateral_retention_nodes(valuation, tail_nodes_by_spec["ES99_h1"])
assert np.allclose(retention_nodes.mean(axis=1), retention["ES99_h1"], rtol=0.0, atol=TAIL_NODE_TOLERANCE), "ES99_h1: node retention != retention."
lgd["V1t"] = lgd_tail_average(hf_entry_v1, lt_w, lb_w, retention_nodes)  # LGD2: ES of the loss over the tail
del retention_nodes

for variant in UNCONDITIONAL_VARIANTS:
    values = lgd[variant]
    assert values.shape == (len(valuation),) and np.isfinite(values).all(), f"{variant}: invalid LGD."
    assert (values >= 0).all() and (values <= 1 + 1e-12).all(), f"{variant}: LGD outside [0, 1]."
# tail-averaged LGD against its plug-in twin: Jensen (slack = node tolerance x 1 / (LT (1 + LB)))
node_slack = TAIL_NODE_TOLERANCE / (lt_w * (1.0 + lb_w))
assert (lgd["V1t"] >= lgd["V1"] - node_slack).all(), "LGD2 below LGD1: Jensen's inequality fails."
print("LGD assertions passed for LGD1 and LGD2: finite, 0 <= LGD <= 1, and LGD2 >= LGD1 (Jensen).")

# ---- aggregation helper --------------------------------------------------------------------------------
LINE_ORDER = TRANSIENT_STATES + ["S2-S6", "S7", "ALL"]


def aggregate_variant(frame: pd.DataFrame, lgd_values: np.ndarray, pd_column: str = "pd_point") -> pd.DataFrame:
    """n, EAD, PD, EAD-weighted LGD, ECL and share of wallets with LGD > 0 per segment and state.

    State rows: ECL = EAD x PD x LGD holds exactly (PD is constant within a state). The subtotal rows
    ``S2-S6`` and ``ALL`` (= S2-S7) add n, EAD and ECL; their PD and LGD are EAD-weighted averages.
    """
    work = pd.DataFrame(
        {"scenario": frame["scenario"], "profile": frame["profile"], "state": frame["state"], "ead": frame["total_debt_usd"],
         "pd": frame[pd_column], "lgd": lgd_values}
    )  # fmt: skip
    work["ead_pd"] = work["ead"] * work["pd"]
    work["ead_lgd"] = work["ead"] * work["lgd"]
    work["ecl"] = work["ead"] * work["pd"] * work["lgd"]
    work["positive"] = (work["lgd"] > 0).astype(int)
    work["n"] = 1
    sums = work.groupby(["scenario", "profile", "state"])[["n", "ead", "ead_pd", "ead_lgd", "ecl", "positive"]].sum()
    out = []
    for segment in SEGMENTS:
        per_state = pd.DataFrame(0.0, index=TRANSIENT_STATES + ["S7"], columns=sums.columns)
        for state in per_state.index:
            if (segment[0], segment[1], state) in sums.index:
                per_state.loc[state] = sums.loc[(segment[0], segment[1], state)]
        lines = per_state.copy()
        lines.loc["S2-S6"] = per_state.loc[TRANSIENT_STATES].sum()
        lines.loc["ALL"] = per_state.sum()
        lines = lines.loc[LINE_ORDER]
        result = pd.DataFrame(
            {
                "n": lines["n"].astype(int), "ead": lines["ead"],
                "pd30": (lines["ead_pd"] / lines["ead"].where(lines["ead"] > 0)),
                "lgd_mean": (lines["ead_lgd"] / lines["ead"].where(lines["ead"] > 0)),
                "ecl": lines["ecl"], "ecl_over_ead": lines["ecl"] / lines["ead"].where(lines["ead"] > 0),
                "share_lgd_positive": lines["positive"] / lines["n"].where(lines["n"] > 0),
            }
        )  # fmt: skip
        result.index = pd.MultiIndex.from_product([[segment[0]], [segment[1]], LINE_ORDER], names=["scenario", "profile", "state"])
        out.append(result)
    return pd.concat(out)


variant_tables = {variant: aggregate_variant(valuation, lgd[variant]) for variant in UNCONDITIONAL_VARIANTS}  # empirical PD; LGD3 and LGD1-cond are added in Section 6.4
wallet_ecl: dict[str, np.ndarray] = {}  # wallet-level ECL per variant, filled by check_variant_ecl (Section 7 and the Appendix)


def display_lgd_by_state(variants: list[str], labels: dict[str, str]) -> None:
    """EAD-weighted mean LGD and share of wallets with LGD > 0 by scenario x profile x state, one column per variant."""
    names = {v: labels.get(v, v) for v in variants}
    lgd_mean_table = pd.DataFrame({names[v]: variant_tables[v]["lgd_mean"] for v in variants})
    lgd_share_table = pd.DataFrame({names[v]: variant_tables[v]["share_lgd_positive"] for v in variants})
    n_table = variant_tables[variants[0]][["n", "ead"]]  # n and EAD do not depend on the variant
    print("EAD-weighted mean LGD (%), by scenario x profile x state (subtotal S2-S6 is EAD-weighted; empty cell = no wallets):")
    display((100 * lgd_mean_table).join(n_table["n"]).style.format({name: "{:.3f}" for name in names.values()}, na_rep="-"))
    print("\nShare of wallets with LGD > 0 (%):")
    display((100 * lgd_share_table).join(n_table["n"]).style.format({name: "{:.1f}" for name in names.values()}, na_rep="-"))


# %% [markdown]
# ### 6.4 LGD3 and LGD1-cond: the GARCH-EVT conditional tail
#
# `evt_garch_params_not_for_prod.csv` (notebook 03, Section 24.4) has one row per scenario and asset with the GARCH(1,1) parameters, the one-step forecast $(\mu_{t+1}, \sigma_{t+1})$ of the loss of the day after $t$ (daily log-loss units), the long-run volatility, the conditional risk measures and `es99_price_shock_cond`, the **conditional ES price shock**: the mean of the 1,000 `garch_evt` nodes $\tilde s(u_j) = 1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u_j)]\}$ of `evt_tail_shock_nodes_not_for_prod.csv` (Section 24.3 of notebook 03). Notebook 04 does not re-estimate the model; it reads and checks it:
#
# - the parameter file has the 8 rows (2 scenarios $\times$ 4 assets), finite positive volatilities, $\alpha + \beta < 1$ and $\sigma_{LR}^2 (1 - \alpha - \beta) = \omega / 100^2$;
# - the `garch_evt` nodes (selected with `tail_node_matrix(..., method="garch_evt")`) have the same shape as the unconditional ones, a **node mean per asset equal to `es99_price_shock_cond` within `TAIL_NODE_TOLERANCE` ($10^{-4}$)**, non-decreasing shocks along the tail and stablecoins at 0; LSTs take the ETH nodes, as in LGD2.
#
# **Wallet level.** LGD3 = `lgd_tail_average` on the conditional nodes (same $HF_{entry}$, $LT_w$, $LB_w$ as LGD1 and LGD2); LGD1-cond = `lgd_at_entry` with the retention computed from `es99_price_shock_cond`. Assertions: finite, $0 \le \mathrm{LGD} \le 1$, $\mathrm{LGD3} \ge 0$, and LGD3 at least as large as LGD1-cond (Jensen on the conditional tail, up to the node tolerance). **Unit check against notebook 03:** for a wallet entirely in one asset (the LT and LB of its own reserve: WETH, WBTC, UNI, LINK), LGD1-cond and LGD3 must reproduce `lgd1_cond_hf1` and `lgd3_hf1` of the export ($10^{-9}$).
#
# The first table shows what the conditioning does to the shock: unconditional ES price shock, conditional one, and $\sigma_{t+1}/\sigma_{LR}$ (above 1: the valuation date is more volatile than the average of the window). The second one gives the single-asset LGD at $HF_{entry} = 1$ of the four alternatives; as it depends only on the exports of notebook 03 and on the Aave parameters, it is not a sample result.

# %%
REQUIRED_GARCH_COLUMNS = [
    "scenario", "asset", "mu_next", "sigma_next", "sigma_lr_daily", "persistence", "omega", "var99_cond", "es99_price_shock_cond",
    "lgd1_cond_hf1", "lgd3_hf1",
]  # fmt: skip
GARCH_SYMBOL_ASSET = {"WETH": "ETH", "WBTC": "BTC", "UNI": "UNI", "LINK": "LINK"}  # reserves used by notebook 03 for its single-asset LGD
GARCH_UNIT_TOLERANCE = 1e-9

garch_params = pd.read_csv(GARCH_PARAMS_PATH)
assert set(REQUIRED_GARCH_COLUMNS) <= set(garch_params.columns), "GARCH parameter export lacks required columns."
assert len(garch_params) == 4 * len(SCENARIOS) and not garch_params.duplicated(["scenario", "asset"]).any(), "Expected one row per scenario and asset."
assert set(garch_params["scenario"]) == set(SCENARIOS) and set(garch_params["asset"]) == {"ETH", "BTC", "UNI", "LINK"}
assert np.isfinite(garch_params[REQUIRED_GARCH_COLUMNS[2:]].to_numpy(dtype=float)).all(), "Non-finite value in the GARCH parameter export."
assert (garch_params["sigma_next"] > 0).all() and (garch_params["sigma_lr_daily"] > 0).all() and (garch_params["omega"] > 0).all()
assert (garch_params["persistence"] >= 0).all() and (garch_params["persistence"] < 1).all(), "alpha + beta must be in [0, 1)."
assert np.allclose(garch_params["sigma_lr_daily"] ** 2 * (1.0 - garch_params["persistence"]), garch_params["omega"] / 100.0**2, rtol=1e-9, atol=0.0)
assert garch_params["es99_price_shock_cond"].between(0, 1).all()


def garch_shock_vector(scenario: str) -> np.ndarray:
    """Conditional ES price shock of the five collateral groups (COLLATERAL_GROUPS order; stable 0, LST = ETH)."""
    shocks = garch_params.loc[garch_params["scenario"] == scenario].set_index("asset")["es99_price_shock_cond"].astype(float)
    return np.array([shocks[GROUP_ASSET[group]] if GROUP_ASSET[group] else 0.0 for group in COLLATERAL_GROUPS])


garch_shock_by_scenario = {scenario: garch_shock_vector(scenario) for scenario in SCENARIOS}
garch_nodes = {scenario: tail_node_matrix(scenario, "ES99_h1", method="garch_evt") for scenario in SCENARIOS}
node_gaps = {}
for scenario, matrix in garch_nodes.items():
    assert matrix.shape == tail_nodes_by_spec["ES99_h1"][scenario].shape, f"{scenario}: garch_evt nodes and unconditional nodes differ in shape."
    node_gaps[scenario] = float(np.abs(matrix.mean(axis=1) - garch_shock_by_scenario[scenario]).max())
    assert node_gaps[scenario] <= TAIL_NODE_TOLERANCE, f"{scenario}: garch_evt node mean differs from es99_price_shock_cond by {node_gaps[scenario]:.2e}."
    assert (np.diff(matrix, axis=1) >= -1e-12).all(), f"{scenario}: garch_evt shocks decrease along the nodes."
    assert (matrix[COLLATERAL_GROUPS.index("stable_usd")] == 0.0).all()
    assert (matrix >= 0).all() and (matrix <= 1).all()
print(
    f"GARCH-EVT nodes: {next(iter(garch_nodes.values())).shape[1]} per asset; node mean equals es99_price_shock_cond within {TAIL_NODE_TOLERANCE:g} "
    f"(max gap {max(node_gaps.values()):.2e}); non-decreasing along the tail; stablecoins at 0, LSTs at the ETH nodes."
)

# ---- wallet-level LGD1-cond and LGD3 ---------------------------------------------------------------------------
retention_cond = collateral_retention(valuation, garch_shock_by_scenario)
assert (retention_cond > 0).all() and (retention_cond <= 1 + 1e-12).all()
lgd["V1c"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention_cond)  # LGD1-cond: plug-in of the conditional ES price shock
retention_nodes_garch = collateral_retention_nodes(valuation, garch_nodes)
assert np.allclose(retention_nodes_garch.mean(axis=1), retention_cond, rtol=0.0, atol=TAIL_NODE_TOLERANCE), "garch_evt node retention != conditional retention."
lgd["V7t"] = lgd_tail_average(hf_entry_v1, lt_w, lb_w, retention_nodes_garch)  # LGD3: ES of the loss over the conditional tail
del retention_nodes_garch
for variant in NEW_VARIANTS:
    values = lgd[variant]
    assert values.shape == (len(valuation),) and np.isfinite(values).all(), f"{variant}: invalid LGD."
    assert (values >= 0).all() and (values <= 1 + 1e-12).all(), f"{variant}: LGD outside [0, 1]."
assert (lgd["V7t"] >= 0).all(), "LGD3 must be non-negative."
assert (lgd["V7t"] >= lgd["V1c"] - node_slack).all(), "LGD3 below LGD1-cond: Jensen's inequality fails on the conditional tail."
print("LGD assertions passed for LGD3 and LGD1-cond: finite, 0 <= LGD <= 1, LGD3 >= 0 and LGD3 >= LGD1-cond (Jensen on the conditional tail).")

# ---- single-asset unit check against the notebook-03 export, and the tables ---------------------------------------
single_rows, shock_rows = [], []
for record, (_, row) in zip(unit_rows, breakeven.iterrows()):
    group_idx = COLLATERAL_GROUPS.index(ASSET_GROUP[row["asset"]])
    shock_cond = float(garch_shock_by_scenario[row["scenario"]][group_idx])
    nodes = garch_nodes[row["scenario"]][group_idx]
    one = (np.array([1.0]), np.array([row["lt"]]), np.array([row["lb"]]))
    lgd1_cond = float(lgd_at_entry(*one, np.array([1.0 - shock_cond]))[0])
    lgd3 = float(lgd_tail_average(*one, (1.0 - nodes)[None, :])[0])
    slack = TAIL_NODE_TOLERANCE / (row["lt"] * (1.0 + row["lb"]))
    assert lgd3 >= 0.0 and lgd3 >= lgd1_cond - slack, f"{row['scenario']}/{row['aave_symbol']}: LGD3 below LGD1-cond."
    gap = np.nan
    if row["aave_symbol"] in GARCH_SYMBOL_ASSET:
        exported = garch_params.loc[(garch_params["scenario"] == row["scenario"]) & (garch_params["asset"] == GARCH_SYMBOL_ASSET[row["aave_symbol"]])].iloc[0]
        gap = max(abs(lgd1_cond - exported["lgd1_cond_hf1"]), abs(lgd3 - exported["lgd3_hf1"]))
        assert gap <= GARCH_UNIT_TOLERANCE, f"{row['scenario']}/{row['aave_symbol']}: LGD1-cond / LGD3 differ from the notebook-03 export by {gap:.2e}."
    single_rows.append(
        {"scenario": row["scenario"], "asset": row["aave_symbol"], "break-even (bonus)": row["breakeven_with_bonus"], "ES99 shock (uncond.)": record["ES99 shock"],
         "ES99 shock (cond.)": shock_cond, "LGD1": record["LGD1 (V1)"], "LGD2": record["LGD2 (V1t)"], "LGD1-cond": lgd1_cond, "LGD3": lgd3, "gap vs notebook 03": gap}
    )  # fmt: skip
print("Unit check passed: single-asset LGD1-cond and LGD3 reproduce lgd1_cond_hf1 and lgd3_hf1 of notebook 03 (WETH, WBTC, UNI, LINK) within 1e-9.")

for scenario in SCENARIOS:
    shocks_uncond = asset_shocks(scenario, "ES99_h1")
    for _, grow in garch_params.loc[garch_params["scenario"] == scenario].iterrows():
        shock_rows.append(
            {"scenario": scenario.split("_")[0], "asset": grow["asset"], "ES99 price shock (uncond.)": shocks_uncond[grow["asset"]],
             "ES99 price shock (cond.)": grow["es99_price_shock_cond"], "sigma_next": grow["sigma_next"], "sigma_LR": grow["sigma_lr_daily"],
             "sigma_next / sigma_LR": grow["sigma_next"] / grow["sigma_lr_daily"], "alpha + beta": grow["persistence"]}
        )  # fmt: skip
print("\nConditional versus unconditional ES 99% price shock and the volatility of the valuation date:")
display(pd.DataFrame(shock_rows).set_index(["scenario", "asset"]).style.format(
    {"ES99 price shock (uncond.)": "{:.4f}", "ES99 price shock (cond.)": "{:.4f}", "sigma_next": "{:.5f}", "sigma_LR": "{:.5f}", "sigma_next / sigma_LR": "{:.2f}", "alpha + beta": "{:.3f}"}
))  # fmt: skip
print("\nSingle-asset LGD at HF_entry = 1 (LT and LB of the reserve): LGD1, LGD2 (unconditional), LGD1-cond, LGD3 (GARCH-EVT):")
display(pd.DataFrame(single_rows).set_index(["scenario", "asset"]).style.format("{:.4f}", na_rep="-").format({"gap vs notebook 03": "{:.1e}"}, na_rep="-"))

variant_tables.update({variant: aggregate_variant(valuation, lgd[variant]) for variant in NEW_VARIANTS})  # empirical PD
display_lgd_by_state(MAIN_VARIANTS + [DECOMPOSITION_VARIANT], VARIANT_LABELS)

# %% [markdown]
# ## 7. Integrated table per scenario $\times$ profile: PD (two credibility estimators) $\times$ {LGD1, LGD2, LGD3}
#
# ### 7.1 The table of the prospective portfolio
#
# One table per segment and per credibility estimator, following the chain: number of wallets $\to$ initial distribution by state (n, %) $\to$ EAD $\to$ PD30 $\to$ LGD $\to$ ECL $\to$ ECL/EAD. The PD is the credibility PD (Section 4.2 for the common-$k$ estimator, Section 4.2.1 for the wallets estimator; both are shown, one after the other, and neither is the selected one) with its bootstrap interval, next to the empirical PD of Section 4.1 and the credibility factor $Z$ of the state; **LGD1, LGD2 and LGD3 are side by side** (the wallets, the EAD and the PD are the same; only the LGD, and hence the ECL, change). The table covers the **prospective portfolio `S2`-`S6` only**: the wallets already in `S7` at $t$ are not added to its counts, its EAD or its ECL; they have their own table in Section 7.2.
#
# **Two weightings of the LGD.** For every line the table gives the LGD weighted by EAD, $\sum_w \mathrm{EAD}_w \mathrm{LGD}_w / \sum_w \mathrm{EAD}_w$, and the LGD weighted by EAD $\times$ PD, $\sum_w \mathrm{EAD}_w \mathrm{PD}_w \mathrm{LGD}_w / \sum_w \mathrm{EAD}_w \mathrm{PD}_w$. In a state row the PD is constant, so the two coincide. In the `S2-S6` subtotal they differ, and only the second one reproduces the ECL: $\mathrm{EAD} \times \mathrm{PD}_{\text{EAD-wtd}} \times \mathrm{LGD}_{\text{EAD}\times\text{PD-wtd}} = \mathrm{ECL}$ exactly (asserted for every row, with the maximum relative error printed). The first one answers "what LGD does the average exposed euro have", the second "what LGD does the average expected-loss euro have". In state rows $\mathrm{ECL}/\mathrm{EAD} = \mathrm{PD} \times \mathrm{LGD}$ exactly.
#
# **ECL range.** The last lines of each segment recompute the ECL of `S2-S6` with the lower and the upper bound of the PD interval of each state (the LGD does not change): it propagates the sampling uncertainty of the matrix (including that of $k$), not the uncertainty of the severity. The tables of every combination of PD estimator and LGD alternative are in Section 8.

# %%
MAIN_LGD_VARIANTS = MAIN_VARIANTS + [DECOMPOSITION_VARIANT]
main_tables = {
    (estimator, variant): aggregate_variant(valuation, lgd[variant], column)
    for estimator, column in PD_ESTIMATORS.items()
    for variant in MAIN_LGD_VARIANTS
}
for variant in MAIN_LGD_VARIANTS:  # the empirical tables are the variant tables of Sections 6.3-6.4
    pd.testing.assert_frame_equal(main_tables[("empirical", variant)], variant_tables[variant])


def ecl_from_pd_bounds(frame: pd.DataFrame, lgd_values: np.ndarray, columns: tuple[str, str, str] = ("pd_low", "pd_point", "pd_high")) -> pd.DataFrame:
    """Total ECL of S2-S6 (and ALL) per segment using the lower, point and upper PD columns of each state."""
    rows = []
    at_risk = ~(frame["state"] == "S7").to_numpy()
    for segment in SEGMENTS:
        seg_mask = ((frame["scenario"] == segment[0]) & (frame["profile"] == segment[1])).to_numpy()
        ead = frame["total_debt_usd"].to_numpy()
        record = {"scenario": segment[0], "profile": segment[1], "ead_s2_s6": ead[seg_mask & at_risk].sum(), "ead_all": ead[seg_mask].sum()}
        for bound, column in zip(("low", "point", "high"), columns):
            ecl_w = ead * frame[column].to_numpy() * lgd_values
            record[f"ecl_s2_s6_{bound}"] = ecl_w[seg_mask & at_risk].sum()
            record[f"ecl_all_{bound}"] = ecl_w[seg_mask].sum()
        rows.append(record)
    return pd.DataFrame(rows).set_index(["scenario", "profile"])


ranges = {
    (estimator, variant): ecl_from_pd_bounds(valuation, lgd[variant], PD_BOUND_COLUMNS[estimator])
    for estimator in CREDIBILITY_ESTIMATORS
    for variant in MAIN_VARIANTS
}


def ead_pd_weighted_lgd(frame: pd.DataFrame, lgd_values: np.ndarray, pd_column: str) -> pd.Series:
    """LGD weighted by EAD x PD, sum(EAD PD LGD) / sum(EAD PD), per scenario x profile x table line (NaN where the denominator is 0)."""
    work = pd.DataFrame({"scenario": frame["scenario"], "profile": frame["profile"], "state": frame["state"],
                         "ead_pd": frame["total_debt_usd"] * frame[pd_column], "ead_pd_lgd": frame["total_debt_usd"] * frame[pd_column] * lgd_values})  # fmt: skip
    sums = work.groupby(["scenario", "profile", "state"])[["ead_pd", "ead_pd_lgd"]].sum()
    out = {}
    for segment in SEGMENTS:
        per_state = pd.DataFrame(0.0, index=TRANSIENT_STATES + ["S7"], columns=sums.columns)
        for state in per_state.index:
            if (segment[0], segment[1], state) in sums.index:
                per_state.loc[state] = sums.loc[(segment[0], segment[1], state)]
        lines = per_state.copy()
        lines.loc["S2-S6"] = per_state.loc[TRANSIENT_STATES].sum()
        lines.loc["ALL"] = per_state.sum()
        lines = lines.loc[LINE_ORDER]
        for line in LINE_ORDER:
            out[(segment[0], segment[1], line)] = lines.loc[line, "ead_pd_lgd"] / lines.loc[line, "ead_pd"] if lines.loc[line, "ead_pd"] > 0 else np.nan
    return pd.Series(out)


INTEGRATED_LINES = TRANSIENT_STATES + ["S2-S6"]  # the prospective portfolio only: the wallets in S7 at t are in Section 7.2
integrated_tables: dict[tuple[str, tuple[str, str]], pd.DataFrame] = {}  # (estimator, segment) -> the displayed table
identity_errors = []
for estimator in CREDIBILITY_ESTIMATORS:
    cred_segments, pd_column = CREDIBILITY_SEGMENTS[estimator], PD_ESTIMATORS[estimator]
    weighted_lgd = {variant: ead_pd_weighted_lgd(valuation, lgd[variant], pd_column) for variant in MAIN_VARIANTS}
    for segment in SEGMENTS:
        blocks = {variant: main_tables[(estimator, variant)].loc[segment[0]].loc[segment[1]].loc[INTEGRATED_LINES].copy() for variant in MAIN_VARIANTS}
        reference = blocks[MAIN_VARIANTS[0]]  # n, EAD and PD30 do not depend on the LGD alternative
        assert all(np.allclose(block["pd30"], reference["pd30"], equal_nan=True) and (block["n"] == reference["n"]).all() for block in blocks.values())
        n_at_risk = int(reference.loc["S2-S6", "n"])
        ci, cred_table = markov[segment]["pd"], cred_segments[segment]["table"]

        def pd_text(line: str, which: str) -> str:
            """PD30 cell of a table line: state rows with their interval, the subtotal EAD-weighted."""
            if line in TRANSIENT_STATES and which == "empirical":
                return f"{ci.loc[line, 'pd30']:.4f} [{ci.loc[line, 'ci_low']:.4f}, {ci.loc[line, 'ci_high']:.4f}]" + ("" if bool(ci.loc[line, "estimated"]) else " (not estimated)")
            if line in TRANSIENT_STATES:
                return f"{cred_table.loc[line, 'pd30_cred']:.4f} [{cred_table.loc[line, 'pd30_cred_lo']:.4f}, {cred_table.loc[line, 'pd30_cred_hi']:.4f}]"
            source = main_tables[("empirical", MAIN_VARIANTS[0])].loc[segment[0]].loc[segment[1]] if which == "empirical" else reference
            return f"{source.loc[line, 'pd30']:.4f} (EAD-wtd)" if source.loc[line, "ead"] > 0 else "-"

        columns = {
            "n": reference["n"],
            "% of S2-S6 wallets": 100 * reference["n"] / n_at_risk,
            "EAD (USD)": reference["ead"],
            "PD30 empirical [95% CI]": [pd_text(s, "empirical") for s in INTEGRATED_LINES],
            "Z": [float(cred_table.loc[s, "z"]) if s in TRANSIENT_STATES else np.nan for s in INTEGRATED_LINES],
            f"PD30 {ESTIMATOR_LABELS[estimator]} [95% CI]": [pd_text(s, estimator) for s in INTEGRATED_LINES],
        }
        formats = {"% of S2-S6 wallets": "{:.1f}", "EAD (USD)": "{:,.0f}", "Z": "{:.3f}"}
        for variant in MAIN_VARIANTS:
            name = VARIANT_LABELS[variant]
            lgd_ep = weighted_lgd[variant].loc[segment[0]].loc[segment[1]].loc[INTEGRATED_LINES]
            columns[f"{name}: LGD (EAD-wtd)"] = blocks[variant]["lgd_mean"]
            columns[f"{name}: LGD (EAD x PD-wtd)"] = lgd_ep
            columns[f"{name}: ECL (USD)"] = blocks[variant]["ecl"]
            columns[f"{name}: ECL/EAD (bp)"] = 1e4 * blocks[variant]["ecl_over_ead"]
            formats.update({f"{name}: LGD (EAD-wtd)": "{:.4%}", f"{name}: LGD (EAD x PD-wtd)": "{:.4%}", f"{name}: ECL (USD)": "{:,.2f}", f"{name}: ECL/EAD (bp)": "{:.3f}"})
            # identity: EAD x PD (EAD-weighted) x LGD (EAD x PD-weighted) = ECL on every line with EAD x PD > 0; ECL = 0 where EAD x PD = 0
            rebuilt = blocks[variant]["ead"] * blocks[variant]["pd30"] * lgd_ep
            positive = lgd_ep.notna() & (blocks[variant]["ecl"] > 0)
            identity_errors.append(float(((rebuilt - blocks[variant]["ecl"]).abs() / blocks[variant]["ecl"].where(positive)).dropna().max()) if positive.any() else 0.0)
            assert (blocks[variant].loc[lgd_ep.isna(), "ecl"] == 0).all(), f"{estimator}/{variant}/{segment}: ECL > 0 where EAD x PD = 0."
        display_block = pd.DataFrame(columns).rename(index={"S2-S6": "S2-S6 (at risk)"})
        integrated_tables[(estimator, segment)] = display_block
        print(f"\n=== {segment[0]} | profile {segment[1]}  --  PD {ESTIMATOR_LABELS[estimator]} x LGD1, LGD2, LGD3 (prospective portfolio S2-S6) ===")
        display(display_block.style.format(formats, na_rep="-"))
        n_s7 = int(((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & is_s7).sum())
        print(f"(Not in the lines above: {n_s7:,} wallets already in S7 at valuation, Section 7.2.)")
        for variant in MAIN_VARIANTS:
            rng = ranges[(estimator, variant)].loc[segment]
            print(
                f"{VARIANT_LABELS[variant]}: ECL of S2-S6 with the PD interval of the state: low {rng['ecl_s2_s6_low']:,.2f}  point {rng['ecl_s2_s6_point']:,.2f}  high {rng['ecl_s2_s6_high']:,.2f} USD   "
                f"(ECL/EAD {1e4 * rng['ecl_s2_s6_low'] / rng['ead_s2_s6']:.3f} / {1e4 * rng['ecl_s2_s6_point'] / rng['ead_s2_s6']:.3f} / {1e4 * rng['ecl_s2_s6_high'] / rng['ead_s2_s6']:.3f} bp)"
            )  # fmt: skip
assert max(identity_errors) <= 1e-12, f"EAD x PD x LGD(EAD x PD-wtd) differs from the ECL (max relative error {max(identity_errors):.2e})."
print(f"\nIdentity asserted on every line of every table: EAD x PD30 (EAD-wtd) x LGD (EAD x PD-wtd) = ECL; max relative error {max(identity_errors):.2e}.")
lgd_weighting_gap = pd.DataFrame(
    {
        (segment_name(segment), VARIANT_LABELS[variant]): {
            "LGD EAD-wtd (%)": 100 * main_tables[("credibility", variant)].loc[(segment[0], segment[1], "S2-S6"), "lgd_mean"],
            **{f"LGD EAD x PD-wtd, {ESTIMATOR_LABELS[e]} (%)": 100 * ead_pd_weighted_lgd(valuation, lgd[variant], PD_ESTIMATORS[e]).loc[(segment[0], segment[1], "S2-S6")] for e in CREDIBILITY_ESTIMATORS},
        }
        for segment in SEGMENTS for variant in MAIN_VARIANTS
    }
).T  # fmt: skip
print("\nLGD of the S2-S6 subtotal under the two weightings (percent of the debt):")
display(lgd_weighting_gap.style.format("{:.4f}", na_rep="-"))

# %% [markdown]
# ### 7.2 Wallets already in `S7` at $t$
#
# A wallet is in `S7` on the snapshot of $t$ if its Health Factor on that snapshot is $\le 1$ **or** a `liquidationCall` dated $t-1$ hit it (the event is attached to the transition $t-1 \to t$; the calls dated $t$ itself are out of time). The second group has $HF > 1$ on the snapshot: the liquidation already restored it, so **its debt at $t$ is what remains after that liquidation** and its collateral is what remains of the position. These wallets are not part of the prospective risk of the chain (the event has already happened, $\mathrm{PD} = 1$ by definition): they are **not added to the `S2-S6` counts, EAD or ECL** of Sections 7.1 and 8, and are described here apart. The table is derived from the state and the Health Factor at $t$ of the valuation cohort (not from the trigger columns of the cohort file): for each segment the number of wallets, their debt and collateral at $t$, how many have $HF \le 1$ on the snapshot versus how many are there only because of a call dated $t-1$, and how many hold less collateral than debt, with the uncovered amount $\sum_w (D_w - C_w)^+$.
#
# **What the notebook assumes for them.** $\mathrm{PD}_w = 1$ and $HF_{entry,w} = \min(1, HF_{observed,w})$: a wallet with $HF \le 1$ enters at its observed $HF$, and a wallet that was already liquidated (HF above 1 on the snapshot) enters at 1. The ECL of the `S7` line of the exports (`state = "S7"`) uses those two assumptions with the debt of the snapshot of $t$ as exposure.

# %%
s7_wallets = valuation.loc[is_s7]
s7_rows = []
for segment in SEGMENTS:
    seg = s7_wallets.loc[(s7_wallets["scenario"] == segment[0]) & (s7_wallets["profile"] == segment[1])]
    at_or_below_1 = seg["health_factor"] <= 1.0
    only_call = ~at_or_below_1  # in S7 only because of a liquidationCall dated t-1: HF > 1 on the snapshot, already liquidated
    gap = (seg["total_debt_usd"] - seg["total_collateral_usd"]).clip(lower=0.0)
    under = seg["total_collateral_usd"] < seg["total_debt_usd"]
    s7_rows.append(
        {"scenario": segment[0], "profile": segment[1], "n": len(seg), "debt_at_t_usd": seg["total_debt_usd"].sum(), "collateral_at_t_usd": seg["total_collateral_usd"].sum(),
         "n_hf_le_1_on_snapshot_t": int(at_or_below_1.sum()), "debt_hf_le_1_usd": seg.loc[at_or_below_1, "total_debt_usd"].sum(),
         "n_only_liquidation_call_tm1": int(only_call.sum()), "debt_remaining_after_liquidation_usd": seg.loc[only_call, "total_debt_usd"].sum(),
         "n_collateral_lt_debt": int(under.sum()), "uncovered_usd": gap.sum(),
         "n_collateral_lt_debt_hf_le_1": int((under & at_or_below_1).sum()), "uncovered_hf_le_1_usd": gap[at_or_below_1].sum(),
         "n_collateral_lt_debt_liq_only": int((under & only_call).sum()), "uncovered_liq_only_usd": gap[only_call].sum()}
    )  # fmt: skip
s7_at_valuation = pd.DataFrame(s7_rows)
assert (s7_at_valuation["n_hf_le_1_on_snapshot_t"] + s7_at_valuation["n_only_liquidation_call_tm1"] == s7_at_valuation["n"]).all()
assert np.isclose(s7_at_valuation["debt_at_t_usd"].sum(), valuation.loc[is_s7, "total_debt_usd"].sum())
for estimator in CREDIBILITY_ESTIMATORS:  # the S7 line of the main tables is exactly this set of wallets, apart from the prospective totals
    for variant in MAIN_VARIANTS:
        table = main_tables[(estimator, variant)]
        assert int(table.xs("S7", level="state")["n"].sum()) == int(s7_at_valuation["n"].sum())
        assert np.isclose(table.xs("S7", level="state")["ead"].sum(), s7_at_valuation["debt_at_t_usd"].sum())
print("Wallets already in S7 on the snapshot of t, apart from the prospective S2-S6 totals (PD = 1, HF_entry = min(1, HF observed)):")
display(s7_at_valuation.set_index(["scenario", "profile"]).T.style.format("{:,.2f}", subset=pd.IndexSlice[[c for c in s7_at_valuation.columns if c.endswith("_usd")], :]))
print(
    "Notebook assumption for these wallets: PD = 1 and HF_entry = min(1, HF observed on the snapshot of t); the exposure is the debt of the snapshot of t "
    "(for a wallet that was already liquidated on t-1 it is the debt that remains after that liquidation)."
)

# %% [markdown]
# **Definitions of the S7 line and of the totals.** In Sections 8 and 10 the table line `S2-S6` is the prospective portfolio; the line `S7` is the set of Section 7.2 and the line `ALL` is kept in the exports only as the sum of both (the exported rows are unchanged). The prospective loss rates of the notebook are always those of `S2-S6`.

# %%


def check_variant_ecl(variants: list[str]) -> None:
    """Identities and bounds of the ECL of the given variants (empirical PD); fills ``wallet_ecl`` with their wallet-level ECL."""
    for variant in variants:
        table = variant_tables[variant]
        states = table.loc[table.index.get_level_values("state").isin(TRANSIENT_STATES + ["S7"])]
        present = states["ead"] > 0
        recomputed = (states["ead"] * states["pd30"] * states["lgd_mean"]).where(present, 0.0)
        assert np.allclose(states["ecl"], recomputed, rtol=1e-9, atol=1e-6), f"{variant}: ECL != EAD x PD x LGD on a state row."
        assert (table["ecl"] >= -1e-9).all() and (table["ecl"] <= table["ead"] + 1e-6).all(), f"{variant}: ECL outside [0, EAD]."
    for variant in variants:
        wallet_ecl[variant] = valuation["total_debt_usd"].to_numpy() * valuation["pd_point"].to_numpy() * lgd[variant]
        values = wallet_ecl[variant]
        assert (values >= -1e-9).all() and (values <= valuation["total_debt_usd"].to_numpy() + 1e-6).all(), f"{variant}: a wallet has ECL outside [0, EAD]."
        assert abs(values.sum() - variant_tables[variant].xs("ALL", level="state")["ecl"].sum()) < 1e-6 * max(1.0, values.sum())
    print(f"\nAssertions passed ({', '.join(variants)}): ECL = EAD x PD x LGD in every state row; 0 <= ECL_w <= EAD_w for every wallet.")


wallet_ecl_main: dict[tuple[str, str], np.ndarray] = {}  # wallet-level ECL of every (PD estimator, LGD alternative) of the main results


def check_main_tables() -> None:
    """The same identities for the main results of both PD estimators; fills ``wallet_ecl_main``."""
    for (estimator, variant), table in main_tables.items():
        column = PD_ESTIMATORS[estimator]
        states = table.loc[table.index.get_level_values("state").isin(TRANSIENT_STATES + ["S7"])]
        present = states["ead"] > 0
        recomputed = (states["ead"] * states["pd30"] * states["lgd_mean"]).where(present, 0.0)
        assert np.allclose(states["ecl"], recomputed, rtol=1e-9, atol=1e-6), f"{estimator}/{variant}: ECL != EAD x PD x LGD on a state row."
        assert (table["ecl"] >= -1e-9).all() and (table["ecl"] <= table["ead"] + 1e-6).all(), f"{estimator}/{variant}: ECL outside [0, EAD]."
        assert table["pd30"].dropna().between(0, 1).all() and table["lgd_mean"].dropna().between(0, 1).all()
        wallet = valuation["total_debt_usd"].to_numpy() * valuation[column].to_numpy() * lgd[variant]
        assert (wallet >= -1e-9).all() and (wallet <= valuation["total_debt_usd"].to_numpy() + 1e-6).all(), f"{estimator}/{variant}: a wallet has ECL outside [0, EAD]."
        assert abs(wallet.sum() - table.xs("ALL", level="state")["ecl"].sum()) < 1e-6 * max(1.0, wallet.sum())
        wallet_ecl_main[(estimator, variant)] = wallet
    print(f"Assertions passed for the {len(main_tables)} main tables ({', '.join(PD_ESTIMATORS)} x {', '.join(VARIANT_LABELS[v] for v in MAIN_LGD_VARIANTS)}).")


check_variant_ecl(MAIN_LGD_VARIANTS)
check_main_tables()

# %% [markdown]
# ## 8. Main results: PD estimator $\times$ LGD alternative
#
# ### 8.1 Complete table
#
# For each scenario $\times$ profile, the three PD estimators (empirical; credibility with common $k$, `credibility`; credibility with the wallets as periods, `credibility_wallets`) crossed with the three LGD alternatives (LGD1, LGD2, LGD3): EAD, PD30 (EAD-weighted), EAD-weighted LGD, share of wallets with $\mathrm{LGD} > 0$, ECL (USD) and ECL/EAD (basis points of the EAD of the line). The line shown is the **prospective `S2-S6` portfolio** (the wallets whose arrival at `S7` within 30 days is still uncertain); the wallets already in `S7` at $t$ are described apart in Section 7.2. The ECL/EAD of the table is a **30-day** loss rate and is not annualised. An empirical PD of 0 in every state (baseline B) is a placeholder of the sample, not an estimate (Section 4.2).

# %%
def main_results_table(line: str) -> pd.DataFrame:
    """Scenario x profile x PD estimator x LGD alternative: EAD, PD30, EAD-weighted LGD, share LGD > 0, ECL and ECL/EAD of one table line."""
    rows = []
    for segment in SEGMENTS:
        for estimator in PD_ESTIMATORS:
            for variant in MAIN_VARIANTS:
                cell = main_tables[(estimator, variant)].loc[(segment[0], segment[1], line)]
                rows.append(
                    {"segment": segment_name(segment), "PD estimator": estimator, "LGD": VARIANT_LABELS[variant], "n": int(cell["n"]),
                     "EAD (USD)": cell["ead"], "PD30 (EAD-wtd)": cell["pd30"], "LGD (EAD-wtd)": cell["lgd_mean"],
                     "share LGD > 0 (%)": 100 * cell["share_lgd_positive"], "ECL (USD)": cell["ecl"], "ECL/EAD (bp)": 1e4 * cell["ecl_over_ead"]}
                )  # fmt: skip
    return pd.DataFrame(rows).set_index(["segment", "PD estimator", "LGD"])


MAIN_FORMATS = {
    "EAD (USD)": "{:,.0f}", "PD30 (EAD-wtd)": "{:.4f}", "LGD (EAD-wtd)": "{:.4%}", "share LGD > 0 (%)": "{:.1f}",
    "ECL (USD)": "{:,.2f}", "ECL/EAD (bp)": "{:.3f}",
}  # fmt: skip
main_s2s6 = main_results_table("S2-S6")
print("S2-S6 portfolio (prospective), every PD estimator x LGD alternative (30-day loss rates):")
display(main_s2s6.style.format(MAIN_FORMATS, na_rep="-"))

# %% [markdown]
# ### 8.2 Headline: PD$_{cred}$ (two estimators) $\times$ {LGD1, LGD2, LGD3}
#
# The credibility PD against the three LGD alternatives, one column per scenario $\times$ profile and **one block per credibility estimator**: total ECL of `S2-S6` (USD), ECL/EAD (bp, a 30-day loss rate) and the EAD of the portfolio. The figure repeats the ECL/EAD of the two credibility estimators (red: common $k$; blue: wallets as periods) with the empirical PD (grey) behind them. **Reading rule for a sample run:** the figures are not estimates (Section 0, assumption 9).

# %%
def comparison_matrix(
    metric: str, line: str, variants: list[str], labels: dict[str, str], scale: float = 1.0, tables: dict | None = None
) -> pd.DataFrame:
    """Variants x segments matrix of a metric of one table line (rows named with ``labels``, else the internal code).

    ``tables`` maps a variant to its aggregate table; the default is ``variant_tables`` (empirical PD).
    """
    tables = variant_tables if tables is None else tables
    data = {
        segment_name(segment): [scale * tables[v].loc[(segment[0], segment[1], line), metric] for v in variants]
        for segment in SEGMENTS
    }
    return pd.DataFrame(data, index=[labels.get(v, v) for v in variants]).rename_axis("variant")


cred_tables_by_estimator = {estimator: {variant: main_tables[(estimator, variant)] for variant in MAIN_LGD_VARIANTS} for estimator in CREDIBILITY_ESTIMATORS}
for estimator in CREDIBILITY_ESTIMATORS:
    cred_tables_est = cred_tables_by_estimator[estimator]
    print(f"\n##### PD {ESTIMATOR_LABELS[estimator]}: total ECL of the S2-S6 portfolio (USD):")
    display(comparison_matrix("ecl", "S2-S6", MAIN_VARIANTS, VARIANT_LABELS, tables=cred_tables_est).style.format("{:,.0f}"))
    print(f"PD {ESTIMATOR_LABELS[estimator]}: ECL/EAD of the S2-S6 portfolio (bp, 30-day loss rate):")
    display(comparison_matrix("ecl_over_ead", "S2-S6", MAIN_VARIANTS, VARIANT_LABELS, scale=1e4, tables=cred_tables_est).style.format("{:.3f}"))
print("\nEAD of the S2-S6 portfolio (USD): " + ", ".join(f"{segment_name(s)} = {cred_tables_by_estimator['credibility']['V1'].loc[(s[0], s[1], 'S2-S6'), 'ead']:,.0f}" for s in SEGMENTS))

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
for ax, segment in zip(axes.ravel(), SEGMENTS):
    ypos = np.arange(len(MAIN_VARIANTS))[::-1]
    bars = [("credibility", "#c0392b", "PD credibility, common k", 0.27), ("credibility_wallets", "#1f77b4", "PD credibility, wallets as periods", 0.0), ("empirical", "#9aa5b1", "PD empirical", -0.27)]
    series = {}
    for estimator, color, label, offset in bars:
        series[estimator] = [1e4 * main_tables[(estimator, v)].loc[(segment[0], segment[1], "S2-S6"), "ecl_over_ead"] for v in MAIN_VARIANTS]
        ax.barh(ypos + offset, series[estimator], 0.25, color=color, label=label)
    ax.set_yticks(ypos)
    ax.set_yticklabels([VARIANT_LABELS[v] for v in MAIN_VARIANTS])
    ax.set_title(segment_name(segment))
    ax.set_xlabel("ECL/EAD of S2-S6 (bp, 30 days)")
    ax.set_xlim(left=0, right=max(max(max(values) for values in series.values()), 1e-3) * 1.1)
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("ECL/EAD of S2-S6 by LGD alternative: credibility PD (common k red, wallets as periods blue) and empirical PD (grey)", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 8.3 Decomposition: from LGD1 to LGD3
#
# Two paths lead from LGD1 to LGD3 (Part 2 introduction): **(i)** LGD1 $\to$ LGD2 $\to$ LGD3 (second Jensen under the unconditional law, then the conditioning on the volatility of the valuation date), and **(ii)** LGD1 $\to$ LGD1-cond $\to$ LGD3 (the conditioning at the plug-in level, then the second Jensen under the conditional law). The tables give the EAD-weighted LGD of `S2-S6` (percentage points of the debt, independent of the PD) and the ECL/EAD of `S2-S6` (bp) with each credibility estimator, with the four steps and the total; both paths must add up to $\mathrm{LGD3} - \mathrm{LGD1}$ (asserted).

# %%
DECOMPOSITION_COLUMNS = {
    "Jensen (LGD2 - LGD1)": ("V1t", "V1"), "conditioning + Jensen-cond (LGD3 - LGD2)": ("V7t", "V1t"),
    "conditioning at plug-in (LGD1-cond - LGD1)": ("V1c", "V1"), "Jensen-cond (LGD3 - LGD1-cond)": ("V7t", "V1c"), "total (LGD3 - LGD1)": ("V7t", "V1"),
}  # fmt: skip


def decomposition_table(metric: str, scale: float, estimator: str = "credibility") -> pd.DataFrame:
    """LGD1, LGD1-cond, LGD2, LGD3 and their steps for every segment (S2-S6 line, PD of the given credibility estimator)."""
    tables = cred_tables_by_estimator[estimator]
    rows = []
    for segment in SEGMENTS:
        level = {v: scale * tables[v].loc[(segment[0], segment[1], "S2-S6"), metric] for v in MAIN_LGD_VARIANTS}
        row = {"segment": segment_name(segment), **{VARIANT_LABELS[v]: level[v] for v in ["V1", "V1c", "V1t", "V7t"]}}
        row.update({name: level[a] - level[b] for name, (a, b) in DECOMPOSITION_COLUMNS.items()})
        steps_i = row["Jensen (LGD2 - LGD1)"] + row["conditioning + Jensen-cond (LGD3 - LGD2)"]
        steps_ii = row["conditioning at plug-in (LGD1-cond - LGD1)"] + row["Jensen-cond (LGD3 - LGD1-cond)"]
        assert abs(steps_i - row["total (LGD3 - LGD1)"]) <= 1e-12 * max(1.0, scale) and abs(steps_ii - row["total (LGD3 - LGD1)"]) <= 1e-12 * max(1.0, scale), "The two paths do not add up."
        rows.append(row)
    return pd.DataFrame(rows).set_index("segment")


decomposition_lgd = decomposition_table("lgd_mean", 100.0)
print("EAD-weighted LGD of the S2-S6 portfolio (%) and its steps (percentage points; independent of the PD estimator):")
display(decomposition_lgd.style.format("{:+.3f}", subset=list(DECOMPOSITION_COLUMNS)).format("{:.3f}", subset=["LGD1", "LGD1-cond", "LGD2", "LGD3"]))
for estimator in CREDIBILITY_ESTIMATORS:
    decomposition_bp = decomposition_table("ecl_over_ead", 1e4, estimator)
    print(f"\nECL/EAD of the S2-S6 portfolio with the PD {ESTIMATOR_LABELS[estimator]} (bp) and its steps:")
    display(decomposition_bp.style.format("{:+.3f}", subset=list(DECOMPOSITION_COLUMNS)).format("{:.3f}", subset=["LGD1", "LGD1-cond", "LGD2", "LGD3"]))
print("Both paths add up to LGD3 - LGD1 in every segment, for both estimators (asserted).")

# %% [markdown]
# ### 8.4 LGD3-$\tau$: the GARCH term structure weighted by the time to the event
#
# LGD3 prices the loss at the volatility of the **day after $t$**, $\sigma_{t+1}$, whereas the event can happen at any day $\tau = 1, \dots, 30$ of the horizon. LGD3-$\tau$ computes **the LGD of each day $\tau$ with the volatility $\sigma_{t+\tau}$ of that day and only then weights the daily LGDs** by the probability that the event happens on that day; the volatilities are never averaged before the LGD is computed (the LGD is convex in the shock, so the LGD of the average volatility would understate the average of the LGDs).
#
# 1. **First-passage distribution.** With `S7` absorbing, the probability that a wallet that starts in state $i$ reaches `S7` for the first time on day $\tau$ is $f_i(\tau) = [\mathbf{P}_{cred}^{\tau}]_{i,S7} - [\mathbf{P}_{cred}^{\tau-1}]_{i,S7}$, with $\sum_{\tau=1}^{30} f_i(\tau) = \mathrm{PD}^{cred}_i$ (asserted). The chain is that of each credibility estimator, so there is one set of weights per estimator. Given that the event happens within the 30 days, the day is distributed with the **conditional pmf** $w_i(\tau) = f_i(\tau)/\mathrm{PD}_i$, whose weights **sum to 1 for every state** (asserted, the maximum deviation is printed). If the 30-day PD of a state were 0 there would be no event to place; the code then puts all the weight on $\tau = 1$ (so the wallet keeps LGD3) and the number of such states is printed (none in the current exports).
# 2. **GARCH variance term structure.** $E[\sigma^2_{t+\tau}] = \sigma^2_{LR} + (\alpha+\beta)^{\tau-1}(\sigma^2_{t+1} - \sigma^2_{LR})$, with $\sigma_{LR}$ and $\alpha+\beta$ from the parameter file; the volatility of day $\tau$ is the square root of that expectation (an approximation: the expectation of the variance, not of the volatility).
# 3. **Residual quantiles.** The standardised-residual quantiles are backed out from the `garch_evt` nodes: $z_k(u) = (-\ln(1 - \tilde s_k(u)) - \mu_{t+1})/\sigma_{t+1}$ (asserted to reproduce the nodes, to lie above the conditional VaR quantile and to increase along the tail). The conditional price shock of day $\tau$ is $1 - \exp\{-[\mu_{t+1} + \sigma_{t+\tau}\, z_k(u)]\}$ (the mean is kept at $\mu_{t+1}$, constant in the model).
# 4. **LGD3-$\tau$ of a wallet** in state $i$: $\sum_{\tau=1}^{30} w_i(\tau)\, \mathrm{LGD3}(\sigma_{t+\tau})$, with $\mathrm{LGD3}(\sigma_{t+\tau})$ the tail-averaged LGD (`lgd_tail_average`) evaluated on the shocks of day $\tau$. For $\tau = 1$ it is LGD3 (asserted). Wallets already in `S7` keep LGD3 (the event has happened).
#
# **It is still an approximation.** The volatility forecast $\sigma_{t+\tau}$ is the forecast of day $\tau$ given the information at $t$, **not the volatility conditional on the liquidation happening that day**: a day on which a wallet is liquidated is, by construction, a day with a large collateral move, and that conditional volatility is higher than the forecast. LGD3-$\tau$ corrects the *timing* of the loss (the next-day volatility is applied to an event that the chain places inside the horizon) and not the selection of the event day. It uses the same comonotonic coupling and parameters as LGD3, is shown for both credibility estimators and is exported in Section 10.3 (`ecl_lgd3_tau_not_for_prod.csv`). If $\sigma_{t+1} > \sigma_{LR}$ the term structure decays towards the long-run level and LGD3-$\tau$ is *below* LGD3 (LGD3 over-states a loss that happens later); if $\sigma_{t+1} < \sigma_{LR}$ it is above.

# %%
LGD3_TAUS = np.arange(1, HORIZON_DAYS + 1)


def first_passage_pmf(daily: np.ndarray, horizon: int = HORIZON_DAYS) -> np.ndarray:
    """f_i(tau) = P^tau[i, S7] - P^(tau-1)[i, S7] for tau = 1..horizon, shape (N_STATES, horizon) (S7 absorbing: first-passage pmf)."""
    cumulative = np.empty((N_STATES, horizon + 1))
    power = np.eye(N_STATES)
    cumulative[:, 0] = power[:, S7_IDX]
    for tau in range(1, horizon + 1):
        power = power @ daily
        cumulative[:, tau] = power[:, S7_IDX]
    return np.diff(cumulative, axis=1)


def garch_sigma_path(sigma_next: float, sigma_lr: float, persistence: float, horizon: int = HORIZON_DAYS) -> np.ndarray:
    """sqrt(E[sigma^2_{t+tau}]) for tau = 1..horizon with E[sigma^2_{t+tau}] = sigma_LR^2 + (alpha + beta)^(tau-1) (sigma_{t+1}^2 - sigma_LR^2)."""
    taus = np.arange(1, horizon + 1)
    variance = sigma_lr**2 + persistence ** (taus - 1) * (sigma_next**2 - sigma_lr**2)
    assert (variance > 0).all(), "Non-positive variance forecast."
    return np.sqrt(variance)


# ---- shocks of every asset and day: residual quantiles backed out from the nodes, scaled by sigma_{t+tau} -----------
price_shock_paths: dict[tuple[str, str], np.ndarray] = {}
sigma_paths: dict[tuple[str, str], np.ndarray] = {}
for scenario in SCENARIOS:
    for asset in ["ETH", "BTC", "UNI", "LINK"]:
        prow = garch_params.loc[(garch_params["scenario"] == scenario) & (garch_params["asset"] == asset)].iloc[0]
        nodes = garch_nodes[scenario][COLLATERAL_GROUPS.index(ASSET_GROUP[asset])]
        z = (-np.log1p(-nodes) - prow["mu_next"]) / prow["sigma_next"]
        assert np.abs(-np.expm1(-(prow["mu_next"] + prow["sigma_next"] * z)) - nodes).max() <= 1e-12, f"{scenario}/{asset}: z does not reproduce the nodes."
        assert (np.diff(z) >= -1e-9).all(), f"{scenario}/{asset}: residual quantiles decrease along the tail."
        assert z.min() >= (prow["var99_cond"] - prow["mu_next"]) / prow["sigma_next"] - 1e-9, f"{scenario}/{asset}: z below the conditional VaR quantile."
        sigma_tau = garch_sigma_path(prow["sigma_next"], prow["sigma_lr_daily"], prow["persistence"])
        assert abs(sigma_tau[0] - prow["sigma_next"]) <= 1e-12
        sigma_paths[(scenario, asset)] = sigma_tau
        price_shock_paths[(scenario, asset)] = -np.expm1(-(prow["mu_next"] + sigma_tau[:, None] * z[None, :]))  # (30, n_nodes)
        assert np.abs(price_shock_paths[(scenario, asset)][0] - nodes).max() <= 1e-12, f"{scenario}/{asset}: tau = 1 does not reproduce the nodes."
n_garch_nodes = next(iter(garch_nodes.values())).shape[1]

# ---- LGD3 evaluated at the volatility of every day tau, wallet by wallet ------------------------------------------
lgd_by_tau = np.empty((len(valuation), HORIZON_DAYS))
for tau_idx in range(HORIZON_DAYS):
    matrices = {
        scenario: np.vstack(
            [price_shock_paths[(scenario, GROUP_ASSET[group])][tau_idx] if GROUP_ASSET[group] else np.zeros(n_garch_nodes) for group in COLLATERAL_GROUPS]
        )
        for scenario in SCENARIOS
    }
    lgd_by_tau[:, tau_idx] = lgd_tail_average(hf_entry_v1, lt_w, lb_w, collateral_retention_nodes(valuation, matrices))
assert np.abs(lgd_by_tau[:, 0] - lgd["V7t"]).max() <= 1e-12, "LGD3 at tau = 1 must be LGD3."
assert np.isfinite(lgd_by_tau).all() and (lgd_by_tau >= 0).all() and (lgd_by_tau <= 1 + 1e-12).all()

# ---- first-passage weights of each credibility chain and LGD3-tau ---------------------------------------------------
def conditional_first_passage_weights(first_passage_row: np.ndarray) -> tuple[np.ndarray, bool]:
    """w(tau) = f(tau) / sum_tau f(tau): the day of the event given arrival within the horizon (sums to 1).

    If the 30-day PD of the state is 0 there is no event to place: all the weight goes to tau = 1 (the wallet keeps LGD3) and the flag is True.
    """
    total = float(first_passage_row.sum())
    if total > 0:
        return first_passage_row / total, False
    return np.eye(1, len(first_passage_row), 0)[0], True


first_passage_by_estimator: dict[str, dict[tuple[str, str], np.ndarray]] = {}
lgd3_tau_by_estimator: dict[str, np.ndarray] = {}
hit_day_by_estimator: dict[str, np.ndarray] = {}  # E[tau | event within 30 days] of the state of each wallet
weight_sum_errors: list[float] = []
zero_pd_cells: list[tuple[str, tuple[str, str], str]] = []
for estimator in CREDIBILITY_ESTIMATORS:
    chain = CREDIBILITY_SEGMENTS[estimator]
    first_passage = {segment: first_passage_pmf(chain[segment]["P"].to_numpy()) for segment in SEGMENTS}
    lgd3_tau_est = lgd["V7t"].copy()  # the wallets already in S7 keep LGD3
    hit_day = np.full(len(valuation), np.nan)
    for segment in SEGMENTS:
        f = first_passage[segment]
        assert (f >= -1e-15).all(), f"{estimator}/{segment}: negative first-passage probability."
        assert np.abs(f[TRANSIENT_IDX].sum(axis=1) - chain[segment]["P30"].to_numpy()[TRANSIENT_IDX, S7_IDX]).max() <= 1e-12, f"{estimator}/{segment}: sum of f_i(tau) != PD_i."
        for state in TRANSIENT_STATES:
            mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & (valuation["state"] == state)).to_numpy()
            weights, degenerate = conditional_first_passage_weights(f[STATE_INDEX[state]])
            weight_sum_errors.append(abs(float(weights.sum()) - 1.0))
            if degenerate:
                zero_pd_cells.append((estimator, segment, state))
            lgd3_tau_est[mask] = lgd_by_tau[mask] @ weights  # the LGD of each day first, the weighted mean over the days afterwards
            hit_day[mask] = float((LGD3_TAUS * weights).sum())
    assert np.isfinite(lgd3_tau_est).all() and (lgd3_tau_est >= 0).all() and (lgd3_tau_est <= 1 + 1e-12).all()
    assert np.isnan(hit_day[is_s7]).all() and np.isfinite(hit_day[~is_s7]).all()
    first_passage_by_estimator[estimator], lgd3_tau_by_estimator[estimator], hit_day_by_estimator[estimator] = first_passage, lgd3_tau_est, hit_day
assert max(weight_sum_errors) <= 1e-12, f"The conditional first-passage weights do not sum to 1 (max deviation {max(weight_sum_errors):.2e})."
print(
    "LGD3-tau assertions passed: sum_tau f_i(tau) = PD_i, z reproduces the nodes, tau = 1 reproduces LGD3, 0 <= LGD3-tau <= 1, "
    f"conditional weights sum to 1 in every state (max |sum - 1| = {max(weight_sum_errors):.1e}); states with a 30-day PD of 0: {len(zero_pd_cells)}."
)

tau_tables = {estimator: aggregate_variant(valuation, lgd3_tau_by_estimator[estimator], PD_ESTIMATORS[estimator]) for estimator in CREDIBILITY_ESTIMATORS}
tau_rows = []
for estimator in CREDIBILITY_ESTIMATORS:
    for segment in SEGMENTS:
        base = main_tables[(estimator, "V7t")].loc[(segment[0], segment[1], "S2-S6")]
        sens = tau_tables[estimator].loc[(segment[0], segment[1], "S2-S6")]
        mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy() & ~is_s7
        weight = valuation["total_debt_usd"].to_numpy() * valuation[PD_ESTIMATORS[estimator]].to_numpy()
        tau_rows.append(
            {"PD estimator": ESTIMATOR_LABELS[estimator], "segment": segment_name(segment),
             "LGD3 (EAD-wtd, %)": 100 * base["lgd_mean"], "LGD3-tau (EAD-wtd, %)": 100 * sens["lgd_mean"],
             "ratio LGD": sens["lgd_mean"] / base["lgd_mean"] if base["lgd_mean"] > 0 else np.nan,
             "ECL/EAD LGD3 (bp)": 1e4 * base["ecl_over_ead"], "ECL/EAD LGD3-tau (bp)": 1e4 * sens["ecl_over_ead"],
             "ratio ECL": sens["ecl_over_ead"] / base["ecl_over_ead"] if base["ecl_over_ead"] > 0 else np.nan,
             "mean day of the event (ECL-wtd)": float((weight[mask] * hit_day_by_estimator[estimator][mask]).sum() / weight[mask].sum())}
        )  # fmt: skip
print("LGD3 versus LGD3-tau, S2-S6 portfolio, for each credibility estimator (30-day loss rates):")
display(pd.DataFrame(tau_rows).set_index(["PD estimator", "segment"]).style.format("{:.3f}", na_rep="-"))

print("\nMean day of the first passage to S7 given an event within 30 days, by starting state:")
display(
    pd.concat(
        {
            ESTIMATOR_LABELS[estimator]: pd.DataFrame(
                {segment_name(s): [float((LGD3_TAUS * first_passage_by_estimator[estimator][s][STATE_INDEX[st]]).sum() / first_passage_by_estimator[estimator][s][STATE_INDEX[st]].sum()) for st in TRANSIENT_STATES] for s in SEGMENTS},
                index=TRANSIENT_STATES,
            )
            for estimator in CREDIBILITY_ESTIMATORS
        },
        axis=1,
    ).style.format("{:.1f}")
)
print("\nGARCH volatility term structure sigma_{t+tau} / sigma_{t+1} (the long-run level is sigma_LR / sigma_{t+1}):")
display(
    pd.DataFrame(
        {(scenario.split("_")[0], asset): [sigma_paths[(scenario, asset)][tau - 1] / sigma_paths[(scenario, asset)][0] for tau in (1, 5, 15, 30)] + [
            float(garch_params.loc[(garch_params["scenario"] == scenario) & (garch_params["asset"] == asset), "sigma_lr_daily"].iloc[0] / sigma_paths[(scenario, asset)][0])]
         for scenario in SCENARIOS for asset in ["ETH", "BTC", "UNI", "LINK"]},
        index=["tau = 1", "tau = 5", "tau = 15", "tau = 30", "long run"],
    ).T.style.format("{:.3f}")
)  # fmt: skip

# %% [markdown]
# ### 8.5 The two credibility estimators side by side
#
# Both credibility estimators are main estimators and every table of Sections 7 and 8.1-8.4 is shown for each. This subsection puts them next to each other on the ECL/EAD (bp, 30-day loss rate) of the prospective `S2-S6` portfolio, with the same three LGD alternatives, and reads the ratio of the wallets estimator to the common-$k$ one. The LGD of a wallet does not depend on the PD, so only the PD column changes between the two blocks; the exposure, the LGD and the share of wallets with $\mathrm{LGD} > 0$ are identical (asserted), and the PD of every state row is the PD30 of the table of Section 4.2 or 4.2.1 (asserted).

# %%
for variant in MAIN_LGD_VARIANTS:
    reference, other = main_tables[("credibility", variant)], main_tables[("credibility_wallets", variant)]
    assert np.array_equal(reference["n"].to_numpy(), other["n"].to_numpy()) and np.allclose(reference["ead"], other["ead"], rtol=1e-12, atol=1e-6)
    assert np.allclose(reference["lgd_mean"], other["lgd_mean"], rtol=1e-12, atol=0.0, equal_nan=True)
    assert np.allclose(reference["share_lgd_positive"], other["share_lgd_positive"], rtol=0.0, atol=1e-15, equal_nan=True)
    for estimator in CREDIBILITY_ESTIMATORS:
        for segment in SEGMENTS:
            expected = CREDIBILITY_SEGMENTS[estimator][segment]["table"]["pd30_cred"]
            for state in TRANSIENT_STATES:
                cell = main_tables[(estimator, variant)].loc[(segment[0], segment[1], state)]
                if cell["n"] > 0:
                    assert abs(cell["pd30"] - expected[state]) <= 1e-12, f"{estimator}/{segment}/{state}: pd30 differs from the PD of its estimator."
print("Same exposure, LGD and share of wallets with LGD > 0 under both credibility estimators; the PD of every state row is the PD30 of its own table (asserted).")

row_index = pd.MultiIndex.from_product([list(PD_ESTIMATORS), [VARIANT_LABELS[v] for v in MAIN_VARIANTS]], names=["PD estimator", "LGD"])
estimator_bp_table = pd.DataFrame(
    {
        segment_name(s): [1e4 * float(main_tables[(e, v)].loc[(s[0], s[1], "S2-S6"), "ecl_over_ead"]) for e in PD_ESTIMATORS for v in MAIN_VARIANTS]
        for s in SEGMENTS
    },
    index=row_index,
)  # fmt: skip
print("ECL/EAD (bp) of the S2-S6 portfolio by PD estimator x LGD alternative:")
display(estimator_bp_table.style.format("{:.3f}"))
ratio_wallets_to_common = pd.DataFrame(
    {
        column: [
            estimator_bp_table.loc[("credibility_wallets", VARIANT_LABELS[v]), column] / estimator_bp_table.loc[("credibility", VARIANT_LABELS[v]), column]
            if estimator_bp_table.loc[("credibility", VARIANT_LABELS[v]), column] > 0 else np.nan
            for v in MAIN_VARIANTS
        ]
        for column in SEGMENT_LABELS
    },
    index=[VARIANT_LABELS[v] for v in MAIN_VARIANTS],
)  # fmt: skip
print("\nRatio of the ECL/EAD with the wallets-as-periods PD to the one with the common-k PD (same LGD; empty = common-k ECL of 0):")
display(ratio_wallets_to_common.style.format("{:.2f}", na_rep="-"))

# %% [markdown]
# **Reading of 8.5 (structure; the numbers come from the full run).** The two estimators change only the transient rows of the chain, so the ordering of the three LGD alternatives and every statement about the LGD (Sections 6 and 9) hold under either estimator; what the tables above show is how much the **PD** moves the loss rate and whether a conclusion that rests on the PD is the same under both. The ratio is largest where the wallets estimator gives a much larger credibility factor $Z$ to a thin row than the common $k$ does (stress B), and close to 1 where both give the data a large weight (A, where the rows that carry the `S7` hazard have a large $n$). In Section 9, hypothesis H1 (frequency) and the stress measure are compared under both estimators; hypothesis H2 (severity) rests on the LGD and does not depend on the PD estimator.

# %% [markdown]
# #### Sensitivity: ECL/EAD with the date-block bounds of the PD
#
# The wallet interval used above (Sections 4.2, 4.2.1 and 7.1) measures uncertainty **across wallets conditional on the market period that was observed**: every replicate redraws wallets inside the same 30 days, so the shocks those wallets share stay fixed. The date-block interval adds the **common component**. Notebook 02 (Section 17.8) runs a circular moving-block bootstrap over the 30 daily intervals of the calibration window $[t-30, t)$: a block is $L$ consecutive intervals, blocks are concatenated until 30 intervals are drawn, and a drawn day enters with every transition of that day, of every wallet and of the five collateral classes together. Each replicate recomputes the matrix and the PD$_{30}$. The file `markov_date_block_ci_not_for_prod.csv` carries the point, the date-block ends (percentiles 2.5% and 97.5%) and the wallet ends, by state `S2`-`S6`, for $L \in \{1, 3, 5\}$. In that file `k=3000` is the common-$k$ credibility PD of this notebook and `BS_wallets` is the wallets-as-periods one. The empirical rows are part of the file and are not used for the ECL below.
#
# **What is computed.** For the two credibility estimators and for LGD1, LGD2 and LGD3, the ECL/EAD of `S2`-`S6` in basis points at the point, at the wallet ends (the bounds already used in Section 7.1) and at the date-block ends for $L = 1, 3, 5$. The function and the convention are those of `ecl_from_pd_bounds`: every state is set to its low end at once, or to its high end at once. The LGD of each wallet stays the one of Sections 6.3-6.4. Before any ECL is computed, the cell checks that `pd30_point` equals the PD of this notebook and that the wallet ends equal the notebook's PD ends, state by state (tolerance $10^{-9}$). If a check fails, the cell stops and changes nothing.
#
# **Pre-registered reading.** Next to the wallet interval, without replacing it. The width ratio is the width of the date-block ECL/EAD range over the width of the wallet range, by segment, estimator and LGD. A ratio above 1 indicates that the wallet interval understates the uncertainty that comes from the common component.
#
# **Limits, fixed beforehand.** With 30 intervals there are 10 blocks of 3 and 6 of 5, so the interval is indicative. A replicate cannot produce a day more adverse than the days that were observed. Where the events are concentrated in one or two days, the replicate distribution is discrete. Putting every state at its end at once is a range obtained from the PD ends, not a confidence interval of the ECL. $L$ is not chosen; the three values are shown. The LGD is held fixed. LGD1-cond is not part of this sensitivity. The results are exported apart (`ecl_date_block_bounds_not_for_prod.csv`) and no table of this section, and no existing export, is changed.

# %%
DATE_BLOCK_CI_COLUMNS = [
    "scenario", "profile", "state", "estimator", "block_length", "pd30_point", "pd30_block_low", "pd30_block_high",
    "pd30_wallet_low", "pd30_wallet_high", "width_ratio", "n_replicates",
]  # fmt: skip
DATE_BLOCK_FILE_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
DATE_BLOCK_LENGTHS = (1, 3, 5)
DATE_BLOCK_STATES = ("S2", "S3", "S4", "S5", "S6")
DATE_BLOCK_PD_MAP = {"k=3000": "credibility", "BS_wallets": "credibility_wallets"}  # file estimator -> pd_estimator of this notebook
DATE_BLOCK_PD_ESTIMATORS = ("credibility", "credibility_wallets")
DATE_BLOCK_LGD_VARIANTS = ("V1", "V1t", "V7t")  # LGD1, LGD2, LGD3; the internal codes of the other exports
DATE_BLOCK_INTERVALS = ("wallet", "date_block")
DATE_BLOCK_ECL_COLUMNS = [
    "scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length",
    "ecl_over_ead_bp_low", "ecl_over_ead_bp_point", "ecl_over_ead_bp_high",
]  # fmt: skip


def validate_date_block_ci(table: pd.DataFrame) -> None:
    """Columns and value sets of the date-block PD export (notebook 02, Section 17.8). Wallet ends may be empty."""
    assert list(table.columns) == DATE_BLOCK_CI_COLUMNS, "Date-block export: unexpected columns."
    keys = ["scenario", "profile", "state", "estimator", "block_length"]
    assert table[keys].notna().all().all() and not table.duplicated(keys).any(), "Date-block export: missing or duplicated key."
    assert set(table["estimator"]) == set(DATE_BLOCK_FILE_ESTIMATORS), "Date-block export: unexpected estimator."
    assert set(table["block_length"]) == set(DATE_BLOCK_LENGTHS), "Date-block export: unexpected block length."
    assert set(table["state"]) == set(DATE_BLOCK_STATES), "Date-block export: unexpected state."
    assert (table["n_replicates"] > 0).all(), "Date-block export: n_replicates must be positive."
    block_cols = ["pd30_point", "pd30_block_low", "pd30_block_high"]
    assert table[block_cols].notna().all().all() and table[block_cols].ge(0).all().all() and table[block_cols].le(1).all().all(), "Date-block PD outside [0, 1]."
    assert (table["pd30_block_low"] <= table["pd30_point"] + 1e-12).all() and (table["pd30_point"] <= table["pd30_block_high"] + 1e-12).all(), "Date-block ends are out of order."
    present = table["pd30_wallet_low"].notna() & table["pd30_wallet_high"].notna()
    assert (table.loc[present, "pd30_wallet_low"] <= table.loc[present, "pd30_point"] + 1e-12).all()
    assert (table.loc[present, "pd30_point"] <= table.loc[present, "pd30_wallet_high"] + 1e-12).all()
    positive = present & table["width_ratio"].notna() & ((table["pd30_wallet_high"] - table["pd30_wallet_low"]) > 1e-15)
    recomputed = (table.loc[positive, "pd30_block_high"] - table.loc[positive, "pd30_block_low"]) / (table.loc[positive, "pd30_wallet_high"] - table.loc[positive, "pd30_wallet_low"])
    assert np.allclose(recomputed, table.loc[positive, "width_ratio"], rtol=0.0, atol=1e-9), "width_ratio is not the ratio of the PD widths."


def assert_date_block_matches_notebook_pd(date_block: pd.DataFrame, notebook_pd: pd.DataFrame, tolerance: float = 1e-9) -> None:
    """Stop if the date-block point or the wallet ends differ from the notebook PD. Nothing is adjusted.

    ``notebook_pd`` has columns ``scenario, profile, state, pd_estimator, pd_point, pd_low, pd_high``, with
    ``pd_estimator`` equal to ``credibility`` (file estimator ``k=3000``) or ``credibility_wallets`` (``BS_wallets``).
    Every state and every block length is compared. The empirical rows of the file are not compared.
    """
    required = {"scenario", "profile", "state", "pd_estimator", "pd_point", "pd_low", "pd_high"}
    assert required <= set(notebook_pd.columns), "notebook_pd lacks the PD columns."
    for file_estimator, pd_estimator in DATE_BLOCK_PD_MAP.items():
        block = date_block.loc[date_block["estimator"] == file_estimator, ["scenario", "profile", "state", "block_length", "pd30_point", "pd30_wallet_low", "pd30_wallet_high"]]
        ref = notebook_pd.loc[notebook_pd["pd_estimator"] == pd_estimator, ["scenario", "profile", "state", "pd_point", "pd_low", "pd_high"]]
        assert not block.duplicated(["scenario", "profile", "state", "block_length"]).any(), f"{file_estimator}: duplicated state."
        assert not ref.duplicated(["scenario", "profile", "state"]).any(), f"{pd_estimator}: duplicated notebook PD."
        expanded = ref.loc[ref.index.repeat(len(DATE_BLOCK_LENGTHS))].copy()
        expanded["block_length"] = np.tile(np.array(DATE_BLOCK_LENGTHS), len(ref))
        pair = expanded.merge(block, on=["scenario", "profile", "state", "block_length"], how="outer", indicator=True)
        assert (pair["_merge"] == "both").all(), f"{file_estimator}: the states or the block lengths do not match the notebook PD. Not adjusted."
        assert pair[["pd30_wallet_low", "pd30_wallet_high"]].notna().all().all(), f"{file_estimator}: a wallet end is empty. Not adjusted."
        gaps = {
            "pd30_point": (pair["pd30_point"] - pair["pd_point"]).abs(),
            "wallet low": (pair["pd30_wallet_low"] - pair["pd_low"]).abs(),
            "wallet high": (pair["pd30_wallet_high"] - pair["pd_high"]).abs(),
        }
        for name, gap in gaps.items():
            worst = pair.loc[gap.idxmax()]
            assert float(gap.max()) <= tolerance, (
                f"{file_estimator} / {worst['scenario']} / {worst['profile']} / {worst['state']} / L={int(worst['block_length'])}: "
                f"{name} differs from the notebook PD by {float(gap.max()):.3e} (tolerance {tolerance:.0e}). Not adjusted."
            )


def attach_pd_bound_columns(frame: pd.DataFrame, bounds: pd.DataFrame, low_column: str, high_column: str) -> pd.DataFrame:
    """Copy of ``frame`` with ``low_column`` and ``high_column`` looked up by scenario, profile and state.

    ``bounds`` has columns ``scenario, profile, state, pd_low, pd_high``. Wallets in ``S7`` are set to 1
    (the event has already happened). Every other state present in ``frame`` must appear in ``bounds``.
    ``frame`` is not modified.
    """
    assert low_column not in frame.columns and high_column not in frame.columns, "The bound columns are already on the frame."
    lookup = bounds[["scenario", "profile", "state", "pd_low", "pd_high"]].rename(columns={"pd_low": low_column, "pd_high": high_column})
    assert not lookup.duplicated(["scenario", "profile", "state"]).any(), "Duplicated PD bound."
    out = frame.merge(lookup, on=["scenario", "profile", "state"], how="left", validate="many_to_one")
    assert len(out) == len(frame), "The merge changed the number of wallets."
    s7 = out["state"].eq("S7")
    missing = out[low_column].isna() | out[high_column].isna()
    assert not missing.loc[~s7].any(), "A wallet outside S7 has no PD bound for its state."
    out.loc[s7, [low_column, high_column]] = 1.0
    return out


def ecl_over_ead_bp(ecl_low: float, ecl_point: float, ecl_high: float, ead: float) -> tuple[float, float, float]:
    """ECL/EAD in basis points at the low end, the point and the high end. ``ead`` is the EAD of S2-S6."""
    values = np.array([ecl_low, ecl_point, ecl_high, ead], dtype=float)
    assert values.shape == (4,) and np.isfinite(values).all() and ead > 0, "ECL/EAD needs a positive EAD and finite ECL."
    scale = 1e4 / float(ead)
    return float(ecl_low * scale), float(ecl_point * scale), float(ecl_high * scale)


def ecl_width_ratio(block_low: float, block_high: float, wallet_low: float, wallet_high: float) -> float:
    """Width of a date-block ECL/EAD range over the width of the wallet range. NaN when the wallet width is 0."""
    wallet_width = float(wallet_high) - float(wallet_low)
    block_width = float(block_high) - float(block_low)
    if not np.isfinite(wallet_width) or not np.isfinite(block_width) or abs(wallet_width) <= 1e-9:
        return float("nan")
    return block_width / wallet_width


def build_date_block_ecl_table(rows: list[dict]) -> pd.DataFrame:
    """Long export of the ECL/EAD range. ``block_length`` is 0 on the wallet rows and 1, 3 or 5 on the date-block rows."""
    table = pd.DataFrame(rows)
    assert list(table.columns) == DATE_BLOCK_ECL_COLUMNS, "Export rows are not in the documented column order."
    table["interval"] = pd.Categorical(table["interval"], categories=list(DATE_BLOCK_INTERVALS), ordered=True)
    table["pd_estimator"] = pd.Categorical(table["pd_estimator"], categories=list(DATE_BLOCK_PD_ESTIMATORS), ordered=True)
    table["lgd_variant"] = pd.Categorical(table["lgd_variant"], categories=list(DATE_BLOCK_LGD_VARIANTS), ordered=True)
    table = table.sort_values(["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length"], kind="mergesort").reset_index(drop=True)
    for column in ("pd_estimator", "lgd_variant", "interval"):
        table[column] = table[column].astype(str)
    table["block_length"] = table["block_length"].astype(int)
    return table[DATE_BLOCK_ECL_COLUMNS]


def validate_date_block_ecl_table(table: pd.DataFrame) -> None:
    """Consistency checks of the date-block ECL export, before writing and after reloading."""
    assert list(table.columns) == DATE_BLOCK_ECL_COLUMNS, "Date-block ECL export: unexpected columns."
    key = ["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length"]
    assert table[key].notna().all().all() and not table.duplicated(key).any(), "Date-block ECL export: missing or duplicated key."
    assert set(table["pd_estimator"]) == set(DATE_BLOCK_PD_ESTIMATORS) and set(table["lgd_variant"]) == set(DATE_BLOCK_LGD_VARIANTS)
    assert set(table["interval"]) == set(DATE_BLOCK_INTERVALS)
    wallet = table["interval"].eq("wallet")
    assert set(table.loc[wallet, "block_length"]) == {0} and set(table.loc[~wallet, "block_length"]) == set(DATE_BLOCK_LENGTHS)
    values = table[["ecl_over_ead_bp_low", "ecl_over_ead_bp_point", "ecl_over_ead_bp_high"]]
    assert values.notna().all().all() and (values >= -1e-9).all().all()
    assert (table["ecl_over_ead_bp_low"] <= table["ecl_over_ead_bp_point"] + 1e-9).all()
    assert (table["ecl_over_ead_bp_point"] <= table["ecl_over_ead_bp_high"] + 1e-9).all()
    for _, block in table.groupby(["scenario", "profile", "pd_estimator", "lgd_variant"]):
        assert len(block) == 1 + len(DATE_BLOCK_LENGTHS), "A segment is missing an interval."
        assert np.allclose(block["ecl_over_ead_bp_point"], block["ecl_over_ead_bp_point"].iloc[0], rtol=0.0, atol=1e-9), "The point differs across intervals."


def date_block_ecl_display(table: pd.DataFrame) -> pd.DataFrame:
    """Wide table: the point, the wallet range, the date-block range for each L, and the width ratio of each L."""
    validate_date_block_ecl_table(table)
    records = []
    for (scenario, profile, estimator, variant), block in table.groupby(["scenario", "profile", "pd_estimator", "lgd_variant"], sort=False):
        wallet_row = block.loc[block["interval"] == "wallet"].iloc[0]
        record = {
            "scenario": scenario, "profile": profile, "pd_estimator": estimator, "lgd_variant": variant,
            "point (bp)": float(wallet_row["ecl_over_ead_bp_point"]),
            "wallet low (bp)": float(wallet_row["ecl_over_ead_bp_low"]),
            "wallet high (bp)": float(wallet_row["ecl_over_ead_bp_high"]),
        }
        for length in DATE_BLOCK_LENGTHS:
            row = block.loc[(block["interval"] == "date_block") & (block["block_length"] == length)].iloc[0]
            record[f"L={length} low (bp)"] = float(row["ecl_over_ead_bp_low"])
            record[f"L={length} high (bp)"] = float(row["ecl_over_ead_bp_high"])
            record[f"L={length} width ratio"] = ecl_width_ratio(row["ecl_over_ead_bp_low"], row["ecl_over_ead_bp_high"], wallet_row["ecl_over_ead_bp_low"], wallet_row["ecl_over_ead_bp_high"])
        records.append(record)
    return pd.DataFrame(records).set_index(["scenario", "profile", "pd_estimator", "lgd_variant"])


def write_checked_csv(table: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write an extension export and return it read back with exact float parsing (same convention as ``write_extension_csv``)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_csv(output_path, index=False)
        return pd.read_csv(output_path, float_precision="round_trip")
    except OSError as exc:
        raise OSError(f"Failed to write or reload {output_path.resolve()}: {exc}") from exc


date_block_ci = pd.read_csv(DATE_BLOCK_CI_PATH, float_precision="round_trip") if DATE_BLOCK_CI_PATH.exists() else None
if date_block_ci is None:
    print(f"The date-block sensitivity is skipped: {DATE_BLOCK_CI_PATH.name} not found (notebook 02, Section 17.8, writes it).")
else:
    validate_date_block_ci(date_block_ci)
    assert set(date_block_ci["scenario"]) == set(SCENARIOS) and set(date_block_ci["profile"]) == set(PROFILES), "Date-block export: unexpected scenario or profile."
    notebook_pd_rows = []
    for estimator in DATE_BLOCK_PD_ESTIMATORS:
        for segment in SEGMENTS:
            cred_table = CREDIBILITY_SEGMENTS[estimator][segment]["table"]
            for state in DATE_BLOCK_STATES:
                notebook_pd_rows.append(
                    {"scenario": segment[0], "profile": segment[1], "state": state, "pd_estimator": estimator,
                     "pd_point": float(cred_table.loc[state, "pd30_cred"]), "pd_low": float(cred_table.loc[state, "pd30_cred_lo"]), "pd_high": float(cred_table.loc[state, "pd30_cred_hi"])}
                )  # fmt: skip
    assert_date_block_matches_notebook_pd(date_block_ci, pd.DataFrame(notebook_pd_rows), tolerance=1e-9)
    print("Date-block point and wallet ends equal the notebook PD of both credibility estimators, state by state (tolerance 1e-9). The empirical rows of the file are not compared.")

    export_rows: list[dict] = []
    for estimator in DATE_BLOCK_PD_ESTIMATORS:
        file_estimator = next(name for name, mapped in DATE_BLOCK_PD_MAP.items() if mapped == estimator)
        point_column = PD_ESTIMATORS[estimator]
        for variant in DATE_BLOCK_LGD_VARIANTS:
            wallet_bounds = ecl_from_pd_bounds(valuation, lgd[variant], PD_BOUND_COLUMNS[estimator])
            previous = ranges[(estimator, variant)]
            for column in ("ecl_s2_s6_low", "ecl_s2_s6_point", "ecl_s2_s6_high", "ead_s2_s6"):
                assert np.allclose(wallet_bounds[column], previous[column], rtol=0.0, atol=1e-6), f"{estimator}/{variant}: the wallet ECL differs from Section 7.1."
            by_length = {}
            for length in DATE_BLOCK_LENGTHS:
                slice_ = date_block_ci.loc[(date_block_ci["estimator"] == file_estimator) & (date_block_ci["block_length"] == length), ["scenario", "profile", "state", "pd30_block_low", "pd30_block_high"]]
                bounds = slice_.rename(columns={"pd30_block_low": "pd_low", "pd30_block_high": "pd_high"})
                work = attach_pd_bound_columns(valuation, bounds, "_date_block_pd_low", "_date_block_pd_high")
                by_length[length] = ecl_from_pd_bounds(work, lgd[variant], ("_date_block_pd_low", point_column, "_date_block_pd_high"))
            for segment in SEGMENTS:
                ead = float(wallet_bounds.loc[segment, "ead_s2_s6"])
                low_bp, point_bp, high_bp = ecl_over_ead_bp(
                    float(wallet_bounds.loc[segment, "ecl_s2_s6_low"]), float(wallet_bounds.loc[segment, "ecl_s2_s6_point"]), float(wallet_bounds.loc[segment, "ecl_s2_s6_high"]), ead
                )
                main_bp = 1e4 * float(main_tables[(estimator, variant)].loc[(segment[0], segment[1], "S2-S6"), "ecl_over_ead"])
                assert abs(point_bp - main_bp) <= 1e-6, f"{estimator}/{variant}/{segment_name(segment)}: point ECL/EAD differs from the table above by {abs(point_bp - main_bp):.3e} bp."
                export_rows.append(
                    {"scenario": segment[0], "profile": segment[1], "pd_estimator": estimator, "lgd_variant": variant, "interval": "wallet", "block_length": 0,
                     "ecl_over_ead_bp_low": low_bp, "ecl_over_ead_bp_point": point_bp, "ecl_over_ead_bp_high": high_bp}
                )  # fmt: skip
                for length in DATE_BLOCK_LENGTHS:
                    block_row = by_length[length].loc[segment]
                    block_low, block_point, block_high = ecl_over_ead_bp(float(block_row["ecl_s2_s6_low"]), float(block_row["ecl_s2_s6_point"]), float(block_row["ecl_s2_s6_high"]), float(block_row["ead_s2_s6"]))
                    assert abs(block_point - point_bp) <= 1e-6, f"{estimator}/{variant}/L={length}: the date-block point differs from the wallet point."
                    export_rows.append(
                        {"scenario": segment[0], "profile": segment[1], "pd_estimator": estimator, "lgd_variant": variant, "interval": "date_block", "block_length": length,
                         "ecl_over_ead_bp_low": block_low, "ecl_over_ead_bp_point": block_point, "ecl_over_ead_bp_high": block_high}
                    )  # fmt: skip
    date_block_ecl = build_date_block_ecl_table(export_rows)
    validate_date_block_ecl_table(date_block_ecl)
    date_block_reloaded = write_checked_csv(date_block_ecl, ECL_DATE_BLOCK_EXPORT_PATH)
    pd.testing.assert_frame_equal(date_block_reloaded, date_block_ecl, check_dtype=False, rtol=0, atol=0)
    validate_date_block_ecl_table(date_block_reloaded)
    print(
        f"Export written (manual notebook export, NOT for production):\n  {repo_relative(ECL_DATE_BLOCK_EXPORT_PATH)}  "
        f"({len(date_block_ecl)} rows = {len(SEGMENTS)} segments x {len(DATE_BLOCK_PD_ESTIMATORS)} credibility estimators x {len(DATE_BLOCK_LGD_VARIANTS)} LGD "
        f"x {1 + len(DATE_BLOCK_LENGTHS)} intervals); round trip OK"
    )
    date_block_view = date_block_ecl_display(date_block_ecl)
    print("ECL/EAD of S2-S6 (bp) at the point, at the wallet ends and at the date-block ends. The width ratio is the date-block width over the wallet width (empty when the wallet width is 0):")
    display(date_block_view.style.format("{:.3f}", na_rep="-"))

# %% [markdown]
# ECL/EAD of S2-S6 with LGD3 for the two credibility estimators: the point, the wallet range and the date-block ranges for L = 1, 3 and 5, in each of the four segments.

# %%
if date_block_ci is not None:
    BLOCK_FLOOR_BP = 1e-3  # lower axis limit; a range end equal to 0 is drawn at this floor
    block_colors = {1: "#e69f00", 3: "#009e73", 5: "#8e44ad"}
    block_offsets = {"wallet": -0.3, 1: -0.1, 3: 0.1, 5: 0.3}
    lgd3_block = date_block_ecl.loc[date_block_ecl["lgd_variant"] == "V7t"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    for ax, segment in zip(axes, SEGMENTS):
        for position, estimator in enumerate(DATE_BLOCK_PD_ESTIMATORS):
            segment_rows = lgd3_block.loc[(lgd3_block["scenario"] == segment[0]) & (lgd3_block["profile"] == segment[1]) & (lgd3_block["pd_estimator"] == estimator)]
            wallet_row = segment_rows.loc[segment_rows["interval"] == "wallet"].iloc[0]
            ax.vlines(position + block_offsets["wallet"], max(wallet_row["ecl_over_ead_bp_low"], BLOCK_FLOOR_BP), wallet_row["ecl_over_ead_bp_high"], color="#9aa5b1", lw=7)
            for length in DATE_BLOCK_LENGTHS:
                block_row = segment_rows.loc[(segment_rows["interval"] == "date_block") & (segment_rows["block_length"] == length)].iloc[0]
                ax.vlines(position + block_offsets[length], max(block_row["ecl_over_ead_bp_low"], BLOCK_FLOOR_BP), block_row["ecl_over_ead_bp_high"], color=block_colors[length], lw=2.5)
            ax.hlines(wallet_row["ecl_over_ead_bp_point"], position - 0.4, position + 0.4, color="black", lw=1.5, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(BLOCK_FLOOR_BP, 1e2)
        ax.set_xlim(-0.6, len(DATE_BLOCK_PD_ESTIMATORS) - 0.4)
        ax.set_xticks(range(len(DATE_BLOCK_PD_ESTIMATORS)))
        ax.set_xticklabels([ESTIMATOR_LABELS[e].replace(", ", ",\n") for e in DATE_BLOCK_PD_ESTIMATORS], fontsize=8)
        ax.set_title(segment_name(segment))
    axes[0].set_ylabel("ECL/EAD of S2-S6 (bp)")
    legend_handles = [
        plt.Line2D([0], [0], color="black", lw=1.5, label="point"),
        plt.Line2D([0], [0], color="#9aa5b1", lw=7, label="wallet range"),
        *[plt.Line2D([0], [0], color=block_colors[length], lw=2.5, label=f"date-block range, L = {length}") for length in DATE_BLOCK_LENGTHS],
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("ECL/EAD of S2-S6 with LGD3: wallet range and date-block ranges of the PD (log scale; a range end equal to 0 is drawn at the axis floor of 0.001 bp)", y=1.0, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()

# %% [markdown]
# **Reading of the date-block sensitivity (full run).** The point and the wallet ends of the two credibility estimators match the PD of this notebook, state by state, and the wallet ECL/EAD matches the table of Section 8.5. `k=3000` is the common-$k$ estimator and `BS_wallets` the wallets-as-periods one. Figures are ECL/EAD of `S2`-`S6` in basis points. The width ratio is the date-block width over the wallet width.
#
# - **Where the LGD is zero, the range is zero.** LGD1 is 0 for baseline B and for both profiles in stress, at the point and at every end, so the width ratio is not defined there. The only positive LGD1 is baseline A: 0.552 bp with the common-$k$ estimator (wallet range 0.316 to 0.858; date-block ranges 0.179 to 1.477, 0.195 to 1.134 and 0.234 to 0.982 for $L = 1, 3, 5$; ratios 2.39, 1.73 and 1.38) and 0.539 bp with the wallets estimator (wallet 0.284 to 0.867; date-block 0.172 to 1.410, 0.189 to 1.127 and 0.224 to 0.964; ratios 2.12, 1.61 and 1.27).
# - **Every defined ratio is above 1.** The smallest is 1.27 (baseline A, wallets estimator, LGD1, $L = 5$) and the largest is 15.94 (stress A, common-$k$ estimator, LGD2, $L = 5$). On the pre-registered reading, the wallet interval understates the uncertainty that comes from the common component in every cell where the ratio is defined. The ratio of LGD2 stays within 0.17 of the ratio of LGD3 in every cell, so the lines below are LGD3 and the same statement covers LGD2.
# - **LGD3, baseline.** Profile A: 0.231 bp (common $k$; wallet 0.130 to 0.361) and 0.225 bp (wallets; 0.117 to 0.365). Date-block ranges, common $k$ then wallets: $L = 1$ gives 0.068 to 0.620 and 0.066 to 0.590 (ratios 2.40 and 2.11); $L = 3$ gives 0.077 to 0.474 and 0.075 to 0.472 (1.72 and 1.60); $L = 5$ gives 0.092 to 0.424 and 0.088 to 0.411 (1.44 and 1.30). Profile B: 0.014 bp (wallet 0.008 to 0.021) and 0.012 bp (0.005 to 0.021). Date-block, common $k$ then wallets: $L = 1$ gives 0.004 to 0.048 and 0.004 to 0.042 (ratios 3.36 and 2.39); $L = 3$ gives 0.004 to 0.038 and 0.005 to 0.036 (2.60 and 1.99); $L = 5$ gives 0.005 to 0.033 and 0.005 to 0.031 (2.19 and 1.65).
# - **LGD3, stress.** Profile A: 19.580 bp (common $k$; wallet 17.908 to 21.292) and 21.535 bp (wallets; 19.604 to 23.438). The date-block range is about fifteen times as wide and moves little with $L$. Common $k$: 2.632 to 54.765, 1.071 to 54.641 and 1.180 to 55.019 (ratios 15.41, 15.83 and 15.91). Wallets: 2.700 to 57.668, 1.089 to 58.407 and 1.232 to 58.234 (14.34, 14.95 and 14.87). Profile B: 0.053 bp (wallet 0.048 to 0.059) and 0.085 bp (0.063 to 0.110). Common $k$: 0.006 to 0.163, 0.003 to 0.157 and 0.002 to 0.152 (ratios 13.61, 13.45 and 13.00). Wallets: 0.006 to 0.215, 0.002 to 0.206 and 0.002 to 0.199 (4.42, 4.32 and 4.18). The wallets estimator already has the wider wallet range in stress B, which is why its ratio is smaller; the date-block range itself is of the same order for both estimators.
# - **What the grid shows, and what it does not.** In the baseline the ratio falls as $L$ goes from 1 to 5 and stays above 1. In stress A it stays near 15 for all three $L$ and both estimators: with the arrivals concentrated on few days, drawing longer blocks does not narrow the range. The low end of stress A falls to about 1 bp and the high end rises to about 55 bp (common $k$, LGD3), against a wallet range of 17.9 to 21.3 around the point 19.6. This is a range obtained by setting every state to its PD end at once, with the LGD held fixed. It is not a confidence interval of the ECL. Thirty intervals give 10 blocks of 3 and 6 of 5, a replicate cannot produce a day worse than the days already observed, and $L$ is not chosen.

# %% [markdown]
# ### 8.5.1 ECL interval computed replicate by replicate
#
# **Why.** The range at the end of Section 8.5 puts **every state at its PD end at the same time**. It is an envelope: it answers how far the ECL/EAD can go if all the PD ends were reached together, so it is a sensitivity to the PD ends and not an interval of the ECL. In a bootstrap replicate the five states are not all in the tail at once, and percentiles are not additive, so the 2.5% and 97.5% percentiles of the ECL are not the ECL at the percentiles of the PD. This subsection computes the interval of the ECL itself.
#
# **Method.** For each segment, PD estimator, LGD alternative and type of interval (wallet bootstrap, or date-block bootstrap with $L = 1, 3, 5$):
#
# 1. $EL_s = \sum_{w \in \text{segment},\, state(w) = s} EAD_w \cdot LGD_w$ for $s \in \{S2, \dots, S6\}$. It does not depend on the PD.
# 2. For each replicate $b$ of the PD, $ECL_b = \sum_s PD_{30,b}(s) \cdot EL_s$, and $ECL/EAD_b = 10^4 \cdot ECL_b / \sum_{s} EAD_s$ in basis points (EAD of `S2`-`S6`).
# 3. The interval is made of the 2.5% and 97.5% percentiles of the replicates $ECL/EAD_b$ (linear interpolation, 500 replicates).
#
# The LGD of each wallet stays at its point value, as in the envelope, so the interval measures the uncertainty of the **PD** only. The PD replicates come from notebook 02 (`markov_pd30_replicates_not_for_prod.csv`; `k=3000` is the common-$k$ estimator and `BS_wallets` the wallets-as-periods one) and use nothing after $t$. Before any ECL is computed the cell checks that the percentiles of the PD replicates, state by state, equal the PD ends already used in this notebook: the wallet ends of Sections 4.2 and 4.2.1 and the date-block ends of Section 8.5 (tolerance $10^{-12}$). The point is asserted equal to the main table. Nothing says that the replicate interval lies inside the envelope, because quantiles are not additive; the cell reports, row by row, whether it does. The file is skipped if it is absent, and no table above and no existing export changes.

# %%
REPLICATE_COLUMNS = ["scenario", "profile", "estimator", "interval", "block_length", "replicate", "state", "pd30"]
REPLICATE_INTERVALS = (("wallet", 0), ("date_block", 1), ("date_block", 3), ("date_block", 5))
REPLICATE_CI_PERCENTILES = (2.5, 97.5)
REPLICATE_CI_COLUMNS = [
    "scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length",
    "ecl_over_ead_bp_point", "ecl_over_ead_bp_low", "ecl_over_ead_bp_high", "envelope_bp_low", "envelope_bp_high", "n_replicates",
]  # fmt: skip


def validate_pd_replicates(table: pd.DataFrame) -> None:
    """Columns, keys and value sets of the PD30 replicate file of notebook 02 (Sections 16, 17.4 and 17.8)."""
    assert list(table.columns) == REPLICATE_COLUMNS, "PD replicates: unexpected columns."
    keys = ["scenario", "profile", "estimator", "interval", "block_length", "replicate", "state"]
    assert table[keys + ["pd30"]].notna().all().all() and not table.duplicated(keys).any(), "PD replicates: missing or duplicated key."
    assert set(table["estimator"]) == set(DATE_BLOCK_PD_MAP), "PD replicates: unexpected estimator."
    assert set(zip(table["interval"], table["block_length"])) == set(REPLICATE_INTERVALS), "PD replicates: unexpected interval or block length."
    assert set(table["state"]) == set(TRANSIENT_STATES), "PD replicates: unexpected state."
    assert set(table["scenario"]) == set(SCENARIOS) and set(table["profile"]) == set(PROFILES), "PD replicates: unexpected scenario or profile."
    assert table["pd30"].between(0.0, 1.0).all(), "PD replicates: PD outside [0, 1]."
    counts = table.groupby(["scenario", "profile", "estimator", "interval", "block_length"])["replicate"].nunique()
    assert counts.nunique() == 1 and len(counts) == len(SEGMENTS) * len(DATE_BLOCK_PD_MAP) * len(REPLICATE_INTERVALS), "PD replicates: groups with a different number of replicates."
    per_group = table.groupby(["scenario", "profile", "estimator", "interval", "block_length"]).size()
    assert (per_group == counts * len(TRANSIENT_STATES)).all(), "PD replicates: a replicate lacks a state."


def replicate_matrices(table: pd.DataFrame) -> dict[tuple, np.ndarray]:
    """PD30 replicates of every group as an array (replicates x states S2-S6), keyed by (scenario, profile, estimator, interval, block_length)."""
    out = {}
    for key, block in table.groupby(["scenario", "profile", "estimator", "interval", "block_length"], sort=False):
        wide = block.pivot(index="replicate", columns="state", values="pd30")[list(TRANSIENT_STATES)].sort_index()
        out[key] = wide.to_numpy(dtype=float)
    return out


def el_ead_by_state(frame: pd.DataFrame, lgd_values: np.ndarray, segment: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """EAD x LGD and EAD summed by state S2-S6 over the wallets of one segment (the S7 wallets are reported apart)."""
    in_segment = ((frame["scenario"] == segment[0]) & (frame["profile"] == segment[1])).to_numpy()
    ead = frame["total_debt_usd"].to_numpy()
    states = frame["state"].to_numpy()
    el = np.array([float((ead * lgd_values)[in_segment & (states == s)].sum()) for s in TRANSIENT_STATES])
    ead_by_state = np.array([float(ead[in_segment & (states == s)].sum()) for s in TRANSIENT_STATES])
    assert abs(ead_by_state.sum() - float(ead[in_segment & (states != "S7")].sum())) <= 1e-6, "A wallet outside S7 is in a state other than S2-S6."
    return el, ead_by_state


def validate_replicate_ci_table(table: pd.DataFrame) -> None:
    """Consistency checks of the replicate-by-replicate ECL export, before writing and after reloading."""
    assert list(table.columns) == REPLICATE_CI_COLUMNS, "Replicate ECL export: unexpected columns."
    key = ["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length"]
    assert table[key].notna().all().all() and not table.duplicated(key).any(), "Replicate ECL export: missing or duplicated key."
    assert set(table["pd_estimator"]) == set(DATE_BLOCK_PD_ESTIMATORS) and set(table["lgd_variant"]) == set(DATE_BLOCK_LGD_VARIANTS)
    assert set(zip(table["interval"], table["block_length"])) == set(REPLICATE_INTERVALS)
    assert len(table) == len(SEGMENTS) * len(DATE_BLOCK_PD_ESTIMATORS) * len(DATE_BLOCK_LGD_VARIANTS) * len(REPLICATE_INTERVALS), "Replicate ECL export: unexpected number of rows."
    values = table[["ecl_over_ead_bp_point", "ecl_over_ead_bp_low", "ecl_over_ead_bp_high", "envelope_bp_low", "envelope_bp_high"]]
    assert values.notna().all().all() and (values >= -1e-9).all().all(), "Replicate ECL export: missing or negative value."
    assert (table["ecl_over_ead_bp_low"] <= table["ecl_over_ead_bp_high"] + 1e-9).all(), "Replicate ECL export: interval ends out of order."
    assert (table["envelope_bp_low"] <= table["envelope_bp_high"] + 1e-9).all(), "Replicate ECL export: envelope ends out of order."
    assert (table["n_replicates"] > 0).all()
    for _, block in table.groupby(["scenario", "profile", "pd_estimator", "lgd_variant"]):
        assert np.allclose(block["ecl_over_ead_bp_point"], block["ecl_over_ead_bp_point"].iloc[0], rtol=0.0, atol=1e-9), "The point differs across intervals."


pd_replicates = pd.read_csv(REPLICATES_PATH, float_precision="round_trip") if REPLICATES_PATH.exists() else None
replicate_ecl = None
if pd_replicates is None:
    print(f"The replicate-by-replicate interval is skipped: {REPLICATES_PATH.name} not found (notebook 02 writes it).")
elif date_block_ci is None:
    print(f"The replicate-by-replicate interval is skipped: {DATE_BLOCK_CI_PATH.name} not found (its envelope and its date-block ends are needed).")
else:
    validate_pd_replicates(pd_replicates)
    matrices = replicate_matrices(pd_replicates)
    low_q, high_q = REPLICATE_CI_PERCENTILES

    # 1. The percentiles of the PD replicates are the PD ends already used in this notebook.
    worst_gap = 0.0
    for estimator in DATE_BLOCK_PD_ESTIMATORS:
        file_estimator = next(name for name, mapped in DATE_BLOCK_PD_MAP.items() if mapped == estimator)
        for segment in SEGMENTS:
            cred_table = CREDIBILITY_SEGMENTS[estimator][segment]["table"]
            for interval, length in REPLICATE_INTERVALS:
                low_pd, high_pd = np.percentile(matrices[(segment[0], segment[1], file_estimator, interval, length)], [low_q, high_q], axis=0)
                if interval == "wallet":
                    expected_low = np.array([float(cred_table.loc[s, "pd30_cred_lo"]) for s in TRANSIENT_STATES])
                    expected_high = np.array([float(cred_table.loc[s, "pd30_cred_hi"]) for s in TRANSIENT_STATES])
                    in_frame = valuation.loc[(valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & (valuation["state"] != "S7")]
                    low_column, _, high_column = PD_BOUND_COLUMNS[estimator]
                    for s_index, s in enumerate(TRANSIENT_STATES):
                        in_state = in_frame.loc[in_frame["state"] == s]
                        if len(in_state):
                            assert np.allclose(in_state[low_column], expected_low[s_index], rtol=0.0, atol=1e-12) and np.allclose(in_state[high_column], expected_high[s_index], rtol=0.0, atol=1e-12)
                else:
                    ends = date_block_ci.loc[(date_block_ci["estimator"] == file_estimator) & (date_block_ci["scenario"] == segment[0]) & (date_block_ci["profile"] == segment[1]) & (date_block_ci["block_length"] == length)].set_index("state")
                    expected_low = np.array([float(ends.loc[s, "pd30_block_low"]) for s in TRANSIENT_STATES])
                    expected_high = np.array([float(ends.loc[s, "pd30_block_high"]) for s in TRANSIENT_STATES])
                gap = max(float(np.abs(low_pd - expected_low).max()), float(np.abs(high_pd - expected_high).max()))
                worst_gap = max(worst_gap, gap)
                assert gap <= 1e-12, f"{file_estimator}/{segment_name(segment)}/{interval} L={length}: the percentiles of the PD replicates differ from the PD ends of this notebook by {gap:.3e}."
    print(f"The 2.5% and 97.5% percentiles of the PD replicates equal the PD ends already used (wallet ends of Sections 4.2 and 4.2.1, date-block ends of Section 8.5); largest gap {worst_gap:.2e}.")

    # 2. ECL/EAD replicate by replicate.
    envelope_lookup = date_block_ecl.set_index(["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length"])
    replicate_rows: list[dict] = []
    for estimator in DATE_BLOCK_PD_ESTIMATORS:
        file_estimator = next(name for name, mapped in DATE_BLOCK_PD_MAP.items() if mapped == estimator)
        for variant in DATE_BLOCK_LGD_VARIANTS:
            for segment in SEGMENTS:
                el, ead_by_state = el_ead_by_state(valuation, lgd[variant], segment)
                ead = float(ead_by_state.sum())
                assert ead > 0, "ECL/EAD needs a positive EAD."
                cred_table = CREDIBILITY_SEGMENTS[estimator][segment]["table"]
                pd_point = np.array([float(cred_table.loc[s, "pd30_cred"]) for s in TRANSIENT_STATES])
                point_bp = 1e4 * float(pd_point @ el) / ead
                main_bp = 1e4 * float(main_tables[(estimator, variant)].loc[(segment[0], segment[1], "S2-S6"), "ecl_over_ead"])
                assert abs(point_bp - main_bp) <= 1e-6, f"{estimator}/{variant}/{segment_name(segment)}: point ECL/EAD differs from the main table by {abs(point_bp - main_bp):.3e} bp."
                for interval, length in REPLICATE_INTERVALS:
                    matrix = matrices[(segment[0], segment[1], file_estimator, interval, length)]
                    ecl_bp = 1e4 * (matrix @ el) / ead
                    low_bp, high_bp = (float(v) for v in np.percentile(ecl_bp, [low_q, high_q]))
                    envelope = envelope_lookup.loc[(segment[0], segment[1], estimator, variant, interval, length)]
                    assert abs(float(envelope["ecl_over_ead_bp_point"]) - point_bp) <= 1e-6, "The envelope table has another point."
                    replicate_rows.append(
                        {"scenario": segment[0], "profile": segment[1], "pd_estimator": estimator, "lgd_variant": variant, "interval": interval, "block_length": length,
                         "ecl_over_ead_bp_point": point_bp, "ecl_over_ead_bp_low": low_bp, "ecl_over_ead_bp_high": high_bp,
                         "envelope_bp_low": float(envelope["ecl_over_ead_bp_low"]), "envelope_bp_high": float(envelope["ecl_over_ead_bp_high"]),
                         "n_replicates": int(matrix.shape[0])}
                    )  # fmt: skip
    replicate_ecl = pd.DataFrame(replicate_rows)
    replicate_ecl["pd_estimator"] = pd.Categorical(replicate_ecl["pd_estimator"], categories=list(DATE_BLOCK_PD_ESTIMATORS), ordered=True)
    replicate_ecl["lgd_variant"] = pd.Categorical(replicate_ecl["lgd_variant"], categories=list(DATE_BLOCK_LGD_VARIANTS), ordered=True)
    replicate_ecl["interval"] = pd.Categorical(replicate_ecl["interval"], categories=list(DATE_BLOCK_INTERVALS), ordered=True)
    replicate_ecl = replicate_ecl.sort_values(["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length"], kind="mergesort").reset_index(drop=True)
    for column in ("pd_estimator", "lgd_variant", "interval"):
        replicate_ecl[column] = replicate_ecl[column].astype(str)
    replicate_ecl = replicate_ecl[REPLICATE_CI_COLUMNS]
    validate_replicate_ci_table(replicate_ecl)
    tolerance = 1e-9
    replicate_ecl_inside = (replicate_ecl["ecl_over_ead_bp_low"] >= replicate_ecl["envelope_bp_low"] - tolerance) & (replicate_ecl["ecl_over_ead_bp_high"] <= replicate_ecl["envelope_bp_high"] + tolerance)
    print(f"Replicate interval inside the envelope of Section 8.5 in {int(replicate_ecl_inside.sum())} of {len(replicate_ecl)} rows (not asserted: quantiles are not additive).")
    if not replicate_ecl_inside.all():
        print("Rows where the replicate interval is not inside the envelope:")
        display(replicate_ecl.loc[~replicate_ecl_inside, ["scenario", "profile", "pd_estimator", "lgd_variant", "interval", "block_length", "ecl_over_ead_bp_low", "ecl_over_ead_bp_high", "envelope_bp_low", "envelope_bp_high"]])

    replicate_view = replicate_ecl.loc[replicate_ecl["lgd_variant"] == "V7t"].copy()
    replicate_view["inside envelope"] = replicate_ecl_inside.loc[replicate_view.index].map({True: "yes", False: "no"})
    replicate_view["interval"] = replicate_view["interval"].where(replicate_view["interval"] == "wallet", "L=" + replicate_view["block_length"].astype(str))
    replicate_view = replicate_view.rename(
        columns={"ecl_over_ead_bp_point": "point (bp)", "ecl_over_ead_bp_low": "replicate low (bp)", "ecl_over_ead_bp_high": "replicate high (bp)",
                 "envelope_bp_low": "envelope low (bp)", "envelope_bp_high": "envelope high (bp)"}
    ).set_index(["scenario", "profile", "pd_estimator", "interval"])[["point (bp)", "replicate low (bp)", "replicate high (bp)", "envelope low (bp)", "envelope high (bp)", "inside envelope"]]  # fmt: skip
    print("\nECL/EAD of S2-S6 with LGD3 (bp): the point, the interval from the replicates and the envelope of Section 8.5:")
    display(replicate_view.style.format({column: "{:.3f}" for column in replicate_view.columns if column.endswith("(bp)")}))

# %% [markdown]
# ECL/EAD of S2-S6 with LGD3: the point (black), the interval from the replicates (solid bars: wallet bootstrap in grey, date-block bootstrap for L = 1, 3, 5 in colour) and the envelope of Section 8.5 (faint thin bar to the right of each solid bar), by segment and PD estimator.

# %%
if replicate_ecl is not None:
    REPLICATE_FLOOR_BP = 1e-3  # lower axis limit; an end equal to 0 is drawn at this floor
    replicate_colors = {0: "#7f8c9a", 1: "#e69f00", 3: "#009e73", 5: "#8e44ad"}
    replicate_offsets = {0: -0.3, 1: -0.1, 3: 0.1, 5: 0.3}
    lgd3_replicate = replicate_ecl.loc[replicate_ecl["lgd_variant"] == "V7t"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, segment in zip(axes.ravel(), SEGMENTS):
        for position, estimator in enumerate(DATE_BLOCK_PD_ESTIMATORS):
            segment_rows = lgd3_replicate.loc[(lgd3_replicate["scenario"] == segment[0]) & (lgd3_replicate["profile"] == segment[1]) & (lgd3_replicate["pd_estimator"] == estimator)]
            for interval, length in REPLICATE_INTERVALS:
                row = segment_rows.loc[(segment_rows["interval"] == interval) & (segment_rows["block_length"] == length)].iloc[0]
                x = position + replicate_offsets[length]
                ax.vlines(x, max(row["ecl_over_ead_bp_low"], REPLICATE_FLOOR_BP), max(row["ecl_over_ead_bp_high"], REPLICATE_FLOOR_BP), color=replicate_colors[length], lw=5, zorder=2)
                ax.vlines(x + 0.07, max(row["envelope_bp_low"], REPLICATE_FLOOR_BP), max(row["envelope_bp_high"], REPLICATE_FLOOR_BP), color=replicate_colors[length], lw=1.2, alpha=0.4, zorder=1)
            point = float(segment_rows["ecl_over_ead_bp_point"].iloc[0])
            ax.hlines(max(point, REPLICATE_FLOOR_BP), position - 0.4, position + 0.4, color="black", lw=1.2, zorder=3)
            ax.plot([position], [max(point, REPLICATE_FLOOR_BP)], marker="o", color="black", ms=4, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(REPLICATE_FLOOR_BP, 2e2)
        ax.set_xlim(-0.6, len(DATE_BLOCK_PD_ESTIMATORS) - 0.4)
        ax.set_xticks(range(len(DATE_BLOCK_PD_ESTIMATORS)))
        ax.set_xticklabels([ESTIMATOR_LABELS[e] for e in DATE_BLOCK_PD_ESTIMATORS], fontsize=9)
        ax.set_title(segment_name(segment))
    for ax in axes[:, 0]:
        ax.set_ylabel("ECL/EAD of S2-S6 (bp)")
    legend_handles = [
        plt.Line2D([0], [0], color="black", marker="o", ms=4, lw=1.2, label="point"),
        plt.Line2D([0], [0], color=replicate_colors[0], lw=5, label="replicate interval, wallet"),
        *[plt.Line2D([0], [0], color=replicate_colors[length], lw=5, label=f"replicate interval, date-block L = {length}") for length in DATE_BLOCK_LENGTHS],
        plt.Line2D([0], [0], color="#7f8c9a", lw=1.2, alpha=0.4, label="envelope of Section 8.5 (thin, to the right of each bar)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("ECL/EAD of S2-S6 with LGD3: interval computed replicate by replicate and envelope (log scale; an end equal to 0 is drawn at 0.001 bp)", y=1.0, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    plt.show()

# %%
if replicate_ecl is not None:
    replicate_reloaded = write_checked_csv(replicate_ecl, ECL_REPLICATE_EXPORT_PATH)
    pd.testing.assert_frame_equal(replicate_reloaded, replicate_ecl, check_dtype=False, rtol=0, atol=0)
    validate_replicate_ci_table(replicate_reloaded)
    print(
        f"Export written (manual notebook export, NOT for production):\n  {repo_relative(ECL_REPLICATE_EXPORT_PATH)}  "
        f"({len(replicate_ecl)} rows = {len(SEGMENTS)} segments x {len(DATE_BLOCK_PD_ESTIMATORS)} credibility estimators x {len(DATE_BLOCK_LGD_VARIANTS)} LGD "
        f"x {len(REPLICATE_INTERVALS)} intervals); round trip OK"
    )

# %% [markdown]
# **Reading of 8.5.1** (full run of 2026-11-15; LGD3, common-$k$ estimator, the wallets estimator in brackets).
#
# - **The interval is close to the envelope.** Stress A: 17.97 to 21.21 bp with the wallet bootstrap (envelope 17.91 to 21.29) and 2.62 to 54.41, 1.15 to 54.10 and 1.20 to 55.46 bp with date blocks of $L = 1, 3, 5$ (envelopes 2.63 to 54.77, 1.07 to 54.64 and 1.18 to 55.02) [19.77 to 23.31; 2.67 to 57.18, 1.15 to 57.62 and 1.27 to 58.53]. Baseline A: 0.146 to 0.339 bp with the wallet bootstrap (envelope 0.130 to 0.361) and 0.075 to 0.626 bp with $L = 1$.
# - **Why.** Inside one replicate the PD of the five states moves together: a draw of days with many arrivals at `S7` raises every row of the matrix at once. The percentiles of the sum are therefore close to the sum of the percentiles.
# - **Envelope.** The replicate interval is not always inside the envelope (24 of 96 rows; stress A with $L = 5$ ends at 55.46 against 55.02), because quantiles are not additive.
#
# The envelope of Section 8.5 was a good approximation. The date-block interval of the ECL is wide because the whole matrix depends on which days enter the window, not because the states were put at their ends together.

# %% [markdown]
# ### 8.6 Sensitivity: LGD2 and LGD3 to the GPD shape $\xi$
#
# Most of LGD2 and LGD3 comes from tail quantiles beyond the 730 observations, so they rest on the extrapolated shape $\hat\xi$, whose Wald interval includes zero in most fits. Notebook 03 (Section 19.9) refits the GPD of the losses (the nodes of LGD2) and of the GARCH residuals (the nodes of LGD3) with the shape fixed at zero and at the bounds of its 95% Wald interval, re-estimating the scale by profile likelihood, and exports the tail nodes of every case (`evt_xi_sensitivity_nodes_not_for_prod.csv`, Section 24.6). Here they replace the nodes of Sections 6.3-6.4 in `lgd_tail_average`, with the same $HF_{entry}$, $LT_w$, $LB_w$, comonotonic coupling and LST rule, and the ECL is aggregated with the PD of each credibility estimator. The `mle` case must reproduce LGD2 and LGD3 of every wallet ($10^{-9}$). It is a **sensitivity, not a variant**: nothing is exported, and the section is skipped if the file is absent. Every asset is at its own bound at the same time, the conservative reading for a portfolio.

# %%
XI_CASES = ["mle", "zero", "ci_low", "ci_high"]
XI_METHOD_VARIANT = {"closed_form": "V1t", "garch_evt": "V7t"}  # tail nodes of LGD2 and LGD3

xi_nodes = pd.read_csv(XI_NODES_PATH, float_precision="round_trip") if XI_NODES_PATH.exists() else None
if xi_nodes is None:
    print(f"{XI_NODES_PATH.name} not found: Section 8.6 skipped.")
else:

    def xi_node_matrix(scenario: str, method: str, case: str) -> np.ndarray:
        """Price shock of the five collateral groups at the tail nodes of a shape case, shape (5, n_nodes); stablecoins at 0, LSTs at ETH."""
        rows = xi_nodes.loc[(xi_nodes["scenario"] == scenario) & (xi_nodes["method"] == method) & (xi_nodes["xi_case"] == case)]
        by_asset = rows.pivot(index="node", columns="asset", values="price_shock").sort_index()
        assert set(by_asset.columns) == {"ETH", "BTC", "UNI", "LINK"} and by_asset.notna().all().all(), f"{scenario}/{method}/{case}: incomplete nodes."
        return np.vstack([by_asset[GROUP_ASSET[group]].to_numpy() if GROUP_ASSET[group] else np.zeros(len(by_asset)) for group in COLLATERAL_GROUPS])

    xi_tables: dict[tuple[str, str], pd.DataFrame] = {}
    for method, variant in XI_METHOD_VARIANT.items():
        for case in XI_CASES:
            matrices = {scenario: xi_node_matrix(scenario, method, case) for scenario in SCENARIOS}
            lgd_case = lgd_tail_average(hf_entry_v1, lt_w, lb_w, collateral_retention_nodes(valuation, matrices))
            assert np.isfinite(lgd_case).all() and (lgd_case >= 0).all() and (lgd_case <= 1).all(), f"{method}/{case}: LGD outside [0, 1]."
            if case == "mle":
                gap = float(np.abs(lgd_case - lgd[variant]).max())
                assert gap <= 1e-9, f"{method}: the mle case differs from {VARIANT_LABELS[variant]} by {gap:.2e}."
            for estimator in CREDIBILITY_ESTIMATORS:
                xi_tables[(estimator, VARIANT_LABELS[variant], case)] = aggregate_variant(valuation, lgd_case, pd_column=PD_ESTIMATORS[estimator])
    print("Section 8.6: the mle case reproduces LGD2 and LGD3 of every wallet within 1e-9.")

    xi_shapes = xi_nodes.groupby(["scenario", "asset", "method", "xi_case"])["xi"].first().unstack("xi_case")[XI_CASES]
    display(xi_shapes.style.format("{:.3f}").set_caption("Shape xi of every case (closed_form: losses, nodes of LGD2; garch_evt: GARCH residuals, nodes of LGD3)"))
    xi_s2s6 = {
        (estimator, metric): pd.DataFrame({key[1:]: table.xs("S2-S6", level="state")[metric] * scale for key, table in xi_tables.items() if key[0] == estimator})
        for estimator in CREDIBILITY_ESTIMATORS
        for metric, scale in [("lgd_mean", 100.0), ("ecl_over_ead", 1e4)]
    }
    for frame in xi_s2s6.values():
        frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["LGD", "xi case"])
    display(xi_s2s6[("credibility", "lgd_mean")].style.format("{:.3f}").set_caption("EAD-weighted mean LGD of S2-S6 (%) under every shape case (independent of the PD estimator)"))
    for estimator in CREDIBILITY_ESTIMATORS:
        display(
            xi_s2s6[(estimator, "ecl_over_ead")].style.format("{:.2f}")
            .set_caption(f"ECL/EAD of S2-S6 (bp) with the PD {ESTIMATOR_LABELS[estimator]}, LGD2 and LGD3 under every shape case (mle = Section 8.1)")
        )

# %% [markdown]
# **Reading of 8.6 (full-data run; figures with the common-$k$ credibility PD, the wallets estimator gives the second block of tables).** The level of the tail-averaged ECL is very sensitive to the shape: for stress A, LGD3 gives 19.58 bp at the MLE, 11.49 bp with $\xi = 0$ and 5.81 to 59.18 bp across the Wald interval (LGD2: 12.30, 2.90, and 1.65 to 51.81 bp). The conclusions that compare segments barely move: under LGD2 and LGD3 the stress ECL of profile A is above the baseline one in every case, and B stays below A in every case. For profile B the stress ECL is above the baseline one except at the lower bound, where both are close to zero (LGD2: 0.01 against 0.02 bp). One case moves against the others: for stress B, $\xi = 0$ raises LGD3 (from 0.05 to 1.46 bp), because the residual $\hat\xi$ of UNI in stress is negative ($-0.20$), so the exponential tail is heavier than the fitted one. Every asset is at its own bound at the same time, which is the conservative reading; the interval is a statement about the level, not about the ranking.

# %% [markdown]
# ## 9. Economic-sense checklist
#
# Questions on the main results, for the PD estimator {empirical, credibility with common $k$, credibility with wallets as periods} $\times$ LGD {LGD1, LGD2, LGD3}, answered before any premium is built on the numbers. Where the answer is "no", the reason is stated. The two hypotheses of the work are tested **in the same initial Health Factor band**: the band is the origin state (`S2`-`S6`) of a wallet at the valuation instant, 00:00 UTC of 2024-03-15 (baseline, "Mar" in the tables) and of 2024-08-05 (stress, "Aug"), so that neither a comparison between the dates nor one between the profiles mixes wallets that start at different distances from the liquidation threshold.
#
# - **H1 (frequency).** In the same initial HF band, the probability of reaching the event `S7` within 30 days is higher in August than in March 2024, and higher in the profile with more market risk. It is tested on the PD30 by origin state of the chain, with the three PD estimators.
# - **H2 (severity).** The loss under the tail shock is higher in August and in the profile with more market risk, attenuated by that profile's lower liquidation threshold (LT). It is tested on the EAD-weighted LGD of the wallets of each band, with LGD3 as the main specification, LGD2 as the unconditional comparison and LGD1 as the reference. The LGD is evaluated at the liquidation trigger, so it differs across bands only through the collateral and the parameters of the wallets in them, and it does not depend on the PD estimator. How much the lower LT attenuates the loss is measured in Appendix A.12, which gives profile B the LT of profile A (step 1) and then also its liquidation bonus (step 2).
# - **Market risk** is measured by the conditional volatility $\sigma_{t+1}$ and by the ES 99% of the one-day price shock of the collateral (conditional, GARCH-EVT; the unconditional one as comparison), averaged over the collateral of the wallets of each band with EAD weights (Section 2.1). Profile B (UNI and LINK) holds the more volatile collateral; item 0 checks, band by band, whether it is also the one with the larger tail shock.
#
# The stress measure EAD $\times$ PD $\times$ LGD of `S2-S6` combines both sides. It is compared between the dates and between the profiles after item 2, for information and not as the test of a hypothesis; its last table compares every verdict with the one of the empirical PD with LGD1 and lists the combinations in which it **changes**: that is how the effect of the credibility estimators and of the conditional severity on the stress measure is read. The discarded variants are covered in Appendix A.8.
#
# 0. **Which profile has more market risk, band by band?**
# 1. **H1: is the PD30 of a band higher in August, and higher for the profile with more market risk?** In the baseline the empirical matrix of B has no `S7` transition and an empty `S6` row, so its empirical PD is exactly 0 in every state: a **rare-event problem of the sample**, not evidence that B is safer. The two credibility PDs (Sections 4.2 and 4.2.1) are the answer to that problem, and the comparison with the empirical PD below shows what they change. For the credibility estimators the table also says whether the 95% intervals of the two dates are disjoint; the interval of the difference between B and A is in notebook 02, Section 17.4.
# 2. **H2: is the LGD of a band higher in August, and higher for the profile with more market risk?** It is followed by the stress measure of `S2-S6`.
# 3. **Magnitudes against the observed liquidations.** The expected number of arrivals at `S7` in the next 30 days implied by $\sum_i n_i \mathrm{PD}_i$ over the valuation cohort, for the three estimators, is compared with the realised incidence in the calibration window (day-1 cohort, events inside the filter, and the followed count that adds the leavers: the reference of Section 5) and with the wallets that are already in `S7` at $t$. The out-of-time outcomes are *not* used.
# 4. **Which alternatives produce a non-zero LGD, and why?** Linked to the break-even table of Section 6.1 and to the conditional shocks of Section 6.4.

# %%
BASELINE_SCENARIO, STRESS_SCENARIO = SCENARIOS


def segment_value(variant: str, line: str, metric: str, segment: tuple[str, str], estimator: str = "credibility") -> float:
    """One cell of a main table (common-k credibility PD unless another estimator is given)."""
    return float(main_tables[(estimator, variant)].loc[(segment[0], segment[1], line), metric])


def verdict(condition: bool | None) -> str:
    """Text verdict used in the checklist ("-" when the comparison does not exist)."""
    if condition is None:
        return "-"
    return "YES" if condition else "NO"


def greater(left: float, right: float) -> bool | None:
    """left > right, or None when either value is missing (an empty HF band)."""
    if np.isnan(left) or np.isnan(right):
        return None
    return bool(left > right)


def pd_by_state(segment: tuple[str, str], estimator: str) -> pd.Series:
    """PD30 of the states S2-S6 of a segment under one estimator."""
    if estimator == "empirical":
        return markov[segment]["pd"].loc[TRANSIENT_STATES, "pd30"]
    return CREDIBILITY_SEGMENTS[estimator][segment]["table"]["pd30_cred"]


def bp_s2s6(estimator: str, variant: str, segment: tuple[str, str]) -> float:
    """ECL/EAD of S2-S6 in basis points."""
    return 1e4 * segment_value(variant, "S2-S6", "ecl_over_ead", segment, estimator)


COLUMN_SEGMENTS = {"Mar A": (BASELINE_SCENARIO, "A"), "Mar B": (BASELINE_SCENARIO, "B"), "Aug A": (STRESS_SCENARIO, "A"), "Aug B": (STRESS_SCENARIO, "B")}


def band_verdicts(values: dict[str, float]) -> dict[str, str]:
    """The four H1/H2 comparisons of one HF band, from the values of the four segments."""
    return {
        "Aug > Mar (A)": verdict(greater(values["Aug A"], values["Mar A"])), "Aug > Mar (B)": verdict(greater(values["Aug B"], values["Mar B"])),
        "B > A (Mar)": verdict(greater(values["Mar B"], values["Mar A"])), "B > A (Aug)": verdict(greater(values["Aug B"], values["Aug A"])),
    }  # fmt: skip


print("0. Which profile has more market risk, by HF band?")
risk_by_state = profile_market_risk_by_state.set_index(["scenario", "profile", "state"])


def risk_value(scenario: str, profile: str, state: str, column: str) -> float:
    """One market-risk figure of a profile in an HF band (Section 2.1), NaN for a band without wallets."""
    return float(risk_by_state.loc[(scenario, profile, state), column]) if (scenario, profile, state) in risk_by_state.index else np.nan


risk_rows = []
for scenario in SCENARIOS:
    for state in TRANSIENT_STATES:
        record = {"scenario": scenario, "state": state}
        for label, column in (("sigma_{t+1}", "sigma_next"), ("cond. ES99", "es99_cond"), ("uncond. ES99", "es99_uncond")):
            for profile in PROFILES:
                record[f"{label} {profile}"] = risk_value(scenario, profile, state, column)
        for label, column in (("sigma", "sigma_next"), ("cond. ES", "es99_cond"), ("uncond. ES", "es99_uncond")):
            record[f"B > A: {label}"] = verdict(greater(risk_value(scenario, "B", state, column), risk_value(scenario, "A", state, column)))
        risk_rows.append(record)
display(
    pd.DataFrame(risk_rows).set_index(["scenario", "state"]).style.format(
        {**{f"sigma_{{t+1}} {profile}": "{:.2%}" for profile in PROFILES}, **{f"{label} {profile}": "{:.1%}" for label in ("cond. ES99", "uncond. ES99") for profile in PROFILES}}, na_rep="-"
    )
)

print("\n1. H1 (frequency): PD30 by HF band (%), the same origin state compared across dates and profiles")
h1_rows = []
for estimator in PD_ESTIMATORS:
    pd_values = {label: pd_by_state(segment, estimator) for label, segment in COLUMN_SEGMENTS.items()}
    for state in TRANSIENT_STATES:
        values = {label: 100 * float(series[state]) for label, series in pd_values.items()}
        record = {"PD estimator": estimator, "state": state, **values, **band_verdicts(values)}
        for profile in PROFILES:
            if estimator == "empirical":
                record[f"Aug > Mar, 95% CIs disjoint ({profile})"] = "-"
            else:
                mar_table = CREDIBILITY_SEGMENTS[estimator][(BASELINE_SCENARIO, profile)]["table"]
                aug_table = CREDIBILITY_SEGMENTS[estimator][(STRESS_SCENARIO, profile)]["table"]
                record[f"Aug > Mar, 95% CIs disjoint ({profile})"] = verdict(greater(float(aug_table.loc[state, "pd30_cred_lo"]), float(mar_table.loc[state, "pd30_cred_hi"])))
        h1_rows.append(record)
display(pd.DataFrame(h1_rows).set_index(["PD estimator", "state"]).style.format({label: "{:.3f}" for label in COLUMN_SEGMENTS}, na_rep="-"))
b_empty_rows = {scenario: [s for s in TRANSIENT_STATES if bool(markov[(scenario, "B")]["row_empty"][s])] for scenario in SCENARIOS}
print(
    "   (baseline B: zero S7 transitions in "
    f"{int(markov[('baseline_mar2024', 'B')]['N'].loc[TRANSIENT_STATES].to_numpy().sum()):,} observed transitions; the empirical PD = 0 reflects the sample size, not safety. "
    + "; ".join(f"empty rows of B, {scenario.split('_')[0]}: {', '.join(rows) or '-'}" for scenario, rows in b_empty_rows.items())
    + ")"
)

print("\n2. H2 (severity): EAD-weighted LGD by HF band (%), under the tail shock")
for variant in MAIN_VARIANTS:  # the LGD does not depend on the PD, so every estimator gives the same column
    for estimator in PD_ESTIMATORS:
        pd.testing.assert_series_equal(main_tables[(estimator, variant)]["lgd_mean"], main_tables[("empirical", variant)]["lgd_mean"], check_exact=True)
h2_rows = []
for variant in MAIN_VARIANTS:
    for state in TRANSIENT_STATES:
        values = {label: 100 * segment_value(variant, state, "lgd_mean", segment) for label, segment in COLUMN_SEGMENTS.items()}
        h2_rows.append({"LGD": VARIANT_LABELS[variant], "state": state, **values, **band_verdicts(values)})
display(pd.DataFrame(h2_rows).set_index(["LGD", "state"]).style.format({label: "{:.3f}" for label in COLUMN_SEGMENTS}, na_rep="-"))

print("\nStress measure EAD x PD x LGD of S2-S6 (not a hypothesis): August above March, and B above A")
episode_ecl_rows, profile_ecl_rows = [], []
for profile in PROFILES:
    for estimator in PD_ESTIMATORS:
        for variant in MAIN_VARIANTS:
            base_bp, stress_bp = bp_s2s6(estimator, variant, (BASELINE_SCENARIO, profile)), bp_s2s6(estimator, variant, (STRESS_SCENARIO, profile))
            episode_ecl_rows.append({"profile": profile, "PD estimator": estimator, "LGD": VARIANT_LABELS[variant], "baseline ECL/EAD (bp)": base_bp, "stress ECL/EAD (bp)": stress_bp, "stress > baseline?": verdict(stress_bp > base_bp)})  # fmt: skip
for scenario in SCENARIOS:
    for estimator in PD_ESTIMATORS:
        for variant in MAIN_VARIANTS:
            a_bp, b_bp = bp_s2s6(estimator, variant, (scenario, "A")), bp_s2s6(estimator, variant, (scenario, "B"))
            profile_ecl_rows.append({"scenario": scenario, "PD estimator": estimator, "LGD": VARIANT_LABELS[variant], "A ECL/EAD (bp)": a_bp, "B ECL/EAD (bp)": b_bp, "B > A?": verdict(b_bp > a_bp)})  # fmt: skip
display(pd.DataFrame(episode_ecl_rows).set_index(["profile", "PD estimator", "LGD"]).style.format({"baseline ECL/EAD (bp)": "{:.3f}", "stress ECL/EAD (bp)": "{:.3f}"}))
display(pd.DataFrame(profile_ecl_rows).set_index(["scenario", "PD estimator", "LGD"]).style.format({"A ECL/EAD (bp)": "{:.3f}", "B ECL/EAD (bp)": "{:.3f}"}))

# which verdicts change with the credibility PD and with LGD3 (reference: empirical PD, LGD1)
verdicts = {}
for profile in PROFILES:
    verdicts[f"stress measure Aug > Mar, profile {profile}"] = {
        (estimator, VARIANT_LABELS[variant]): verdict(bp_s2s6(estimator, variant, (STRESS_SCENARIO, profile)) > bp_s2s6(estimator, variant, (BASELINE_SCENARIO, profile)))
        for estimator in PD_ESTIMATORS for variant in MAIN_VARIANTS
    }  # fmt: skip
for scenario in SCENARIOS:
    verdicts[f"stress measure B > A, {'Mar' if scenario == BASELINE_SCENARIO else 'Aug'}"] = {
        (estimator, VARIANT_LABELS[variant]): verdict(bp_s2s6(estimator, variant, (scenario, "B")) > bp_s2s6(estimator, variant, (scenario, "A")))
        for estimator in PD_ESTIMATORS for variant in MAIN_VARIANTS
    }  # fmt: skip
verdict_matrix = pd.DataFrame(verdicts).T
reference_column = ("empirical", VARIANT_LABELS["V1"])
verdict_matrix["changes vs (empirical, LGD1)"] = [
    ", ".join(f"({estimator}, {label})" for (estimator, label) in verdict_matrix.columns[:-1] if row[(estimator, label)] != row[reference_column]) or "-"
    for _, row in verdict_matrix.iterrows()
]
print("\nVerdicts of the stress measure (ECL/EAD of S2-S6) for every PD estimator x LGD, and the combinations that differ from (empirical, LGD1):")
display(verdict_matrix)

print("\n3. Magnitudes against the observed liquidations (no out-of-time data):")
magnitude_rows = []
for segment in SEGMENTS:
    seg_mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy()
    at_risk_n = int((seg_mask & ~is_s7).sum())
    day1_rows = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1]) & (day1["state"] != "S7")]
    observed_rate = float((day1_rows["final_state"] == "S7").mean())
    expected_emp = float(valuation.loc[seg_mask & ~is_s7, "pd_point"].sum())
    expected_cred = float(valuation.loc[seg_mask & ~is_s7, "pd_cred"].sum())
    expected_credw = float(valuation.loc[seg_mask & ~is_s7, "pd_cred_wallets"].sum())
    magnitude_rows.append(
        {"segment": segment_name(segment), "valuation S2-S6 wallets": at_risk_n,
         "expected arrivals at S7 in 30d: empirical PD": expected_emp, "credibility PD (common k)": expected_cred, "credibility PD (wallets as periods)": expected_credw,
         "expected rate (%): empirical": 100 * expected_emp / max(at_risk_n, 1), "credibility (common k)": 100 * expected_cred / max(at_risk_n, 1),
         "credibility (wallets)": 100 * expected_credw / max(at_risk_n, 1),
         "observed rate, day-1 cohort in window (%)": 100 * observed_rate, "already in S7 at t (wallets)": int((seg_mask & is_s7).sum()),
         **{f"{VARIANT_LABELS[v]} ECL/EAD S2-S6, {tag} (bp)": bp_s2s6(estimator, v, segment) for v in MAIN_VARIANTS for estimator, tag in (("credibility", "common k"), ("credibility_wallets", "wallets"))}}
    )  # fmt: skip
display(
    pd.DataFrame(magnitude_rows).set_index("segment").style.format(
        {"expected arrivals at S7 in 30d: empirical PD": "{:.1f}", "credibility PD (common k)": "{:.1f}", "credibility PD (wallets as periods)": "{:.1f}",
         "expected rate (%): empirical": "{:.2f}", "credibility (common k)": "{:.2f}", "credibility (wallets)": "{:.2f}",
         "observed rate, day-1 cohort in window (%)": "{:.2f}", **{f"{VARIANT_LABELS[v]} ECL/EAD S2-S6, {tag} (bp)": "{:.3f}" for v in MAIN_VARIANTS for tag in ("common k", "wallets")}}
    )
)  # fmt: skip
if followed_available:  # the column above counts the events seen inside the filter; the reference of Section 5 also follows the leavers
    print("Observed rate of the day-1 cohort counting the followed outcome of the leavers (reference of Section 5; the column above is the one inside the filter):")
    for segment in SEGMENTS:
        followed_rows_seg = day1.loc[(day1["scenario"] == segment[0]) & (day1["profile"] == segment[1]) & (day1["state"] != "S7")]
        print(f"  {segment_name(segment)}: {100 * float((followed_rows_seg['followed_final_state'] == 'S7').mean()):.2f}% ({int((followed_rows_seg['followed_final_state'] == 'S7').sum())} wallets)")

print("\n4. Non-zero LGD (share of S2-S6 wallets with LGD > 0, and EAD-weighted LGD of S2-S6):")
display(
    pd.concat(
        {
            "share LGD>0 (%)": 100 * pd.DataFrame({VARIANT_LABELS[v]: [variant_tables[v].loc[(s[0], s[1], "S2-S6"), "share_lgd_positive"] for s in SEGMENTS] for v in MAIN_LGD_VARIANTS}, index=SEGMENT_LABELS),
            "LGD EAD-wtd (%)": 100 * pd.DataFrame({VARIANT_LABELS[v]: [variant_tables[v].loc[(s[0], s[1], "S2-S6"), "lgd_mean"] for s in SEGMENTS] for v in MAIN_LGD_VARIANTS}, index=SEGMENT_LABELS),
        },
        axis=1,
    ).T.style.format("{:.3f}")
)
non_zero_variants = [VARIANT_LABELS[v] for v in MAIN_LGD_VARIANTS if (lgd[v][~is_s7] > 0).any()]
zero_variants = [VARIANT_LABELS[v] for v in MAIN_LGD_VARIANTS if VARIANT_LABELS[v] not in non_zero_variants]
print(f"   alternatives with LGD > 0 for at least one S2-S6 wallet: {non_zero_variants}")
print(f"   alternatives with LGD = 0 for every S2-S6 wallet: {zero_variants}")
print("   Break-even link: for a wallet entirely in one asset, LGD1 > 0 iff ES99 > break-even with bonus, and LGD1-cond > 0 iff the conditional ES99 > break-even with bonus (Sections 6.1 and 6.4):")
single_asset_table = pd.DataFrame(single_rows)
single_asset_table["ES99 > break-even?"] = single_asset_table["ES99 shock (uncond.)"] > single_asset_table["break-even (bonus)"]
single_asset_table["conditional ES99 > break-even?"] = single_asset_table["ES99 shock (cond.)"] > single_asset_table["break-even (bonus)"]
print(single_asset_table.loc[:, ["scenario", "asset", "break-even (bonus)", "ES99 shock (uncond.)", "ES99 shock (cond.)", "ES99 > break-even?", "conditional ES99 > break-even?", "LGD1", "LGD1-cond", "LGD2", "LGD3"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# **Reading of the checklist** (full run of 2026-12-08; every figure quoted here is in the printed tables and in the exports `ecl_main_not_for_prod.csv`, `ecl_profile_market_risk_by_state_not_for_prod.csv`, `markov_credibility_not_for_prod.csv`, `markov_credibility_wallets_not_for_prod.csv` and `ecl_common_params_not_for_prod.csv`). **A run on `data/sample/` only checks the code, and none of its figures is an estimate.** The single-asset figures come from Section 6.4, which depends only on the exports of notebook 03 and on the Aave parameters.
#
# 0. **Market risk: B holds the more volatile collateral on both dates; its tail shock is the larger one only on 2024-03-15.** In every band $\sigma_{t+1}$ of B is above that of A (3.71%-4.11% against 2.99%-3.00% on 2024-03-15; 4.58%-4.90% against 3.96%-3.97% on 2024-08-05), and so is the unconditional ES 99%. The conditional ES 99% of B is above that of A in every band on 2024-03-15 (10.98%-11.85% against 10.43%-10.44%) and below it in every band on 2024-08-05 (13.07%-13.47% against 13.87%-13.91%), because the volatility of ETH moved further above its long-run level than that of UNI and LINK (Section 2.1). Below, "the profile with more market risk" is B, by the conditional volatility; on 2024-08-05 it is not the profile with the larger conditional tail shock, and the readings say so where it matters.
# 1. **H1 (frequency): the part on the dates holds in every band; the part on the profiles does not hold on 2024-03-15 and depends on the PD estimator on 2024-08-05.** With the three estimators the PD30 of August is above that of March in the five bands of both profiles (for B with the empirical PD trivially, because its March PD is 0), and with both credibility estimators the 95% intervals of the two dates are disjoint in every band: with the common $k$, from 0.30% to 1.09% in `S2` of A and from 15.8% [9.3%, 23.8%] to 42.8% [39.3%, 46.3%] in `S6` of B. Credibility shrinks each row towards the collective of its own date, and the August collective is itself riskier, so this part does not depend on the estimator. The part on the profiles compares B, the profile with more market risk (item 0), with A. On 2024-03-15 B is below A in every band under every estimator: with the empirical PD by construction, and with credibility because B, with no `S7` event, takes its hazard from a collective dominated by A and WBTC (common $k$: 0.12% against 0.30% in `S2`, 15.8% against 16.1% in `S6`). That is a statement about the data (B has too few events to show a higher risk), not a proof that B is safer. On 2024-08-05 the verdict depends on the estimator: B is above A in the five bands with the empirical PD and with the wallets estimator (2.38% against 1.22% in `S2`, 71.6% against 48.5% in `S6`), and only in `S2` with the common $k$ (1.26% against 1.09%; below A in `S3`-`S6`), whose small credibility factor for the thin rows of B pulls them towards the collective. Notebook 02, Section 17.4, gives the bootstrap interval of the difference: with the common $k$ it excludes 0 from below in `S4`-`S6`; with the wallets estimator it excludes 0 from above in `S2` and `S6`. **H1 is supported for the dates, robustly, and not for the profiles**: the higher volatility of B does not show as a higher frequency in March, and in August it shows only under the estimators that give the thin rows of B their own weight.
# 2. **H2 (severity): the part on the dates holds for A under LGD3 only; the part on the profiles does not hold, and not only because of the lower LT of B.** For A the LGD3 of August is above that of March in the five bands (0.21%-0.33% against 1.53%-1.69%). The reason is the conditioning on the volatility of the valuation date: it is below its long-run level on 2024-03-15 ($\sigma_{t+1}/\sigma_{LR}$ = 0.85 for ETH) and above it on 2024-08-05 (1.27), so the conditional ES 99% of ETH goes from 10.4% to 13.9%, from below to above the WETH break-even with bonus (12.85%), and the single-asset LGD3 of WETH goes from 0.33% to 1.91%. Without the conditioning the order reverses: the LGD2 of A is lower in August in every band (1.81%-2.31% against 0.97%-1.05%) and its LGD1 is positive in March and zero in August, because the unconditional ES 99% of ETH is 14.1% in the March window and 12.0% in the August one, above and below the break-even (an open point of the methodology: the two 730-day windows overlap and only the March one contains the 2022 sell-off). The same conditioning lowers March: for every asset the LGD3 of March is below its LGD2 (the valuation date was calmer than the window average), while in August LGD3 is above LGD2 for ETH and BTC and below it for UNI and LINK (Section 6.4). So H2 for the dates rests on what LGD3 adds, the volatility state of the valuation date. For B the LGD is small on both dates (LGD3 at most 0.13% and LGD2 at most 0.42%, both in `S3` of March, where UNI is 30% of the collateral) and the direction of LGD3 changes with the band (higher in August in `S2`, `S4` and `S5`, lower in `S3`), so the part on the dates does not hold for B. UNI and LINK need more cover than their tail reaches: their break-even shocks with bonus are 15.3% for UNI on 2024-03-15 and 18.6% on 2024-08-05 (Aave lowered its LT from 0.77 to 0.74) and 27.2% for LINK, against a conditional ES 99% of 13.8% and 13.7% for UNI and 11.0% and 13.1% for LINK, so LGD1 and LGD1-cond are zero and the single-asset LGD2 and LGD3 of UNI and LINK are 0.0%-1.2% in March and 0.0%-0.24% in August, against 1.2%-1.9% (LGD2 and LGD3) for WETH in August. **The part on the profiles does not hold**: the LGD of B is below that of A in every band, on both dates and under the three LGDs. Appendix A.12 separates the two collateral parameters. With the mean LT of A and its own liquidation bonus (step 1 of C1) the LGD3 of `S2`-`S6` of B goes from 0.04% to 0.65% on 2024-03-15 and from 0.005% to 2.05% on 2024-08-05, above that of A (0.26% and 1.59%; above A in 6 of the 9 bands with wallets of B, and equal to it to the second decimal in `S4` on both dates). Part of that excess is the higher liquidation bonus of B (EAD-weighted 7.2% and 7.7% against 5.5% for A), which raises the loss: with the LT and the LB of A (step 2) the LGD3 of B is 0.21% against 0.26% on 2024-03-15 and 0.83% against 1.59% on 2024-08-05, below A in every band except `S3` of March (0.41% against 0.27%, where UNI is 30% of the collateral). So even with the parameters of A, the more volatile collateral of B does not give it the larger loss under the tail shock. On 2024-08-05 its conditional ES is the lower one (item 0). On 2024-03-15 its conditional ES is the higher one, but the LGD averages the loss over the whole conditional tail beyond the break-even, and there the point estimates give the GARCH residuals of UNI and LINK a bounded tail ($\hat\xi$ = -0.07 and -0.08, against +0.04 for ETH; their Wald intervals include 0, Section 8.6). The lower LT of B therefore attenuates a loss that, under this severity, is not higher to begin with: H2 is not supported for the profiles, and the order of the loss follows the collateral parameters and the shape of the tail beyond the break-even rather than the volatility of the collateral.
# 3. **What credibility changes, and what it does not.** (a) It removes the placeholder PD = 0 of the baseline B: the ECL of B in the baseline stops being exactly zero for LGD2 and LGD3 (it stays zero for LGD1, because there the LGD is zero, not the PD). (b) Where the weight $Z$ of the empirical row is large (the rows of A that carry the `S7` hazard), it moves the PD only slightly, so the ECL of A changes little; the two estimators differ most in the thin rows (stress B). (c) The stress measure of `S2-S6` (the tables after item 2) is above in August for both profiles under LGD2 and LGD3, with every estimator; under LGD1 the March value of A is the larger one (0.55 bp against 0 with the common $k$), because the LGD1 of A is zero in August. For A the ratio of August to March under LGD3 is about 85 with the common $k$ and about 95 with the wallets estimator (19.58 / 0.231 bp and 21.54 / 0.225 bp): a ratio of 30-day loss rates, not of premiums. Credibility changes the comparison for B: with the empirical PD the March value of B is zero, so August exceeds it trivially; with credibility the March value is positive, and August stays above it (LGD3: 0.053 against 0.014 bp with the common $k$, 0.085 against 0.012 bp with the wallets estimator) because the PD of August is much higher, although the LGD3 of B is lower in August (item 2). B stays below A on both dates under LGD2 and LGD3. (d) It does not repair the time-inhomogeneity of stress: the in-sample backtest of Section 5 (its reference, the followed comparison) shows that, in stress, the chain over-predicts the liquidations of its own calibration window with all three matrices, because credibility shrinks across collateral classes and not across days. The stress PD, with either estimator, therefore reflects a hazard concentrated at the end of the window and is read as such, not as a bound.
# 4. **Magnitudes and non-zero LGD.** The expected number of arrivals at `S7` with a credibility PD is a row-by-row convex combination of the empirical and the collective hazard: the change is largest for the thin rows (baseline B: from 0 to a positive expected count) and negligible where $Z$ is large. In stress the 30-day expected incidence is several times the in-window incidence of the day-1 cohort (the table counts the events inside the filter; the followed count of Section 5, the reference, adds the leavers and is printed below it), as in Section 5. LGD1 is a threshold: positive only where the ES 99% exceeds the break-even with bonus (WETH-type collateral in the baseline); LGD1-cond only for WETH in stress. LGD2 gives a positive LGD to every wallet (the GPD tail has no upper bound); LGD3 to every wallet except those whose collateral is essentially LINK in the baseline, where no node of the conditional tail reaches the break-even, and UNI in stress is almost zero. Most of the tail average of LGD2 and LGD3 comes from quantiles beyond the 730 observations (notebook 03, Sections 18 and 19.6), so both rest on the extrapolated shape of the GPD.
# 5. **LGD3-$\tau$ (Section 8.4).** The direction follows the volatility term structure: where $\sigma_{t+1} < \sigma_{LR}$ (baseline: ETH, BTC, LINK) the expected volatility on the day of the event is higher than the one-day-ahead one, so LGD3-$\tau$ is above LGD3; where $\sigma_{t+1} > \sigma_{LR}$ (stress, all four assets) it is below. Part of the baseline-stress gap of LGD3 is therefore the use of the next-day volatility for an event that the chain places, on average, well inside the horizon (the mean day by state is printed: early for `S6`, late for `S2`); LGD3-$\tau$ narrows that gap. It remains an approximation (the forecast volatility of a day is not the volatility conditional on the liquidation happening that day) and its size has to be read from the full run, for each estimator.

# %% [markdown]
# ## Appendix: discarded LGD variants and sensitivities
#
# **Why these variants are kept.** They are the sensitivities requested earlier in the project (the liquidation bonus, the Health Factor at entry observed in the data, the level of the ES, a multi-day horizon, a de-peg of the stablecoins), and they show how much each choice moves the ECL. They are exported together with LGD1 and LGD2 (Section 10.1), but they are not part of the main flow.
#
# **Why they are not LGD candidates.** (i) The multi-day horizons ($h = 3, 5$ days; V4 and V4t) are not supported by the observed liquidation latency (Appendix A.4), and the 30-day path to the trigger is already inside the PD. (ii) A higher confidence level (V3, V3b and their tail-averaged twins) raises the LGD without an economic reason that distinguishes one scenario from the other: it is a more conservative setting, not a better description of the event. (iii) V0, V1nb, V2 and the de-peg variants isolate one ingredient of the formula and are shown to document it.
#
# In this appendix **V1 is LGD1 and V1t is LGD2** of the main flow, and the internal variant codes are used throughout. Every variant shares the exposure of the main flow and the **empirical PD** (Section 4.1), as in the export of Section 10.1; the credibility PD and LGD3 are not crossed with these variants. **The numerical readings of A.8 were written on a run before the EVT window excluded day $t$ and before the credibility PD and LGD3 existed: refresh them with the full run** (the arguments about the ranking of the variants do not depend on that).
#
# | Variant | Definition |
# |---|---|
# | **V0** "original project formula" | $\mathrm{LGD} = \max\!\big(0,\, 1 - \tfrac{C_w \sum_k s_k (1-\text{shock}_k)}{D_w}\big)$ with the **current** collateral $C_w$ and debt $D_w$ at $t$, ES 99% (1 day), no liquidation bonus |
# | **V1nb** | V1 without the bonus ($LB_w = 0$): isolates the effect of the bonus |
# | **V2** "empirical HF at entry (gap risk)" | V1 averaged over the empirical distribution of $HF_{entry}$ of the `S7` entries of the same scenario $\times$ profile calibration window |
# | **V3** / **V3b** | V1 with ES 99.5% / ES 99.9% (1 day); 99.9% is **out of sample** for the 730-day window |
# | **V4** ($h = 3$, $h = 5$) | V1 with the ES 99% of an $h$-day loss (Monte Carlo rows of notebook 03) |
# | **V2t**, **V3t**, **V3bt**, **V4t** ($h = 3$, $h = 5$) "tail-averaged" | The same shock, HF and parameters as V2, V3, V3b and V4, but the LGD is **averaged over the comonotonic tail** instead of evaluated at the mean tail shock, as LGD2 does for V1: $ES_p(\mathrm{LGD}_w)$ |
# | **S-depeg** | V1 with the stablecoin part of the **collateral** valued at 0.88 (USDC low of March 2023) |
# | **S-depeg-debt** (`S_depeg_debt_up05`, `_up1`, `_up2`, `_down12`) | V1 with a move $u$ of the **debt** stablecoin (relative to USD) between the trigger and the liquidation, so that the collateral retention in debt units becomes $\text{retention}/(1+u)$: $u = +0.5\%,\ +1\%,\ +2\%$ (the debt stablecoin appreciates: an extra collateral shock) and $u = -12\%$ (the March 2023 low of USDC/DAI, in the direction that *reduces* the loss) |
#
# **Why V0 is shown.** V0 is the formula of the original project. It applies the shock to the *current* position of a healthy wallet, so it asks "would a one-day crash from here wipe out the collateral?" instead of "what is lost once the wallet is liquidated?". It is shown only to document why it is (almost) zero and why it mixes PD and LGD.

# %% [markdown]
# ### A.1 Shocks and break-even for the other specifications
#
# The discarded variants use the shock specifications that the main flow does not need: ES 99.5% (V3) and ES 99.9% (V3b; **out of sample** for the 730-day window), both at one day in closed form, and the Monte Carlo ES 99% of an $h$-day loss for $h = 3$ and $h = 5$ (V4). Their tail nodes are validated like the ones of Section 6.1 (the node mean must reproduce the ES price shock, and the shocks must not decrease along the tail). The table gives the shocks of **every** specification, and the break-even table is extended with the ES 99.5% column.

# %%
APPENDIX_SHOCK_SPECS = [spec for spec in SHOCK_SPECS if spec not in MAIN_SHOCK_SPECS]
tail_nodes_by_spec.update(build_tail_nodes(APPENDIX_SHOCK_SPECS))
DEPEG_STABLE_SHOCK = 0.12  # stablecoin collateral valued at 0.88

print("\nES price shocks of every specification (fraction of the price lost):")
display(shock_summary(list(SHOCK_SPECS)).style.format({a: "{:.4f}" for a in ["ETH", "BTC", "UNI", "LINK"]}))

breakeven_check["ES99.5 h=1 shock"] = [asset_shocks(s, "ES995_h1")[a] for s, a in zip(breakeven_check["scenario"], breakeven_check["asset"])]
breakeven_check["ES99.5 > break-even (bonus)?"] = breakeven_check["ES99.5 h=1 shock"] > breakeven_check["breakeven_with_bonus"]
print("\nBreak-even shocks (Aave LT/LB) versus the ES shocks, with the ES99.5 column used by V3:")
display(breakeven_check.set_index(["scenario", "aave_symbol"]).drop(columns=["asset"]).round(4))

# %% [markdown]
# ### A.2 Debt-side stablecoin move: channel and break-even debt move $u^*$
#
# **Units.** The loss is measured in units of the *debt* stablecoin (the currency of the Deficit Buffer), and the base variants keep that stablecoin at parity. Two facts support it. (i) The EVT shocks of notebook 03 come from ETHUSDT and the other Binance `*USDT` pairs, so they are already price changes in USDT units and nothing is converted to USD. (ii) On the Health Factor side (notebook 02) stablecoins and LSTs are valued at their **Aave oracle price**, which stayed close to 1: the observed USDC/USDT/DAI oracle range is 0.9988-1.0024 in the baseline window and 0.9992-1.0009 in the stress window.
#
# **Channel.** Let the debt stablecoin move by $u$ relative to USD between the liquidation trigger and the liquidation. The debt is fixed in units of that stablecoin, so its USD value is multiplied by $(1+u)$ while the collateral keeps its post-shock USD value: the collateral retention in debt units becomes $\text{retention}/(1+u)$ and
#
# $$\mathrm{LGD}_w(u) = \max\!\Big(0,\ 1 - \tfrac{HF_{entry}}{LT_w}\,\tfrac{\sum_k s_k (1-\text{shock}_k)}{(1+LB_w)\,(1+u)}\Big).$$
#
# An **upward** move ($u>0$) acts like an extra collateral shock (the stablecoin to be repaid became more expensive). A **downward** move ($u<0$; the historical case is USDC/DAI near 0.88 in March 2023) makes the debt cheaper in USD and **reduces** the loss. The EVT shocks themselves are not touched: $u$ is a separate, exploratory stress added on top of them, applied through `debt_move` in `lgd_at_entry`.
#
# **Why the debt side and not the collateral side.** The collateral-side de-peg `S_depeg` (stablecoin collateral valued at 0.88) is immaterial because stablecoins are only a tiny part of the collateral of these portfolios (the aggregate share is printed below, roughly 0.03%-0.16% depending on the segment), whereas the *whole* debt is a stablecoin.
#
# **Break-even debt move.** For a wallet entirely in one asset, V1 turns positive when $(1-\text{shock})/(1+u^*) = LT\,(1+LB)$, that is
#
# $$u^* = \frac{1-\text{shock}}{LT\,(1+LB)} - 1 .$$
#
# V1 is positive for $u > u^*$. A **negative** $u^*$ means V1 is already positive without any move of the debt stablecoin (the ES shock exceeds the break-even shock with bonus); a positive $u^*$ is the appreciation of the debt stablecoin that the liquidation bonus and the LT margin can absorb before the first loss. The table shows $u^*$ at ES 99% ($h = 1$) for each collateral symbol and scenario, and which of the four debt moves of the variants makes the single-asset V1 positive.

# %%
DEBT_MOVES = {  # variant -> move u of the debt stablecoin relative to USD between trigger and liquidation
    "S_depeg_debt_up05": 0.005,
    "S_depeg_debt_up1": 0.01,
    "S_depeg_debt_up2": 0.02,
    "S_depeg_debt_down12": -0.12,
}
assert all(move > -1.0 for move in DEBT_MOVES.values()), "A debt move of -100% or lower is not defined."

debt_breakeven = breakeven[["scenario", "aave_symbol", "lt", "lb"]].copy()
debt_breakeven["ES99 h=1 shock"] = [asset_shocks(s, "ES99_h1")[a] for s, a in zip(breakeven["scenario"], breakeven["asset"])]
debt_breakeven["u* (%)"] = 100 * ((1.0 - debt_breakeven["ES99 h=1 shock"]) / (debt_breakeven["lt"] * (1.0 + debt_breakeven["lb"])) - 1.0)
# u* < 0 exactly when the ES99 shock exceeds the break-even shock with bonus (same condition, other unit)
assert ((debt_breakeven["u* (%)"] < 0) == (debt_breakeven["ES99 h=1 shock"] > breakeven["breakeven_with_bonus"])).all()
for variant, move in DEBT_MOVES.items():
    debt_breakeven[f"{variant}: LGD > 0"] = (100 * move) > debt_breakeven["u* (%)"]
print("Break-even debt move u* at ES99 (h = 1): V1 of a single-asset wallet is positive for u > u* (negative u* = V1 already positive):")
display(
    debt_breakeven.set_index(["scenario", "aave_symbol"]).style.format(
        {"lt": "{:.2f}", "lb": "{:.2f}", "ES99 h=1 shock": "{:.4f}", "u* (%)": "{:+.3f}"}
    )
)

stable_share = valuation.groupby(["scenario", "profile"])[["stable_usd", "total_collateral_usd"]].sum()
stable_share = (100 * stable_share["stable_usd"] / stable_share["total_collateral_usd"]).rename("stablecoin share of the collateral (%)")
print("\nStablecoin share of the collateral of the valuation cohort (why the collateral-side de-peg S_depeg is immaterial):")
display(stable_share.to_frame().style.format("{:.3f}"))

# %% [markdown]
# ### A.3 Other LGD functions, with unit checks
#
# `lgd_current_position` is V0; `lgd_at_entry` with `bonus=False` is V1nb, and with another retention (ES 99.5%, ES 99.9%, $h$-day ES, de-peg of the stablecoin collateral) it is V3, V3b, V4 and S-depeg, and with `debt_move` the S-depeg-debt variants; `lgd_empirical_entry` is V2 and `lgd_tail_empirical_entry` (the tail-averaged LGD averaged over the empirical $HF_{entry}$ pool) is V2t. The unit checks continue those of Section 6.2 on the same synthetic one-asset wallets: V1nb is positive exactly when the ES shock exceeds `breakeven_no_bonus` and never above V1; and, for the debt move, the LGD is positive exactly when $u$ exceeds the break-even debt move $u^*$ of Appendix A.2.

# %%
def lgd_current_position(collateral: np.ndarray, debt: np.ndarray, retention: np.ndarray) -> np.ndarray:
    """V0: max(0, 1 - C (1 - shock) / D) on the current position, no bonus."""
    return np.maximum(0.0, 1.0 - (collateral / debt) * retention)


def lgd_empirical_entry(entry_pool: np.ndarray, lt_w: np.ndarray, lb_w: np.ndarray, retention: np.ndarray) -> np.ndarray:
    """V2: V1 averaged over an empirical sample of HF_entry values (equal weights)."""
    coverage = (entry_pool[None, :] / lt_w[:, None]) * (retention / (1.0 + lb_w))[:, None]
    return np.maximum(0.0, 1.0 - coverage).mean(axis=1)


def lgd_tail_empirical_entry(entry_pool: np.ndarray, lt_w: np.ndarray, lb_w: np.ndarray, retention_nodes: np.ndarray) -> np.ndarray:
    """V2t: the tail-averaged LGD averaged over an empirical sample of HF_entry values (equal weights)."""
    values, counts = np.unique(entry_pool, return_counts=True)
    total = np.zeros(len(lt_w))
    for value, count in zip(values, counts):
        total += count * lgd_tail_average(np.full(len(lt_w), value), lt_w, lb_w, retention_nodes)
    return total / counts.sum()


for record, (_, row) in zip(unit_rows, breakeven.iterrows()):
    shock = asset_shocks(row["scenario"], "ES99_h1")[row["asset"]]
    single_retention = np.array([1.0 - shock])
    one = (np.array([1.0]), np.array([row["lt"]]), np.array([row["lb"]]))
    lgd_bonus = lgd_at_entry(*one, single_retention)[0]
    lgd_no_bonus = lgd_at_entry(*one, single_retention, bonus=False)[0]
    assert (lgd_no_bonus > 0) == (shock > row["breakeven_no_bonus"]), f"V1nb sign mismatch for {row['scenario']}/{row['aave_symbol']}."
    assert lgd_bonus >= lgd_no_bonus
    record["LGD V1nb"] = lgd_no_bonus
print("Unit checks passed: V1nb > 0 iff ES99 > break-even without bonus; V1 >= V1nb.")

# debt move: default 0 changes nothing, the LGD is zero just below u* and positive just above it, and it is increasing in u
for _, row in debt_breakeven.iterrows():
    args = (np.array([1.0]), np.array([row["lt"]]), np.array([row["lb"]]), np.array([1.0 - row["ES99 h=1 shock"]]))
    u_star = row["u* (%)"] / 100
    assert np.array_equal(lgd_at_entry(*args, debt_move=0.0), lgd_at_entry(*args)), "debt_move = 0 must not change the LGD."
    assert lgd_at_entry(*args, debt_move=u_star - 1e-6)[0] == 0.0, f"{row['scenario']}/{row['aave_symbol']}: LGD > 0 below u*."
    assert lgd_at_entry(*args, debt_move=u_star + 1e-6)[0] > 0.0, f"{row['scenario']}/{row['aave_symbol']}: LGD = 0 above u*."
    assert abs(lgd_at_entry(*args, debt_move=u_star)[0]) < 1e-12, f"{row['scenario']}/{row['aave_symbol']}: LGD(u*) != 0."
    grid = [lgd_at_entry(*args, debt_move=u)[0] for u in sorted(DEBT_MOVES.values())]
    assert all(a <= b + 1e-15 for a, b in zip(grid, grid[1:])), "The LGD must not decrease with the debt move."
    for variant, move in DEBT_MOVES.items():
        assert (lgd_at_entry(*args, debt_move=move)[0] > 0) == bool(row[f"{variant}: LGD > 0"]), f"{variant}: sign mismatch with u*."
print("Unit checks passed: debt_move = 0 is the identity; single-asset V1 is 0 below u* and > 0 above it; LGD is non-decreasing in the debt move.")

display(pd.DataFrame(unit_rows)[["scenario", "asset", "ES99 shock", "LGD1 (V1)", "LGD V1nb", "LGD2 (V1t)"]].set_index(["scenario", "asset"]).style.format("{:.4f}"))

# %% [markdown]
# ### A.4 Empirical Health Factor at `S7` entry (input of V2) and liquidation latency
#
# V2 needs the distribution of the Health Factor at which wallets actually enter `S7`. The entries observed in the calibration window $[t-30, t]$ are taken from the cohort file:
#
# - `day1` cohort wallets that **end in `S7`** by $t$ (the calibration outcome), **excluding the wallets already in `S7` on day 1** (they are persistent under-water positions, most of them never liquidated, not transitions into `S7`), and
# - valuation-cohort wallets that are in `S7` at $t$ (their entry falls in the last interval of the window) and are not already counted from the day-1 cohort (late entrants, re-entries).
#
# Each wallet appears once. For an entry triggered by the Health Factor (`s7_trigger = hf`) the observed `hf_at_s7_entry` ($\le 1$) is used; for an entry triggered by a `liquidationCall` the previous-day HF is above 1 by construction, so $HF_{entry} = 1$ (the Health Factor at the moment of the liquidation). **If a segment has fewer than 10 entries, the entries of profiles A and B of the same scenario are pooled and the segment is flagged.** The `oot_*` columns are not used; the entries of $(t, t+30]$ are not part of the calibration window.
#
# **Latency.** `days_s7_to_liquidation` is the number of days from the first snapshot with $HF \le 1$ to the first `liquidationCall` (0 for a `liquidationCall` entry by construction; empty if no liquidation followed). It describes how long a wallet stays under water before it is liquidated and is *not* an input of any variant: the horizons $h = 3, 5$ of V4 are fixed scenarios. Note that this variable can look beyond $t$ (the event file spans $t+30$), so it is descriptive only.

# %%
MIN_POOL_ENTRIES = 10


def build_s7_entry_pool(cohorts: pd.DataFrame, include_initial_s7: bool = False) -> pd.DataFrame:
    """S7 entries of the calibration window with the HF_entry used by V2 (one row per wallet).

    Wallets already in S7 on day 1 (persistent under-water positions, not transitions) are left out unless
    ``include_initial_s7`` is True (sensitivity only).
    """
    day1_rows = cohorts.loc[cohorts["cohort"] == "day1"]
    day1_s7_wallets = day1_rows.loc[day1_rows["final_state"] == "S7", ["scenario", "user_id"]]
    keep_day1 = (day1_rows["final_state"] == "S7") & ((day1_rows["state"] != "S7") | include_initial_s7)
    entries_day1 = day1_rows.loc[keep_day1].assign(source="day-1 cohort")
    valuation_s7 = cohorts.loc[(cohorts["cohort"] == "valuation") & (cohorts["state"] == "S7")]
    merged = valuation_s7.merge(day1_s7_wallets.assign(_in_day1=True), on=["scenario", "user_id"], how="left")
    entries_valuation = merged.loc[merged["_in_day1"].isna()].drop(columns="_in_day1").assign(source="valuation cohort (late/re-entry)")
    pool = pd.concat([entries_day1, entries_valuation], ignore_index=True)
    assert pool["s7_trigger"].isin(["hf", "liquidation_call"]).all(), "An S7 entry without trigger."
    assert not pool.duplicated(["scenario", "user_id"]).any()
    hf_trigger = pool["s7_trigger"] == "hf"
    assert (pool.loc[hf_trigger, "hf_at_s7_entry"] <= 1.0 + 1e-9).all(), "An hf-triggered S7 entry has HF > 1."
    assert pool.loc[hf_trigger, "hf_at_s7_entry"].notna().all(), "An hf-triggered S7 entry without HF."
    pool["hf_entry"] = np.where(hf_trigger, np.minimum(pool["hf_at_s7_entry"], 1.0), 1.0)
    return pool[["scenario", "profile", "user_id", "source", "s7_trigger", "hf_at_s7_entry", "hf_entry", "days_s7_to_liquidation"]]


s7_pool = build_s7_entry_pool(cohorts_all)

entry_pools: dict[tuple[str, str], np.ndarray] = {}
pool_flags: dict[tuple[str, str], str] = {}
for segment in SEGMENTS:
    own = s7_pool.loc[(s7_pool["scenario"] == segment[0]) & (s7_pool["profile"] == segment[1]), "hf_entry"].to_numpy()
    if len(own) >= MIN_POOL_ENTRIES:
        entry_pools[segment], pool_flags[segment] = own, "own segment"
    else:
        entry_pools[segment] = s7_pool.loc[s7_pool["scenario"] == segment[0], "hf_entry"].to_numpy()
        pool_flags[segment] = f"POOLED A+B (own segment has only {len(own)} entries)"
    assert len(entry_pools[segment]) >= MIN_POOL_ENTRIES, f"{segment}: fewer than {MIN_POOL_ENTRIES} entries even pooled."


def quantile_row(values: np.ndarray) -> dict:
    """Min, quartiles, median, max and share below 1 of an HF_entry sample."""
    return {"n": len(values), "min": values.min(), "p25": np.quantile(values, 0.25), "median": np.median(values),
            "p75": np.quantile(values, 0.75), "max": values.max(), "share HF_entry < 1 (%)": 100 * float((values < 1.0 - 1e-12).mean())}  # fmt: skip


pool_rows = []
for segment in SEGMENTS:
    own = s7_pool.loc[(s7_pool["scenario"] == segment[0]) & (s7_pool["profile"] == segment[1])]
    pool_rows.append(
        {"segment": segment_name(segment), "entries": len(own), "via hf": int((own["s7_trigger"] == "hf").sum()),
         "via liquidationCall": int((own["s7_trigger"] == "liquidation_call").sum()), "V2 uses": pool_flags[segment],
         **{f"V2 pool {k}": v for k, v in quantile_row(entry_pools[segment]).items() if k != "n"}, "V2 pool n": len(entry_pools[segment])}
    )  # fmt: skip
print("S7 entries of the calibration window and the HF_entry sample V2 uses (HF_entry = 1 for liquidationCall entries):")
display(pd.DataFrame(pool_rows).set_index("segment").T)

hf_entries = s7_pool.loc[s7_pool["s7_trigger"] == "hf"]
print("\nEntries triggered by the Health Factor (the only ones with HF_entry < 1) and their latency to the first liquidationCall:")
latency_rows = []
for segment in SEGMENTS:
    own = hf_entries.loc[(hf_entries["scenario"] == segment[0]) & (hf_entries["profile"] == segment[1])]
    liquidated = own["days_s7_to_liquidation"].dropna()
    latency_rows.append(
        {"segment": segment_name(segment), "hf entries": len(own), "never liquidated in the file": int(own["days_s7_to_liquidation"].isna().sum()),
         "liquidated: n": len(liquidated), "days median": liquidated.median() if len(liquidated) else np.nan,
         "days mean": liquidated.mean() if len(liquidated) else np.nan, "days max": liquidated.max() if len(liquidated) else np.nan,
         "HF_entry min": own["hf_entry"].min() if len(own) else np.nan, "HF_entry median": own["hf_entry"].median() if len(own) else np.nan}
    )  # fmt: skip
latency = pd.DataFrame(latency_rows).set_index("segment")
display(latency)
initial_s7 = day1.loc[day1["state"] == "S7"]
print("\nWallets already in S7 on day 1 (excluded from the V2 pool): persistent under-water positions that were not liquidated")
display(
    initial_s7.groupby(["scenario", "profile"]).agg(
        n=("user_id", "size"), debt_usd_median=("total_debt_usd", "median"), hf_min=("health_factor", "min"),
        hf_median=("health_factor", "median"), never_liquidated=("days_s7_to_liquidation", lambda x: int(x.isna().sum())),
    )
)
share_same_interval = (s7_pool["s7_trigger"] == "liquidation_call").groupby([s7_pool["scenario"], s7_pool["profile"]]).mean()
print("Share of S7 entries that were liquidated inside the daily interval in which they crossed HF = 1 (liquidationCall entries, latency 0 by construction):")
display(share_same_interval.rename("share").to_frame().style.format("{:.1%}"))

# %% [markdown]
# ### A.5 LGD of every wallet under the discarded variants
#
# LGD1 (`V1`) and LGD2 (`V1t`) were computed in Section 6.3 and are reused here. Wallets in `S2`-`S6` take $HF_{entry} = 1$ (V1 family) or the empirical sample (V2). Wallets already in `S7` at $t$ take their own entry, $HF_{entry} = \min(1, HF_{observed})$, in every variant of the V1 family (including V2: the entry has already happened, so no distribution is needed); V0 uses the current $C_w, D_w$ as for everybody. The four S-depeg-debt variants are V1 with $HF_{entry} = 1$, ES 99% ($h = 1$), the real $LT_w$ and $LB_w$ and only the debt move $u$ of Appendix A.2 changed (`debt_move` in `lgd_at_entry`). The tail-averaged variants (`V1t`, `V2t`, `V3t`, `V3bt`, `V4t_h3`, `V4t_h5`) use the same $HF_{entry}$, $LT_w$, $LB_w$ and specification as their plug-in twin, with the LGD averaged over the tail nodes. Assertions, for all 19 variants: $0 \le \mathrm{LGD}_w \le 1$, no missing value, for the debt moves $\mathrm{LGD}_{down12} \le \mathrm{LGD}_{V1} \le \mathrm{LGD}_{up05} \le \mathrm{LGD}_{up1} \le \mathrm{LGD}_{up2}$, and every `*t` variant at least as large as its plug-in twin (Jensen), with the same orderings in the level, the horizon and $HF_{entry}$. A memo after the assertions shows how fragile V2 is to the treatment of the wallets that were already in `S7` on day 1.

# %%
DEBT_VARIANTS = list(DEBT_MOVES)  # S_depeg_debt_up05, _up1, _up2, _down12 (order of DEBT_MOVES)
TAIL_VARIANTS = {"V1t": "V1", "V2t": "V2", "V3t": "V3", "V3bt": "V3b", "V4t_h3": "V4_h3", "V4t_h5": "V4_h5"}  # tail-averaged -> plug-in twin
VARIANT_ORDER = ["V0", "V1nb", "V1", "V2", "V3", "V3b", "V4_h3", "V4_h5"] + list(TAIL_VARIANTS) + ["S_depeg"] + DEBT_VARIANTS
VARIANT_DESCRIPTION = {
    "V0": "original formula, current position, ES99 h=1, no bonus",
    "V1nb": "V1 without liquidation bonus",
    "V1": "conditional on the event, HF_entry=1, LT_w, bonus, ES99 h=1 (base candidate)",
    "V2": "V1 averaged over empirical HF_entry of S7 entries (gap risk)",
    "V3": "V1 with ES 99.5% h=1",
    "V3b": "V1 with ES 99.9% h=1 (OUT OF SAMPLE)",
    "V4_h3": "V1 with ES99 of a 3-day loss (Monte Carlo)",
    "V4_h5": "V1 with ES99 of a 5-day loss (Monte Carlo)",
    "V1t": "V1 with the LGD averaged over the comonotonic tail (ES99 of the loss, h=1)",
    "V2t": "V2 with the LGD averaged over the comonotonic tail",
    "V3t": "V3 with the LGD averaged over the comonotonic tail (ES 99.5%, h=1)",
    "V3bt": "V3b with the LGD averaged over the comonotonic tail (ES 99.9%, h=1, OUT OF SAMPLE)",
    "V4t_h3": "V4_h3 with the LGD averaged over the comonotonic tail (3-day loss, Monte Carlo quantiles)",
    "V4t_h5": "V4_h5 with the LGD averaged over the comonotonic tail (5-day loss, Monte Carlo quantiles)",
    "S_depeg": "V1 with stablecoin collateral valued at 0.88",
    "S_depeg_debt_up05": "V1 with the debt stablecoin up 0.5% vs USD (retention / 1.005)",
    "S_depeg_debt_up1": "V1 with the debt stablecoin up 1% vs USD (retention / 1.01)",
    "S_depeg_debt_up2": "V1 with the debt stablecoin up 2% vs USD (retention / 1.02)",
    "S_depeg_debt_down12": "V1 with the debt stablecoin down 12% vs USD (retention / 0.88; reduces the loss)",
}
assert set(VARIANT_DESCRIPTION) == set(VARIANT_ORDER) and len(set(VARIANT_ORDER)) == len(VARIANT_ORDER)
display(pd.DataFrame({"variant": VARIANT_ORDER, "description": [VARIANT_DESCRIPTION[v] for v in VARIANT_ORDER]}).set_index("variant"))


# ---- shocks and retention of the other specifications --------------------------------------------------------
for spec in APPENDIX_SHOCK_SPECS:
    shock_by_spec[spec] = {scenario: group_shock_vector(scenario, spec) for scenario in SCENARIOS}
    retention[spec] = collateral_retention(valuation, shock_by_spec[spec])
depeg_vectors = {scenario: group_shock_vector(scenario, "ES99_h1", stable_shock=DEPEG_STABLE_SHOCK) for scenario in SCENARIOS}
retention["depeg"] = collateral_retention(valuation, depeg_vectors)
assert all((r > 0).all() and (r <= 1 + 1e-12).all() for r in retention.values())

collateral, debt = valuation["total_collateral_usd"].to_numpy(), valuation["total_debt_usd"].to_numpy()

# ---- LGD per plug-in variant (V1 is computed in Section 6.3) -------------------------------------------------
lgd["V0"] = lgd_current_position(collateral, debt, retention["ES99_h1"])
lgd["V1nb"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES99_h1"], bonus=False)
lgd["V2"] = lgd["V1"].copy()  # S7 at valuation keeps its own entry
for segment in SEGMENTS:
    mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & ~is_s7).to_numpy()
    lgd["V2"][mask] = lgd_empirical_entry(entry_pools[segment], lt_w[mask], lb_w[mask], retention["ES99_h1"][mask])
lgd["V3"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES995_h1"])
lgd["V3b"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES999_h1"])
lgd["V4_h3"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES99_h3"])
lgd["V4_h5"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES99_h5"])
lgd["S_depeg"] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["depeg"])
for variant, move in DEBT_MOVES.items():
    lgd[variant] = lgd_at_entry(hf_entry_v1, lt_w, lb_w, retention["ES99_h1"], debt_move=move)

# ---- tail-averaged twins (V1t = LGD2 is computed in Section 6.3): the same specification, LGD averaged over the tail nodes
TAIL_VARIANT_SPEC = {"V1t": "ES99_h1", "V2t": "ES99_h1", "V3t": "ES995_h1", "V3bt": "ES999_h1", "V4t_h3": "ES99_h3", "V4t_h5": "ES99_h5"}
for spec in sorted(set(TAIL_VARIANT_SPEC.values())):
    retention_nodes = collateral_retention_nodes(valuation, tail_nodes_by_spec[spec])
    assert np.allclose(retention_nodes.mean(axis=1), retention[spec], rtol=0.0, atol=TAIL_NODE_TOLERANCE), f"{spec}: node retention != retention."
    for variant in [v for v, s in TAIL_VARIANT_SPEC.items() if s == spec and v not in ("V1t", "V2t")]:
        lgd[variant] = lgd_tail_average(hf_entry_v1, lt_w, lb_w, retention_nodes)
    if spec == TAIL_VARIANT_SPEC["V2t"]:
        lgd["V2t"] = lgd["V1t"].copy()  # S7 at valuation keeps its own entry
        for segment in SEGMENTS:
            mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & ~is_s7).to_numpy()
            lgd["V2t"][mask] = lgd_tail_empirical_entry(entry_pools[segment], lt_w[mask], lb_w[mask], retention_nodes[mask])
    del retention_nodes

for variant in VARIANT_ORDER:
    values = lgd[variant]
    assert values.shape == (len(valuation),) and np.isfinite(values).all(), f"{variant}: invalid LGD."
    assert (values >= 0).all() and (values <= 1 + 1e-12).all(), f"{variant}: LGD outside [0, 1]."
# monotonicity checks implied by the definitions
assert (lgd["V1"] >= lgd["V1nb"] - 1e-15).all(), "The bonus must not reduce the LGD."
assert (lgd["V3"] >= lgd["V1"] - 1e-15).all() and (lgd["V3b"] >= lgd["V3"] - 1e-15).all(), "A higher ES level must not reduce the LGD."
assert (lgd["V4_h5"] >= lgd["V4_h3"] - 1e-15).all() and (lgd["V4_h3"] >= lgd["V1"] - 1e-15).all()
assert (lgd["S_depeg"] >= lgd["V1"] - 1e-15).all()
assert (lgd["V2"] >= lgd["V1"] - 1e-15).all(), "HF_entry <= 1 in the pool: V2 cannot be below V1."
assert (lgd["S_depeg_debt_down12"] <= lgd["V1"] + 1e-15).all(), "A fall of the debt stablecoin must not increase the LGD."
assert (lgd["V1"] <= lgd["S_depeg_debt_up05"] + 1e-15).all(), "A rise of the debt stablecoin must not reduce the LGD."
assert (lgd["S_depeg_debt_up05"] <= lgd["S_depeg_debt_up1"] + 1e-15).all() and (lgd["S_depeg_debt_up1"] <= lgd["S_depeg_debt_up2"] + 1e-15).all()
# tail-averaged variants: Jensen against the plug-in twin, and the same orderings (slack = node tolerance x 1 / (LT (1 + LB)))
node_slack = TAIL_NODE_TOLERANCE / (lt_w * (1.0 + lb_w))
for tail_variant, twin in TAIL_VARIANTS.items():
    assert (lgd[tail_variant] >= lgd[twin] - node_slack).all(), f"{tail_variant} below {twin}: Jensen's inequality fails."
assert (lgd["V2t"] >= lgd["V1t"] - 1e-15).all(), "HF_entry <= 1 in the pool: V2t cannot be below V1t."
assert (lgd["V3t"] >= lgd["V1t"] - node_slack).all() and (lgd["V3bt"] >= lgd["V3t"] - node_slack).all(), "A deeper tail must not reduce the LGD."
assert (lgd["V4t_h3"] >= lgd["V1t"] - node_slack).all() and (lgd["V4t_h5"] >= lgd["V4t_h3"] - node_slack).all(), "A longer horizon must not reduce the LGD."
print(
    "LGD assertions passed for all variants: finite, 0 <= LGD <= 1, and the expected orderings V1nb <= V1 <= V2, V1 <= V3 <= V3b, V1 <= V4_h3 <= V4_h5, V1 <= S_depeg, "
    "S_depeg_debt_down12 <= V1 <= S_depeg_debt_up05 <= up1 <= up2; every *t variant >= its plug-in twin (Jensen), V1t <= V2t, V1t <= V3t <= V3bt, V1t <= V4t_h3 <= V4t_h5."
)

# ---- memo: V2 if the persistent under-water positions of day 1 were treated as S7 entries -----------------
pool_with_initial = build_s7_entry_pool(cohorts_all, include_initial_s7=True)
lgd_v2_memo = lgd["V1"].copy()
memo_rows = []
for segment in SEGMENTS:
    mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & ~is_s7).to_numpy()
    own = pool_with_initial.loc[(pool_with_initial["scenario"] == segment[0]) & (pool_with_initial["profile"] == segment[1]), "hf_entry"].to_numpy()
    sample = own if len(own) >= MIN_POOL_ENTRIES else pool_with_initial.loc[pool_with_initial["scenario"] == segment[0], "hf_entry"].to_numpy()
    lgd_v2_memo[mask] = lgd_empirical_entry(sample, lt_w[mask], lb_w[mask], retention["ES99_h1"][mask])
    ead_all = valuation["total_debt_usd"].to_numpy()
    ead_pd = ead_all * valuation["pd_point"].to_numpy()
    memo_rows.append(
        {"segment": segment_name(segment), "pool size": len(sample), "entries with HF_entry < 0.5": int((sample < 0.5).sum()),
         "V2 as defined: ECL/EAD S2-S6 (bp)": 1e4 * float((ead_pd * lgd["V2"])[mask].sum() / ead_all[mask].sum()),
         "V2 + initial-S7 positions: ECL/EAD S2-S6 (bp)": 1e4 * float((ead_pd * lgd_v2_memo)[mask].sum() / ead_all[mask].sum())}
    )  # fmt: skip
print("Memo (not a variant, not exported): V2 is fragile to a handful of extreme HF_entry values. Counting the wallets already in S7 on day 1 as entries:")
display(pd.DataFrame(memo_rows).set_index("segment").style.format({"V2 as defined: ECL/EAD S2-S6 (bp)": "{:.3f}", "V2 + initial-S7 positions: ECL/EAD S2-S6 (bp)": "{:.3f}"}))

variant_tables.update({variant: aggregate_variant(valuation, lgd[variant]) for variant in VARIANT_ORDER if variant not in MAIN_VARIANTS})
display_lgd_by_state(VARIANT_ORDER, {})

# %% [markdown]
# ### A.6 V0: why it is (almost) zero
#
# **V0: why it is (almost) zero, and why it mixes PD and LGD.** The diagnostic below applies V0 to the wallets in `S2`-`S6`. $\mathrm{LGD}_{V0} > 0$ requires $C_w \sum_k s_k(1-\text{shock}_k) < D_w$, that is $HF_w < LT_w / \sum_k s_k(1-\text{shock}_k)$. With the ES 99% shocks of 9-16% and $LT_w$ between 0.68 and 0.83 the critical Health Factor is at most about 0.96 (the table gives the maximum by segment), below 1, whereas the whole `S2`-`S6` range has $HF > 1$ by definition: no wallet that is not yet in `S7` can have a positive V0 loss. The few positive V0 values come from wallets already in `S7` with $HF < 1$. In addition V0 is conceptually the *unconditional* loss of a one-day crash from today's position, so a positive V0 would already be a "probability of being wiped out", and multiplying it by the 30-day PD would count the price path twice.

# %%
critical_rows = []
for segment in SEGMENTS:
    mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & ~is_s7).to_numpy()
    critical_hf = lt_w[mask] / retention["ES99_h1"][mask]
    critical_rows.append(
        {"segment": segment_name(segment), "wallets S2-S6": int(mask.sum()), "min HF observed": valuation.loc[mask, "health_factor"].min(),
         "max critical HF  (LT_w / retention)": critical_hf.max(), "wallets with V0 LGD > 0": int((lgd["V0"][mask] > 0).sum()),
         "wallets in S7 with V0 LGD > 0": int(((lgd["V0"] > 0) & is_s7 & (valuation["scenario"] == segment[0]).to_numpy() & (valuation["profile"] == segment[1]).to_numpy()).sum())}
    )  # fmt: skip
display(pd.DataFrame(critical_rows).set_index("segment").style.format({"min HF observed": "{:.4f}", "max critical HF  (LT_w / retention)": "{:.4f}"}))
assert all(row["wallets with V0 LGD > 0"] == 0 for row in critical_rows), "V0 should be exactly zero for every wallet with HF > 1."

# %% [markdown]
# ### A.7 Comparison of all 19 variants
#
# Total ECL and ECL/EAD (in basis points of the EAD of the corresponding portfolio) per scenario $\times$ profile for every variant. Two portfolios are shown: the **forward-looking `S2-S6`** portfolio (the wallets whose liquidation within 30 days is still uncertain) and **`ALL`**, which adds the line of wallets already in `S7` at $t$. The rows `V1` and `V1t` are LGD1 and LGD2 of Sections 7-8 (with the empirical PD). The six tail-averaged variants (`V1t` to `V4t_h5`) follow their plug-in twins, so that each pair can be read side by side. The four debt-side de-peg variants (`S_depeg_debt_up05`, `_up1`, `_up2`, `_down12`) close every table: read them against V1 with the break-even debt move $u^*$ of Appendix A.2 in mind: an upward move raises the LGD of the wallets whose V1 is already positive and switches on those whose own $u^*$ (which depends on their collateral mix) is below the move, while the downward move can only lower the LGD.

# %%
discarded_variants = [v for v in VARIANT_ORDER if v not in MAIN_VARIANTS]
check_variant_ecl(discarded_variants)
assert set(variant_tables) == set(VARIANT_ORDER) | set(NEW_VARIANTS) == set(wallet_ecl), "variant_tables / wallet_ecl must hold the 19 variants plus LGD3 and LGD1-cond."

ecl_s2s6_full = comparison_matrix("ecl", "S2-S6", VARIANT_ORDER, {})
ecl_all_full = comparison_matrix("ecl", "ALL", VARIANT_ORDER, {})
bp_s2s6_full = comparison_matrix("ecl_over_ead", "S2-S6", VARIANT_ORDER, {}, scale=1e4)
bp_all_full = comparison_matrix("ecl_over_ead", "ALL", VARIANT_ORDER, {}, scale=1e4)

print("Total ECL of the S2-S6 portfolio (USD):")
display(ecl_s2s6_full.style.format("{:,.0f}"))
print("\nECL/EAD of the S2-S6 portfolio (bp):")
display(bp_s2s6_full.style.format("{:.3f}"))
print("\nTotal ECL including the S7-at-valuation line (USD):")
display(ecl_all_full.style.format("{:,.0f}"))
print("\nECL/EAD including the S7-at-valuation line (bp):")
display(bp_all_full.style.format("{:.3f}"))

fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=False)
for ax, segment in zip(axes.ravel(), SEGMENTS):
    values = bp_s2s6_full[segment_name(segment)]
    ax.barh(
        VARIANT_ORDER[::-1], values.to_numpy()[::-1],
        color=["#c0392b" if v in ("V3b", "V3bt") else ("#8e6bbf" if v in DEBT_VARIANTS else ("#27ae60" if v in TAIL_VARIANTS else "#2e86c1")) for v in VARIANT_ORDER[::-1]],
    )  # fmt: skip
    ax.set_title(segment_name(segment))
    ax.set_xlabel("ECL/EAD of S2-S6 (bp)")
    ax.set_xlim(left=0, right=max(float(values.max()) * 1.05, 1.0))
    if float(values.max()) == 0.0:
        ax.text(0.5, 0.5, "all variants are 0\n(PD = 0 in every state)", transform=ax.transAxes, ha="center", va="center", fontsize=11)
fig.suptitle("ECL/EAD by LGD variant (red: out of sample; green: tail-averaged LGD; purple: debt-stablecoin move)", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### A.8 Economic-sense checklist: item 4 for every variant, and reading of the discarded variants
#
# Item 4 of Section 9 (which variants produce a non-zero LGD) for all 19 variants, with the ES 99.5% break-even link of Appendix A.1.

# %%
print("4. Variants with a non-zero LGD (share of S2-S6 wallets with LGD > 0, and EAD-weighted LGD of S2-S6):")
display(
    pd.concat(
        {
            "share LGD>0 (%)": 100 * pd.DataFrame({v: [variant_tables[v].loc[(s[0], s[1], "S2-S6"), "share_lgd_positive"] for s in SEGMENTS] for v in VARIANT_ORDER}, index=SEGMENT_LABELS),
            "LGD EAD-wtd (%)": 100 * pd.DataFrame({v: [variant_tables[v].loc[(s[0], s[1], "S2-S6"), "lgd_mean"] for s in SEGMENTS] for v in VARIANT_ORDER}, index=SEGMENT_LABELS),
        },
        axis=1,
    ).T.style.format("{:.3f}")
)
non_zero_variants_all = [v for v in VARIANT_ORDER if (lgd[v][~is_s7] > 0).any()]
zero_variants_all = [v for v in VARIANT_ORDER if v not in non_zero_variants_all]
print(f"   variants with LGD > 0 for at least one S2-S6 wallet: {non_zero_variants_all}")
print(f"   variants with LGD = 0 for every S2-S6 wallet: {zero_variants_all}")
print("   Break-even link: for a wallet entirely in one asset, V1 > 0 iff ES99 > break-even with bonus (see Section 6.1), and V3 iff ES99.5 > break-even with bonus (Appendix A.1):")
print(breakeven_check.loc[:, ["scenario", "aave_symbol", "ES99 h=1 shock", "breakeven_with_bonus", "ES99 > break-even (bonus)?", "ES99.5 > break-even (bonus)?"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# **Reading of the discarded variants.** The printed answers are the facts; this is how they read for the discussion.
#
# 1. **Stress > baseline.** The ECL/EAD of V2 and S-depeg is, like that of LGD1, *lower* in stress than in the baseline for profile A (zero against about 0.5-0.7 bp; V0 and V1nb are zero in both). The sign is restored as soon as the shock is raised (V3, V3b, V4); the reason is the ES question of the main flow (Section 9, item 1).
# 2. **Profile B > A.** B holds LINK and UNI, whose lower LT leave a break-even margin of 15%-27%, so its LGD is zero in most variants and its ECL/EAD is below that of A in V3b and V4.
# 3. **Magnitudes.** The more severe variants give 3-13 bp (V3), 7-57 bp (V4, $h=3$) and 11-107 bp (V4, $h=5$) for profile A.
# 4. **Which variants give a non-zero LGD.** V0 and V1nb are exactly zero for every wallet in `S2`-`S6` (no loss without the bonus, and V0 cannot be positive when $HF > 1$). V2 adds the gap risk observed in the baseline (HF slightly under 1 when the liquidation arrives); V3, V3b and V4 enlarge the shock and are positive almost everywhere in profile A; S-depeg is almost indistinguishable from V1 because stablecoins are a negligible part of the collateral of these portfolios. The four S-depeg-debt variants move the same V1 formula along the debt-stablecoin axis: an upward move behaves like an extra collateral shock and a downward move (the March 2023 case) can only lower the loss; where each one switches the LGD on is given by the break-even debt move $u^*$ of Appendix A.2.
# 5. **Sensitivity of V2.** The memo of Appendix A.5 shows that V2 is fragile: five wallets that were already in `S7` on day 1 (four of them with a Health Factor close to 0: persistent bad debt that was never liquidated) would add tens of basis points in stress if they were counted as entries. They are excluded by construction (they are not transitions), but this has to be discussed before V2 is considered.
# 6. **Tail-averaged twins (`*t`).** V3t roughly doubles V3 in stress A (about 25 against 13 bp). V3bt and V4t are within a few basis points of their twins in profile A, where almost the whole tail is beyond the break-even, and higher in stress B (about 27 against 14 bp for V3bt; 22 against 15 bp and 60 against 46 bp for V4t). Every `*t` variant gives a positive LGD to every wallet, and most of the LGD comes from quantiles beyond the sample (notebook 03, Section 23): it rests on the extrapolated GPD shape.

# %% [markdown]
# ### A.9 Sensitivity: per-asset liquidation bonus
#
# The main formula uses the **collateral-weighted bonus** of the wallet, $LB_w = \sum_k s_k LB_k$, in the denominator of the recovery:
# $$\text{recovery} = \frac{HF_{entry}}{LT_w}\,\frac{\sum_k s_k (1 - \text{shock}_k)}{1 + LB_w}.$$
# Each collateral is in fact seized with its own bonus, so the per-asset recovery is $\frac{HF_{entry}}{LT_w} \sum_k \frac{s_k (1 - \text{shock}_k)}{1 + LB_k}$. The two coincide when all the groups of a wallet have the same bonus, and they differ only for wallets that hold collateral in several groups with different bonuses. This appendix recomputes LGD1, LGD2 and LGD3 with the per-asset form (for LGD2 and LGD3 node by node, then averaged over the tail) and reports the change in the ECL/EAD of `S2-S6` for each credibility estimator; **the main formula stays with $LB_w$** and nothing of Sections 6-10 changes.
#
# It reads the columns `lb_eth_core, lb_wbtc, lb_uni, lb_link, lb_stable` of the cohort export (notebook 02): the collateral-weighted bonus of each collateral group at $t$, built from the reserve-level collateral and the bonus of each reserve (so reserves of a group with different bonuses, e.g. eMode, are collateral-weighted inside the group), empty where the wallet has no collateral in the group. If the columns are absent the appendix is skipped with a message. Checks: the group bonuses re-averaged with the group collateral reproduce `lb_w` (maximum absolute difference printed and asserted), and the per-asset code with every group bonus set to `lb_w` reproduces the main LGD1, LGD2 and LGD3 of every wallet.

# %%
LB_GROUP_COLUMNS = ["lb_eth_core", "lb_wbtc", "lb_uni", "lb_link", "lb_stable"]  # same order as COLLATERAL_GROUPS
per_asset_bonus_available = set(LB_GROUP_COLUMNS) <= set(valuation.columns)


def per_asset_recovery_factor(frame: pd.DataFrame, bonus_by_group: np.ndarray) -> np.ndarray:
    """s_k / (1 + LB_k) per wallet and collateral group, shape (n, 5) (a group without collateral has share 0)."""
    shares = frame[COLLATERAL_GROUPS].to_numpy(dtype=float) / frame[["total_collateral_usd"]].to_numpy(dtype=float)
    return shares / (1.0 + bonus_by_group)


def per_asset_lgds(frame: pd.DataFrame, bonus_by_group: np.ndarray) -> dict[str, np.ndarray]:
    """LGD1, LGD2 and LGD3 (variants V1, V1t, V7t) of every wallet with the recovery sum_k s_k (1 - shock_k) / (1 + LB_k)."""
    factor = per_asset_recovery_factor(frame, bonus_by_group)
    scenario_of = frame["scenario"].to_numpy()
    entry, lt = hf_entry_v1, lt_w
    shock = np.vstack([shock_by_spec["ES99_h1"][scenario] for scenario in scenario_of])
    out = {"V1": np.maximum(0.0, 1.0 - entry / lt * (factor * (1.0 - shock)).sum(axis=1))}
    for variant, nodes_by_scenario in (("V1t", tail_nodes_by_spec["ES99_h1"]), ("V7t", garch_nodes)):
        values = np.empty(len(frame))
        for scenario, matrix in nodes_by_scenario.items():
            mask = scenario_of == scenario
            recovery = factor[mask] @ (1.0 - matrix)  # (wallets, nodes)
            values[mask] = np.maximum(0.0, 1.0 - (entry[mask] / lt[mask])[:, None] * recovery).mean(axis=1)
        out[variant] = values
    return out


if not per_asset_bonus_available:
    print(f"Appendix A.9 skipped: the cohort file lacks the columns {LB_GROUP_COLUMNS} (notebook 02 exports them).")
else:
    group_collateral = valuation[COLLATERAL_GROUPS].to_numpy(dtype=float)
    holds = group_collateral > 0
    lb_raw = valuation[LB_GROUP_COLUMNS].to_numpy(dtype=float)
    assert np.isfinite(lb_raw[holds]).all(), "A collateral group with collateral has no bonus."
    lb_groups = np.where(holds, lb_raw, 0.0)
    assert (lb_groups >= 0).all() and (lb_groups <= 0.5).all(), "Group bonus outside [0, 0.5]."
    gap_lb_w = float(np.abs((group_collateral * lb_groups).sum(axis=1) / valuation["total_collateral_usd"].to_numpy() - lb_w).max())
    assert gap_lb_w <= 1e-9, f"The group bonuses do not reproduce lb_w (max abs diff {gap_lb_w:.2e})."
    same_bonus = per_asset_lgds(valuation, np.repeat(lb_w[:, None], len(COLLATERAL_GROUPS), axis=1))
    gap_main = max(float(np.abs(same_bonus[variant] - lgd[variant]).max()) for variant in MAIN_VARIANTS)
    assert gap_main <= 1e-12, f"The per-asset code with a common bonus differs from the main LGD ({gap_main:.2e})."
    lgd_per_asset = per_asset_lgds(valuation, lb_groups)
    print(f"Per-asset bonus: group bonuses re-averaged reproduce lb_w (max abs diff {gap_lb_w:.1e}); with a common bonus the per-asset code reproduces LGD1, LGD2 and LGD3 of every wallet (max abs diff {gap_main:.1e}).")

    rows = []
    for estimator in CREDIBILITY_ESTIMATORS:
        for variant in MAIN_VARIANTS:
            current = main_tables[(estimator, variant)]
            changed = aggregate_variant(valuation, lgd_per_asset[variant], PD_ESTIMATORS[estimator])
            for segment in SEGMENTS:
                key = (segment[0], segment[1], "S2-S6")
                c, n = float(current.loc[key, "ecl_over_ead"]), float(changed.loc[key, "ecl_over_ead"])
                rows.append(
                    {"PD estimator": ESTIMATOR_LABELS[estimator], "LGD": VARIANT_LABELS[variant], "segment": segment_name(segment),
                     "ECL/EAD, lb_w (bp)": 1e4 * c, "ECL/EAD, per-asset bonus (bp)": 1e4 * n, "change (bp)": 1e4 * (n - c), "relative change": (n - c) / c if c > 0 else np.nan}
                )  # fmt: skip
    print("\nECL/EAD of S2-S6 (30-day loss rate): main formula (lb_w) versus per-asset bonus")
    display(pd.DataFrame(rows).set_index(["PD estimator", "LGD", "segment"]).style.format({"ECL/EAD, lb_w (bp)": "{:.4f}", "ECL/EAD, per-asset bonus (bp)": "{:.4f}", "change (bp)": "{:+.5f}", "relative change": "{:+.2e}"}, na_rep="-"))

    spread = np.where(holds, lb_groups, -np.inf).max(axis=1) - np.where(holds, lb_groups, np.inf).min(axis=1)
    multi_group = (holds.sum(axis=1) > 1) & (spread > 1e-9)
    debt = valuation["total_debt_usd"].to_numpy()
    summary_rows = []
    for segment in SEGMENTS:
        seg = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy()
        record = {"segment": segment_name(segment), "wallets": int(seg.sum()), "wallets in several groups with different bonuses": int((seg & multi_group).sum()),
                  "share of wallets (%)": 100 * float((seg & multi_group).sum() / seg.sum()), "share of EAD (%)": 100 * float(debt[seg & multi_group].sum() / debt[seg].sum())}  # fmt: skip
        for variant in MAIN_VARIANTS:
            record[f"max |LGD change| {VARIANT_LABELS[variant]}"] = float(np.abs(lgd_per_asset[variant] - lgd[variant])[seg].max())
        summary_rows.append(record)
    print("\nWallets that hold collateral in more than one group with different bonuses, and the largest wallet-level change of the LGD:")
    display(pd.DataFrame(summary_rows).set_index("segment").style.format({"share of wallets (%)": "{:.2f}", "share of EAD (%)": "{:.2f}", **{f"max |LGD change| {VARIANT_LABELS[v]}": "{:.2e}" for v in MAIN_VARIANTS}}))

# %% [markdown]
# ### A.10 Exploratory: severity conditional on liquidation
#
# LGD3 is a conservative tail severity: it averages the LGD over the 99% tail of the one-day loss, whatever the day on which a wallet is liquidated. A different question is the **expected LGD given that a liquidation happens**, $E[\mathrm{LGD}_w \mid \text{liquidation}] = \sum_j w_j\, \mathrm{LGD}_w\big(s(u_j)\big)$, where $s(u_j)$ is the comonotone conditional price shock of day $t+1$ at the quantile $u_j$ (the same GARCH-EVT model as LGD3) and $w_j$ is the distribution of the quantile **on the days on which the protocol liquidates**, estimated from the liquidations observed before $t$ (notebook 03). Notebook 03 exports two such distributions: `G`, the empirical distribution of the quantiles of the observed liquidations, and `L`, a logistic model of the liquidation probability in the quantile (`evt_conditional_severity_nodes_not_for_prod.csv`: `scenario, variant, node, u, weight, asset, price_shock`, with the weights summing to 1 per scenario $\times$ variant $\times$ asset), and a summary with the pre-registered selection steps (`evt_conditional_severity_summary_not_for_prod.csv`).
#
# **This appendix is exploratory and adopts nothing.** It computes the wallet-level $E[\mathrm{LGD}_w \mid \text{liquidation}]$ with the same $HF_{entry}$, $LT_w$ and $LB_w$ as LGD3, the resulting ECL/EAD of `S2-S6` with both credibility estimators next to LGD3, and shows the summary table. **No variant is adopted and LGD3 remains the tail severity** of the main results. If the two files are absent the appendix is skipped with a message.

# %%
COND_NODE_COLUMNS = ["scenario", "variant", "node", "u", "weight", "asset", "price_shock"]
COND_SUMMARY_COLUMNS = ["scenario", "variant", "n_obs", "n_days", "u_star", "mass_above_u_star", "mass_lo", "mass_hi", "realised_uncovered_share", "step1", "step2", "step3", "adopted"]
cond_severity_available = COND_SEVERITY_NODES_PATH.exists() and COND_SEVERITY_SUMMARY_PATH.exists()

if not cond_severity_available:
    print(f"Appendix A.10 skipped: {COND_SEVERITY_NODES_PATH.name} and/or {COND_SEVERITY_SUMMARY_PATH.name} not found (notebook 03 exports them).")
else:
    cond_nodes = pd.read_csv(COND_SEVERITY_NODES_PATH, float_precision="round_trip")
    cond_summary = pd.read_csv(COND_SEVERITY_SUMMARY_PATH, float_precision="round_trip")
    assert set(COND_NODE_COLUMNS) <= set(cond_nodes.columns) and set(COND_SUMMARY_COLUMNS) <= set(cond_summary.columns), "Conditional severity exports lack required columns."
    assert set(cond_nodes["asset"]) == {"ETH", "BTC", "UNI", "LINK"} and set(cond_nodes["scenario"]) <= set(SCENARIOS) and set(cond_nodes["variant"]) <= {"G", "L"}
    assert (cond_nodes["price_shock"] < 1).all() and (cond_nodes["u"].between(0, 1)).all() and (cond_nodes["weight"] >= 0).all()  # a price shock below 0 is a gain and cond_nodes[COND_NODE_COLUMNS].notna().all().all()
    weight_sums = cond_nodes.groupby(["scenario", "variant", "asset"])["weight"].sum()
    assert np.allclose(weight_sums, 1.0, rtol=0.0, atol=1e-9), f"Conditional severity weights do not sum to 1 (max deviation {np.abs(weight_sums - 1.0).max():.2e})."
    assert not cond_summary["adopted"].astype(bool).any(), "A variant is flagged as adopted in the summary: update the statement of Appendix A.10 (no variant is adopted)."
    print(f"Conditional severity nodes: {len(cond_nodes):,} rows; weights sum to 1 per scenario x variant x asset (max deviation {np.abs(weight_sums - 1.0).max():.1e}); no variant is adopted in the summary.")

    def cond_node_matrix(scenario: str, variant: str) -> tuple[np.ndarray, np.ndarray]:
        """Weights (n_nodes,) and price shocks of the five collateral groups (5, n_nodes) of a scenario and variant; stablecoins at 0, LSTs at ETH."""
        block = cond_nodes.loc[(cond_nodes["scenario"] == scenario) & (cond_nodes["variant"] == variant)]
        by_asset = block.pivot(index="node", columns="asset", values="price_shock").sort_index()
        weights = block.loc[block["asset"] == "ETH"].set_index("node").sort_index()["weight"]
        assert by_asset.notna().all().all() and set(by_asset.columns) == {"ETH", "BTC", "UNI", "LINK"}, f"{scenario}/{variant}: incomplete nodes."
        for asset in ("BTC", "UNI", "LINK"):  # the weight and the quantile of a node are the same for every asset
            other = block.loc[block["asset"] == asset].set_index("node").sort_index()
            assert np.array_equal(other["weight"].to_numpy(), weights.to_numpy()) and np.array_equal(other["u"].to_numpy(), block.loc[block["asset"] == "ETH"].set_index("node").sort_index()["u"].to_numpy())
        matrix = np.vstack([by_asset[GROUP_ASSET[group]].to_numpy() if GROUP_ASSET[group] else np.zeros(len(by_asset)) for group in COLLATERAL_GROUPS])
        return weights.to_numpy(dtype=float), matrix

    cond_lgd: dict[str, np.ndarray] = {}
    for variant in sorted(set(cond_nodes["variant"])):
        if not all(((cond_nodes["scenario"] == scenario) & (cond_nodes["variant"] == variant)).any() for scenario in SCENARIOS):
            print(f"Variant {variant}: not available in both scenarios, skipped.")
            continue
        values = np.empty(len(valuation))
        for scenario in SCENARIOS:
            mask = (valuation["scenario"] == scenario).to_numpy()
            weights, matrix = cond_node_matrix(scenario, variant)
            retention = collateral_retention_nodes(valuation.loc[mask], {scenario: matrix})
            values[mask] = lgd_at_entry(hf_entry_v1[mask][:, None], lt_w[mask][:, None], lb_w[mask][:, None], retention) @ weights
        assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1 + 1e-12).all()
        cond_lgd[variant] = values
    COND_LABELS = {"G": "E[LGD | liquidation], G (empirical)", "L": "E[LGD | liquidation], L (logistic)"}

    rows = []
    for estimator in CREDIBILITY_ESTIMATORS:
        tables = {"LGD3": main_tables[(estimator, "V7t")], **{COND_LABELS[v]: aggregate_variant(valuation, values, PD_ESTIMATORS[estimator]) for v, values in cond_lgd.items()}}
        for label, table in tables.items():
            rows.append({"PD estimator": ESTIMATOR_LABELS[estimator], "severity": label,
                         **{segment_name(s): 1e4 * float(table.loc[(s[0], s[1], "S2-S6"), "ecl_over_ead"]) for s in SEGMENTS}})  # fmt: skip
    print("\nECL/EAD of S2-S6 (bp, 30-day loss rate): LGD3 versus E[LGD | liquidation]")
    display(pd.DataFrame(rows).set_index(["PD estimator", "severity"]).style.format("{:.4f}"))
    lgd_rows = [
        {"severity": label, **{segment_name(s): 100 * float(aggregate_variant(valuation, values, "pd_cred").loc[(s[0], s[1], "S2-S6"), "lgd_mean"]) for s in SEGMENTS}}
        for label, values in [("LGD3", lgd["V7t"]), *[(COND_LABELS[v], values) for v, values in cond_lgd.items()]]
    ]
    print("EAD-weighted LGD of S2-S6 (%):")
    display(pd.DataFrame(lgd_rows).set_index("severity").style.format("{:.4f}"))
    print("\nSummary of the conditional severity (pre-registered selection steps; no variant is adopted, LGD3 remains the tail severity):")
    display(cond_summary[COND_SUMMARY_COLUMNS].set_index(["scenario", "variant"]).style.format({"u_star": "{:.4f}", "mass_above_u_star": "{:.4f}", "mass_lo": "{:.4f}", "mass_hi": "{:.4f}", "realised_uncovered_share": "{:.4f}"}, na_rep="-"))

# %% [markdown]
# ### A.11 Sensitivity: an asymmetric (GJR) variance for UNI
#
# The GARCH(1,1) of LGD3 reacts in the same way to a rise and to a fall of the price, and the possible asymmetry of UNI was kept as a limitation. Notebook 03 (Sections 19.11 and 24.9) fits a **GJR-GARCH(1,1)** with constant mean to the same 730 losses of UNI of each scenario (quasi-maximum likelihood with normal innovations and robust standard errors), takes POT/GPD on its residuals with the current threshold rule, and exports the tail nodes of the conditional price shock of UNI, `method = "gjr_evt"` (`evt_gjr_uni_nodes_not_for_prod.csv`: 2,000 rows, the 8 columns of the `garch_evt` rows of `evt_tail_shock_nodes_not_for_prod.csv`). **Sign convention:** the model is fitted on **losses**, not on returns; the asymmetry parameter $\gamma$ multiplies the squared innovation when the loss innovation is negative (a price rise), so $\gamma < 0$ means that a price rise raises next-day variance less than a price fall of the same size, and $\alpha + \gamma \ge 0$ is the non-negativity constraint.
#
# This appendix swaps **only the UNI nodes** of LGD3 for the GJR ones (the nodes of ETH, BTC and LINK, the stablecoins at 0, the LST rule, $HF_{entry}$, $LT_w$, $LB_w$ and the comonotonic coupling are those of Section 6.4), recomputes LGD3 wallet by wallet and the ECL/EAD of `S2`-`S6` with **both credibility estimators**, symmetric versus GJR. **Profile A holds no UNI**, so its LGD3 must be exactly unchanged (asserted); the change of profile B comes from the wallets that hold UNI. Checks: the file has the 2,000 rows of the two scenarios, the same node numbers and quantiles $u$ as the `garch_evt` nodes of UNI, price shocks in $[0, 1)$ and non-decreasing along the tail; swapping the *symmetric* UNI nodes for themselves reproduces LGD3 of every wallet exactly. **It is a sensitivity of one asset's variance specification, not a variant of the main flow:** nothing of Sections 6-10 changes, the section is skipped if the file is absent, and its results are exported apart (`ecl_gjr_uni_not_for_prod.csv`, columns `scenario, profile, pd_estimator, variance_model, state, n, ead, pd30, lgd_mean, ecl, ecl_over_ead, ecl_over_ead_bp`, lines `S2` to `S6` and `S2-S6`).
#
# **Pre-registered reading** (2026-11-14), fixed before the computation. Notebook 03 reports for the baseline $\hat\gamma = -0.230$ with a 95% interval $[-0.469;\, 0.009]$, which **includes 0**: with these data the asymmetry cannot be told apart from zero, so the baseline change below is shown but **not read as the effect of an asymmetry**, and the LGD of March is not attributed to the rise of 2024-02-23. For the stress scenario $\hat\gamma = -0.283$ with interval $[-0.564;\, -0.002]$, which excludes 0 only just, with the estimate on the constraint $\alpha + \gamma \ge 0$: the stress change is a **sensitivity, not a correction**. Limits: 730 observations and a single extreme observation can dominate $\gamma$, and the $\beta$ at the edge in stress may persist.

# %%
GJR_METHOD = "gjr_evt"
GJR_MODELS = ["garch_symmetric", "gjr_uni"]
GJR_EXPORT_COLUMNS = ["scenario", "profile", "pd_estimator", "variance_model", "state", "n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead", "ecl_over_ead_bp"]
GJR_EXPORT_LINES = TRANSIENT_STATES + ["S2-S6"]
UNI_GROUP_INDEX = COLLATERAL_GROUPS.index("uni_usd")


def swap_asset_nodes(node_matrix: np.ndarray, row: int, new_nodes: np.ndarray) -> np.ndarray:
    """Copy of a (groups, nodes) tail-node matrix with the row ``row`` replaced by ``new_nodes``; every other row is untouched."""
    assert node_matrix.ndim == 2 and 0 <= row < node_matrix.shape[0], "row outside the node matrix."
    new_nodes = np.asarray(new_nodes, dtype=float)
    assert new_nodes.shape == (node_matrix.shape[1],) and np.isfinite(new_nodes).all(), "The new nodes must be a finite vector with one value per node."
    swapped = node_matrix.copy()
    swapped[row] = new_nodes
    return swapped


def write_extension_csv(table: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write an extension export (A.11, A.12) and return it read back with exact float parsing (same convention as ``write_csv_exact`` of Section 10)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_csv(output_path, index=False)
        return pd.read_csv(output_path, float_precision="round_trip")
    except OSError as exc:
        raise OSError(f"Failed to write or reload {output_path.resolve()}: {exc}") from exc


def build_gjr_export_table(symmetric: dict[str, pd.DataFrame], gjr: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table of the S2-S6 lines of LGD3 with the symmetric variance and with the GJR variance of UNI, per credibility estimator."""
    frames = []
    for estimator in CREDIBILITY_ESTIMATORS:
        for model, tables in zip(GJR_MODELS, (symmetric, gjr)):
            frame = tables[estimator].reset_index()
            frame = frame.loc[frame["state"].isin(GJR_EXPORT_LINES)].assign(pd_estimator=estimator, variance_model=model)
            frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    long["ecl_over_ead_bp"] = 1e4 * long["ecl_over_ead"]
    long["state"] = pd.Categorical(long["state"], categories=GJR_EXPORT_LINES, ordered=True)
    long = long.sort_values(["scenario", "profile", "pd_estimator", "variance_model", "state"], kind="mergesort").reset_index(drop=True)
    long["state"] = long["state"].astype(str)
    return long[GJR_EXPORT_COLUMNS]


def validate_gjr_export_table(table: pd.DataFrame) -> None:
    """Consistency checks of the GJR export (before writing and after reloading)."""
    assert list(table.columns) == GJR_EXPORT_COLUMNS and not table.duplicated(["scenario", "profile", "pd_estimator", "variance_model", "state"]).any()
    populated = table["n"] > 0
    assert table.loc[populated, ["pd30", "lgd_mean", "ecl_over_ead"]].notna().all().all() and table.loc[populated, "lgd_mean"].between(0, 1).all()
    state_rows = table.loc[populated & table["state"].isin(TRANSIENT_STATES)]
    assert np.allclose(state_rows["ecl"], state_rows["ead"] * state_rows["pd30"] * state_rows["lgd_mean"], rtol=1e-9, atol=1e-6), "ECL != EAD x PD x LGD on a state row."
    for _, block in table.groupby(["scenario", "profile", "pd_estimator", "variance_model"]):
        by_state = block.set_index("state")
        for column in ("n", "ead", "ecl"):
            assert np.isclose(by_state.loc["S2-S6", column], by_state.loc[TRANSIENT_STATES, column].sum(), rtol=1e-12, atol=1e-9), f"S2-S6 {column} != sum of the states."
    assert np.allclose(table["ecl_over_ead_bp"], 1e4 * table["ecl_over_ead"], rtol=1e-12, atol=0.0, equal_nan=True)


gjr_uni_nodes = pd.read_csv(GJR_UNI_NODES_PATH, float_precision="round_trip") if GJR_UNI_NODES_PATH.exists() else None
if gjr_uni_nodes is None:
    print(f"Appendix A.11 skipped: {GJR_UNI_NODES_PATH.name} not found (notebook 03 exports it).")
else:
    # ---- validation of the file against the garch_evt nodes of UNI -----------------------------------------------
    assert list(gjr_uni_nodes.columns) == REQUIRED_TAIL_NODE_COLUMNS, "GJR node export: unexpected columns."
    assert (gjr_uni_nodes["method"] == GJR_METHOD).all() and (gjr_uni_nodes["asset"] == "UNI").all(), "GJR node export: method must be gjr_evt and asset UNI."
    assert np.allclose(gjr_uni_nodes["confidence_level"], 0.99) and (gjr_uni_nodes["horizon_days"] == 1).all(), "GJR nodes must be ES 99%, h = 1."
    assert set(gjr_uni_nodes["scenario"]) == set(SCENARIOS) and len(gjr_uni_nodes) == 2 * garch_nodes[SCENARIOS[0]].shape[1], "GJR node export: expected the nodes of both scenarios."
    gjr_vectors: dict[str, np.ndarray] = {}
    for scenario in SCENARIOS:
        block = gjr_uni_nodes.loc[gjr_uni_nodes["scenario"] == scenario].sort_values("node")
        reference = tail_shock_nodes.loc[
            (tail_shock_nodes["scenario"] == scenario) & (tail_shock_nodes["method"] == "garch_evt") & (tail_shock_nodes["asset"] == "UNI")
            & np.isclose(tail_shock_nodes["confidence_level"], 0.99) & (tail_shock_nodes["horizon_days"] == 1)
        ].sort_values("node")  # fmt: skip
        assert np.array_equal(block["node"].to_numpy(), reference["node"].to_numpy()), f"{scenario}: GJR node numbers differ from the garch_evt ones."
        assert np.allclose(block["u"].to_numpy(), reference["u"].to_numpy(), rtol=0.0, atol=1e-12), f"{scenario}: GJR quantiles differ from the garch_evt ones."
        shocks = block["price_shock"].to_numpy(dtype=float)
        assert np.isfinite(shocks).all() and (shocks >= 0).all() and (shocks < 1).all(), f"{scenario}: GJR price shock outside [0, 1)."
        assert (np.diff(shocks) >= -1e-12).all(), f"{scenario}: GJR shocks decrease along the tail."
        gjr_vectors[scenario] = shocks
    gjr_nodes = {scenario: swap_asset_nodes(garch_nodes[scenario], UNI_GROUP_INDEX, gjr_vectors[scenario]) for scenario in SCENARIOS}
    for scenario in SCENARIOS:
        assert np.array_equal(np.delete(gjr_nodes[scenario], UNI_GROUP_INDEX, axis=0), np.delete(garch_nodes[scenario], UNI_GROUP_INDEX, axis=0)), "A node row other than UNI changed."

    # ---- wallet-level LGD3 with the GJR nodes of UNI --------------------------------------------------------------
    own_nodes = {scenario: swap_asset_nodes(garch_nodes[scenario], UNI_GROUP_INDEX, garch_nodes[scenario][UNI_GROUP_INDEX]) for scenario in SCENARIOS}
    gap_identity = float(np.abs(lgd_tail_average(hf_entry_v1, lt_w, lb_w, collateral_retention_nodes(valuation, own_nodes)) - lgd["V7t"]).max())
    assert gap_identity <= 1e-15, f"Swapping the symmetric UNI nodes for themselves changes LGD3 ({gap_identity:.2e})."
    lgd_gjr = lgd_tail_average(hf_entry_v1, lt_w, lb_w, collateral_retention_nodes(valuation, gjr_nodes))
    assert np.isfinite(lgd_gjr).all() and (lgd_gjr >= 0).all() and (lgd_gjr <= 1 + 1e-12).all(), "GJR LGD3 outside [0, 1]."
    holds_uni = (valuation["uni_usd"].to_numpy() > 0)
    is_profile_a = (valuation["profile"] == "A").to_numpy()
    assert not holds_uni[is_profile_a].any(), "Profile A holds UNI: the check of the unchanged LGD3 does not apply."
    assert np.array_equal(lgd_gjr[~holds_uni], lgd["V7t"][~holds_uni]), "A wallet without UNI has a different LGD3 under the GJR nodes."
    assert np.array_equal(lgd_gjr[is_profile_a], lgd["V7t"][is_profile_a]), "LGD3 of profile A changed."
    print(
        f"GJR nodes: {len(gjr_uni_nodes):,} rows, same node numbers and quantiles as the garch_evt nodes of UNI, non-decreasing; swapping the symmetric nodes for themselves reproduces LGD3 "
        f"(max gap {gap_identity:.1e}). Profile A holds no UNI and its LGD3 is exactly unchanged ({int(is_profile_a.sum()):,} wallets); {int(holds_uni.sum())} wallets hold UNI, all of profile B."
    )

    # ---- what the GJR does to the UNI shock and to the single-asset LGD ------------------------------------------
    uni_row = breakeven.loc[breakeven["asset"] == "UNI"].set_index("scenario").iloc[:]
    shock_rows = []
    for scenario in SCENARIOS:
        single = (np.array([1.0]), np.array([uni_row.loc[scenario, "lt"]]), np.array([uni_row.loc[scenario, "lb"]]))
        symmetric_nodes, gjr_nodes_uni = garch_nodes[scenario][UNI_GROUP_INDEX], gjr_vectors[scenario]
        shock_rows.append(
            {"scenario": scenario.split("_")[0],
             "ES99 price shock, symmetric": float(symmetric_nodes.mean()), "ES99 price shock, GJR": float(gjr_nodes_uni.mean()),
             "single-asset LGD3 (UNI, HF = 1), symmetric": float(lgd_tail_average(*single, (1.0 - symmetric_nodes)[None, :])[0]),
             "single-asset LGD3 (UNI, HF = 1), GJR": float(lgd_tail_average(*single, (1.0 - gjr_nodes_uni)[None, :])[0])}
        )  # fmt: skip
    shock_table = pd.DataFrame(shock_rows).set_index("scenario")
    shock_table["change in the shock (pp)"] = 100 * (shock_table["ES99 price shock, GJR"] - shock_table["ES99 price shock, symmetric"])
    shock_table["change in the single-asset LGD3 (pp)"] = 100 * (shock_table["single-asset LGD3 (UNI, HF = 1), GJR"] - shock_table["single-asset LGD3 (UNI, HF = 1), symmetric"])
    print("\nConditional ES 99% price shock of UNI and single-asset LGD3 (UNI reserve, HF_entry = 1), symmetric GARCH-EVT versus GJR-EVT:")
    display(shock_table.style.format("{:.4f}"))

    uni_share_rows = []
    for segment in SEGMENTS:
        seg = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & ~is_s7).to_numpy()
        uni_share_rows.append(
            {"segment": segment_name(segment), "S2-S6 wallets": int(seg.sum()), "wallets with UNI": int((seg & holds_uni).sum()),
             "EAD share of those wallets (%)": 100 * float(valuation.loc[seg & holds_uni, "total_debt_usd"].sum() / valuation.loc[seg, "total_debt_usd"].sum()),
             "UNI share of the collateral of S2-S6 (%)": 100 * float(valuation.loc[seg, "uni_usd"].sum() / valuation.loc[seg, "total_collateral_usd"].sum())}
        )  # fmt: skip
    print("\nWho holds UNI (wallets in S2-S6):")
    display(pd.DataFrame(uni_share_rows).set_index("segment").style.format({"EAD share of those wallets (%)": "{:.2f}", "UNI share of the collateral of S2-S6 (%)": "{:.2f}"}))

    # ---- ECL/EAD of S2-S6, symmetric versus GJR, both credibility estimators ----------------------------------------
    gjr_symmetric_tables: dict[str, pd.DataFrame] = {}
    gjr_variance_tables: dict[str, pd.DataFrame] = {}
    gjr_rows = []
    for estimator in CREDIBILITY_ESTIMATORS:
        gjr_symmetric_tables[estimator] = main_tables[(estimator, "V7t")]
        gjr_variance_tables[estimator] = aggregate_variant(valuation, lgd_gjr, PD_ESTIMATORS[estimator])
        for segment in SEGMENTS:
            key = (segment[0], segment[1], "S2-S6")
            before, after = gjr_symmetric_tables[estimator].loc[key], gjr_variance_tables[estimator].loc[key]
            gjr_rows.append(
                {"PD estimator": ESTIMATOR_LABELS[estimator], "segment": segment_name(segment),
                 "LGD3 symmetric (%)": 100 * before["lgd_mean"], "LGD3 GJR (%)": 100 * after["lgd_mean"],
                 "ECL/EAD symmetric (bp)": 1e4 * before["ecl_over_ead"], "ECL/EAD GJR (bp)": 1e4 * after["ecl_over_ead"],
                 "change (bp)": 1e4 * (after["ecl_over_ead"] - before["ecl_over_ead"]),
                 "relative change": (after["ecl_over_ead"] - before["ecl_over_ead"]) / before["ecl_over_ead"] if before["ecl_over_ead"] > 0 else np.nan}
            )  # fmt: skip
    gjr_summary = pd.DataFrame(gjr_rows).set_index(["PD estimator", "segment"])
    for segment in SEGMENTS:
        if segment[1] == "A":
            assert (gjr_summary.xs(segment_name(segment), level="segment")["change (bp)"] == 0.0).all(), f"{segment_name(segment)}: the ECL of profile A changed."
    print("\nLGD3 and ECL/EAD of S2-S6 (30-day loss rate, bp): symmetric GARCH-EVT versus GJR-EVT for UNI (profile A: exactly unchanged)")
    display(gjr_summary.style.format({"LGD3 symmetric (%)": "{:.4f}", "LGD3 GJR (%)": "{:.4f}", "ECL/EAD symmetric (bp)": "{:.4f}", "ECL/EAD GJR (bp)": "{:.4f}", "change (bp)": "{:+.4f}", "relative change": "{:+.2%}"}, na_rep="-"))

    baseline_b_at_risk = (valuation["scenario"] == SCENARIOS[0]).to_numpy() & ~is_profile_a & ~is_s7
    n_positive_baseline_b = int((lgd_gjr[baseline_b_at_risk] > 0).sum())
    print(f"Baseline, profile B, wallets in S2-S6: positive LGD3 under the GJR nodes of UNI: {n_positive_baseline_b} (symmetric nodes: {int((lgd['V7t'][baseline_b_at_risk] > 0).sum())}).")
    assert n_positive_baseline_b == 0, "The text of A.11 states that no wallet of B in S2-S6 has a positive baseline LGD3 under the GJR nodes."

    gjr_export_table = build_gjr_export_table(gjr_symmetric_tables, gjr_variance_tables)
    validate_gjr_export_table(gjr_export_table)
    # the symmetric rows are the V7t rows of main_tables, i.e. of ecl_main_not_for_prod.csv (Section 10.2): the comparison with the previous export is done by scripts/compare_exports.py
    gjr_export_reloaded = write_extension_csv(gjr_export_table, ECL_GJR_UNI_EXPORT_PATH)
    pd.testing.assert_frame_equal(gjr_export_reloaded, gjr_export_table, check_dtype=False, rtol=0, atol=0)
    validate_gjr_export_table(gjr_export_reloaded)
    print("Export written (manual notebook export, NOT for production):")
    print(f"  {repo_relative(ECL_GJR_UNI_EXPORT_PATH)}  ({len(gjr_export_table)} rows = {len(SEGMENTS)} segments x {len(CREDIBILITY_ESTIMATORS)} credibility estimators x {len(GJR_MODELS)} variance models x {len(GJR_EXPORT_LINES)} lines); round trip OK")

# %% [markdown]
# **Reading of A.11 (full-data run; the wording follows the pre-registered rule above).** Profile A holds no UNI, so its LGD3 and its ECL/EAD do not change at all (asserted, exactly). The change is in profile B, and it comes from the wallets that hold UNI: 18 of the 300 wallets of B in `S2`-`S6` in the baseline (8.4% of its EAD, 4.6% of its collateral) and 34 of 353 in stress (22.8% of its EAD, 15.7% of its collateral).
#
# - **Baseline: shown, not read as an asymmetry effect.** The 95% interval of $\gamma$ includes 0, so the asymmetry cannot be told apart from zero with these data. The GJR lowers the conditional ES 99% price shock of UNI from 13.81% to 11.49% (the single-asset LGD3 of the UNI reserve at $HF_{entry} = 1$ goes from 0.43% to 0: the whole GJR tail lies below the break-even shock with bonus), and LGD3 of B goes from 0.036% to 0, so its ECL/EAD of `S2`-`S6` goes from 0.014 bp to 0 with the common-$k$ estimator and from 0.012 bp to 0 with the wallets estimator. In absolute terms the change is of the order of a hundredth of a basis point: the baseline LGD3 of B is so small that it is carried by the UNI tail alone: with the GJR nodes no wallet of B in `S2`-`S6` has a positive LGD3 in the baseline (asserted below the table), so it is the one number that the GJR can switch off. This change is **not** read as the effect of an asymmetry, and the LGD of March is not attributed to the rise of 2024-02-23.
# - **Stress: a sensitivity, not a correction.** The GJR raises the conditional ES 99% price shock of UNI from 13.72% to 15.39% and the single-asset LGD3 of the UNI reserve from 0.003% to 0.138%. LGD3 of B goes from 0.005% to 0.036% and its ECL/EAD of `S2`-`S6` from 0.053 to 0.540 bp with the common-$k$ estimator (0.085 to 0.823 bp with the wallets estimator), about nine to ten times in relative terms but less than one basis point in absolute terms. The interval of $\gamma$ excludes 0 only just and the estimate is on the constraint $\alpha + \gamma \ge 0$, so the number shows how much the stress ECL of B moves when the variance of UNI is allowed to react to falls, not a better estimate of it. With either variance **B stays far below A** in stress (0.54 and 0.82 bp against 19.58 and 21.54 bp), so no comparison between profiles changes.
# - **Limits.** 730 observations and a single extreme one can dominate $\gamma$, the $\beta$ at the edge in stress may persist, and only UNI is changed (ETH, BTC and LINK keep the symmetric variance), so this is not an assessment of asymmetry in general.

# %% [markdown]
# ### A.12 Extension: counterfactual with common collateral parameters (the LT and LB of Profile A applied to Profile B)
#
# **Question.** How much of the gap in modelled loss between profile A and profile B is associated with the collateral parameters (the attenuation by the lower LT stated in hypothesis H2, Section 9)? Profile B holds the more volatile collateral but, under the observed parameters, a lower liquidation threshold ($LT_w$ about 0.69 against 0.82 for A), which requires more collateral cover before a liquidation loses money; a lower LT requires more cover and is not a premium charged. The exercise gives each wallet of B the parameters of A and recomputes the loss. **One direction only** (those of A on B).
#
# **Definition (as pre-registered on 2026-11-14).** The parameters of A are, by scenario, the **EAD-weighted means of `lt_w` and `lb_w` of the A wallets in `S2`-`S6` at $t$**: $LT_A$ and $LB_A$. **Step 1** replaces only the LT of every B wallet by $LT_A$; **step 2** replaces the LT and the LB by $LT_A$ and $LB_A$.
#
# - **C1, severity only.** LGD1, LGD2 and LGD3 of B are recomputed with those parameters, with $HF_{entry} = 1$ and the shocks, nodes and collateral composition of every wallet unchanged. The PD does not change.
# - **C2, static.** In addition, the Health Factor of each B wallet is **rescaled** by $LT_A / LT_w$ (same collateral, same debt, so $HF = C \cdot LT / D$ moves in proportion to the LT), its state at $t$ is **reassigned** with that Health Factor, and the PD$_{30}$ of the new state is read from **the same B matrices** (the chain is not re-estimated), with both credibility estimators. The LGD is the one of C1 ($HF_{entry} = 1$ does not depend on the state). The wallets that were in `S7` at $t$ are outside this exercise, as everywhere else in `S2`-`S6`; the EAD of the table is the one of the observed `S2`-`S6` wallets, which does not change.
# - **State mapping.** It is the one of notebook 02 (`HF_STATE_BINS` with right-closed bins, and the single boundary $HF = 1.10$ in `S5`), restated here as `hf_to_state`. Before it is used, the section **asserts that it reproduces the exported `state` of every wallet of A and B from its exported Health Factor**: the only wallets of `S7` that it does not reproduce from the Health Factor are those that are in `S7` because of a `liquidationCall` dated $t - 1$, which have $HF > 1$ on the snapshot.
#
# **What is reported.** The common parameters next to the EAD-weighted ones of B; the state distribution of B before and after the reassignment; and the ECL/EAD of `S2`-`S6` in basis points for A observed, B observed, B with C1 and B with C1 + C2, in steps 1 and 2, by LGD alternative and credibility estimator. The result is exported to `ecl_common_params_not_for_prod.csv` (columns `scenario, profile, case, step, pd_estimator, lgd_variant, state, n, ead, pd30, lgd_mean, ecl, ecl_over_ead_bp, lt_ead_wtd, lb_ead_wtd`; `case` is `observed`, `C1` or `C1_C2`, `step` is 0 for the observed rows and 1 or 2 otherwise; the `state` of the C1 + C2 rows is the reassigned one).
#
# **Limits fixed beforehand.** (i) It does **not model behaviour**: with a higher LT borrowers would borrow more, so C2 is a **mechanical exercise** (the same collateral and the same debt under a different threshold) and not a prediction. (ii) The gap between A and B also depends on the composition of the collateral, on the initial states and on the other assumptions of the chain and of the severity, which this exercise does not change. (iii) The result does **not show** that the LT compensates the risk of B. The tables measure how much of the modelled gap moves when the parameters move, under these assumptions.

# %%
HF_STATE_BINS = [-np.inf, 1.0, 1.10, 1.25, 1.50, 2.0, np.inf]  # same bins as notebook 02 (right-closed); HF == 1.10 goes to S5
HF_STATE_LABELS = ["S7", "S6", "S5", "S4", "S3", "S2"]
COMMON_PARAMS_CASES = [("observed", 0), ("C1", 1), ("C1", 2), ("C1_C2", 1), ("C1_C2", 2)]  # (case, step); step 0 = observed parameters
COMMON_PARAMS_EXPORT_COLUMNS = [
    "scenario", "profile", "case", "step", "pd_estimator", "lgd_variant", "state", "n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead_bp", "lt_ead_wtd", "lb_ead_wtd",
]  # fmt: skip
COMMON_PARAMS_LINES = TRANSIENT_STATES + ["S2-S6"]


def hf_to_state(health_factor: np.ndarray) -> np.ndarray:
    """HF-based state S2-S7 as in notebook 02 (``pd.cut`` with right-closed bins; the boundary HF = 1.10 belongs to S5)."""
    hf = np.asarray(health_factor, dtype=float)
    assert np.isfinite(hf).all(), "Health Factor must be finite."
    state = pd.Series(pd.cut(hf, bins=HF_STATE_BINS, labels=HF_STATE_LABELS, right=True).astype(str))
    state = state.mask(np.isclose(hf, 1.10), "S5")
    return state.to_numpy(dtype=object)


def rescale_health_factor(health_factor: np.ndarray, lt_w: np.ndarray, lt_target: np.ndarray) -> np.ndarray:
    """Health Factor of the same collateral and debt under another liquidation threshold: HF x LT_target / LT_w."""
    assert (np.asarray(lt_w) > 0).all() and (np.asarray(lt_target) > 0).all(), "Liquidation thresholds must be positive."
    return np.asarray(health_factor, dtype=float) * np.asarray(lt_target, dtype=float) / np.asarray(lt_w, dtype=float)


def ead_weighted_mean(values: np.ndarray, ead: np.ndarray) -> float:
    """EAD-weighted mean (NaN if the total EAD is 0)."""
    values, ead = np.asarray(values, dtype=float), np.asarray(ead, dtype=float)
    return float((values * ead).sum() / ead.sum()) if ead.sum() > 0 else float("nan")


# ---- the state mapping must reproduce the exported state of every wallet ------------------------------------------
mapped_state = hf_to_state(valuation["health_factor"].to_numpy())
by_call = ((valuation["state"] == "S7") & (valuation["s7_trigger"] == "liquidation_call")).to_numpy()
assert (valuation.loc[valuation["state"] == "S7", "s7_trigger"].isin(["hf", "liquidation_call"])).all(), "Unexpected s7_trigger at valuation."
assert (mapped_state[~by_call] == valuation.loc[~by_call, "state"].to_numpy()).all(), "hf_to_state does not reproduce the exported state from the Health Factor."
assert (mapped_state[by_call] != "S7").all(), "A wallet in S7 because of a liquidation call must have HF > 1 on the snapshot."
print(
    f"hf_to_state reproduces the exported state of {int((~by_call).sum()):,} of {len(valuation):,} valuation wallets (profiles A and B, both scenarios) from the exported Health Factor; "
    f"the other {int(by_call.sum())} are in S7 only because of a liquidationCall dated t - 1 (HF > 1 on the snapshot)."
)

# ---- common parameters ---------------------------------------------------------------------------------------------
cf_at_risk = ~is_s7
cf_frame = valuation.loc[cf_at_risk].reset_index(drop=True)  # the prospective portfolio S2-S6 of both profiles
assert (hf_entry_v1[cf_at_risk] == 1.0).all()
cf_is_b = (cf_frame["profile"] == "B").to_numpy()
cf_lgd_observed = {variant: lgd[variant][cf_at_risk].copy() for variant in MAIN_VARIANTS}

cf_params = {}
for scenario in SCENARIOS:
    for profile in PROFILES:
        rows_sp = cf_frame.loc[(cf_frame["scenario"] == scenario) & (cf_frame["profile"] == profile)]
        cf_params[(scenario, profile)] = {
            "lt": ead_weighted_mean(rows_sp["lt_w"], rows_sp["total_debt_usd"]), "lb": ead_weighted_mean(rows_sp["lb_w"], rows_sp["total_debt_usd"]),
            "lt_min": float(rows_sp["lt_w"].min()), "lt_max": float(rows_sp["lt_w"].max()),
        }  # fmt: skip
lt_common = {scenario: cf_params[(scenario, "A")]["lt"] for scenario in SCENARIOS}
lb_common = {scenario: cf_params[(scenario, "A")]["lb"] for scenario in SCENARIOS}
assert all(lt_common[s] > cf_params[(s, "B")]["lt_max"] for s in SCENARIOS), "LT_A is expected above every LT of B: rescaling raises the HF of B (no wallet can fall into S7)."

param_table = pd.DataFrame(
    {
        scenario.split("_")[0]: {
            "LT, A (common parameter)": lt_common[scenario], "LT, B own": cf_params[(scenario, "B")]["lt"], "LT_A / LT_B own": lt_common[scenario] / cf_params[(scenario, "B")]["lt"],
            "LB, A (common parameter)": lb_common[scenario], "LB, B own": cf_params[(scenario, "B")]["lb"], "LB_A - LB_B own": lb_common[scenario] - cf_params[(scenario, "B")]["lb"],
        }
        for scenario in SCENARIOS
    }
)  # fmt: skip
print("\nCommon parameters (EAD-weighted means of lt_w and lb_w of the A wallets in S2-S6 at t) next to those of B:")
display(param_table.style.format("{:.4f}"))

# dispersion of lt_w inside profile A: the common parameter is a mean
dispersion_rows = []
for scenario in SCENARIOS:
    a_rows = (cf_frame["scenario"] == scenario).to_numpy() & ~cf_is_b
    a_lt, a_ead = cf_frame.loc[a_rows, "lt_w"].to_numpy(), cf_frame.loc[a_rows, "total_debt_usd"].to_numpy()
    a_ecl = a_ead * cf_frame.loc[a_rows, "pd_cred"].to_numpy() * cf_lgd_observed["V7t"][a_rows]  # LGD3 with the common-k credibility PD
    top = a_lt >= a_lt.max() - 1e-9
    above_mean = a_lt > lt_common[scenario]
    dispersion_rows.append(
        {"scenario": scenario.split("_")[0], "A wallets (S2-S6)": int(a_rows.sum()), "min lt_w": float(a_lt.min()), "median lt_w": float(np.median(a_lt)), "max lt_w": float(a_lt.max()),
         "LT_A (EAD-wtd mean)": lt_common[scenario], "EAD share with lt_w > 0.90 (%)": 100 * float(a_ead[a_lt > 0.90].sum() / a_ead.sum()),
         "EAD share with lt_w above LT_A (%)": 100 * float(a_ead[above_mean].sum() / a_ead.sum()), "share of A's ECL (LGD3) from them (%)": 100 * float(a_ecl[above_mean].sum() / a_ecl.sum()),
         "EAD share at the maximum lt_w (%)": 100 * float(a_ead[top].sum() / a_ead.sum()), "B max lt_w": cf_params[(scenario, "B")]["lt_max"]}
    )  # fmt: skip
dispersion_table = pd.DataFrame(dispersion_rows).set_index("scenario")
print("\nDispersion of lt_w inside profile A (S2-S6) against the common parameter, with the share of A's modelled loss (LGD3, common-k PD) that comes from the wallets above it:")
display(dispersion_table.style.format({c: "{:.4f}" for c in ("min lt_w", "median lt_w", "max lt_w", "LT_A (EAD-wtd mean)", "B max lt_w")} | {c: "{:.1f}" for c in dispersion_table.columns if c.endswith("(%)")}))


def counterfactual_lgds(frame: pd.DataFrame, lt: np.ndarray, lb: np.ndarray) -> dict[str, np.ndarray]:
    """LGD1, LGD2 and LGD3 (V1, V1t, V7t) of the wallets of ``frame`` with HF_entry = 1 and the liquidation parameters ``lt`` and ``lb``."""
    entry = np.ones(len(frame))
    retention_cf = collateral_retention(frame, shock_by_spec["ES99_h1"])
    return {
        "V1": lgd_at_entry(entry, lt, lb, retention_cf),
        "V1t": lgd_tail_average(entry, lt, lb, collateral_retention_nodes(frame, tail_nodes_by_spec["ES99_h1"])),
        "V7t": lgd_tail_average(entry, lt, lb, collateral_retention_nodes(frame, garch_nodes)),
    }


# unit check: with the observed parameters the recomputation reproduces LGD1, LGD2 and LGD3 of every B wallet
cf_b_frame = cf_frame.loc[cf_is_b].reset_index(drop=True)
own_check = counterfactual_lgds(cf_b_frame, cf_b_frame["lt_w"].to_numpy(), cf_b_frame["lb_w"].to_numpy())
cf_gap = max(float(np.abs(own_check[variant] - cf_lgd_observed[variant][cf_is_b]).max()) for variant in MAIN_VARIANTS)
assert cf_gap <= 1e-12, f"The counterfactual LGD code does not reproduce the observed LGD of B ({cf_gap:.2e})."
print(f"\nUnit check: with its own LT and LB the recomputation reproduces LGD1, LGD2 and LGD3 of every B wallet in S2-S6 (max abs diff {cf_gap:.1e}).")

cf_pd_lookup = {
    estimator: {scenario: CREDIBILITY_SEGMENTS[estimator][(scenario, "B")]["table"]["pd30_cred"].loc[TRANSIENT_STATES] for scenario in SCENARIOS} for estimator in CREDIBILITY_ESTIMATORS
}  # PD30 by state of the B matrices, per estimator and scenario
for estimator in CREDIBILITY_ESTIMATORS:  # the lookup reproduces the PD already attached to every B wallet
    column = PD_ESTIMATORS[estimator]
    looked_up = np.array([cf_pd_lookup[estimator][s][st] for s, st in zip(cf_b_frame["scenario"], cf_b_frame["state"])])
    assert np.array_equal(looked_up, cf_b_frame[column].to_numpy()), f"{estimator}: the PD lookup of the B matrices differs from the PD of the wallets."


def build_counterfactual(step: int, restate: bool) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Frame (S2-S6 of both profiles) and LGDs with the parameters of A on B: step 1 = LT, step 2 = LT and LB; ``restate`` adds C2 (HF rescaled, state and PD reassigned)."""
    assert step in (1, 2)
    frame = cf_frame.copy()
    b_scenario = frame.loc[cf_is_b, "scenario"]
    lt_new, lb_new = frame["lt_w"].to_numpy().copy(), frame["lb_w"].to_numpy().copy()
    lt_new[cf_is_b] = b_scenario.map(lt_common).to_numpy()
    if step == 2:
        lb_new[cf_is_b] = b_scenario.map(lb_common).to_numpy()
    new_lgd = counterfactual_lgds(frame.loc[cf_is_b], lt_new[cf_is_b], lb_new[cf_is_b])
    lgd_case = {variant: cf_lgd_observed[variant].copy() for variant in MAIN_VARIANTS}
    for variant in MAIN_VARIANTS:
        lgd_case[variant][cf_is_b] = new_lgd[variant]
    if restate:
        hf_new = frame["health_factor"].to_numpy().copy()
        hf_new[cf_is_b] = rescale_health_factor(hf_new[cf_is_b], frame.loc[cf_is_b, "lt_w"].to_numpy(), lt_new[cf_is_b])
        collateral_b, debt_b = frame.loc[cf_is_b, "total_collateral_usd"].to_numpy(), frame.loc[cf_is_b, "total_debt_usd"].to_numpy()
        assert np.allclose(hf_new[cf_is_b], collateral_b * lt_new[cf_is_b] / debt_b, rtol=1e-12), "Rescaled HF != C x LT_A / D."
        state_new = hf_to_state(hf_new[cf_is_b])
        assert np.isin(state_new, TRANSIENT_STATES).all(), "A B wallet moved out of S2-S6 after the rescaling."
        frame["health_factor"] = hf_new
        frame.loc[cf_is_b, "state"] = state_new
        for estimator in CREDIBILITY_ESTIMATORS:
            frame.loc[cf_is_b, PD_ESTIMATORS[estimator]] = [cf_pd_lookup[estimator][s][st] for s, st in zip(frame.loc[cf_is_b, "scenario"], state_new)]
    frame["lt_w"], frame["lb_w"] = lt_new, lb_new
    return frame, lgd_case


cf_cases: dict[tuple[str, int], tuple[pd.DataFrame, dict[str, np.ndarray]]] = {("observed", 0): (cf_frame, cf_lgd_observed)}
for case, step in COMMON_PARAMS_CASES[1:]:
    cf_cases[(case, step)] = build_counterfactual(step, restate=(case == "C1_C2"))

# ---- state distribution of B before and after the reassignment ---------------------------------------------------
c2_step1_frame = cf_cases[("C1_C2", 1)][0]
c2_step2_frame = cf_cases[("C1_C2", 2)][0]
assert c2_step1_frame["state"].equals(c2_step2_frame["state"]) and np.array_equal(c2_step1_frame["health_factor"], c2_step2_frame["health_factor"]), "The state does not depend on the step."
state_rows_cf = []
for scenario in SCENARIOS:
    before_b = cf_frame.loc[(cf_frame["scenario"] == scenario) & (cf_frame["profile"] == "B")]
    after_b = c2_step1_frame.loc[(c2_step1_frame["scenario"] == scenario) & (c2_step1_frame["profile"] == "B")]
    for state in TRANSIENT_STATES:
        b_mask, a_mask = before_b["state"] == state, after_b["state"] == state
        state_rows_cf.append(
            {"scenario": scenario.split("_")[0], "state": state,
             "wallets before": int(b_mask.sum()), "wallets after": int(a_mask.sum()),
             "% wallets before": 100 * b_mask.mean(), "% wallets after": 100 * a_mask.mean(),
             "% EAD before": 100 * before_b.loc[b_mask, "total_debt_usd"].sum() / before_b["total_debt_usd"].sum(),
             "% EAD after": 100 * after_b.loc[a_mask, "total_debt_usd"].sum() / after_b["total_debt_usd"].sum()}
        )  # fmt: skip
state_table_cf = pd.DataFrame(state_rows_cf).set_index(["scenario", "state"])
print("\nProfile B: state distribution at t before and after the HF rescaling by LT_A / lt_w (wallets in S2-S6):")
display(state_table_cf.style.format({"% wallets before": "{:.1f}", "% wallets after": "{:.1f}", "% EAD before": "{:.1f}", "% EAD after": "{:.1f}"}))
hf_rows_cf = []
for scenario in SCENARIOS:
    before_b = cf_frame.loc[(cf_frame["scenario"] == scenario) & (cf_frame["profile"] == "B")]
    after_b = c2_step1_frame.loc[(c2_step1_frame["scenario"] == scenario) & (c2_step1_frame["profile"] == "B")]
    hf_rows_cf.append(
        {"scenario": scenario.split("_")[0], "median HF before": before_b["health_factor"].median(), "median HF after": after_b["health_factor"].median(),
         "min HF before": before_b["health_factor"].min(), "min HF after": after_b["health_factor"].min(),
         "wallets that change state": int((before_b["state"].to_numpy() != after_b["state"].to_numpy()).sum()), "wallets of B (S2-S6)": len(before_b)}
    )  # fmt: skip
display(pd.DataFrame(hf_rows_cf).set_index("scenario").style.format({"median HF before": "{:.3f}", "median HF after": "{:.3f}", "min HF before": "{:.3f}", "min HF after": "{:.3f}"}))

# ---- ECL/EAD of S2-S6 by case, LGD alternative and estimator -----------------------------------------------------
cf_tables: dict[tuple[str, int, str, str], pd.DataFrame] = {}  # (case, step, estimator, variant) -> aggregate_variant table of the case frame
for (case, step), (frame, lgd_case) in cf_cases.items():
    for estimator in CREDIBILITY_ESTIMATORS:
        for variant in MAIN_VARIANTS:
            cf_tables[(case, step, estimator, variant)] = aggregate_variant(frame, lgd_case[variant], PD_ESTIMATORS[estimator])
for estimator in CREDIBILITY_ESTIMATORS:  # the observed case is the main table of Section 8.1, line by line
    for variant in MAIN_VARIANTS:
        reference = main_tables[(estimator, variant)]
        reference = reference.loc[reference.index.get_level_values("state").isin(COMMON_PARAMS_LINES)]  # S2-S6 portfolio only (the S7 line is outside this exercise)
        assert np.allclose(cf_tables[("observed", 0, estimator, variant)]["ecl"].loc[reference.index], reference["ecl"], rtol=1e-12, atol=1e-9), "Observed case differs from the main table."
for estimator in CREDIBILITY_ESTIMATORS:  # profile A never changes
    for case, step in COMMON_PARAMS_CASES[1:]:
        for variant in MAIN_VARIANTS:
            a_lines = lambda t: t.xs("A", level="profile")  # noqa: E731
            pd.testing.assert_frame_equal(a_lines(cf_tables[(case, step, estimator, variant)]), a_lines(cf_tables[("observed", 0, estimator, variant)]), check_dtype=False, rtol=0, atol=0)


def s2s6_bp(case: str, step: int, estimator: str, variant: str, scenario: str, profile: str) -> float:
    """ECL/EAD of the S2-S6 line in basis points."""
    return 1e4 * float(cf_tables[(case, step, estimator, variant)].loc[(scenario, profile, "S2-S6"), "ecl_over_ead"])


CF_COLUMNS = [("A observed", ("observed", 0, "A")), ("B observed", ("observed", 0, "B")), ("B, C1, step 1 (LT)", ("C1", 1, "B")), ("B, C1, step 2 (LT, LB)", ("C1", 2, "B")),
              ("B, C1 + C2, step 1 (LT)", ("C1_C2", 1, "B")), ("B, C1 + C2, step 2 (LT, LB)", ("C1_C2", 2, "B"))]  # fmt: skip
cf_summary_rows = []
for estimator in CREDIBILITY_ESTIMATORS:
    for scenario in SCENARIOS:
        for variant in MAIN_VARIANTS:
            record = {"PD estimator": ESTIMATOR_LABELS[estimator], "scenario": scenario.split("_")[0], "LGD": VARIANT_LABELS[variant]}
            for label, (case, step, profile) in CF_COLUMNS:
                record[label] = s2s6_bp(case, step, estimator, variant, scenario, profile)
            cf_summary_rows.append(record)
cf_summary = pd.DataFrame(cf_summary_rows).set_index(["PD estimator", "scenario", "LGD"])
print("\nECL/EAD of S2-S6 (30-day loss rate, bp): A observed, B observed, B with the parameters of A (C1: severity only; C1 + C2: also the state and the PD), steps 1 and 2")
display(cf_summary.style.format("{:.4f}"))

gap_rows = []
for key, record in cf_summary.iterrows():
    gap_ab = record["A observed"] - record["B observed"]
    row = {"A - B observed (bp)": gap_ab}
    for label in [c[0] for c in CF_COLUMNS[2:]]:
        row[f"{label}: change in B (bp)"] = record[label] - record["B observed"]
        row[f"{label}: share of the A - B gap"] = (record[label] - record["B observed"]) / gap_ab if gap_ab > 1e-9 else np.nan
    gap_rows.append(row)
cf_gap_table = pd.DataFrame(gap_rows, index=cf_summary.index)
print("\nChange of the ECL/EAD of B (bp) and its size relative to the gap A - B observed (descriptive: NaN where A does not exceed B; it is not a causal attribution):")
display(cf_gap_table.style.format("{:+.4f}", na_rep="-").format({c: "{:+.1%}" for c in cf_gap_table.columns if c.endswith("share of the A - B gap")}, na_rep="-"))

lgd_pd_rows = []
for scenario in SCENARIOS:
    for label, (case, step, profile) in CF_COLUMNS:
        frame, lgd_case = cf_cases[(case, step)]
        seg = ((frame["scenario"] == scenario) & (frame["profile"] == profile)).to_numpy()
        ead_seg = frame.loc[seg, "total_debt_usd"].to_numpy()
        lgd_pd_rows.append(
            {"scenario": scenario.split("_")[0], "column": label, **{f"LGD EAD-wtd {VARIANT_LABELS[v]} (%)": 100 * ead_weighted_mean(lgd_case[v][seg], ead_seg) for v in MAIN_VARIANTS},
             **{f"PD EAD-wtd, {ESTIMATOR_LABELS[e]} (%)": 100 * ead_weighted_mean(frame.loc[seg, PD_ESTIMATORS[e]], ead_seg) for e in CREDIBILITY_ESTIMATORS}}
        )  # fmt: skip
print("\nThe two factors behind the ECL/EAD of S2-S6: EAD-weighted LGD (by alternative) and EAD-weighted PD30 (by estimator):")
display(pd.DataFrame(lgd_pd_rows).set_index(["scenario", "column"]).style.format("{:.4f}"))


# ---- export --------------------------------------------------------------------------------------------------------
def build_common_params_export() -> pd.DataFrame:
    """Long table of every case: S2 to S6 and S2-S6 lines per scenario, profile, case, step, estimator and LGD alternative."""
    frames = []
    for (case, step), (frame, lgd_case) in cf_cases.items():
        profiles = PROFILES if case == "observed" else ["B"]
        ead_w = frame["total_debt_usd"]
        weighted = frame.assign(ead_lt=ead_w * frame["lt_w"], ead_lb=ead_w * frame["lb_w"])
        sums = weighted.groupby(["scenario", "profile", "state"])[["total_debt_usd", "ead_lt", "ead_lb"]].sum()
        for estimator in CREDIBILITY_ESTIMATORS:
            for variant in MAIN_VARIANTS:
                table = cf_tables[(case, step, estimator, variant)].reset_index()
                table = table.loc[table["state"].isin(COMMON_PARAMS_LINES) & table["profile"].isin(profiles)].copy()
                lt_wtd, lb_wtd = [], []
                for _, row in table.iterrows():
                    if row["state"] == "S2-S6":
                        parts = sums.loc[(row["scenario"], row["profile"])].reindex(TRANSIENT_STATES).fillna(0.0).sum()
                    elif (row["scenario"], row["profile"], row["state"]) in sums.index:
                        parts = sums.loc[(row["scenario"], row["profile"], row["state"])]
                    else:
                        parts = pd.Series({"total_debt_usd": 0.0, "ead_lt": 0.0, "ead_lb": 0.0})
                    lt_wtd.append(parts["ead_lt"] / parts["total_debt_usd"] if parts["total_debt_usd"] > 0 else np.nan)
                    lb_wtd.append(parts["ead_lb"] / parts["total_debt_usd"] if parts["total_debt_usd"] > 0 else np.nan)
                table["lt_ead_wtd"], table["lb_ead_wtd"] = lt_wtd, lb_wtd
                table = table.assign(case=case, step=step, pd_estimator=estimator, lgd_variant=variant, ecl_over_ead_bp=1e4 * table["ecl_over_ead"])
                frames.append(table)
    long = pd.concat(frames, ignore_index=True)
    long["state"] = pd.Categorical(long["state"], categories=COMMON_PARAMS_LINES, ordered=True)
    long["case"] = pd.Categorical(long["case"], categories=["observed", "C1", "C1_C2"], ordered=True)
    long["lgd_variant"] = pd.Categorical(long["lgd_variant"], categories=MAIN_VARIANTS, ordered=True)
    long = long.sort_values(["scenario", "profile", "case", "step", "pd_estimator", "lgd_variant", "state"], kind="mergesort").reset_index(drop=True)
    for column in ("state", "case", "lgd_variant"):
        long[column] = long[column].astype(str)
    return long[COMMON_PARAMS_EXPORT_COLUMNS]


def validate_common_params_export(table: pd.DataFrame) -> None:
    """Consistency checks of the common-parameters export (before writing and after reloading)."""
    key = ["scenario", "profile", "case", "step", "pd_estimator", "lgd_variant", "state"]
    assert list(table.columns) == COMMON_PARAMS_EXPORT_COLUMNS and not table.duplicated(key).any()
    assert set(table["case"]) == {"observed", "C1", "C1_C2"} and set(table["state"]) == set(COMMON_PARAMS_LINES)
    assert (table.loc[table["case"] == "observed", "step"] == 0).all() and (table.loc[table["case"] != "observed", "step"].isin([1, 2])).all()
    assert (table.loc[table["case"] != "observed", "profile"] == "B").all()
    populated = table["n"] > 0
    assert table.loc[populated, ["pd30", "lgd_mean", "ecl_over_ead_bp", "lt_ead_wtd", "lb_ead_wtd"]].notna().all().all() and table.loc[populated, "lgd_mean"].between(0, 1).all()
    state_rows = table.loc[populated & table["state"].isin(TRANSIENT_STATES)]
    assert np.allclose(state_rows["ecl"], state_rows["ead"] * state_rows["pd30"] * state_rows["lgd_mean"], rtol=1e-9, atol=1e-6), "ECL != EAD x PD x LGD on a state row."
    for _, block in table.groupby(["scenario", "profile", "case", "step", "pd_estimator", "lgd_variant"]):
        by_state = block.set_index("state")
        for column in ("n", "ead", "ecl"):
            assert np.isclose(by_state.loc["S2-S6", column], by_state.loc[TRANSIENT_STATES, column].sum(), rtol=1e-12, atol=1e-9), f"S2-S6 {column} != sum of the states."
    assert np.allclose(table["ecl_over_ead_bp"], 1e4 * table["ecl"] / table["ead"].where(table["ead"] > 0), rtol=1e-12, atol=0.0, equal_nan=True)


common_params_export = build_common_params_export()
validate_common_params_export(common_params_export)
for (scenario, profile), params in cf_params.items():  # the S2-S6 parameters of the export are the ones of the parameter table (observed rows) and the common ones (counterfactual rows)
    observed_line = common_params_export.loc[(common_params_export["scenario"] == scenario) & (common_params_export["profile"] == profile) & (common_params_export["case"] == "observed") & (common_params_export["state"] == "S2-S6")]
    assert np.allclose(observed_line["lt_ead_wtd"], params["lt"], rtol=1e-12) and np.allclose(observed_line["lb_ead_wtd"], params["lb"], rtol=1e-12)
step2_lines = common_params_export.loc[(common_params_export["case"] != "observed") & (common_params_export["step"] == 2) & (common_params_export["state"] == "S2-S6")]
assert np.allclose(step2_lines["lt_ead_wtd"], step2_lines["scenario"].map(lt_common)) and np.allclose(step2_lines["lb_ead_wtd"], step2_lines["scenario"].map(lb_common)), "Step 2 rows must carry LT_A and LB_A."
common_params_reloaded = write_extension_csv(common_params_export, ECL_COMMON_PARAMS_EXPORT_PATH)
pd.testing.assert_frame_equal(common_params_reloaded, common_params_export, check_dtype=False, rtol=0, atol=0)
validate_common_params_export(common_params_reloaded)
print("Export written (manual notebook export, NOT for production):")
print(f"  {repo_relative(ECL_COMMON_PARAMS_EXPORT_PATH)}  ({len(common_params_export)} rows); round trip OK; observed rows equal the main tables of Section 8.1")

# %% [markdown]
# ECL/EAD of S2-S6 with LGD3 for profile B observed, profile B with the collateral parameters of A (C1, steps 1 and 2; C1 + C2, step 2) and profile A observed, in each scenario.

# %%
CF_FIGURE_CASES = [
    ("B observed", ("observed", 0, "B")), ("B with LT of A\n(C1, step 1)", ("C1", 1, "B")), ("B with LT, LB of A\n(C1, step 2)", ("C1", 2, "B")),
    ("B with LT, LB of A,\nstate reassigned\n(C1 + C2, step 2)", ("C1_C2", 2, "B")), ("A observed", ("observed", 0, "A")),
]  # fmt: skip
cf_bar_colors = {"credibility": "#c0392b", "credibility_wallets": "#1f77b4"}
cf_neutral_colors = {"credibility": "#5f6b7a", "credibility_wallets": "#aab2bd"}  # A observed: neutral, same order of estimators
cf_values = [s2s6_bp(case, step, estimator, "V7t", scenario, profile) for scenario in SCENARIOS for estimator in CREDIBILITY_ESTIMATORS for _, (case, step, profile) in CF_FIGURE_CASES]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, scenario in zip(axes, SCENARIOS):
    for shift, estimator in zip((-0.2, 0.2), CREDIBILITY_ESTIMATORS):
        for position, (_, (case, step, profile)) in enumerate(CF_FIGURE_CASES):
            value = s2s6_bp(case, step, estimator, "V7t", scenario, profile)
            color = cf_neutral_colors[estimator] if profile == "A" else cf_bar_colors[estimator]
            ax.bar(position + shift, value, 0.38, color=color)
            ax.text(position + shift, value * 1.12, f"{value:.3f}" if value < 1 else f"{value:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(min(cf_values) / 3, max(cf_values) * 3)
    ax.set_xticks(range(len(CF_FIGURE_CASES)))
    ax.set_xticklabels([label for label, _ in CF_FIGURE_CASES], fontsize=7.5)
    ax.set_title(scenario.split("_")[0])
axes[0].set_ylabel("ECL/EAD of S2-S6 (bp)")
cf_legend = [
    plt.Rectangle((0, 0), 1, 1, color=cf_bar_colors["credibility"], label="PD credibility, common k (profile B)"),
    plt.Rectangle((0, 0), 1, 1, color=cf_bar_colors["credibility_wallets"], label="PD credibility, wallets as periods (profile B)"),
    plt.Rectangle((0, 0), 1, 1, color=cf_neutral_colors["credibility"], label="A observed, common k"),
    plt.Rectangle((0, 0), 1, 1, color=cf_neutral_colors["credibility_wallets"], label="A observed, wallets as periods"),
]
fig.legend(handles=cf_legend, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("ECL/EAD of S2-S6 with LGD3: profile B with the collateral parameters of profile A, against A observed (log scale)", y=1.0, fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
plt.show()

# %% [markdown]
# **Reading of A.12 (full-data run; figures with the common-$k$ credibility PD, the wallets estimator in brackets).**
#
# - **The parameters.** The EAD-weighted $LT_A$ is 0.820 in both scenarios against 0.689 (baseline) and 0.695 (stress) for B, a ratio of 1.19 and 1.18; $LB_A$ is 5.5% against 7.2% and 7.7% for B. Giving B the parameters of A therefore **raises** its LT (less collateral cover is required before a liquidation loses money) and **lowers** its LB.
# - **The states.** Rescaling the Health Factor of B by $LT_A / LT_w$ moves 63 of its 300 wallets in the baseline and 195 of 353 in stress to a better state (the median HF goes from 2.64 to 3.18 and from 1.61 to 1.94, and no wallet can fall into `S7`, because $LT_A$ is above every LT of B). In stress, `S5` goes from 15.6% to 2.5% of the wallets and `S6` from 5.7% to 0, and the EAD-weighted PD$_{30}$ of B falls from 11.05% to 5.14% (baseline: from 0.38% to 0.21%).
# - **Severity only (C1).** The LT is the parameter that matters: with $LT_A$ alone (step 1) the LGD3 of B goes from 0.036% to 0.65% in the baseline and from 0.005% to 2.05% in stress, and its ECL/EAD of `S2`-`S6` from 0.014 to 0.255 bp and from 0.053 to 25.96 bp (0.012 to 0.227 and 0.085 to 40.48 bp), **above that of A** (0.231 and 19.58 bp; 0.225 and 21.54 bp) in stress and about equal in the baseline. The LB of A is lower than that of B, which raises the recovery and offsets part of it: with both parameters (step 2) the ECL/EAD of B is 0.081 bp in the baseline and 9.07 bp in stress (0.072 and 14.43 bp), that is 31% and 46% of the gap between A and B observed (28% and 67% with the wallets estimator). The response to the LT is that of a stop-loss on the shock, so it is not proportional: it depends on where the tail of each asset lies with respect to the break-even.
# - **Static (C1 + C2).** Letting the state and the PD follow the rescaled HF reduces what C1 adds (by one fifth to one third in the baseline and by about a half in stress), because the wallets sit in states with a lower PD$_{30}$: with step 2 the ECL/EAD of B is 0.059 bp in the baseline and 4.21 bp in stress (0.053 and 7.02 bp), 21% and 21% of the observed gap (19% and 32%); with step 1, 0.204 and 12.45 bp (0.182 and 20.66 bp). LGD2 gives 28% and 50% (28% and 81%) with step 2; LGD1 cannot be expressed as a share in stress, where the ECL/EAD of A is exactly 0, and B goes from 0 to 12.0 bp (19.9 bp) with step 1 and to 0.84 bp (1.39 bp) with step 2.
# - **The common LT is a mean, not the LT of every wallet of A.** In `S2`-`S6` the `lt_w` of A goes from 0.770 to 0.830 in the baseline and from 0.750 to 0.830 in stress (median 0.830, EAD-weighted mean 0.820 in both), and **none of its wallets has an LT above 0.90 (0% of its EAD)**; 49.3% (baseline) and 45.7% (stress) of A's EAD sits at the maximum of 0.830, and 54.5% and 53.6% sit above the common LT, and those wallets give 56.6% and 69.6% of A's modelled ECL (LGD3, common-$k$ PD). B with the mean parameters of A is therefore **not "B treated as A"**: A has wallets with an LT of 0.830 next to wallets with 0.770 or 0.750, and part of A's modelled loss can come from the wallets with an LT above the mean.
# - **What this says about the LT attenuation of H2.** The parameters of collateral are associated with a large part of the modelled gap: with A's LT, B's loss goes from nearly zero to the order of magnitude of A's, and with both parameters and the mechanical re-staging B moves between about one fifth and four fifths of the observed gap depending on the scenario, the LGD alternative and the estimator (19% to 32% for LGD3). **B still stays below A under LGD3 in both scenarios** (with both parameters and the re-staging, between one fifth and one third of A's ECL/EAD), so the rest of the gap is associated with something else: the composition of the collateral, the initial states and the PD of the chain, which this exercise does not separate. The figures do not say that the LT of B compensates its risk, and C2 is a mechanical exercise: with a higher LT the borrowers would borrow more, so the HF of the counterfactual wallets is not a forecast. They are compatible with the reading that a lower LT, which requires more cover, is one of the reasons for the lower modelled loss of B. On the severity alone, which is what H2 is about: with the LT of A (step 1 of C1) the LGD3 of B is above that of A in `S2`-`S6` on both dates and in 6 of the 9 bands with wallets of B, but with the LT and the LB of A (step 2) it is below that of A in `S2`-`S6` on both dates and in every band except `S3` of March, so the excess of step 1 comes from the higher liquidation bonus of B (Section 9, item 2 of the reading).

# %% [markdown]
# ### A.13 Calibration windows ending one to three days before $t$ (portfolio fixed at $t$)
#
# **Question.** How much does the ECL depend on the last days of the calibration window? In stress the last interval of the window holds the `liquidationCall` events dated 2024-08-04, one day before the valuation instant, and the PD$_{30}$ of every state depends on how many `S7` arrivals that interval contributes.
#
# **Design.** The portfolio is fixed at $t$: the same wallets, the same states, the same EAD and the same LGD of Sections 6.3-6.4. Only the PD$_{30}$ by state changes. Notebook 02 recalibrates the two credibility estimators (`k=3000`, common $k$, and `BS_wallets`, wallets as periods) on the window $[s-30, s]$ for $s = t-3, t-2, t-1$ and $t$ (`markov_shifted_window_pd_not_for_prod.csv`); the offset 0 is the production window and must reproduce the main tables (asserted: ECL/EAD within $10^{-6}$ bp and PD within $10^{-12}$). Every window ends at or before $t$, so nothing after the valuation instant is read. The ECL/EAD of `S2`-`S6` in basis points is reported for LGD2 and LGD3, with the EAD-weighted mean PD$_{30}$ of `S2`-`S6` and the number of `S7` arrivals in the window and in its last interval.
#
# **Limits.** It is a **sensitivity, not a variant**: production is unchanged and no table of the main flow moves. A shifted window does not only drop the last days; it also adds earlier ones (the window keeps its length of 30 days), so the difference between two offsets mixes both effects. The portfolio is not re-staged at $s$: the wallets keep the state they have at $t$.

# %%
SHIFTED_ESTIMATORS = ("empirical", "k=3000", "BS_wallets")
SHIFTED_OFFSETS = (3, 2, 1, 0)
SHIFTED_LGD_VARIANTS = ("V1t", "V7t")  # LGD2 and LGD3
SHIFTED_WINDOW_COLUMNS = [
    "scenario", "profile", "estimator", "window_end_offset", "window_first_date", "window_last_date", "state",
    "pd30", "n_s7_arrivals_window", "n_s7_arrivals_last_interval",
]  # fmt: skip
SHIFTED_ECL_COLUMNS = [
    "scenario", "profile", "pd_estimator", "lgd_variant", "window_end_offset", "window_last_date",
    "pd_mean_ead", "ecl_over_ead_bp", "n_s7_arrivals_window", "n_s7_arrivals_last_interval",
]  # fmt: skip


def validate_shifted_window_pd(table: pd.DataFrame) -> None:
    """Columns, keys, dates and value sets of the shifted-window PD file of notebook 02."""
    assert list(table.columns) == SHIFTED_WINDOW_COLUMNS, "Shifted-window PD: unexpected columns."
    keys = ["scenario", "profile", "estimator", "window_end_offset", "state"]
    assert table[keys + ["pd30", "window_first_date", "window_last_date"]].notna().all().all() and not table.duplicated(keys).any(), "Shifted-window PD: missing or duplicated key."
    assert set(table["estimator"]) == set(SHIFTED_ESTIMATORS), "Shifted-window PD: unexpected estimator."
    assert set(table["window_end_offset"]) == set(SHIFTED_OFFSETS), "Shifted-window PD: unexpected window end."
    assert set(table["state"]) == set(TRANSIENT_STATES), "Shifted-window PD: unexpected state."
    assert set(table["scenario"]) == set(SCENARIOS) and set(table["profile"]) == set(PROFILES), "Shifted-window PD: unexpected scenario or profile."
    assert table["pd30"].between(0.0, 1.0).all(), "Shifted-window PD: PD outside [0, 1]."
    assert len(table) == len(SEGMENTS) * len(SHIFTED_ESTIMATORS) * len(SHIFTED_OFFSETS) * len(TRANSIENT_STATES), "Shifted-window PD: unexpected number of rows."
    for column in ("window_first_date", "window_last_date", "n_s7_arrivals_window", "n_s7_arrivals_last_interval"):
        assert table.groupby(["scenario", "profile", "estimator", "window_end_offset"])[column].nunique().eq(1).all(), f"Shifted-window PD: {column} varies across the states of a window."
    assert (table["n_s7_arrivals_window"] >= table["n_s7_arrivals_last_interval"]).all() and (table["n_s7_arrivals_last_interval"] >= 0).all(), "Shifted-window PD: inconsistent arrival counts."
    last = pd.to_datetime(table["window_last_date"])
    first = pd.to_datetime(table["window_first_date"])
    valuation_date = pd.to_datetime(table["scenario"].map(VALUATION_DATE))
    assert ((valuation_date - last).dt.days == table["window_end_offset"]).all(), "Shifted-window PD: a window does not end window_end_offset days before t."
    assert ((last - first).dt.days == HORIZON_DAYS).all(), "Shifted-window PD: a window is not 30 days long."


def validate_shifted_window_ecl(table: pd.DataFrame) -> None:
    """Consistency checks of the shifted-window ECL export, before writing and after reloading."""
    assert list(table.columns) == SHIFTED_ECL_COLUMNS, "Shifted-window ECL export: unexpected columns."
    key = ["scenario", "profile", "pd_estimator", "lgd_variant", "window_end_offset"]
    assert table[key].notna().all().all() and not table.duplicated(key).any(), "Shifted-window ECL export: missing or duplicated key."
    assert set(table["pd_estimator"]) == set(DATE_BLOCK_PD_ESTIMATORS) and set(table["lgd_variant"]) == set(SHIFTED_LGD_VARIANTS)
    assert set(table["window_end_offset"]) == set(SHIFTED_OFFSETS)
    assert len(table) == len(SEGMENTS) * len(DATE_BLOCK_PD_ESTIMATORS) * len(SHIFTED_LGD_VARIANTS) * len(SHIFTED_OFFSETS), "Shifted-window ECL export: unexpected number of rows."
    assert table[["pd_mean_ead", "ecl_over_ead_bp"]].notna().all().all() and table["pd_mean_ead"].between(0.0, 1.0).all() and (table["ecl_over_ead_bp"] >= -1e-9).all()
    assert (table["n_s7_arrivals_window"] >= table["n_s7_arrivals_last_interval"]).all() and (table["n_s7_arrivals_last_interval"] >= 0).all()
    valuation_date = pd.to_datetime(table["scenario"].map(VALUATION_DATE))
    assert ((valuation_date - pd.to_datetime(table["window_last_date"])).dt.days == table["window_end_offset"]).all(), "Shifted-window ECL export: a window ends after its offset."


shifted_pd = pd.read_csv(SHIFTED_WINDOW_PATH, float_precision="round_trip") if SHIFTED_WINDOW_PATH.exists() else None
shifted_ecl = None
if shifted_pd is None:
    print(f"Appendix A.13 is skipped: {SHIFTED_WINDOW_PATH.name} not found (notebook 02 writes it).")
else:
    validate_shifted_window_pd(shifted_pd)
    shifted_rows: list[dict] = []
    for estimator in DATE_BLOCK_PD_ESTIMATORS:
        file_estimator = next(name for name, mapped in DATE_BLOCK_PD_MAP.items() if mapped == estimator)
        for variant in SHIFTED_LGD_VARIANTS:
            for segment in SEGMENTS:
                el, ead_by_state = el_ead_by_state(valuation, lgd[variant], segment)
                ead = float(ead_by_state.sum())
                assert ead > 0, "ECL/EAD needs a positive EAD."
                for offset in SHIFTED_OFFSETS:
                    window = shifted_pd.loc[
                        (shifted_pd["scenario"] == segment[0]) & (shifted_pd["profile"] == segment[1]) & (shifted_pd["estimator"] == file_estimator) & (shifted_pd["window_end_offset"] == offset)
                    ].set_index("state")
                    pd_state = np.array([float(window.loc[s, "pd30"]) for s in TRANSIENT_STATES])
                    ecl_bp = 1e4 * float(pd_state @ el) / ead
                    pd_mean = float(pd_state @ ead_by_state) / ead
                    if offset == 0:
                        main_bp = 1e4 * float(main_tables[(estimator, variant)].loc[(segment[0], segment[1], "S2-S6"), "ecl_over_ead"])
                        assert abs(ecl_bp - main_bp) <= 1e-6, f"{estimator}/{variant}/{segment_name(segment)}: the offset 0 differs from the main table by {abs(ecl_bp - main_bp):.3e} bp."
                        at_risk = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1]) & (valuation["state"] != "S7")).to_numpy()
                        ead_w = valuation["total_debt_usd"].to_numpy()
                        main_pd_mean = float((ead_w * valuation[PD_ESTIMATORS[estimator]].to_numpy())[at_risk].sum() / ead_w[at_risk].sum())
                        assert abs(pd_mean - main_pd_mean) <= 1e-12, f"{estimator}/{segment_name(segment)}: the offset 0 PD differs from the main PD by {abs(pd_mean - main_pd_mean):.3e}."
                    shifted_rows.append(
                        {"scenario": segment[0], "profile": segment[1], "pd_estimator": estimator, "lgd_variant": variant, "window_end_offset": offset,
                         "window_last_date": str(window["window_last_date"].iloc[0]), "pd_mean_ead": pd_mean, "ecl_over_ead_bp": ecl_bp,
                         "n_s7_arrivals_window": int(window["n_s7_arrivals_window"].iloc[0]), "n_s7_arrivals_last_interval": int(window["n_s7_arrivals_last_interval"].iloc[0])}
                    )  # fmt: skip
    shifted_ecl = pd.DataFrame(shifted_rows)
    shifted_ecl["pd_estimator"] = pd.Categorical(shifted_ecl["pd_estimator"], categories=list(DATE_BLOCK_PD_ESTIMATORS), ordered=True)
    shifted_ecl["lgd_variant"] = pd.Categorical(shifted_ecl["lgd_variant"], categories=list(SHIFTED_LGD_VARIANTS), ordered=True)
    shifted_ecl = shifted_ecl.assign(_offset_order=-shifted_ecl["window_end_offset"]).sort_values(
        ["scenario", "profile", "pd_estimator", "lgd_variant", "_offset_order"], kind="mergesort"
    ).drop(columns="_offset_order").reset_index(drop=True)
    for column in ("pd_estimator", "lgd_variant"):
        shifted_ecl[column] = shifted_ecl[column].astype(str)
    shifted_ecl = shifted_ecl[SHIFTED_ECL_COLUMNS]
    validate_shifted_window_ecl(shifted_ecl)
    print("The window ending at t reproduces the ECL/EAD and the mean PD of the main tables for both estimators, LGD2 and LGD3 (asserted).")

    def window_end_label(offset: int) -> str:
        return "t" if offset == 0 else f"t-{offset}"

    for column, label, number_format in (("ecl_over_ead_bp", "ECL/EAD of S2-S6 (bp)", "{:.3f}"), ("pd_mean_ead", "EAD-weighted mean PD30 of S2-S6", "{:.5f}")):
        wide = shifted_ecl.pivot(index=["scenario", "profile", "pd_estimator", "lgd_variant"], columns="window_end_offset", values=column)[list(SHIFTED_OFFSETS)]
        wide.columns = [f"window ends {window_end_label(o)}" for o in wide.columns]
        print(f"\n{label} by end of the calibration window (the portfolio is the one at t):")
        display(wide.style.format(number_format))
    arrivals = shifted_ecl.drop_duplicates(["scenario", "profile", "pd_estimator", "window_end_offset"]).pivot(
        index=["scenario", "profile", "pd_estimator"], columns="window_end_offset", values=["n_s7_arrivals_window", "n_s7_arrivals_last_interval"]
    )
    print("\nS7 arrivals in the window and in its last interval:")
    display(arrivals)

# %% [markdown]
# ECL/EAD of S2-S6 with LGD3 when the calibration window ends at $t-3$, $t-2$, $t-1$ and $t$, by segment (solid: common-$k$ credibility; dashed: wallets as periods). Under each tick: the date on which the window ends and the number of `S7` arrivals in the window.

# %%
if shifted_ecl is not None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    shifted_styles = {"credibility": ("-", "#1f77b4", "o"), "credibility_wallets": ("--", "#d95f02", "s")}
    lgd3_shifted = shifted_ecl.loc[shifted_ecl["lgd_variant"] == "V7t"]
    for ax, segment in zip(axes.ravel(), SEGMENTS):
        rows = lgd3_shifted.loc[(lgd3_shifted["scenario"] == segment[0]) & (lgd3_shifted["profile"] == segment[1])]
        for estimator in DATE_BLOCK_PD_ESTIMATORS:
            line = rows.loc[rows["pd_estimator"] == estimator].set_index("window_end_offset").loc[list(SHIFTED_OFFSETS)]
            linestyle, color, marker = shifted_styles[estimator]
            ax.plot(range(len(SHIFTED_OFFSETS)), np.maximum(line["ecl_over_ead_bp"].to_numpy(), 1e-3), linestyle=linestyle, color=color, marker=marker, label=ESTIMATOR_LABELS[estimator])
        tick_labels = []
        for offset in SHIFTED_OFFSETS:
            counts = [int(rows.loc[(rows["pd_estimator"] == e) & (rows["window_end_offset"] == offset), "n_s7_arrivals_window"].iloc[0]) for e in DATE_BLOCK_PD_ESTIMATORS]
            date_text = str(rows.loc[rows["window_end_offset"] == offset, "window_last_date"].iloc[0])[5:]
            tick_labels.append(f"{window_end_label(offset)}\n{date_text}\nS7 arrivals: {counts[0] if counts[0] == counts[1] else f'{counts[0]} / {counts[1]}'}")
        ax.set_ylim(bottom=0.0)  # linear scale from zero, so the size of the changes reads directly
        ax.set_xticks(range(len(SHIFTED_OFFSETS)))
        ax.set_xticklabels(tick_labels, fontsize=8)
        ax.set_xlabel("end of the calibration window")
        ax.set_title(segment_name(segment))
        ax.legend(fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("ECL/EAD of S2-S6 (bp)")
    fig.suptitle("ECL/EAD of S2-S6 with LGD3 when the calibration window ends before t (portfolio fixed at t; linear scale from 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plt.show()

# %%
if shifted_ecl is not None:
    shifted_reloaded = write_checked_csv(shifted_ecl, ECL_SHIFTED_EXPORT_PATH)
    pd.testing.assert_frame_equal(shifted_reloaded, shifted_ecl, check_dtype=False, rtol=0, atol=0)
    validate_shifted_window_ecl(shifted_reloaded)
    print(
        f"Export written (manual notebook export, NOT for production):\n  {repo_relative(ECL_SHIFTED_EXPORT_PATH)}  "
        f"({len(shifted_ecl)} rows = {len(SEGMENTS)} segments x {len(DATE_BLOCK_PD_ESTIMATORS)} credibility estimators x {len(SHIFTED_LGD_VARIANTS)} LGD "
        f"x {len(SHIFTED_OFFSETS)} window ends); round trip OK"
    )

# %% [markdown]
# **Reading of A.13** (full run of 2026-11-15; ECL/EAD of `S2`-`S6` with LGD3 for windows ending at $t-3$, $t-2$, $t-1$ and $t$, common-$k$ estimator, the wallets estimator in brackets).
#
# - **Stress A.** 16.70, 18.75, 15.52 and 19.58 bp [16.82, 19.14, 15.73 and 21.54], with an EAD-weighted mean PD$_{30}$ of 10.2%, 11.4%, 9.4% and 12.0%. Dropping the interval of the calls dated 2024-08-04 (118 of the 171 arrivals at `S7` of the production window) lowers the ECL/EAD by 21% (27% with the wallets estimator), not more, because the window ending at $t-1$ starts with the calls dated 2024-07-05, the other concentrated day.
# - **Stress B.** 0.054, 0.060, 0.047 and 0.053 bp [0.090, 0.099, 0.077 and 0.085].
# - **Baseline.** A: 0.180, 0.188, 0.225 and 0.231 bp [0.185, 0.185, 0.236 and 0.225]. B: between 0.011 and 0.014 bp [0.010 and 0.019].
#
# Every window keeps stress above baseline and B below A. Across window ends near $t$, the stress ECL moves by about a fifth. Its level depends on the days of mass liquidations that fall inside the window, which is the limitation of the homogeneous chain (notebook 02, Sections 17.7 and 17.10), not on the information of a single day.

# %% [markdown]
# ## 10. Exports (not for production)
#
# ### 10.1 Export of the ECL variants (not for production)
#
# One long table is written to `data/02_interim/ecl_variants_not_for_prod.csv` with columns `scenario, profile, variant, state, n, ead, pd30, lgd_mean, ecl, ecl_over_ead`. `state` takes the values `S2` to `S6`, `S7` (already in a liquidation event at $t$, PD = 1), and the subtotal lines `S2-S6` and `ALL`. In state rows $\text{ecl} = \text{ead} \times \text{pd30} \times \text{lgd\_mean}$ exactly; in `S2-S6` and `ALL` `pd30` and `lgd_mean` are EAD-weighted averages and `ecl` is the exact sum. `variant` is one of `V0, V1nb, V1, V2, V3, V3b, V4_h3, V4_h5, V1t, V2t, V3t, V3bt, V4t_h3, V4t_h5, S_depeg, S_depeg_debt_up05, S_depeg_debt_up1, S_depeg_debt_up2, S_depeg_debt_down12`; `V1` is **LGD1** and `V1t` is **LGD2** of the main flow and the others are the discarded variants and sensitivities of the Appendix; **`V3b` and `V3bt` are out of sample** (99.9% on a 730-day window) and **every variant is exploratory**. This file keeps the 19 variants of the previous flow, with the empirical PD and byte for byte the same content: LGD3 and LGD1-cond (`V7t`, `V1c`) and the credibility PD are deliberately not in it; they are in `ecl_main_not_for_prod.csv` (Section 10.2).
#
# **Checks before writing:** no missing identifiers, `0 <= lgd_mean <= 1`, `0 <= ecl <= ead`, `n` adds up to the valuation cohort of each segment, the subtotals equal the sum of their states. **After writing:** the file is read back, compared exactly with the table in memory, and the V1 totals are recomputed from the file and from the wallet-level arrays.

# %%
EXPORT_COLUMNS = ["scenario", "profile", "variant", "state", "n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead"]
ROUND_TRIP_TOLERANCE = 1e-12


def build_export_table() -> pd.DataFrame:
    """Stack the variant tables in long format (rows for states without wallets keep n = 0 and empty ratios)."""
    frames = []
    for variant in VARIANT_ORDER:
        frame = variant_tables[variant].reset_index().assign(variant=variant)
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    long["state"] = pd.Categorical(long["state"], categories=LINE_ORDER, ordered=True)
    long["variant"] = pd.Categorical(long["variant"], categories=VARIANT_ORDER, ordered=True)
    long = long.sort_values(["scenario", "profile", "variant", "state"], kind="mergesort").reset_index(drop=True)
    long["state"], long["variant"] = long["state"].astype(str), long["variant"].astype(str)
    return long[EXPORT_COLUMNS]


def validate_export_table(table: pd.DataFrame) -> None:
    """Consistency checks of the export table before writing."""
    assert list(table.columns) == EXPORT_COLUMNS
    assert table[["scenario", "profile", "variant", "state", "n", "ead", "ecl"]].notna().all().all()
    assert not table.duplicated(["scenario", "profile", "variant", "state"]).any()
    assert set(table["variant"]) == set(VARIANT_ORDER) and set(table["state"]) == set(LINE_ORDER)
    populated = table["n"] > 0
    assert table.loc[populated, ["pd30", "lgd_mean", "ecl_over_ead"]].notna().all().all(), "A populated line has an empty ratio."
    assert table.loc[populated, "lgd_mean"].between(0, 1).all(), "lgd_mean outside [0, 1]."
    assert table.loc[populated, "pd30"].between(0, 1).all() and table.loc[populated, "ecl_over_ead"].between(0, 1).all()
    assert (table["ecl"] >= -1e-9).all() and (table["ecl"] <= table["ead"] + 1e-6).all(), "ecl outside [0, ead]."
    for (scenario, profile, variant), block in table.groupby(["scenario", "profile", "variant"]):
        by_state = block.set_index("state")
        n_cohort = int(((valuation["scenario"] == scenario) & (valuation["profile"] == profile)).sum())
        assert by_state.loc[TRANSIENT_STATES + ["S7"], "n"].sum() == n_cohort == by_state.loc["ALL", "n"], "n does not add up to the cohort."
        assert by_state.loc["S2-S6", "n"] == by_state.loc[TRANSIENT_STATES, "n"].sum()
        assert np.isclose(by_state.loc["S2-S6", "ecl"], by_state.loc[TRANSIENT_STATES, "ecl"].sum(), rtol=1e-12, atol=1e-9)
        assert np.isclose(by_state.loc["ALL", "ecl"], by_state.loc[TRANSIENT_STATES + ["S7"], "ecl"].sum(), rtol=1e-12, atol=1e-9)
        assert np.isclose(by_state.loc["ALL", "ead"], by_state.loc[TRANSIENT_STATES + ["S7"], "ead"].sum(), rtol=1e-12, atol=1e-6)


def write_csv_exact(table: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write a table to CSV and return it read back with exact float parsing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_csv(output_path, index=False)
        return pd.read_csv(output_path, float_precision="round_trip")
    except OSError as exc:
        raise OSError(f"Failed to write or reload {output_path.resolve()}: {exc}") from exc


export_table = build_export_table()
validate_export_table(export_table)
export_reloaded = write_csv_exact(export_table, ECL_EXPORT_PATH)

# --- round trip: file versus table in memory -----------------------------------------------------------
pd.testing.assert_frame_equal(export_reloaded, export_table, check_dtype=False, rtol=0, atol=0)
validate_export_table(export_reloaded)

# --- round trip: V1 and V2 totals recomputed from the file and from the wallet-level arrays -----------------
max_gap = 0.0
for variant in VARIANT_ORDER:
    for segment in SEGMENTS:
        seg_mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy()
        from_wallets = float(wallet_ecl[variant][seg_mask].sum())
        from_file = float(export_reloaded.loc[
            (export_reloaded["scenario"] == segment[0]) & (export_reloaded["profile"] == segment[1])
            & (export_reloaded["variant"] == variant) & (export_reloaded["state"] == "ALL"), "ecl"].iloc[0])  # fmt: skip
        gap = abs(from_wallets - from_file) / max(1.0, abs(from_wallets))
        max_gap = max(max_gap, gap)
        assert gap <= 1e-9, f"{variant} {segment}: ECL recomputed from wallets differs from the file by {gap:.2e}."

print("Export written (manual notebook export, NOT for production):")
print(f"  {repo_relative(ECL_EXPORT_PATH)}  ({len(export_table)} rows = {len(SEGMENTS)} segments x {len(VARIANT_ORDER)} variants x {len(LINE_ORDER)} lines)")
print(f"  round trip OK: file equals the in-memory table exactly; max relative gap of ECL totals vs wallet-level = {max_gap:.2e}")
display(export_reloaded.loc[export_reloaded["variant"].isin(["V1"]) & export_reloaded["state"].isin(["S2-S6", "S7", "ALL"])].round(8))

# %% [markdown]
# ### 10.2 Export of the main results (not for production)
#
# A second long table, written **after** the file of Section 10.1 (which it does not touch), holds the main results of Sections 7-8: `data/02_interim/ecl_main_not_for_prod.csv` with columns `scenario, profile, pd_estimator, lgd_variant, state, n, ead, pd30, lgd_mean, ecl, ecl_over_ead`. `pd_estimator` is `empirical`, `credibility` (the common-$k$ estimator of Section 4.2) or `credibility_wallets` (the wallets-as-periods estimator of Section 4.2.1; both credibility estimators are main estimators). The rows of `credibility_wallets` are **appended after all the others**, so that the rows of the first two estimators keep their content and their order; `lgd_variant` uses the internal codes of the other file: `V1` = **LGD1**, `V1t` = **LGD2**, `V7t` = **LGD3** and `V1c` = LGD1-cond (decomposition column, not a candidate). `state` takes `S2` to `S6`, `S7` (already in a liquidation event at $t$, PD = 1) and the subtotal lines `S2-S6` and `ALL`, as in Section 10.1; in state rows $\text{ecl} = \text{ead} \times \text{pd30} \times \text{lgd\_mean}$ exactly and in the subtotals `pd30` and `lgd_mean` are EAD-weighted. The rows of the `empirical` estimator for `V1` and `V1t` are the rows of `ecl_variants_not_for_prod.csv`. Every figure is exploratory, and a run on `data/sample/` is not an estimate.
#
# **Checks before writing:** no missing identifiers, no duplicated key, `0 <= lgd_mean <= 1`, `0 <= ecl <= ead`, `n` adds up to the valuation cohort of each segment, the subtotals equal the sum of their states, the ECL identity on the state rows, `pd30` of the state rows equal to the PD of the estimator (empirical: Section 4.1; credibility: Section 4.2; credibility_wallets: Section 4.2.1) and 1 for `S7`. **After writing:** the file is read back and compared exactly with the table in memory, the `ALL` totals are recomputed from the wallet-level arrays, the rows shared with the first file are compared with it, and the rows of the first two estimators are compared with the table built without `credibility_wallets` (they must be the first rows of the file, unchanged).

# %%
MAIN_EXPORT_COLUMNS = ["scenario", "profile", "pd_estimator", "lgd_variant", "state", "n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead"]
MAIN_EXPORT_VARIANTS = MAIN_LGD_VARIANTS  # V1, V1t, V7t and the decomposition column V1c
KEY_COLUMNS = ["scenario", "profile", "pd_estimator", "lgd_variant", "state"]
BASE_EXPORT_ESTIMATORS = ["empirical", "credibility"]  # written first, in this order
WALLETS_ESTIMATOR = "credibility_wallets"  # its rows are appended after all the others
EXPORT_ESTIMATORS = BASE_EXPORT_ESTIMATORS + [WALLETS_ESTIMATOR]


def estimator_pd(scenario: str, profile: str, estimator: str) -> pd.Series:
    """PD30 of the states of a segment under one estimator (Section 4.1, 4.2 or 4.2.1)."""
    if estimator == "empirical":
        return markov[(scenario, profile)]["pd"]["pd30"]
    return CREDIBILITY_SEGMENTS[estimator][(scenario, profile)]["table"]["pd30_cred"]


def build_main_export_table() -> pd.DataFrame:
    """Stack the main tables (empirical and common-k credibility) in long format, sorted by estimator, LGD alternative and state."""
    frames = [
        main_tables[(estimator, variant)].reset_index().assign(pd_estimator=estimator, lgd_variant=variant)
        for estimator in BASE_EXPORT_ESTIMATORS
        for variant in MAIN_EXPORT_VARIANTS
    ]
    long = pd.concat(frames, ignore_index=True)
    long["state"] = pd.Categorical(long["state"], categories=LINE_ORDER, ordered=True)
    long["pd_estimator"] = pd.Categorical(long["pd_estimator"], categories=BASE_EXPORT_ESTIMATORS, ordered=True)
    long["lgd_variant"] = pd.Categorical(long["lgd_variant"], categories=MAIN_EXPORT_VARIANTS, ordered=True)
    long = long.sort_values(["scenario", "profile", "pd_estimator", "lgd_variant", "state"], kind="mergesort").reset_index(drop=True)
    for column in ("state", "pd_estimator", "lgd_variant"):
        long[column] = long[column].astype(str)
    return long[MAIN_EXPORT_COLUMNS]


def validate_main_export_table(table: pd.DataFrame) -> None:
    """Consistency checks of the main export table (before writing and after reloading)."""
    assert list(table.columns) == MAIN_EXPORT_COLUMNS
    assert table[["scenario", "profile", "pd_estimator", "lgd_variant", "state", "n", "ead", "ecl"]].notna().all().all()
    assert not table.duplicated(KEY_COLUMNS).any(), "Duplicated key in the main export."
    assert set(table["pd_estimator"]) == set(EXPORT_ESTIMATORS) and set(table["lgd_variant"]) == set(MAIN_EXPORT_VARIANTS) and set(table["state"]) == set(LINE_ORDER)
    populated = table["n"] > 0
    assert table.loc[populated, ["pd30", "lgd_mean", "ecl_over_ead"]].notna().all().all(), "A populated line has an empty ratio."
    assert table.loc[populated, "lgd_mean"].between(0, 1).all(), "lgd_mean outside [0, 1]."
    assert table.loc[populated, "pd30"].between(0, 1).all() and table.loc[populated, "ecl_over_ead"].between(0, 1).all()
    assert (table["ecl"] >= -1e-9).all() and (table["ecl"] <= table["ead"] + 1e-6).all(), "ecl outside [0, ead]."
    state_rows = table.loc[populated & table["state"].isin(TRANSIENT_STATES + ["S7"])]
    assert np.allclose(state_rows["ecl"], state_rows["ead"] * state_rows["pd30"] * state_rows["lgd_mean"], rtol=1e-9, atol=1e-6), "ECL != EAD x PD x LGD on a state row."
    assert (state_rows.loc[state_rows["state"] == "S7", "pd30"] == 1.0).all(), "PD of S7 at valuation must be 1."
    for (scenario, profile, estimator, variant), block in table.groupby(["scenario", "profile", "pd_estimator", "lgd_variant"]):
        by_state = block.set_index("state")
        n_cohort = int(((valuation["scenario"] == scenario) & (valuation["profile"] == profile)).sum())
        assert by_state.loc[TRANSIENT_STATES + ["S7"], "n"].sum() == n_cohort == by_state.loc["ALL", "n"], "n does not add up to the cohort."
        assert by_state.loc["S2-S6", "n"] == by_state.loc[TRANSIENT_STATES, "n"].sum()
        assert np.isclose(by_state.loc["S2-S6", "ecl"], by_state.loc[TRANSIENT_STATES, "ecl"].sum(), rtol=1e-12, atol=1e-9)
        assert np.isclose(by_state.loc["ALL", "ecl"], by_state.loc[TRANSIENT_STATES + ["S7"], "ecl"].sum(), rtol=1e-12, atol=1e-9)
        assert np.isclose(by_state.loc["ALL", "ead"], by_state.loc[TRANSIENT_STATES + ["S7"], "ead"].sum(), rtol=1e-12, atol=1e-6)
        # the PD of a state row is the PD of the estimator of its segment (Section 4.1 or 4.2)
        reference_pd = estimator_pd(scenario, profile, estimator)
        present = by_state.loc[TRANSIENT_STATES, "n"] > 0
        assert np.allclose(by_state.loc[TRANSIENT_STATES, "pd30"][present], reference_pd.loc[TRANSIENT_STATES][present], rtol=0.0, atol=1e-12), f"{estimator}: pd30 differs from the PD of the estimator."


def build_wallets_export_table() -> pd.DataFrame:
    """The rows of the credibility estimator with wallets as periods (Section 4.2.1), sorted like the main ones; they are appended after them."""
    frames = [
        main_tables[(WALLETS_ESTIMATOR, variant)].reset_index().assign(pd_estimator=WALLETS_ESTIMATOR, lgd_variant=variant)
        for variant in MAIN_EXPORT_VARIANTS
    ]
    long = pd.concat(frames, ignore_index=True)
    long["state"] = pd.Categorical(long["state"], categories=LINE_ORDER, ordered=True)
    long["lgd_variant"] = pd.Categorical(long["lgd_variant"], categories=MAIN_EXPORT_VARIANTS, ordered=True)
    long = long.sort_values(["scenario", "profile", "lgd_variant", "state"], kind="mergesort").reset_index(drop=True)
    for column in ("state", "lgd_variant"):
        long[column] = long[column].astype(str)
    return long[MAIN_EXPORT_COLUMNS]


base_main_export_table = build_main_export_table()  # empirical and credibility (common k) rows: the content and the order of the file before the wallets estimator
main_export_table = pd.concat([base_main_export_table, build_wallets_export_table()], ignore_index=True)
validate_main_export_table(main_export_table)
main_export_reloaded = write_csv_exact(main_export_table, ECL_MAIN_EXPORT_PATH)

# --- round trip: file versus table in memory ---------------------------------------------------------------
pd.testing.assert_frame_equal(main_export_reloaded, main_export_table, check_dtype=False, rtol=0, atol=0)
validate_main_export_table(main_export_reloaded)

# --- round trip: ALL totals recomputed from the wallet-level arrays ------------------------------------------
main_max_gap = 0.0
for (estimator, variant), wallet in wallet_ecl_main.items():
    for segment in SEGMENTS:
        seg_mask = ((valuation["scenario"] == segment[0]) & (valuation["profile"] == segment[1])).to_numpy()
        from_file = float(main_export_reloaded.loc[
            (main_export_reloaded["scenario"] == segment[0]) & (main_export_reloaded["profile"] == segment[1])
            & (main_export_reloaded["pd_estimator"] == estimator) & (main_export_reloaded["lgd_variant"] == variant)
            & (main_export_reloaded["state"] == "ALL"), "ecl"].iloc[0])  # fmt: skip
        gap = abs(float(wallet[seg_mask].sum()) - from_file) / max(1.0, abs(float(wallet[seg_mask].sum())))
        main_max_gap = max(main_max_gap, gap)
        assert gap <= 1e-9, f"{estimator}/{variant} {segment}: ECL recomputed from wallets differs from the file by {gap:.2e}."

# --- the rows shared with the first file (empirical PD, LGD1 and LGD2) are the same rows ----------------------------
shared = main_export_reloaded.loc[(main_export_reloaded["pd_estimator"] == "empirical") & main_export_reloaded["lgd_variant"].isin(UNCONDITIONAL_VARIANTS)]
shared = shared.rename(columns={"lgd_variant": "variant"}).drop(columns="pd_estimator")
first_file = export_reloaded.loc[export_reloaded["variant"].isin(UNCONDITIONAL_VARIANTS)]
joined = shared.merge(first_file, on=["scenario", "profile", "variant", "state"], suffixes=("", "_first"), validate="one_to_one")
assert len(joined) == len(shared) == len(first_file), "The shared rows of the two exports do not match one to one."
for column in ["n", "ead", "pd30", "lgd_mean", "ecl", "ecl_over_ead"]:
    assert joined[column].equals(joined[f"{column}_first"]) or np.array_equal(joined[column].to_numpy(), joined[f"{column}_first"].to_numpy(), equal_nan=True), f"{column}: shared rows differ."

# --- the rows of the empirical and common-k estimators are the first rows of the file, unchanged; the wallets rows come after ----------
pd.testing.assert_frame_equal(main_export_reloaded.iloc[: len(base_main_export_table)].reset_index(drop=True), base_main_export_table, check_dtype=False, rtol=0, atol=0)
assert (main_export_reloaded.iloc[len(base_main_export_table):]["pd_estimator"] == WALLETS_ESTIMATOR).all(), "Rows after the first two estimators must be the wallets rows."

print("Export written (manual notebook export, NOT for production):")
print(f"  {repo_relative(ECL_MAIN_EXPORT_PATH)}  ({len(main_export_table)} rows = {len(SEGMENTS)} segments x {len(EXPORT_ESTIMATORS)} PD estimators x {len(MAIN_EXPORT_VARIANTS)} LGD alternatives x {len(LINE_ORDER)} lines)")
print(f"  round trip OK: file equals the in-memory table exactly; max relative gap of ECL totals vs wallet-level = {main_max_gap:.2e}; rows of V1 and V1t with the empirical PD equal those of {ECL_EXPORT_PATH.name}")
for estimator in CREDIBILITY_ESTIMATORS:
    print(f"\nRows of pd_estimator = {estimator} (S2-S6 and ALL):")
    display(main_export_reloaded.loc[(main_export_reloaded["pd_estimator"] == estimator) & main_export_reloaded["state"].isin(["S2-S6", "ALL"])].round(8))
print(f"The {len(base_main_export_table)} rows of the empirical and common-k estimators come first and are unchanged; the rows of {WALLETS_ESTIMATOR} are appended after them.")

# %% [markdown]
# ### 10.3 Export of LGD3-$\tau$ (not for production)
#
# `data/02_interim/ecl_lgd3_tau_not_for_prod.csv` holds the LGD3-$\tau$ results of Section 8.4: one row per scenario $\times$ profile $\times$ credibility estimator (`pd_estimator` = `credibility` or `credibility_wallets`) $\times$ line (`S2` to `S6` and the subtotal `S2-S6`), with `n`, `ead`, `pd30` (the PD of the estimator; EAD-weighted in the subtotal), the EAD-weighted LGD3 and LGD3-$\tau$ (`lgd3`, `lgd3_tau`), their ECL (`ecl_lgd3`, `ecl_lgd3_tau`) and the ECL/EAD in basis points (`ecl_over_ead_bp_lgd3`, `ecl_over_ead_bp_lgd3_tau`, 30-day loss rates). The LGD3 columns are the rows of `ecl_main_not_for_prod.csv` for `lgd_variant = V7t` (asserted); in state rows $\text{ecl} = \text{ead} \times \text{pd30} \times \text{lgd}$ exactly, and the file is read back and compared exactly with the table in memory.

# %%
TAU_EXPORT_COLUMNS = ["scenario", "profile", "pd_estimator", "state", "n", "ead", "pd30", "lgd3", "lgd3_tau", "ecl_lgd3", "ecl_lgd3_tau", "ecl_over_ead_bp_lgd3", "ecl_over_ead_bp_lgd3_tau"]
TAU_EXPORT_LINES = TRANSIENT_STATES + ["S2-S6"]


def build_tau_export_table() -> pd.DataFrame:
    """LGD3 and LGD3-tau of the two credibility estimators: state rows S2-S6 and their subtotal."""
    frames = []
    for estimator in CREDIBILITY_ESTIMATORS:
        base, tau = main_tables[(estimator, "V7t")], tau_tables[estimator]
        assert base.index.equals(tau.index)
        frame = base.reset_index()[["scenario", "profile", "state", "n", "ead", "pd30"]].copy()
        frame["pd_estimator"] = estimator
        frame["lgd3"], frame["lgd3_tau"] = base["lgd_mean"].to_numpy(), tau["lgd_mean"].to_numpy()
        frame["ecl_lgd3"], frame["ecl_lgd3_tau"] = base["ecl"].to_numpy(), tau["ecl"].to_numpy()
        frame["ecl_over_ead_bp_lgd3"], frame["ecl_over_ead_bp_lgd3_tau"] = 1e4 * base["ecl_over_ead"].to_numpy(), 1e4 * tau["ecl_over_ead"].to_numpy()
        frames.append(frame.loc[frame["state"].isin(TAU_EXPORT_LINES)])
    long = pd.concat(frames, ignore_index=True)
    long["state"] = pd.Categorical(long["state"], categories=TAU_EXPORT_LINES, ordered=True)
    long = long.sort_values(["scenario", "profile", "pd_estimator", "state"], kind="mergesort").reset_index(drop=True)
    long["state"] = long["state"].astype(str)
    return long[TAU_EXPORT_COLUMNS]


def validate_tau_export_table(table: pd.DataFrame) -> None:
    assert list(table.columns) == TAU_EXPORT_COLUMNS and not table.duplicated(["scenario", "profile", "pd_estimator", "state"]).any()
    populated = table["n"] > 0
    assert table.loc[populated, ["pd30", "lgd3", "lgd3_tau"]].notna().all().all() and table.loc[populated, ["lgd3", "lgd3_tau"]].apply(lambda c: c.between(0, 1)).all().all()
    state_rows = table.loc[populated & table["state"].isin(TRANSIENT_STATES)]
    for lgd_column, ecl_column in (("lgd3", "ecl_lgd3"), ("lgd3_tau", "ecl_lgd3_tau")):
        assert np.allclose(state_rows[ecl_column], state_rows["ead"] * state_rows["pd30"] * state_rows[lgd_column], rtol=1e-9, atol=1e-6), f"ECL != EAD x PD x {lgd_column} on a state row."
    for (scenario, profile, estimator), block in table.groupby(["scenario", "profile", "pd_estimator"]):
        by_state = block.set_index("state")
        for column in ("n", "ead", "ecl_lgd3", "ecl_lgd3_tau"):
            assert np.isclose(by_state.loc["S2-S6", column], by_state.loc[TRANSIENT_STATES, column].sum(), rtol=1e-12, atol=1e-9), f"S2-S6 {column} != sum of the states."


tau_export_table = build_tau_export_table()
validate_tau_export_table(tau_export_table)
# the LGD3 columns are the V7t rows of the main export
main_v7 = main_export_table.loc[(main_export_table["lgd_variant"] == "V7t") & main_export_table["state"].isin(TAU_EXPORT_LINES) & main_export_table["pd_estimator"].isin(CREDIBILITY_ESTIMATORS)]
joined = tau_export_table.merge(main_v7, on=["scenario", "profile", "pd_estimator", "state"], suffixes=("", "_main"), validate="one_to_one")
assert len(joined) == len(tau_export_table) == len(main_v7)
for column, main_column in (("n", "n"), ("ead", "ead"), ("pd30", "pd30"), ("lgd3", "lgd_mean"), ("ecl_lgd3", "ecl")):
    left = joined[column].to_numpy(dtype=float)
    right = joined[main_column if main_column != column else f"{main_column}_main"].to_numpy(dtype=float)
    assert np.array_equal(left, right, equal_nan=True), f"{column}: differs from ecl_main_not_for_prod.csv (V7t)."
tau_export_reloaded = write_csv_exact(tau_export_table, ECL_LGD3_TAU_EXPORT_PATH)
pd.testing.assert_frame_equal(tau_export_reloaded, tau_export_table, check_dtype=False, rtol=0, atol=0)
validate_tau_export_table(tau_export_reloaded)
print("Export written (manual notebook export, NOT for production):")
print(f"  {repo_relative(ECL_LGD3_TAU_EXPORT_PATH)}  ({len(tau_export_table)} rows = {len(SEGMENTS)} segments x {len(CREDIBILITY_ESTIMATORS)} credibility estimators x {len(TAU_EXPORT_LINES)} lines); round trip OK; LGD3 columns equal the V7t rows of {ECL_MAIN_EXPORT_PATH.name}")
display(tau_export_reloaded.loc[tau_export_reloaded["state"] == "S2-S6"].round(6))

