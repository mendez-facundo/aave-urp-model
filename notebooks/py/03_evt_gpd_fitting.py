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
# # Extreme Value Theory: GPD Calibration of Collateral Tail Risk (Peaks Over Threshold)
#
# This notebook estimates the **99% Expected Shortfall** ($ES_{0.99}$) of daily price losses for the four main Aave collateral assets (**ETH, BTC, UNI, LINK**) using the **Peaks Over Threshold (POT)** approach and the **Generalized Pareto Distribution (GPD)**.
#
# Both valuation windows are processed in parallel. Each one is the **730 daily log-losses that end with the return closing at 00:00 UTC of the valuation date $t$**: the information set is the Binance price at that instant, and the candle that opens at $t$ (the day after the information set) is not used:
#
# - **Baseline scenario:** $t$ = 15 March 2024, losses dated 16 March 2022 to 14 March 2024 (`data/01_raw/baseline_mar2024/`)
# - **Stress scenario:** $t$ = 5 August 2024, losses dated 6 August 2022 to 4 August 2024 (`data/01_raw/stress_aug2024/`)
#
# Pipeline:
#
# 1. Continuously compounded returns $r_t = \ln P_t - \ln P_{t-1}$ and the loss variable $X_t = -r_t$ (the market's left tail becomes the right tail modelled by classical EVT).
# 2. Threshold diagnostics: **Mean Residual Life Plot (MRLP)** and **parameter stability plots** for the shape $\xi$ and modified scale $\sigma^*$.
# 3. Selection of the threshold $u^*$ inside the 85th-99th percentile band of the losses.
# 4. **Maximum Likelihood** GPD fit of the excesses $Y = X - u^*$ and verification of the heavy-tail (Fréchet) condition $\xi > 0$.
# 5. Goodness of fit: **Q-Q plot** and **Anderson-Darling** $A^2$ test with a parametric-bootstrap p-value.
# 6. Closed-form $VaR_{0.99}$ and $ES_{0.99}$, plus a **bootstrap 95% confidence interval** for $ES_{0.99}$.
# 7. One consolidated parameter table per scenario ($u^*$, $\xi$, $\sigma$, $ES_{0.99}$).
# 8. The **break-even price shocks** implied by the real Aave parameters (Section 16) and their comparison with the $ES_{0.99}$ price shock at the one-day horizon (Section 17).
# 9. The **tail-averaged LGD** (Section 18): the LGD of a liquidated position averaged over the tail instead of evaluated at the mean tail shock ($p = 0.99$, $h = 1$).
# 10. **GARCH-EVT** (Section 19, McNeil and Frey, 2000): the conditional tail of the one-day loss for the day after $t$. Volatility clustering (ACF and Ljung-Box), GARCH(1,1) by quasi-maximum likelihood, diagnostics of the standardised residuals, POT/GPD on their upper tail, the conditional $VaR_{0.99}$, $ES_{0.99}$ and price shock compared with the unconditional ones and with the break-evens, and the single-asset LGD at $HF = 1$ on the conditional tail nodes (LGD3); the estimation uncertainty of the conditional ES, price shock and LGD3 (residual-excess bootstrap and parametric bootstrap of the two stages); and a backtest of the one-day $VaR$ of the unconditional EVT, GARCH-normal and GARCH-EVT models (Kupiec, Christoffersen and the exceedance-residual test of the ES, whose definition, procedure and results by asset are in Section 19.8.1); the sensitivity of LGD2 and LGD3 to the GPD shape $\xi$ (Section 19.9); and the liquidation days of the 60 days before $t$ placed in the conditional distribution of the daily loss, with an empirical (G) and a logistic (L) severity conditional on liquidation, an exploratory comparison with the tail severity that is judged against the realised uncovered debt (Section 19.10); and a sensitivity of UNI to an asymmetric (GJR) variance (Section 19.11).
# 11. **Appendix: discarded alternatives** (Sections 20-23), kept as sensitivities and not as LGD candidates: $ES_p$ at $p \in \{0.995, 0.999\}$, the ES of the $h$-day loss by Monte Carlo ($h$ = 2, 3, 5), and the break-even comparison and the tail-averaged LGD at those levels and horizons.
# 12. **Exports** (Section 24): the manual test dumps, among them the tail shock nodes (unconditional and GARCH-EVT) that notebook 04 needs to compute the tail-averaged LGD for whole portfolios, the GARCH-EVT parameters with their bootstrap intervals, the VaR backtest, the exceedance residuals of its ES test (Section 19.8.1), the GJR tail nodes of UNI (Section 19.11), and the nodes and summary of the liquidation-conditional severity of Section 19.10.
#
# **What the severity is.** The LGD of this notebook is a loss measure under a conservative **tail severity** with explicit assumptions: a stylised liquidation that starts from $HF = 1$, a full one-day price move, and comonotonic assets. It is not the expected loss conditional on the liquidation event. LGD3 (the loss averaged over the GARCH-EVT conditional tail, Section 19) is the main specification, LGD2 (the same average over the unconditional tail, Section 18) the unconditional comparison, and LGD1 (the loss at the mean tail shock, Section 17) the reference that shows the effect of the non-linearity. The choice rests on the economic and statistical arguments of Sections 18-19 (a convex payoff, a volatility forecast that sets the level of the risk), not on the fact that an alternative gives positive losses. Section 19.10 asks, with the liquidations observed before $t$, whether a severity conditional on liquidation can be supported by the data. A known limitation of all the variants: they apply the full daily fall from $HF = 1$, while part of that fall may have caused the crossing of $HF = 1$ and is then applied a second time.
#
# The main flow (Sections 1-19) covers what the thesis keeps; the appendix (Sections 20-23) holds the discarded alternatives; every file write is in the last section.
#
# Unless stated otherwise, all risk measures are expressed in **daily log-loss units** (e.g. $0.10$ means a daily log-return of $-0.10$).
#
# This notebook is strictly for **exploratory analysis and stochastic validation**: it reads the raw price extracts and the Aave reserve parameters, and keeps every result in memory. The only files it writes are the manual test dumps of Section 24 (`*_not_for_prod.csv`). Their folder is `../data/02_interim` unless the environment variable `EVT_INTERIM_DATA_DIR` says otherwise (set `EVT_INTERIM_DATA_DIR=../data/sample/02_interim` for a development run, so that it can never be mistaken for a full run).

# %% [markdown]
# ## 1. Imports and configuration

# %%
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib.dates import DateFormatter, DayLocator
from matplotlib.ticker import PercentFormatter

sys.path.append(str(Path("..").resolve()))  # project root, so that ``src.utils`` is importable from notebooks/
from src.utils.protocol_params import get_param, load_reserve_params  # noqa: E402

try:
    from scipy import stats
    from scipy.stats import genpareto

    STATS_BACKEND: str = "scipy.stats"
except ImportError:
    # Windows Application Control can block a scipy DLL that scipy.stats needs (see src/utils/stats_compat.py).
    from src.utils import stats_compat as stats
    from src.utils.stats_compat import genpareto

    STATS_BACKEND = stats.BACKEND_NAME

from arch import arch_model  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: E402
from statsmodels.tsa.stattools import acf  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
    force=True,
)
logger = logging.getLogger("evt_gpd")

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
pd.set_option("display.width", 200)

REPO_ROOT = Path("..").resolve()  # the notebooks run from notebooks/


def repo_relative(path: Path) -> str:
    """Path relative to the repository root, for messages (the outputs carry no machine-specific prefix)."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else Path(path).as_posix()


RAW_DATA_DIR = Path("../data/01_raw")
SCENARIO_DIRS: list[str] = ["baseline_mar2024", "stress_aug2024"]
SCENARIO_KEY: dict[str, str] = {
    "baseline_mar2024": "baseline",
    "stress_aug2024": "stress",
}
SCENARIOS: list[str] = [SCENARIO_KEY[folder] for folder in SCENARIO_DIRS]
ASSETS: list[str] = ["ETH", "BTC", "UNI", "LINK"]

CONFIDENCE_LEVEL: float = 0.99

# Valuation date t of each scenario (the information set is the Binance price at 00:00 UTC of t) and the length of the EVT window.
VALUATION_DATES: dict[str, str] = {"baseline": "2024-03-15", "stress": "2024-08-05"}
EVT_WINDOW_RETURNS: int = 730

THRESHOLD_BAND: tuple[float, float] = (0.85, 0.99)
BAND_LABEL: str = f"q{THRESHOLD_BAND[0] * 100:g}-q{THRESHOLD_BAND[1] * 100:g} band"
MRL_QUANTILE_GRID: np.ndarray = np.round(np.arange(0.50, 0.99 + 1e-9, 0.005), 4)
STABILITY_QUANTILE_GRID: np.ndarray = np.round(np.arange(0.60, 0.99 + 1e-9, 0.005), 4)
STABILITY_WINDOW: int = 5
MIN_EXCEEDANCES: int = 30

for grid_name, grid in (("MRL_QUANTILE_GRID", MRL_QUANTILE_GRID), ("STABILITY_QUANTILE_GRID", STABILITY_QUANTILE_GRID)):
    if grid.min() > THRESHOLD_BAND[0] or grid.max() < THRESHOLD_BAND[1] - 1e-9:
        raise ValueError(f"{grid_name} [{grid.min()}, {grid.max()}] does not cover THRESHOLD_BAND {THRESHOLD_BAND}")

# Manual overrides after visual inspection, as {(scenario, asset): loss quantile}, e.g. {("stress", "UNI"): 0.92}
THRESHOLD_OVERRIDES: dict[tuple[str, str], float] = {}

CI_LEVEL: float = 0.95
Z_CRIT: float = float(stats.norm.ppf(0.5 + CI_LEVEL / 2))
N_BOOTSTRAP_ES: int = 1000
N_BOOTSTRAP_AD: int = 999
N_BOOTSTRAP_GARCH: int = 200  # parametric bootstrap of the two GARCH-EVT stages (Section 19.7); each replicate refits a GARCH, so it is smaller than N_BOOTSTRAP_ES
N_BOOTSTRAP_BACKTEST_ES: int = 1000  # bootstrap of the exceedance-residual test of the ES in the VaR backtest (Section 19.8)
RANDOM_SEED: int = 42
XI_ZERO_TOL: float = 1e-8
CDF_CLIP: float = 1e-12

SCENARIO_COLORS: dict[str, str] = {"baseline": "#1f77b4", "stress": "#d62728"}
RNG_STAGES: dict[str, int] = {
    "anderson_darling": 0, "es_bootstrap": 1, "horizon_mc": 2, "garch_anderson_darling": 3,
    "garch_excess_bootstrap": 4, "garch_two_stage_bootstrap": 5, "backtest_es_test": 6,
}  # new stages are appended


def make_rng(scenario_key: str, asset: str, stage: str) -> np.random.Generator:
    """Return a reproducible generator that does not depend on cell execution order."""
    return np.random.default_rng(
        [RANDOM_SEED, SCENARIOS.index(scenario_key), ASSETS.index(asset), RNG_STAGES[stage]]
    )


print(f"Scenarios: {SCENARIOS} | Assets: {ASSETS}")
print(f"Confidence level p = {CONFIDENCE_LEVEL} | Threshold band (loss quantiles) = {THRESHOLD_BAND}")
print(f"Valuation dates: {VALUATION_DATES} | EVT window: {EVT_WINDOW_RETURNS} daily log-losses ending with the candle that closes at 00:00 UTC of t")
print(f"Bootstrap replicates: ES = {N_BOOTSTRAP_ES}, Anderson-Darling = {N_BOOTSTRAP_AD}, GARCH-EVT two-stage = {N_BOOTSTRAP_GARCH}, backtest ES test = {N_BOOTSTRAP_BACKTEST_ES}")
print(f"Statistics backend: {STATS_BACKEND}")

# %% [markdown]
# ## 2. Market data ingestion
#
# For each scenario folder, the single long-format Binance extract `prices/binance_daily.csv` (columns `date`, `ticker`, `timestamp`, `open`, `high`, `low`, `close`, `volume`; one row per day and ticker, e.g. `ETHUSDT`) is loaded. The extract holds daily candles from 15 March 2020 (UNI from 17 September 2020) up to the candle that **opens** at $t$, i.e. much more than the EVT window; the loader does not cut it, the window is selected in Section 3. A candle is dated by its opening time: the candle dated $d$ spans $d$ 00:00 UTC to $d + 1$ 00:00 UTC, so its close is the price at $d + 1$ 00:00 UTC, and the candle dated $t$ closes after the valuation instant. Only the **close** price is kept: the rows are validated per ticker and then pivoted to one column per asset, which is split into one series per asset (ETH, BTC, UNI, LINK). Each series is validated before use:
#
# - required columns (`date`, `ticker`, `close`) are present, and every expected ticker (`{asset}USDT`) is in the file;
# - dates are unique per ticker and sorted;
# - close prices are strictly positive (a requirement of the logarithm);
# - calendar gaps are reported, because a log return across a gap would aggregate more than one day of risk.
#
# Intraday data are not used for EVT (decided on 2026-10-11: they give the ES of an hourly horizon, not a better daily ES), and the per-ticker extracts (`binance_prices_*.csv`) are kept on disk but no longer read.

# %%
BINANCE_DAILY_FILE: str = "prices/binance_daily.csv"
BINANCE_QUOTE: str = "USDT"
REQUIRED_PRICE_COLUMNS: tuple[str, ...] = ("date", "ticker", "close")


def load_close_prices(scenario_dir: Path, assets: list[str]) -> dict[str, pd.Series]:
    """Load and validate the Binance daily close series of several assets from the long-format extract.

    Args:
        scenario_dir: Scenario folder under ``data/01_raw``.
        assets: Asset tickers without quote currency, e.g. ``["ETH", "BTC"]``.

    Returns:
        Close prices of each asset, indexed by calendar date and named after the asset.

    Raises:
        FileNotFoundError: If the CSV extract does not exist.
        ValueError: If required columns or tickers are missing, dates are duplicated within
            a ticker, or close prices are missing or non-positive.
    """
    csv_path = scenario_dir / BINANCE_DAILY_FILE
    if not csv_path.exists():
        raise FileNotFoundError(f"Price extract not found: {csv_path.resolve()}")

    frame = pd.read_csv(csv_path)
    missing_columns = set(REQUIRED_PRICE_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{csv_path.name} is missing columns: {sorted(missing_columns)}")

    ticker_to_asset = {f"{asset}{BINANCE_QUOTE}": asset for asset in assets}
    missing_tickers = sorted(set(ticker_to_asset) - set(frame["ticker"]))
    if missing_tickers:
        raise ValueError(f"{csv_path.name} is missing tickers: {missing_tickers}")

    frame = frame.loc[frame["ticker"].isin(ticker_to_asset), list(REQUIRED_PRICE_COLUMNS)].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asset"] = frame["ticker"].map(ticker_to_asset)
    frame = frame.sort_values(["asset", "date"])

    if frame.duplicated(["asset", "date"]).any():
        raise ValueError(f"{csv_path.name} contains duplicated dates")
    if frame["close"].isna().any() or (frame["close"] <= 0).any():
        raise ValueError(f"{csv_path.name} contains missing or non-positive close prices")

    for asset, group in frame.groupby("asset"):
        n_gaps = int((group["date"].diff().dt.days.dropna() != 1).sum())
        if n_gaps:
            logger.warning(
                "%s [%s]: %d calendar gaps detected; affected returns span several days", csv_path, asset, n_gaps
            )

    wide = frame.pivot(index="date", columns="asset", values="close").sort_index()
    if wide.isna().any().any():
        logger.warning("%s: tickers do not share the same calendar dates; each series keeps its own dates", csv_path)
    return {asset: wide[asset].dropna().rename(asset) for asset in assets}


close_prices: dict[str, dict[str, pd.Series]] = {}
for folder_name in SCENARIO_DIRS:
    scenario_key = SCENARIO_KEY[folder_name]
    scenario_dir = RAW_DATA_DIR / folder_name
    print(f"[{scenario_key}] {repo_relative(scenario_dir)}")
    close_prices[scenario_key] = load_close_prices(scenario_dir, ASSETS)

price_coverage_df = pd.DataFrame(
    [
        {
            "scenario": scenario_key,
            "asset": asset,
            "n_prices": series.size,
            "start": series.index.min().date(),
            "end": series.index.max().date(),
            "first_close": series.iloc[0],
            "last_close": series.iloc[-1],
        }
        for scenario_key, by_asset in close_prices.items()
        for asset, series in by_asset.items()
    ]
).set_index(["scenario", "asset"])

display(price_coverage_df)


# %% [markdown]
# ## 3. Log returns and the loss variable
#
# Daily continuously compounded returns:
#
# $$
# r_t = \ln(P_t) - \ln(P_{t-1})
# $$
#
# Classical EVT (Pickands-Balkema-de Haan theorem) describes the **right** tail of a distribution, whereas the credit risk of a collateralized loan lies in extreme price **drops** (the left tail of returns). The loss variable is therefore defined strictly as the negative log return:
#
# $$
# X_t = -r_t
# $$
#
# so that large positive values of $X_t$ are severe crashes.
#
# **EVT window (information set at 00:00 UTC of $t$).** The loss indexed by the candle date $d$ is $-\ln(\text{close}_d / \text{close}_{d-1})$, the return over the 24 hours that start at $d$ 00:00 UTC. The losses are computed on the full close series and the window keeps the `EVT_WINDOW_RETURNS` = 730 losses whose candle date is at most $t - 1$, i.e. dates $t - 730, \dots, t - 1$: the last one is the return that closes at 00:00 UTC of $t$, the first one needs the close of the candle dated $t - 731$. The loss of the candle dated $t$ (the first day after the information set, which in the stress scenario contains the crash of 5 August 2024) is **excluded**. The window must have exactly 730 losses and no calendar gaps, otherwise the selection fails. The table below reports the empirical moments and quantiles of $X_t$ over that window; positive skewness and large excess kurtosis are the first evidence of tails heavier than the Gaussian.
#
# **Timeline.** Every estimate of the notebook is made at the valuation instant, 00:00 UTC of $t$.
#
# | Object | Dated | Used in an estimate? |
# |---|---|---|
# | First loss of the EVT window | $t - 730$ | yes |
# | Last candle of the EVT window and of the GARCH fit (the return that closes at the valuation instant) | $t - 1$ | yes |
# | Liquidation events and snapshots of Section 19.10 | events $t - 60, \dots, t - 1$; snapshots up to $t$ | yes |
# | Candle dated $t$ (the day after the information set, forecast by the GARCH) | $t$ | **never** |
# | Anything dated after $t$ | $> t$ | **never** (out-of-time validation of notebook 02) |
#
# An event dated $d$ happens between the snapshots of $d$ and $d + 1$, so an event dated $t$ or later happens after the valuation instant.

# %%
def compute_log_losses(close: pd.Series) -> pd.Series:
    """Return daily losses X_t = -(ln P_t - ln P_{t-1}) indexed by the date of P_t."""
    log_returns = np.log(close).diff().dropna()
    return (-log_returns).rename(close.name)


def describe_losses(loss: pd.Series) -> dict[str, object]:
    """Summarize the empirical loss distribution with an emphasis on tail indicators."""
    values = loss.to_numpy()
    return {
        "n_obs": values.size,
        "mean": values.mean(),
        "std": values.std(ddof=1),
        "skewness": stats.skew(values, bias=False),
        "excess_kurtosis": stats.kurtosis(values, fisher=True, bias=False),
        "q90": np.quantile(values, 0.90),
        "q95": np.quantile(values, 0.95),
        "q99": np.quantile(values, 0.99),
        "max_loss": values.max(),
        "max_loss_date": loss.idxmax().date(),
    }


ONE_DAY = pd.Timedelta(1, unit="D")  # (the days= keyword form raises a numpy DeprecationWarning with numpy 2.5)


def select_evt_window(loss: pd.Series, valuation_date: str, n_returns: int = EVT_WINDOW_RETURNS) -> pd.Series:
    """Keep the n_returns losses whose candle date lies in [t - n_returns, t - 1].

    The last kept loss is the return that closes at 00:00 UTC of the valuation date t; the loss of the candle dated t is dropped.

    Raises:
        ValueError: If the window does not have exactly ``n_returns`` losses or has calendar gaps.
    """
    last = pd.Timestamp(valuation_date) - ONE_DAY
    first = last - (n_returns - 1) * ONE_DAY
    window = loss.loc[first:last]
    if window.size != n_returns:
        raise ValueError(f"{loss.name}: expected {n_returns} losses dated {first.date()} to {last.date()}, found {window.size}")
    if window.index.min() != first or window.index.max() != last:
        raise ValueError(f"{loss.name}: the loss window spans {window.index.min().date()} to {window.index.max().date()}, expected {first.date()} to {last.date()}")
    if not (window.index.to_series().diff().dropna() == ONE_DAY).all():
        raise ValueError(f"{loss.name}: the loss window has calendar gaps")
    return window


losses: dict[str, dict[str, pd.Series]] = {
    scenario_key: {
        asset: select_evt_window(compute_log_losses(series), VALUATION_DATES[scenario_key])
        for asset, series in by_asset.items()
    }
    for scenario_key, by_asset in close_prices.items()
}

# Closes behind each window: the 731 prices from the close of the candle dated t - 731 to the close of the candle dated t - 1.
window_prices: dict[str, dict[str, pd.Series]] = {
    scenario_key: {
        asset: close_prices[scenario_key][asset].loc[loss.index.min() - ONE_DAY : loss.index.max()]
        for asset, loss in by_asset.items()
    }
    for scenario_key, by_asset in losses.items()
}
for scenario_key, by_asset in window_prices.items():
    for asset, series in by_asset.items():
        if series.size != EVT_WINDOW_RETURNS + 1:
            raise ValueError(f"[{scenario_key}] {asset}: expected {EVT_WINDOW_RETURNS + 1} window prices, found {series.size}")

window_coverage_df = pd.DataFrame(
    [
        {
            "scenario": scenario_key,
            "asset": asset,
            "n_losses": loss.size,
            "first_loss_date": loss.index.min().date(),
            "last_loss_date": loss.index.max().date(),
            "extract_end": close_prices[scenario_key][asset].index.max().date(),
            "candles_after_window": int((close_prices[scenario_key][asset].index > loss.index.max()).sum()),
        }
        for scenario_key, by_asset in losses.items()
        for asset, loss in by_asset.items()
    ]
).set_index(["scenario", "asset"])
display(window_coverage_df)

loss_summary_df = pd.DataFrame(
    [
        {"scenario": scenario_key, "asset": asset, **describe_losses(loss)}
        for scenario_key, by_asset in losses.items()
        for asset, loss in by_asset.items()
    ]
).set_index(["scenario", "asset"])

display(loss_summary_df.style.format(precision=4).set_caption("Empirical distribution of daily log-losses X_t"))


# %% [markdown]
# ## 4. GPD estimation toolkit
#
# For a threshold $u$, the excesses $Y = X - u \mid X > u$ are approximated by the GPD:
#
# $$
# G_{\xi,\sigma}(y) = 1 - \left(1 + \frac{\xi\, y}{\sigma}\right)^{-1/\xi}, \qquad y \ge 0,\; \sigma > 0
# $$
#
# with the exponential limit $G_{0,\sigma}(y) = 1 - e^{-y/\sigma}$. `scipy.stats.genpareto` uses the same parameterization (shape `c` $= \xi$, `scale` $= \sigma$); the location is fixed at `floc=0` because the model is fitted to excesses.
#
# Helpers defined below:
#
# - `fit_gpd`: MLE of $(\xi, \sigma)$; returns `None` instead of raising when the optimizer fails, so bootstrap loops can discard failed replicates.
# - `fit_gpd_fixed_xi`: MLE of $\sigma$ with the shape fixed (profile likelihood; the sensitivity of Section 19.9). With $\xi = 0$ it is the mean excess; otherwise a golden-section search on $\ln\sigma$, with $\sigma > -\xi \max_i y_i$ when $\xi < 0$. It only evaluates `genpareto.logpdf`, so it works with both statistics backends.
# - `gpd_asymptotic_cov`: inverse expected Fisher information (Hosking & Wallis, 1987), valid for $\xi > -0.5$:
#
# $$
# \operatorname{Cov}(\hat\xi, \hat\sigma) \approx \frac{1+\xi}{N_u}\begin{pmatrix} 1+\xi & -\sigma \\ -\sigma & 2\sigma^2 \end{pmatrix}
# $$
#
# - `modified_scale`: $\sigma^* = \sigma_u - \xi u$ with a delta-method standard error, $\operatorname{Var}(\hat\sigma^*) = \operatorname{Var}(\hat\sigma) + u^2 \operatorname{Var}(\hat\xi) - 2u\operatorname{Cov}(\hat\xi, \hat\sigma)$.
# - `xi_zero_lrt`: likelihood ratio test of $H_0: \xi = 0$ (exponential, Gumbel domain) against $H_1: \xi > 0$ (Fréchet domain), using the signed root $r = \operatorname{sign}(\hat\xi)\sqrt{2(\ell_1 - \ell_0)} \sim N(0,1)$ under $H_0$.

# %%
@dataclass(frozen=True)
class GPDFit:
    """Maximum-likelihood GPD fit on threshold excesses."""

    xi: float
    sigma: float
    n_exceedances: int
    log_likelihood: float


def get_exceedances(loss: pd.Series, threshold: float) -> pd.Series:
    """Return the excesses Y = X - u of the losses strictly above the threshold, keeping their dates."""
    return loss[loss > threshold] - threshold


def fit_gpd(excesses: np.ndarray) -> GPDFit | None:
    """Fit a GPD with location fixed at zero by maximum likelihood.

    Args:
        excesses: Non-negative threshold excesses.

    Returns:
        The fitted parameters, or ``None`` if the optimizer fails or returns
        non-finite estimates.

    Raises:
        ValueError: If any excess is negative.
    """
    excesses = np.asarray(excesses, dtype=float)
    if np.any(excesses < 0):
        raise ValueError("Threshold excesses must be non-negative")
    if excesses.size < 3:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xi, _, sigma = genpareto.fit(excesses, floc=0.0)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        logger.debug("GPD MLE failed on %d excesses: %s", excesses.size, exc)
        return None

    log_likelihood = float(np.sum(genpareto.logpdf(excesses, xi, loc=0.0, scale=sigma)))
    if not (np.isfinite(xi) and np.isfinite(sigma) and sigma > 0 and np.isfinite(log_likelihood)):
        return None
    return GPDFit(xi=float(xi), sigma=float(sigma), n_exceedances=int(excesses.size), log_likelihood=log_likelihood)


def fit_gpd_fixed_xi(excesses: np.ndarray, xi: float, tolerance: float = 1e-12) -> GPDFit | None:
    """Fit the GPD scale by maximum likelihood with the shape fixed at ``xi`` (profile likelihood).

    Args:
        excesses: Non-negative threshold excesses.
        xi: The fixed shape.
        tolerance: Width of the final bracket of ln(sigma) in the golden-section search.

    Returns:
        The fit with the given shape, or ``None`` if there are fewer than three excesses or the likelihood is not finite.

    Raises:
        ValueError: If any excess is negative.
    """
    excesses = np.asarray(excesses, dtype=float)
    if np.any(excesses < 0):
        raise ValueError("Threshold excesses must be non-negative")
    if excesses.size < 3:
        return None

    def negative_log_likelihood(log_sigma: float) -> float:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_density = genpareto.logpdf(excesses, xi, loc=0.0, scale=float(np.exp(log_sigma)))
        return float(-np.sum(log_density)) if np.all(np.isfinite(log_density)) else np.inf

    if abs(xi) < XI_ZERO_TOL:
        sigma = float(excesses.mean())  # the exponential MLE
    else:
        # bracket: the support needs sigma > -xi * max(y) when xi < 0; the MLE lies well inside [mean / 1000, 1000 * mean]
        lower = np.log(-xi * excesses.max()) + 1e-9 if xi < 0 else np.log(excesses.mean()) - np.log(1e3)
        upper = np.log(excesses.mean()) + np.log(1e3)
        grid = np.linspace(lower, upper, 401)
        values = np.array([negative_log_likelihood(value) for value in grid])
        if not np.isfinite(values).any():
            return None
        best = int(np.argmin(values))
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        while high - low > tolerance:
            left, right = high - ratio * (high - low), low + ratio * (high - low)
            if negative_log_likelihood(left) <= negative_log_likelihood(right):
                high = right
            else:
                low = left
        sigma = float(np.exp((low + high) / 2.0))

    log_likelihood = -negative_log_likelihood(np.log(sigma))
    if not np.isfinite(log_likelihood):
        return None
    return GPDFit(xi=float(xi), sigma=sigma, n_exceedances=int(excesses.size), log_likelihood=log_likelihood)


def gpd_asymptotic_cov(fit: GPDFit) -> np.ndarray:
    """Asymptotic covariance of (xi_hat, sigma_hat); NaN where MLE regularity fails (xi <= -0.5)."""
    if fit.xi <= -0.5:
        return np.full((2, 2), np.nan)
    factor = (1.0 + fit.xi) / fit.n_exceedances
    return factor * np.array([[1.0 + fit.xi, -fit.sigma], [-fit.sigma, 2.0 * fit.sigma**2]])


def modified_scale(fit: GPDFit, threshold: float) -> tuple[float, float]:
    """Return the threshold-invariant scale sigma* = sigma_u - xi * u and its delta-method standard error."""
    sigma_star = fit.sigma - fit.xi * threshold
    gradient = np.array([-threshold, 1.0])
    variance = float(gradient @ gpd_asymptotic_cov(fit) @ gradient)
    return sigma_star, float(np.sqrt(variance)) if variance >= 0 else np.nan


def xi_zero_lrt(excesses: np.ndarray, fit: GPDFit) -> tuple[float, float]:
    """Signed-root likelihood ratio test of H0: xi = 0 against H1: xi > 0.

    Returns:
        The signed-root statistic and its one-sided p-value.
    """
    excesses = np.asarray(excesses, dtype=float)
    n = excesses.size
    sigma_exponential = excesses.mean()
    log_likelihood_null = -n * np.log(sigma_exponential) - n
    deviance = max(2.0 * (fit.log_likelihood - log_likelihood_null), 0.0)
    signed_root = float(np.sign(fit.xi) * np.sqrt(deviance))
    return signed_root, float(stats.norm.sf(signed_root))


# %% [markdown]
# ## 5. Threshold diagnostics on a quantile grid
#
# Thresholds are indexed by **empirical loss quantiles** so that the grids are comparable across assets with different volatilities.
#
# **Mean Residual Life (mean excess) function.** If the excesses over some $u_0$ follow a GPD with $\xi < 1$, then for every $u > u_0$:
#
# $$
# e(u) = \mathbb{E}[X - u \mid X > u] = \frac{\sigma_{u_0} + \xi\,(u - u_0)}{1 - \xi}
# $$
#
# so the empirical mean excess $\hat e(u)$ must be approximately **linear** in $u$ above a valid threshold, with slope $\xi / (1 - \xi)$ (an upward slope indicates $\xi > 0$). Pointwise confidence bands are $\hat e(u) \pm z_{0.975}\, s_u / \sqrt{N_u}$. The MRL grid runs from the 50th to the 99th percentile.
#
# **Parameter stability.** Above a valid threshold, $\hat\xi(u)$ and the modified scale $\hat\sigma^*(u) = \hat\sigma_u - \hat\xi u$ must be approximately **constant** (up to sampling noise). The GPD is refitted on the 60th-99th percentile grid in steps of 0.5 percentile points, with Wald 95% intervals from Section 4.
#
# Both grids start well below the 85th-99th percentile selection band, so each plot shows how the curves behave before entering the band, and the configuration cell checks that the grids cover the band. At the upper end of the stability grid, the fits rest on fewer than 20 exceedances and their confidence bands widen sharply; those points are shown for completeness but carry little information.

# %%
def mean_residual_life(loss: pd.Series, quantile_grid: np.ndarray) -> pd.DataFrame:
    """Empirical mean excess function with pointwise normal confidence bands."""
    values = loss.to_numpy()
    rows: list[dict[str, float]] = []
    for quantile in quantile_grid:
        threshold = float(np.quantile(values, quantile))
        excesses = values[values > threshold] - threshold
        if excesses.size < 2:
            continue
        mean_excess = excesses.mean()
        standard_error = excesses.std(ddof=1) / np.sqrt(excesses.size)
        rows.append(
            {
                "quantile": quantile,
                "threshold": threshold,
                "n_exceedances": excesses.size,
                "mean_excess": mean_excess,
                "ci_low": mean_excess - Z_CRIT * standard_error,
                "ci_high": mean_excess + Z_CRIT * standard_error,
            }
        )
    return pd.DataFrame(rows)


def parameter_stability(loss: pd.Series, quantile_grid: np.ndarray) -> pd.DataFrame:
    """Refit the GPD over a threshold grid and report xi and sigma* with Wald confidence intervals."""
    rows: list[dict[str, float]] = []
    for quantile in quantile_grid:
        threshold = float(np.quantile(loss, quantile))
        excesses = get_exceedances(loss, threshold).to_numpy()
        fit = fit_gpd(excesses)
        if fit is None:
            logger.warning("%s: GPD fit failed at quantile %.3f; grid point skipped", loss.name, quantile)
            continue
        xi_se = float(np.sqrt(gpd_asymptotic_cov(fit)[0, 0]))
        sigma_star, sigma_star_se = modified_scale(fit, threshold)
        rows.append(
            {
                "quantile": quantile,
                "threshold": threshold,
                "n_exceedances": fit.n_exceedances,
                "xi": fit.xi,
                "xi_ci_low": fit.xi - Z_CRIT * xi_se,
                "xi_ci_high": fit.xi + Z_CRIT * xi_se,
                "sigma": fit.sigma,
                "sigma_star": sigma_star,
                "sigma_star_ci_low": sigma_star - Z_CRIT * sigma_star_se,
                "sigma_star_ci_high": sigma_star + Z_CRIT * sigma_star_se,
            }
        )
    return pd.DataFrame(rows)


mrl_tables: dict[str, dict[str, pd.DataFrame]] = {scenario_key: {} for scenario_key in SCENARIOS}
stability_tables: dict[str, dict[str, pd.DataFrame]] = {scenario_key: {} for scenario_key in SCENARIOS}

for scenario_key in SCENARIOS:
    for asset in ASSETS:
        loss = losses[scenario_key][asset]
        mrl_tables[scenario_key][asset] = mean_residual_life(loss, MRL_QUANTILE_GRID)
        stability_tables[scenario_key][asset] = parameter_stability(loss, STABILITY_QUANTILE_GRID)

print(f"MRL grid points: {MRL_QUANTILE_GRID.size} | stability grid points: {STABILITY_QUANTILE_GRID.size}")
print("Stability preview (baseline ETH, threshold band):")
preview = stability_tables["baseline"]["ETH"]
display(preview[preview["quantile"].between(THRESHOLD_BAND[0] - 1e-9, THRESHOLD_BAND[1] + 1e-9)].round(4))


# %% [markdown]
# ## 6. Threshold selection ($u^*$)
#
# Threshold choice is a bias-variance trade-off: a low $u$ violates the asymptotic GPD approximation (bias), a high $u$ leaves too few exceedances (variance). With 730 daily observations per window, the 85th-99th percentile band spans from roughly 110 exceedances at $q_{0.85}$ down to roughly 8 at $q_{0.99}$.
#
# To make the visual criterion reproducible, $u^*$ is chosen by the following rule, applied to the stability grid of Section 5:
#
# 1. Restrict candidates to the band $[q_{0.85}, q_{0.99}]$ with at least `MIN_EXCEEDANCES` (30) exceedances. With $n \approx 730$, this floor caps the **effective** upper end of the candidate set at about the 96th percentile; quantiles above it remain visible in the plots but cannot be selected, because the MLE and its asymptotic standard errors are unreliable on so few points.
# 2. For each candidate, measure the **local instability** of $\hat\xi(u)$ as the standard deviation of $\hat\xi$ over a centred window of `STABILITY_WINDOW` grid points (±1 percentile point).
# 3. Keep only candidates with $\hat\xi > 0$ (Fréchet domain). If none exists in the band, all band candidates are kept, the selection is flagged `stability_fallback_xi_nonpositive`, and $\xi$ is **not** constrained (Section 9 explains why).
# 4. Select the candidate with the **flattest** $\hat\xi$ profile, i.e. the minimum local instability.
#
# After inspecting the plots in Sections 7-8, any threshold can be replaced through `THRESHOLD_OVERRIDES` (Section 1); the rest of the notebook updates accordingly.

# %%
@dataclass(frozen=True)
class ThresholdSelection:
    """Selected POT threshold for one asset in one scenario."""

    quantile: float
    threshold: float
    n_exceedances: int
    xi_local_std: float
    method: str


def select_threshold(
    loss: pd.Series,
    stability: pd.DataFrame,
    band: tuple[float, float],
    window: int,
    min_exceedances: int,
    override_quantile: float | None = None,
) -> ThresholdSelection:
    """Select u* as the flattest xi-stability point inside the quantile band, preferring xi > 0.

    Raises:
        ValueError: If the override quantile is outside (0, 1) or no grid point satisfies the band constraints.
    """
    if override_quantile is not None:
        if not 0.0 < override_quantile < 1.0:
            raise ValueError(f"Override quantile must lie in (0, 1), got {override_quantile}")
        threshold = float(np.quantile(loss, override_quantile))
        return ThresholdSelection(
            quantile=override_quantile,
            threshold=threshold,
            n_exceedances=int((loss > threshold).sum()),
            xi_local_std=np.nan,
            method="manual_override",
        )

    table = stability.sort_values("quantile").copy()
    table["xi_local_std"] = table["xi"].rolling(window, center=True, min_periods=window).std()
    is_candidate = (
        table["quantile"].between(band[0] - 1e-9, band[1] + 1e-9)
        & (table["n_exceedances"] >= min_exceedances)
        & table["xi_local_std"].notna()
    )
    candidates = table[is_candidate]
    if candidates.empty:
        raise ValueError(f"{loss.name}: no stability grid point satisfies the threshold band {band}")

    positive = candidates[candidates["xi"] > 0]
    if positive.empty:
        pool, method = candidates, "stability_fallback_xi_nonpositive"
    else:
        pool, method = positive, "stability_xi_positive"

    best = pool.loc[pool["xi_local_std"].idxmin()]
    return ThresholdSelection(
        quantile=float(best["quantile"]),
        threshold=float(best["threshold"]),
        n_exceedances=int(best["n_exceedances"]),
        xi_local_std=float(best["xi_local_std"]),
        method=method,
    )


threshold_selections: dict[str, dict[str, ThresholdSelection]] = {scenario_key: {} for scenario_key in SCENARIOS}
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        selection = select_threshold(
            loss=losses[scenario_key][asset],
            stability=stability_tables[scenario_key][asset],
            band=THRESHOLD_BAND,
            window=STABILITY_WINDOW,
            min_exceedances=MIN_EXCEEDANCES,
            override_quantile=THRESHOLD_OVERRIDES.get((scenario_key, asset)),
        )
        if selection.method == "stability_fallback_xi_nonpositive":
            logger.warning(
                "[%s] %s: no threshold in the %s band yields xi > 0; flattest band point retained (q=%.3f)",
                scenario_key, asset, THRESHOLD_BAND, selection.quantile,
            )
        threshold_selections[scenario_key][asset] = selection

threshold_selection_df = pd.DataFrame(
    [
        {
            "scenario": scenario_key,
            "asset": asset,
            "threshold_quantile": selection.quantile,
            "u_star": selection.threshold,
            "n_exceedances": selection.n_exceedances,
            "xi_local_std": selection.xi_local_std,
            "selection_method": selection.method,
        }
        for scenario_key, by_asset in threshold_selections.items()
        for asset, selection in by_asset.items()
    ]
).set_index(["scenario", "asset"])

display(threshold_selection_df.style.format(precision=4).set_caption("Selected POT thresholds u*"))


# %% [markdown]
# ## 7. Mean Residual Life Plots
#
# Reading guide: the grey area is the 85th-99th percentile band of the losses and the dashed line is the selected $u^*$. A valid threshold is one above which $\hat e(u)$ is roughly linear inside its confidence band. The right end of each curve rests on very few exceedances and should be heavily discounted.

# %%
def plot_mean_residual_life(
    scenario_key: str,
    tables: dict[str, dict[str, pd.DataFrame]] | None = None,
    selections: dict[str, dict[str, ThresholdSelection]] | None = None,
    series: dict[str, dict[str, pd.Series]] | None = None,
    title: str = "Mean Residual Life Plot",
    xlabel: str = "Threshold u (daily log-loss)",
    threshold_label: str = "u^*",
) -> None:
    """Plot the MRLP of the four assets of one scenario with the threshold band and the selected threshold.

    The defaults plot the daily log-losses of Sections 5-6; Section 19.4 passes the tables, selections and series of the GARCH residuals.
    """
    tables = mrl_tables if tables is None else tables
    selections = threshold_selections if selections is None else selections
    series = losses if series is None else series
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    color = SCENARIO_COLORS[scenario_key]
    for ax, asset in zip(axes.flat, ASSETS):
        mrl = tables[scenario_key][asset]
        selection = selections[scenario_key][asset]
        band_low, band_high = np.quantile(series[scenario_key][asset], THRESHOLD_BAND)

        ax.plot(mrl["threshold"], mrl["mean_excess"], color=color, lw=1.6, label="Mean excess $\\hat{e}(u)$")
        ax.fill_between(mrl["threshold"], mrl["ci_low"], mrl["ci_high"], color=color, alpha=0.18, label="95% CI")
        ax.axvspan(band_low, band_high, color="grey", alpha=0.18, label=BAND_LABEL)
        ax.axvline(
            selection.threshold, color="black", ls="--", lw=1.2,
            label=f"${threshold_label}$ = {selection.threshold:.4f} (q = {selection.quantile:.3f})",
        )
        ax.set(title=asset, xlabel=xlabel, ylabel="Mean excess e(u)")
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{title} - {scenario_key} scenario", fontsize=15, y=1.01)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_mean_residual_life(scenario_key)


# %% [markdown]
# ## 8. Parameter stability plots
#
# Left column: shape $\hat\xi(u)$ with the zero line separating the Fréchet ($\xi > 0$) and Weibull ($\xi < 0$) domains. Right column: modified scale $\hat\sigma^*(u) = \hat\sigma_u - \hat\xi u$. Both should be flat (within their confidence bands) above a valid threshold.

# %%
def plot_parameter_stability(
    scenario_key: str,
    tables: dict[str, dict[str, pd.DataFrame]] | None = None,
    selections: dict[str, dict[str, ThresholdSelection]] | None = None,
    series: dict[str, dict[str, pd.Series]] | None = None,
    title: str = "GPD parameter stability",
    xlabel: str = "Threshold u (daily log-loss)",
    threshold_label: str = "u^*",
) -> None:
    """Plot xi(u) and sigma*(u) with Wald confidence bands for the four assets of one scenario.

    The defaults plot the daily log-losses of Section 5; Section 19.4 passes the tables, selections and series of the GARCH residuals.
    """
    tables = stability_tables if tables is None else tables
    selections = threshold_selections if selections is None else selections
    series = losses if series is None else series
    fig, axes = plt.subplots(len(ASSETS), 2, figsize=(13, 3.4 * len(ASSETS)), sharex="row")
    color = SCENARIO_COLORS[scenario_key]
    for row, asset in enumerate(ASSETS):
        stability = tables[scenario_key][asset]
        selection = selections[scenario_key][asset]
        band_low, band_high = np.quantile(series[scenario_key][asset], THRESHOLD_BAND)
        panels = (
            ("xi", "xi_ci_low", "xi_ci_high", "Shape $\\hat{\\xi}(u)$"),
            ("sigma_star", "sigma_star_ci_low", "sigma_star_ci_high", "Modified scale $\\hat{\\sigma}^*(u)$"),
        )
        for col, (estimate, ci_low, ci_high, label) in enumerate(panels):
            ax = axes[row, col]
            ax.plot(stability["threshold"], stability[estimate], "o-", color=color, ms=3, lw=1.3)
            ax.fill_between(stability["threshold"], stability[ci_low], stability[ci_high], color=color, alpha=0.18)
            ax.axvspan(band_low, band_high, color="grey", alpha=0.18)
            ax.axvline(selection.threshold, color="black", ls="--", lw=1.2)
            if estimate == "xi":
                ax.axhline(0.0, color="dimgrey", lw=0.9)
            ax.set(title=f"{asset} - {label}", xlabel=xlabel, ylabel=label)

    fig.suptitle(
        f"{title} - {scenario_key} scenario (grey: {BAND_LABEL}, dashed: ${threshold_label}$)",
        fontsize=15, y=1.005,
    )
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_parameter_stability(scenario_key)


# %% [markdown]
# ## 9. GPD fit at $u^*$ and verification of the heavy-tail condition
#
# The GPD is refitted by MLE on the excesses $Y = X - u^*$ of each asset. The **tail fraction** $\zeta_u = N_u / n$ is stored for the risk measures of Section 11.
#
# Verification of $\xi > 0$ (Fréchet domain, power-law tail) is reported at three levels:
#
# - `xi_positive`: sign of the point estimate;
# - `xi_ci_low`, `xi_ci_high`: Wald 95% interval;
# - `lrt_pvalue`: one-sided p-value of the signed-root likelihood ratio test of $H_0: \xi = 0$ against $H_1: \xi > 0$.
#
# The shape parameter is deliberately **not constrained** to $\xi > 0$ in the optimizer. If the likelihood peaks at $\xi \le 0$, imposing the constraint would place the estimate on the boundary ($\xi = 0$) and would hide, rather than fix, what the data indicate. Non-positive or non-significant estimates are therefore logged and kept visible in the tables. With 30-110 exceedances, the test has limited power, so a non-significant result means that the sample cannot distinguish a power-law tail from an exponential one; it is not evidence of a thin tail. A fit with $\hat\xi \ge 1$ raises an error, because the mean, and hence the ES, would be infinite.

# %%
@dataclass(frozen=True)
class TailModel:
    """Fitted POT/GPD tail model of one asset in one scenario."""

    scenario: str
    asset: str
    n_obs: int
    selection: ThresholdSelection
    excesses: pd.Series
    fit: GPDFit

    @property
    def zeta_u(self) -> float:
        """Empirical probability of exceeding the threshold, N_u / n."""
        return self.fit.n_exceedances / self.n_obs


tail_models: dict[str, dict[str, TailModel]] = {scenario_key: {} for scenario_key in SCENARIOS}
xi_rows: list[dict[str, object]] = []

for scenario_key in SCENARIOS:
    for asset in ASSETS:
        loss = losses[scenario_key][asset]
        selection = threshold_selections[scenario_key][asset]
        excesses = get_exceedances(loss, selection.threshold)
        fit = fit_gpd(excesses.to_numpy())
        if fit is None:
            raise RuntimeError(f"[{scenario_key}] {asset}: GPD MLE failed at u* = {selection.threshold:.5f}")
        if fit.xi >= 1.0:
            raise ValueError(f"[{scenario_key}] {asset}: xi = {fit.xi:.3f} >= 1 implies an infinite mean; ES is undefined")

        model = TailModel(scenario_key, asset, loss.size, selection, excesses, fit)
        tail_models[scenario_key][asset] = model

        cov = gpd_asymptotic_cov(fit)
        xi_se, sigma_se = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
        signed_root, lrt_pvalue = xi_zero_lrt(excesses.to_numpy(), fit)
        xi_positive = fit.xi > 0
        xi_significant = lrt_pvalue < 1 - CI_LEVEL

        if not xi_positive:
            logger.warning(
                "[%s] %s: xi = %.4f <= 0 at u* (q=%.3f); heavy-tail (Frechet) condition NOT met",
                scenario_key, asset, fit.xi, selection.quantile,
            )
        elif not xi_significant:
            logger.info(
                "[%s] %s: xi = %.4f > 0 but not significantly different from 0 (LRT p = %.3f)",
                scenario_key, asset, fit.xi, lrt_pvalue,
            )

        xi_rows.append(
            {
                "scenario": scenario_key,
                "asset": asset,
                "zeta_u": model.zeta_u,
                "xi": fit.xi,
                "xi_se": xi_se,
                "xi_ci_low": fit.xi - Z_CRIT * xi_se,
                "xi_ci_high": fit.xi + Z_CRIT * xi_se,
                "sigma": fit.sigma,
                "sigma_se": sigma_se,
                "log_likelihood": fit.log_likelihood,
                "lrt_signed_root": signed_root,
                "lrt_pvalue": lrt_pvalue,
                "xi_positive": xi_positive,
                "xi_significant": xi_significant,
                "tail_domain": "Frechet (heavy)" if xi_positive else "Gumbel/Weibull (light/bounded)",
            }
        )

xi_verification_df = pd.DataFrame(xi_rows).set_index(["scenario", "asset"])
display(
    xi_verification_df.join(threshold_selection_df[["u_star", "n_exceedances"]])
    .style.format(precision=4)
    .set_caption("GPD MLE at u* and verification of xi > 0")
)
print(
    f"xi > 0 in {int(xi_verification_df['xi_positive'].sum())}/{len(xi_verification_df)} fits; "
    f"significant at {1 - CI_LEVEL:.0%} in {int(xi_verification_df['xi_significant'].sum())}/{len(xi_verification_df)}"
)


# %% [markdown]
# ## 10. Goodness of fit: Q-Q plots and Anderson-Darling test
#
# **Q-Q plot.** The ordered empirical excesses $y_{(1)} \le \dots \le y_{(N_u)}$ are plotted against the theoretical GPD quantiles $G^{-1}_{\hat\xi,\hat\sigma}(p_i)$ at the plotting positions $p_i = (i - 0.5)/N_u$. Points on the 45° line indicate a good fit; systematic upward departures at the right end indicate an underestimated tail.
#
# **Anderson-Darling test.** The statistic weights discrepancies by $[F(1-F)]^{-1}$, which penalizes deviations in the tails far more than Kolmogorov-Smirnov:
#
# $$
# A^2 = -N_u - \frac{1}{N_u}\sum_{i=1}^{N_u} (2i - 1)\left[\ln G\!\left(y_{(i)}\right) + \ln\!\left(1 - G\!\left(y_{(N_u + 1 - i)}\right)\right)\right]
# $$
#
# Because $(\xi, \sigma)$ are estimated from the same data, the standard $A^2$ critical values (valid only for a fully specified null) would be far too conservative. The p-value is therefore obtained by a **parametric bootstrap** with re-estimation: simulate $N_u$ excesses from $G_{\hat\xi,\hat\sigma}$, refit the GPD, recompute $A^{2*}$, and set $p = \left(1 + \#\{A^{2*}_b \ge A^2\}\right) / (B + 1)$ with $B$ = `N_BOOTSTRAP_AD`. $H_0$ (the excesses follow a GPD) is not rejected when $p \ge 0.05$.

# %%
def anderson_darling_statistic(excesses: np.ndarray, xi: float, sigma: float) -> float:
    """Anderson-Darling A^2 of the excesses against a GPD(xi, sigma) with zero location."""
    ordered = np.sort(np.asarray(excesses, dtype=float))
    n = ordered.size
    cdf = np.clip(genpareto.cdf(ordered, xi, loc=0.0, scale=sigma), CDF_CLIP, 1.0 - CDF_CLIP)
    weights = 2.0 * np.arange(1, n + 1) - 1.0
    return float(-n - np.mean(weights * (np.log(cdf) + np.log1p(-cdf[::-1]))))


def anderson_darling_test(
    excesses: np.ndarray, fit: GPDFit, n_boot: int, rng: np.random.Generator
) -> dict[str, float]:
    """Anderson-Darling GPD test with a parametric-bootstrap p-value that accounts for estimated parameters."""
    excesses = np.asarray(excesses, dtype=float)
    a2_observed = anderson_darling_statistic(excesses, fit.xi, fit.sigma)

    a2_bootstrap = np.full(n_boot, np.nan)
    for b in range(n_boot):
        simulated = genpareto.rvs(fit.xi, loc=0.0, scale=fit.sigma, size=excesses.size, random_state=rng)
        refit = fit_gpd(simulated)
        if refit is not None:
            a2_bootstrap[b] = anderson_darling_statistic(simulated, refit.xi, refit.sigma)

    valid = a2_bootstrap[np.isfinite(a2_bootstrap)]
    if valid.size < 0.95 * n_boot:
        logger.warning("Anderson-Darling bootstrap: only %d/%d valid replicates", valid.size, n_boot)
    p_value = (1.0 + np.sum(valid >= a2_observed)) / (valid.size + 1.0)
    return {
        "ad_statistic": a2_observed,
        "ad_pvalue": float(p_value),
        "ad_critical_5pct": float(np.quantile(valid, 0.95)),
        "ad_n_valid": int(valid.size),
    }


gof_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        result = anderson_darling_test(
            model.excesses.to_numpy(), model.fit, N_BOOTSTRAP_AD, make_rng(scenario_key, asset, "anderson_darling")
        )
        if result["ad_pvalue"] < 1 - CI_LEVEL:
            logger.warning(
                "[%s] %s: Anderson-Darling rejects the GPD at 5%% (A2 = %.3f, p = %.3f)",
                scenario_key, asset, result["ad_statistic"], result["ad_pvalue"],
            )
        gof_rows.append({"scenario": scenario_key, "asset": asset, **result})

gof_df = pd.DataFrame(gof_rows).set_index(["scenario", "asset"])
gof_df["gpd_not_rejected"] = gof_df["ad_pvalue"] >= 1 - CI_LEVEL
display(gof_df.style.format(precision=4).set_caption("Anderson-Darling goodness of fit (parametric bootstrap)"))


# %%
def plot_gpd_qq(
    scenario_key: str,
    models: dict[str, dict[str, TailModel]] | None = None,
    gof: pd.DataFrame | None = None,
    title: str = "GPD Q-Q plots of threshold excesses",
) -> None:
    """Q-Q plot of ordered empirical excesses against fitted GPD quantiles for one scenario.

    The defaults plot the fits of Section 9 with the tests of Section 10; Section 19.4 passes the residual fits and their tests
    (``gof`` needs the columns ``ad_statistic`` and ``ad_pvalue``).
    """
    models = tail_models if models is None else models
    gof = gof_df if gof is None else gof
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    color = SCENARIO_COLORS[scenario_key]
    for ax, asset in zip(axes.flat, ASSETS):
        model = models[scenario_key][asset]
        empirical = np.sort(model.excesses.to_numpy())
        n = empirical.size
        plotting_positions = (np.arange(1, n + 1) - 0.5) / n
        theoretical = genpareto.ppf(plotting_positions, model.fit.xi, loc=0.0, scale=model.fit.sigma)
        upper = 1.05 * max(empirical.max(), theoretical.max())

        ax.scatter(theoretical, empirical, s=24, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.plot([0, upper], [0, upper], color="black", ls="--", lw=1)
        test = gof.loc[(scenario_key, asset)]
        ax.text(
            0.04, 0.96,
            f"$A^2$ = {test['ad_statistic']:.3f}\np-value = {test['ad_pvalue']:.3f}\n$N_u$ = {n}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
        ax.set(
            xlim=(0, upper), ylim=(0, upper),
            title=f"{asset}: $\\hat\\xi$ = {model.fit.xi:.3f}, $\\hat\\sigma$ = {model.fit.sigma:.4f}",
            xlabel="Theoretical GPD quantile", ylabel="Empirical excess (ordered)",
        )

    fig.suptitle(f"{title} - {scenario_key} scenario", fontsize=15, y=1.01)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_gpd_qq(scenario_key)


# %% [markdown]
# ## 11. Value-at-Risk and Expected Shortfall
#
# Combining the empirical tail fraction $\zeta_u = N_u / n$ with the GPD for the excesses gives the tail estimator $\bar F(x) = \zeta_u \left(1 + \xi (x - u)/\sigma\right)^{-1/\xi}$ for $x > u$. Inverting at level $p$ (valid when $1 - p < \zeta_u$):
#
# $$
# VaR_p = u + \frac{\sigma}{\xi}\left[\left(\frac{1 - p}{\zeta_u}\right)^{-\xi} - 1\right] \qquad \left(\xi \to 0:\; VaR_p = u - \sigma \ln\frac{1 - p}{\zeta_u}\right)
# $$
#
# By the threshold-stability property, the excess over $VaR_p$ is again GPD with shape $\xi$ and scale $\sigma + \xi(VaR_p - u)$, whose mean is $\frac{\sigma + \xi (VaR_p - u)}{1 - \xi}$. Hence, for $\xi < 1$:
#
# $$
# ES_p = \mathbb{E}[X \mid X > VaR_p] = VaR_p + \frac{\sigma + \xi (VaR_p - u)}{1 - \xi} = \frac{VaR_p}{1 - \xi} + \frac{\sigma - \xi u}{1 - \xi}
# $$
#
# Two complementary figures are reported:
#
# - `es_price_drop`: the ES expressed as an **arithmetic price decline**, $\mathbb{E}[1 - e^{-X} \mid X > VaR_p] = 1 - e^{-VaR_p}\,\mathbb{E}[e^{-Z}]$ with $Z \sim GPD(\xi, \sigma + \xi(VaR_p - u))$, computed by numerical integration. This is the quantity to apply as a collateral price shock. Because of Jensen's inequality it is **not** equal to $1 - e^{-ES_p}$.
# - `var_empirical`, `es_empirical`: historical-simulation benchmarks. With $n \approx 730$, only about 7 observations lie beyond the empirical 99% quantile, which is exactly why a parametric tail model is needed.

# %%
def gpd_value_at_risk(threshold: float, xi: float, sigma: float, zeta_u: float, p: float) -> float:
    """POT tail-estimator VaR_p of the loss distribution.

    Raises:
        ValueError: If zeta_u is not in (0, 1) or p does not lie beyond the threshold (1 - p >= zeta_u).
    """
    if not 0.0 < zeta_u < 1.0:
        raise ValueError(f"zeta_u must lie in (0, 1), got {zeta_u}")
    tail_ratio = (1.0 - p) / zeta_u
    if tail_ratio >= 1.0:
        raise ValueError(f"p = {p} must exceed the threshold non-exceedance level 1 - zeta_u = {1.0 - zeta_u:.4f}")
    if abs(xi) < XI_ZERO_TOL:
        return float(threshold - sigma * np.log(tail_ratio))
    return float(threshold + sigma / xi * (tail_ratio ** (-xi) - 1.0))


def gpd_expected_shortfall(threshold: float, xi: float, sigma: float, zeta_u: float, p: float) -> float:
    """POT tail-estimator ES_p = E[X | X > VaR_p] of the loss distribution.

    Raises:
        ValueError: If xi >= 1 (infinite mean) or VaR_p is undefined.
    """
    if xi >= 1.0:
        raise ValueError(f"ES is infinite for xi >= 1 (xi = {xi:.4f})")
    value_at_risk = gpd_value_at_risk(threshold, xi, sigma, zeta_u, p)
    return float((value_at_risk + sigma - xi * threshold) / (1.0 - xi))


def gpd_expected_price_drop(threshold: float, xi: float, sigma: float, zeta_u: float, p: float) -> float:
    """Expected arithmetic price decline E[1 - exp(-X) | X > VaR_p] under the fitted tail."""
    value_at_risk = gpd_value_at_risk(threshold, xi, sigma, zeta_u, p)
    beyond_var_scale = sigma + xi * (value_at_risk - threshold)
    discount_factor = genpareto.expect(lambda z: np.exp(-z), args=(xi,), loc=0.0, scale=beyond_var_scale)
    return float(1.0 - np.exp(-value_at_risk) * discount_factor)


def empirical_tail_risk(loss: pd.Series, p: float) -> tuple[float, float, int]:
    """Historical-simulation VaR_p, ES_p and the number of observations at or beyond VaR_p."""
    values = loss.to_numpy()
    value_at_risk = float(np.quantile(values, p))
    tail = values[values >= value_at_risk]
    return value_at_risk, float(tail.mean()), int(tail.size)


risk_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        params = (model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, CONFIDENCE_LEVEL)
        var_empirical, es_empirical, n_tail_empirical = empirical_tail_risk(losses[scenario_key][asset], CONFIDENCE_LEVEL)
        risk_rows.append(
            {
                "scenario": scenario_key,
                "asset": asset,
                "var": gpd_value_at_risk(*params),
                "es": gpd_expected_shortfall(*params),
                "es_price_drop": gpd_expected_price_drop(*params),
                "var_empirical": var_empirical,
                "es_empirical": es_empirical,
                "n_tail_empirical": n_tail_empirical,
            }
        )

risk_df = pd.DataFrame(risk_rows).set_index(["scenario", "asset"])
display(
    risk_df.style.format(precision=4)
    .format({"es_price_drop": "{:.2%}"})
    .set_caption(f"GPD-POT risk measures at p = {CONFIDENCE_LEVEL} (daily log-loss units)")
)


# %% [markdown]
# ## 12. Bootstrap confidence interval for $ES_{0.99}$
#
# The point estimate of $ES_{0.99}$ extrapolates beyond the data and is sensitive to $\hat\xi$. Its sampling uncertainty is quantified by a **nonparametric bootstrap over the excesses** with $B$ = `N_BOOTSTRAP_ES` replicates:
#
# 1. Resample the $N_u$ excesses with replacement, holding $u^*$ and $\zeta_u$ fixed.
# 2. Refit the GPD by MLE, giving $(\xi^*_b, \sigma^*_b)$.
# 3. Recompute $ES^*_{0.99,b}$ with the closed form of Section 11.
#
# The 95% interval is the percentile interval $[q_{0.025}, q_{0.975}]$ of $\{ES^*_b\}$. Replicates with $\xi^*_b \ge 1$ (infinite ES) or failed fits are discarded and counted. The share of replicates with $\xi^*_b > 0$ (`boot_xi_positive_share`) provides a direct bootstrap measure of how firmly the data support a Fréchet tail. The histograms below are drawn over the central 99% of the replicates, because a few resamples with $\xi^*$ close to 1 produce extreme ES values that would otherwise flatten the plot.
#
# This interval is a **lower bound** on the true uncertainty: it ignores the randomness of $u^*$ and $\zeta_u$, and i.i.d. resampling ignores the volatility clustering of daily crypto returns.

# %%
def bootstrap_expected_shortfall(
    model: TailModel, p: float, n_boot: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Nonparametric bootstrap of (xi, sigma, ES_p) obtained by resampling the excesses at a fixed u* and zeta_u."""
    excesses = model.excesses.to_numpy()
    replicates = np.full((n_boot, 3), np.nan)
    for b in range(n_boot):
        resample = rng.choice(excesses, size=excesses.size, replace=True)
        fit = fit_gpd(resample)
        if fit is None:
            continue
        replicates[b, :2] = fit.xi, fit.sigma
        if fit.xi < 1.0:
            replicates[b, 2] = gpd_expected_shortfall(model.selection.threshold, fit.xi, fit.sigma, model.zeta_u, p)
    return pd.DataFrame(replicates, columns=["xi", "sigma", "es"])


bootstrap_replicates: dict[str, dict[str, pd.DataFrame]] = {scenario_key: {} for scenario_key in SCENARIOS}
bootstrap_rows: list[dict[str, object]] = []
alpha = 1.0 - CI_LEVEL

for scenario_key in SCENARIOS:
    for asset in ASSETS:
        replicates = bootstrap_expected_shortfall(
            tail_models[scenario_key][asset], CONFIDENCE_LEVEL, N_BOOTSTRAP_ES, make_rng(scenario_key, asset, "es_bootstrap")
        )
        bootstrap_replicates[scenario_key][asset] = replicates
        valid_es = replicates["es"].dropna()
        if valid_es.size < 0.95 * N_BOOTSTRAP_ES:
            logger.warning(
                "[%s] %s: only %d/%d valid ES bootstrap replicates", scenario_key, asset, valid_es.size, N_BOOTSTRAP_ES
            )
        bootstrap_rows.append(
            {
                "scenario": scenario_key,
                "asset": asset,
                "es_ci_low": valid_es.quantile(alpha / 2),
                "es_ci_high": valid_es.quantile(1.0 - alpha / 2),
                "es_boot_se": valid_es.std(ddof=1),
                "boot_xi_positive_share": float((replicates["xi"].dropna() > 0).mean()),
                "boot_n_valid": int(valid_es.size),
            }
        )

bootstrap_summary_df = pd.DataFrame(bootstrap_rows).set_index(["scenario", "asset"])
display(
    bootstrap_summary_df.join(risk_df[["es"]])
    .style.format(precision=4)
    .format({"boot_xi_positive_share": "{:.1%}"})
    .set_caption(f"Bootstrap {CI_LEVEL:.0%} percentile CI for ES (B = {N_BOOTSTRAP_ES})")
)


# %%
def plot_bootstrap_distribution(scenario_key: str) -> None:
    """Histogram of bootstrap ES replicates with the point estimate and the percentile CI."""
    fig, axes = plt.subplots(1, len(ASSETS), figsize=(4.2 * len(ASSETS), 4))
    color = SCENARIO_COLORS[scenario_key]
    for ax, asset in zip(axes, ASSETS):
        es_replicates = bootstrap_replicates[scenario_key][asset]["es"].dropna()
        summary = bootstrap_summary_df.loc[(scenario_key, asset)]
        point = risk_df.loc[(scenario_key, asset), "es"]

        view_low, view_high = es_replicates.quantile([0.005, 0.995])

        sns.histplot(es_replicates, bins=40, binrange=(view_low, view_high), color=color, alpha=0.55, ax=ax, stat="density")
        ax.axvline(point, color="black", lw=1.6, label=f"ES = {point:.4f}")
        ax.axvline(summary["es_ci_low"], color="black", ls="--", lw=1.1, label=f"{CI_LEVEL:.0%} CI")
        ax.axvline(summary["es_ci_high"], color="black", ls="--", lw=1.1)
        ax.set(
            title=asset,
            xlim=(view_low, view_high),
            xlabel=f"Bootstrap $ES_{{{CONFIDENCE_LEVEL}}}$ (log-loss)",
            ylabel="Density",
        )
        ax.legend(fontsize=8)

    fig.suptitle(f"Bootstrap distribution of $ES_{{{CONFIDENCE_LEVEL}}}$ - {scenario_key} scenario", fontsize=14, y=1.03)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_bootstrap_distribution(scenario_key)

# %% [markdown]
# ## 13. Consolidated tail-parameter tables
#
# All outputs are merged into a single DataFrame per scenario, `evt_results[scenario]`, indexed by asset. The **headline view** shows the core tail parameters (threshold $u^*$, shape $\xi$, scale $\sigma$, $ES_{0.99}$ with its bootstrap CI). The **full view** adds the inference and goodness-of-fit diagnostics.

# %%
HEADLINE_LABELS: dict[str, str] = {
    "u_star": "Threshold u*",
    "threshold_quantile": "u* quantile",
    "n_exceedances": "N_u",
    "xi": "Shape ξ",
    "sigma": "Scale σ",
    "var": f"VaR {CONFIDENCE_LEVEL}",
    "es": f"ES {CONFIDENCE_LEVEL}",
    "es_ci_low": f"ES {CI_LEVEL:.0%} CI low",
    "es_ci_high": f"ES {CI_LEVEL:.0%} CI high",
    "es_price_drop": "ES as price drop",
    "xi_positive": "ξ > 0",
    "ad_pvalue": "AD p-value",
}


def build_scenario_table(scenario_key: str) -> pd.DataFrame:
    """Merge threshold, GPD fit, goodness-of-fit, risk and bootstrap outputs of one scenario."""
    components = [threshold_selection_df, xi_verification_df, gof_df, risk_df, bootstrap_summary_df]
    table = pd.concat([frame.xs(scenario_key, level="scenario") for frame in components], axis=1)
    if table.columns.duplicated().any():
        raise ValueError(f"Duplicated result columns: {table.columns[table.columns.duplicated()].tolist()}")
    table.insert(0, "confidence_level", CONFIDENCE_LEVEL)
    return table.loc[ASSETS]


def style_headline(table: pd.DataFrame, scenario_key: str) -> "pd.io.formats.style.Styler":
    """Format the headline parameter view of one scenario for display."""
    headline = table[list(HEADLINE_LABELS)].rename(columns=HEADLINE_LABELS)
    return (
        headline.style.format(precision=4)
        .format({HEADLINE_LABELS["threshold_quantile"]: "{:.3f}", HEADLINE_LABELS["es_price_drop"]: "{:.2%}"})
        .background_gradient(subset=[HEADLINE_LABELS["es"]], cmap="Reds")
        .set_caption(f"GPD-POT tail parameters - {scenario_key} scenario (daily log-loss units)")
        .set_table_styles([{"selector": "caption", "props": "font-size: 14px; font-weight: bold;"}])
    )


evt_results: dict[str, pd.DataFrame] = {scenario_key: build_scenario_table(scenario_key) for scenario_key in SCENARIOS}

for scenario_key in SCENARIOS:
    display(style_headline(evt_results[scenario_key], scenario_key))

# %%
for scenario_key in SCENARIOS:
    display(
        evt_results[scenario_key]
        .style.format(precision=4)
        .set_caption(f"Full EVT diagnostics - {scenario_key} scenario")
    )


# %% [markdown]
# ## 14. Cross-scenario comparison
#
# Left: $ES_{0.99}$ point estimates with their bootstrap 95% intervals. Right: $\hat\xi$ with Wald 95% intervals; estimates above the zero line belong to the Fréchet domain. Both windows cover two years (730 daily losses) and overlap by roughly 19 months (August 2022 to March 2024), so differences between scenarios are driven by the non-overlapping months (March-August 2022 versus March-August 2024).

# %%
def plot_scenario_comparison() -> None:
    """Grouped comparison of ES (bootstrap CI) and xi (Wald CI) across assets and scenarios."""
    fig, (ax_es, ax_xi) = plt.subplots(1, 2, figsize=(15, 5.5))
    positions = np.arange(len(ASSETS))
    width = 0.38

    for offset, scenario_key in zip((-width / 2, width / 2), SCENARIOS):
        table = evt_results[scenario_key]
        color = SCENARIO_COLORS[scenario_key]
        es_error = np.vstack([table["es"] - table["es_ci_low"], table["es_ci_high"] - table["es"]])
        bars = ax_es.bar(positions + offset, table["es"], width, yerr=es_error, capsize=4, color=color, alpha=0.8, label=scenario_key)
        ax_es.bar_label(bars, labels=[f"{value:.3f}" for value in table["es"]], padding=3, fontsize=8, label_type="center", color="white")

        xi_error = np.vstack([table["xi"] - table["xi_ci_low"], table["xi_ci_high"] - table["xi"]])
        ax_xi.errorbar(positions + offset, table["xi"], yerr=xi_error, fmt="o", capsize=4, color=color, ms=7, label=scenario_key)

    ax_es.set(
        xticks=positions, xticklabels=ASSETS,
        ylabel=f"$ES_{{{CONFIDENCE_LEVEL}}}$ (daily log-loss)",
        title=f"$ES_{{{CONFIDENCE_LEVEL}}}$ with bootstrap {CI_LEVEL:.0%} CI",
    )
    ax_xi.axhline(0.0, color="dimgrey", lw=1)
    ax_xi.set(xticks=positions, xticklabels=ASSETS, ylabel="Shape $\\hat\\xi$", title=f"GPD shape with Wald {CI_LEVEL:.0%} CI")
    ax_es.legend()
    ax_xi.legend()
    fig.tight_layout()
    plt.show()


plot_scenario_comparison()

comparison_df = pd.concat(
    {scenario_key: evt_results[scenario_key][["u_star", "xi", "sigma", "es", "es_ci_low", "es_ci_high"]] for scenario_key in SCENARIOS},
    axis=1,
)
display(comparison_df.style.format(precision=4).set_caption("Side-by-side tail parameters"))

# %% [markdown]
# ## 15. Methodological notes
#
# - **Units.** $u^*$, $\sigma$, $VaR$ and $ES$ are daily log-losses. Use `es_price_drop` when a multiplicative collateral price shock $P_{t+1} = P_t\,(1 - \text{shock})$ is needed.
# - **Unconditional i.i.d. model.** The POT fit treats daily losses as independent. Crypto returns show volatility clustering, so exceedances arrive in clusters; this mainly affects the bootstrap width, which is likely understated. Natural extensions are runs declustering of the exceedances or the conditional GARCH-EVT approach of McNeil & Frey (2000), implemented in Section 19.
# - **Small tail samples.** With 30-110 exceedances, $\hat\xi$ carries a standard error of roughly 0.10-0.20, so the sign of $\xi$ can flip between neighbouring thresholds. The stability rule, the LRT p-values and the bootstrap share of $\xi^* > 0$ should be read together, and $u^*$ can be fine-tuned through `THRESHOLD_OVERRIDES`.
# - **Threshold-selection uncertainty** is not propagated into the ES interval.

# %% [markdown]
# ## 16. Break-even price shocks from the Aave parameters
#
# Consider a position liquidated at the instant its Health Factor reaches 1, i.e. $HF = C \cdot LT / D = 1$ and $C / D = 1 / LT$, where $C$ is the collateral value and $D$ the debt (stablecoins, so $D$ is constant in debt units). After a collateral price shock $s$ the protocol bears a loss only if the seized collateral cannot cover the repaid debt plus the liquidation bonus:
#
# $$
# C\,(1 - s) < D\,(1 + LB) \iff \frac{1 - s}{LT} < 1 + LB \iff s > 1 - LT\,(1 + LB)
# $$
#
# The two break-even shocks reported are therefore:
#
# - **with bonus**: $s^*_{LB} = 1 - LT\,(1 + LB)$, the smallest shock for which the LGD of the methodology, $\max\{0,\, 1 - \tfrac{HF_{entry}}{LT}\tfrac{1 - s}{1 + LB}\}$, is positive at $HF_{entry} = 1$;
# - **without bonus** ($LB = 0$): $s^*_{0} = 1 - LT$, the shock at which the collateral is worth less than the debt (the position is under water even if the liquidator received no bonus).
#
# Because $LB > 0$, $s^*_{LB} < s^*_0$: the bonus makes the loss start earlier.
#
# **Parameters.** $LT$ and $LB$ come from `src.utils.protocol_params.load_reserve_params(scenario, date)` at the valuation date $t$ of each scenario (baseline 2024-03-15, stress 2024-08-05), for `WETH`, `wstETH` (ETH shock, since a liquid-staking token is treated as ETH by decision), `WBTC`, `UNI` and `LINK`; the loss window of each scenario must end with the candle dated $t - 1$, the one that closes at 00:00 UTC of $t$ (Section 3). The base reserve parameters apply, not those of the ETH-correlated eMode category (LT 0.95, LB 0.01): in Aave v3, eMode restricts the borrowable assets to the same category, and the profiles borrow only stablecoins. The break-evens refer to a single-asset position; wallets with several collateral assets are weighted in the ECL notebook.

# %%
AAVE_SYMBOL_TO_ASSET: dict[str, str] = {"WETH": "ETH", "wstETH": "ETH", "WBTC": "BTC", "UNI": "UNI", "LINK": "LINK"}
BREAKEVEN_KEY_COLUMNS: list[str] = ["scenario", "asset", "aave_symbol"]


def breakeven_shocks(liquidation_threshold: float, liquidation_bonus: float) -> tuple[float, float]:
    """Minimum collateral price shock that causes a loss for a position liquidated at HF = 1.

    Args:
        liquidation_threshold: LT as a fraction, in (0, 1).
        liquidation_bonus: LB as a fraction above par, in [0, 1).

    Returns:
        ``(without_bonus, with_bonus)`` = ``(1 - LT, 1 - LT * (1 + LB))``.

    Raises:
        ValueError: If LT or LB are outside their valid range.
    """
    if not 0.0 < liquidation_threshold < 1.0:
        raise ValueError(f"liquidation_threshold must lie in (0, 1), got {liquidation_threshold}")
    if not 0.0 <= liquidation_bonus < 1.0:
        raise ValueError(f"liquidation_bonus must lie in [0, 1), got {liquidation_bonus}")
    return 1.0 - liquidation_threshold, 1.0 - liquidation_threshold * (1.0 + liquidation_bonus)


def build_breakeven_table() -> pd.DataFrame:
    """Read LT and LB at the valuation date of each scenario and compute the break-even shocks.

    Raises:
        ValueError: If the loss window does not end with the candle dated t - 1 (the return that closes at 00:00 UTC of the
            valuation date t) or the parameters are not for that date.
        KeyError: If a reserve symbol is missing from the parameter table.
    """
    rows: list[dict[str, object]] = []
    for scenario_key in SCENARIOS:
        valuation_date = VALUATION_DATES[scenario_key]
        expected_window_end = (pd.Timestamp(valuation_date) - ONE_DAY).strftime("%Y-%m-%d")
        window_ends = {losses[scenario_key][asset].index.max().strftime("%Y-%m-%d") for asset in ASSETS}
        if window_ends != {expected_window_end}:
            raise ValueError(
                f"[{scenario_key}] loss windows end on {sorted(window_ends)}, expected {expected_window_end} (the candle that closes at 00:00 UTC of {valuation_date})"
            )

        params = load_reserve_params(scenario_key, valuation_date)
        if set(params["date"]) != {valuation_date}:
            raise ValueError(f"[{scenario_key}] reserve parameters are for {sorted(set(params['date']))}, expected {valuation_date}")

        for symbol, asset in AAVE_SYMBOL_TO_ASSET.items():
            if not bool(params.loc[params["symbol"] == symbol, "usage_as_collateral_enabled"].iloc[0]):
                logger.warning("[%s] %s is not enabled as collateral on %s", scenario_key, symbol, valuation_date)
            liquidation_threshold = get_param(params, symbol, "liquidation_threshold")
            liquidation_bonus = get_param(params, symbol, "liquidation_bonus")
            without_bonus, with_bonus = breakeven_shocks(liquidation_threshold, liquidation_bonus)
            rows.append(
                {
                    "scenario": scenario_key,
                    "asset": asset,
                    "aave_symbol": symbol,
                    "lt": liquidation_threshold,
                    "lb": liquidation_bonus,
                    "breakeven_no_bonus": without_bonus,
                    "breakeven_with_bonus": with_bonus,
                }
            )
    return pd.DataFrame(rows)


breakeven_df = build_breakeven_table().set_index(BREAKEVEN_KEY_COLUMNS)
display(
    breakeven_df.style.format(precision=4)
    .format({"breakeven_no_bonus": "{:.2%}", "breakeven_with_bonus": "{:.2%}"})
    .set_caption("Break-even price shocks for a position liquidated at HF = 1 (Aave v3 parameters at t)")
)


# %% [markdown]
# ## 17. ES price shock versus break-even shocks ($p$ = 0.99, $h$ = 1)
#
# The $ES_{0.99}$ price shock of Section 11 (closed form, $h = 1$) is compared with the break-evens of Section 16 for every collateral symbol. The tables mark the cells where the **ES price shock exceeds the break-even**, i.e. where the tail scenario that the ES describes would leave a loss for the protocol on a position liquidated at $HF = 1$:
#
# - **red**: the shock exceeds the break-even **without bonus** (the collateral is worth less than the debt, and the loss also holds for $LB$ = 0); it exceeds the break-even with bonus as well;
# - **orange**: the shock exceeds only the break-even **with bonus** (the loss is caused by the liquidation bonus);
# - **no colour**: no loss in the ES scenario.
#
# `breakeven_comparison_df` also carries `lgd_hf1`, the LGD of Section 16 evaluated at $HF_{entry} = 1$ and the ES price shock (LGD1: the mean tail shock $\mathbb{E}[1 - e^{-X} \mid X > VaR_{0.99}]$ evaluated in the LGD formula). The ES price shock is an average over the tail beyond $VaR_{0.99}$, so a cell without colour does not rule out a loss for the worst days of that tail, and a coloured cell does not mean every day beyond $VaR_{0.99}$ produces a loss. Section 18 averages the LGD over the tail instead of evaluating it at the mean shock. The higher confidence levels and the multi-day horizons are compared with the break-evens in the appendix (Section 22).

# %%
COLOR_NO_BONUS: str = "background-color: #f4a6a6"
COLOR_WITH_BONUS: str = "background-color: #fbd9a3"


def build_headline_shocks() -> pd.DataFrame:
    """ES_0.99 price shock of every (scenario, asset) at h = 1 (closed form of Sections 11-12), in the layout of the shock grid.

    The long layout is that of the shock grid of the appendix (Section 22), so that both tables go through the same comparison.
    """
    table = (
        risk_df[["es", "es_price_drop"]]
        .join(bootstrap_summary_df[["es_ci_low", "es_ci_high"]])
        .reset_index()
        .assign(confidence_level=CONFIDENCE_LEVEL, horizon_days=1, method="closed_form")
        .rename(columns={"es": "es_log_loss", "es_price_drop": "es_price_shock", "es_ci_low": "ci_low", "es_ci_high": "ci_high"})
    )
    return table[["scenario", "asset", "confidence_level", "horizon_days", "method", "es_log_loss", "es_price_shock", "ci_low", "ci_high"]]


def compare_with_breakeven(shocks: pd.DataFrame) -> pd.DataFrame:
    """Merge ES price shocks with the break-evens of Section 16 and flag the shocks that exceed them.

    Args:
        shocks: Long table of ES price shocks with the columns ``scenario``, ``asset`` and ``es_price_shock``.

    Returns:
        One row per shock and Aave symbol of the asset, with the break-even parameters, the flags ``exceeds_no_bonus`` and
        ``exceeds_with_bonus`` and ``lgd_hf1``, the LGD of Section 16 at HF_entry = 1 and the ES price shock.

    Raises:
        ValueError: If a shock exceeds the break-even without bonus but not the one with bonus.
    """
    comparison = shocks.merge(breakeven_df.reset_index(), on=["scenario", "asset"], how="inner")
    comparison["exceeds_no_bonus"] = comparison["es_price_shock"] > comparison["breakeven_no_bonus"]
    comparison["exceeds_with_bonus"] = comparison["es_price_shock"] > comparison["breakeven_with_bonus"]
    comparison["lgd_hf1"] = np.maximum(
        0.0,
        1.0 - (1.0 - comparison["es_price_shock"]) / (comparison["lt"] * (1.0 + comparison["lb"])),
    )
    if (comparison["exceeds_no_bonus"] & ~comparison["exceeds_with_bonus"]).any():
        raise ValueError("A shock above the no-bonus break-even must also exceed the with-bonus break-even")
    return comparison


breakeven_comparison_df = compare_with_breakeven(build_headline_shocks())


def comparison_wide_table(scenario_key: str, comparison: pd.DataFrame) -> pd.DataFrame:
    """Break-even parameters and ES price shocks of one scenario, one row per Aave symbol."""
    rows = comparison[comparison["scenario"] == scenario_key]
    shocks = rows.pivot(index="aave_symbol", columns=["confidence_level", "horizon_days"], values="es_price_shock")
    shocks = shocks.reindex(list(AAVE_SYMBOL_TO_ASSET))
    shocks.columns = pd.MultiIndex.from_tuples([(f"ES p = {p:.1%}", f"h = {h}") for p, h in shocks.columns])
    parameters = breakeven_df.xs(scenario_key, level="scenario").droplevel("asset").reindex(list(AAVE_SYMBOL_TO_ASSET))
    parameters = parameters[["lt", "lb", "breakeven_no_bonus", "breakeven_with_bonus"]]
    parameters.columns = pd.MultiIndex.from_tuples(
        [("Break-even", "LT"), ("Break-even", "LB"), ("Break-even", "no bonus"), ("Break-even", "with bonus")]
    )
    return pd.concat([parameters, shocks], axis=1)


def style_comparison(table: pd.DataFrame, scenario_key: str) -> "pd.io.formats.style.Styler":
    """Format the comparison table and colour the ES shocks that exceed a break-even."""
    no_bonus = table[("Break-even", "no bonus")].to_numpy()[:, None]
    with_bonus = table[("Break-even", "with bonus")].to_numpy()[:, None]
    shock_columns = [column for column in table.columns if column[0] != "Break-even"]
    shocks = table[shock_columns].to_numpy()

    css = pd.DataFrame("", index=table.index, columns=table.columns)
    css[shock_columns] = np.where(shocks > no_bonus, COLOR_NO_BONUS, np.where(shocks > with_bonus, COLOR_WITH_BONUS, ""))
    formats = {column: "{:.1%}" for column in table.columns if column[0] != "Break-even" or column[1] in ("no bonus", "with bonus")}
    formats[("Break-even", "LT")] = "{:.2f}"
    formats[("Break-even", "LB")] = "{:.2f}"
    return (
        table.style.format(formats, na_rep="-")
        .apply(lambda _: css, axis=None)
        .set_caption(
            f"ES price shock vs break-even - {scenario_key} scenario "
            "(red: above break-even without bonus; orange: above break-even with bonus only)"
        )
    )


for scenario_key in SCENARIOS:
    display(style_comparison(comparison_wide_table(scenario_key, breakeven_comparison_df), scenario_key))


# %% [markdown]
# ## 18. Tail-averaged LGD (the second Jensen) at $p$ = 0.99, $h$ = 1
#
# **The LGD is a stop-loss on the price shock.** For a position liquidated at $HF_{entry}$ with collateral shares $s_k$ (summing to 1) and price shocks $S_k$, the LGD of Section 16 can be rewritten with $c = HF_{entry} / (LT\,(1 + LB))$, the portfolio shock $S = \sum_k s_k S_k$ and the break-even $s^* = 1 - 1/c$:
#
# $$
# \mathrm{LGD} = \max\Big(0,\ 1 - c\,\textstyle\sum_k s_k (1 - S_k)\Big) = c\,(S - s^*)^+ ,
# $$
#
# the payoff of a stop-loss contract on $S$ with priority $s^*$ (at $HF_{entry} = 1$ and one asset, $s^* = 1 - LT(1 + LB)$, the break-even of Section 16).
#
# **Two Jensen inequalities.** Section 11 already handles the first one: the GPD lives in log-losses and $1 - e^{-x}$ is concave, so the price shock is computed as $\mathbb{E}[1 - e^{-X} \mid X > VaR_p]$ and not as $1 - e^{-ES_p}$. The second one goes the other way: $(S - s^*)^+$ is **convex**, so evaluating the LGD at the mean tail shock (the plug-in LGD of notebook 04, variant V1) underestimates the mean LGD over the same tail,
#
# $$
# \mathbb{E}\big[\mathrm{LGD}(S) \mid \text{tail}\big] \;\ge\; \mathrm{LGD}\big(\mathbb{E}[S \mid \text{tail}]\big).
# $$
#
# The gap is not of second order: when the mean shock sits below $s^*$ the plug-in LGD is exactly 0, although a part of the tail lies beyond $s^*$. It vanishes only when the whole tail is beyond $s^*$, where the LGD is linear.
#
# **Tail-averaged LGD.** With comonotonic shocks every asset sits at the same quantile $u$, so the average over the tail is a one-dimensional integral,
#
# $$
# \overline{\mathrm{LGD}}_p = \frac{1}{1 - p} \int_p^1 \mathrm{LGD}\big(s_1(u), \dots, s_K(u)\big)\, du, \qquad s_k(u) = 1 - e^{-F_k^{-1}(u)} .
# $$
#
# Because the LGD is non-decreasing in $u$, $VaR_u(\mathrm{LGD}) = \mathrm{LGD}(VaR_u)$, and the quantile representation of the ES gives $\overline{\mathrm{LGD}}_p = ES_p(\mathrm{LGD})$: the **ES of the loss**, instead of the loss at the mean shock. The comonotonic coupling is still the conservative bound: the ES preserves the increasing convex order, and the comonotonic sum dominates every other dependence structure with the same marginals in that order (Dhaene et al., 2002).
#
# **Discretisation.** The integral is evaluated on the `N_TAIL_NODES` midpoint nodes $u_j = p + (1 - p)(j - \tfrac{1}{2})/N$ of the tail $(p, 1)$ (with 1,000 nodes the error of the mean price shock is about $2 \cdot 10^{-5}$); they are the closed-form quantiles of Section 11 (the appendix extends them to $h > 1$ with the Monte Carlo quantiles of Section 21). For a single asset at $HF_{entry} = 1$ there is also a semi-closed form: with $x^* = -\ln(LT(1+LB))$ and $x_0 = \max(VaR_p, x^*)$, threshold stability gives $X - x_0 \mid X > x_0 \sim GPD(\xi, \sigma + \xi(x_0 - u^*))$ and
#
# $$
# \mathbb{E}[\mathrm{LGD} \mid X > VaR_p] = \mathbb{P}(X > x_0 \mid X > VaR_p)\,\Big(1 - \frac{e^{-x_0}\,\mathbb{E}[e^{-Z}]}{LT(1+LB)}\Big), \qquad Z \sim GPD(\xi, \sigma + \xi(x_0 - u^*)),
# $$
#
# which the node average must reproduce (checked below).
#
# **Outputs.**
#
# - The single-asset table: the plug-in `lgd_hf1` of Section 17 against the tail-averaged `lgd_tail_hf1`, the share of the tail beyond the break-even, and `share_from_out_of_sample`, the part of `lgd_tail_hf1` that comes from nodes whose return period $h/(1-u)$ exceeds the number of daily observations. Most of the tail-averaged LGD comes from the far tail, so it rests on the extrapolated $\hat\xi$: the ES itself averages the same quantiles, but there the far tail weighs less.
# - A bootstrap 95% interval of both LGDs at $p = 0.99$, $h = 1$, from the $(\xi^*_b, \sigma^*_b)$ replicates of Section 12 ($u^*$ and $\zeta_u$ fixed, evaluated on the nodes), with the share of replicates in which the plug-in LGD is exactly 0. The plug-in LGD jumps between 0 and a positive value inside the sampling uncertainty; the tail average does not.
# - Two figures for WETH: the stop-loss (hockey stick) against the distribution of the ETH price shock over the tail, and the bootstrap distributions.
# - The same table at the other levels and horizons, and the full tail node table, are in the appendix (Section 23).

# %%
TAIL_NODE_TOLERANCE: float = 1e-4
FIGURE_SYMBOL: str = "WETH"
N_TAIL_NODES: int = 1000


def tail_nodes(p: float, n_nodes: int = N_TAIL_NODES) -> np.ndarray:
    """Midpoint nodes u_j = p + (1 - p)(j - 1/2) / n_nodes of the tail (p, 1), j = 1, ..., n_nodes."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must lie in (0, 1), got {p}")
    return p + (1.0 - p) * (np.arange(n_nodes) + 0.5) / n_nodes


def gpd_tail_quantile(threshold: float, xi: float, sigma: float, zeta_u: float, u: np.ndarray) -> np.ndarray:
    """Vectorised POT tail quantile F^{-1}(u) (the VaR_u of Section 11) for 1 - zeta_u < u < 1.

    Raises:
        ValueError: If zeta_u is not in (0, 1) or some u does not lie beyond the threshold.
    """
    if not 0.0 < zeta_u < 1.0:
        raise ValueError(f"zeta_u must lie in (0, 1), got {zeta_u}")
    tail_ratio = (1.0 - np.asarray(u, dtype=float)) / zeta_u
    if np.any((tail_ratio <= 0.0) | (tail_ratio >= 1.0)):
        raise ValueError(f"u must lie in (1 - zeta_u, 1) = ({1.0 - zeta_u:.4f}, 1)")
    if abs(xi) < XI_ZERO_TOL:
        return threshold - sigma * np.log(tail_ratio)
    return threshold + sigma / xi * (tail_ratio ** (-xi) - 1.0)


def lgd_single_asset_hf1(price_shock: float | np.ndarray, lt: float, lb: float) -> np.ndarray:
    """LGD of a one-asset position liquidated at HF = 1: max(0, 1 - (1 - s) / (LT (1 + LB)))."""
    return np.maximum(0.0, 1.0 - (1.0 - np.asarray(price_shock, dtype=float)) / (lt * (1.0 + lb)))


def gpd_expected_lgd_hf1(
    threshold: float, xi: float, sigma: float, zeta_u: float, p: float, lt: float, lb: float
) -> tuple[float, float]:
    """Semi-closed E[LGD(1 - exp(-X)) | X > VaR_p] of a one-asset position at HF = 1.

    Returns:
        The tail-averaged LGD and the share of the tail beyond the break-even, P(X > x* | X > VaR_p).
    """
    value_at_risk = gpd_value_at_risk(threshold, xi, sigma, zeta_u, p)
    coverage = lt * (1.0 + lb)
    start = max(value_at_risk, -np.log(coverage))
    beyond_var_scale = sigma + xi * (value_at_risk - threshold)
    if abs(xi) < XI_ZERO_TOL:
        share_above = float(np.exp(-(start - value_at_risk) / beyond_var_scale))
    else:
        share_above = float((1.0 + xi * (start - value_at_risk) / beyond_var_scale) ** (-1.0 / xi))
    start_scale = sigma + xi * (start - threshold)
    discount_factor = genpareto.expect(lambda z: np.exp(-z), args=(xi,), loc=0.0, scale=start_scale)
    return float(share_above * (1.0 - np.exp(-start) * discount_factor / coverage)), share_above


# The vectorised quantile must reproduce the scalar VaR of Section 11 at p = CONFIDENCE_LEVEL (the appendix checks the other levels).
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        params = (model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u)
        vectorised = gpd_tail_quantile(*params, np.array([CONFIDENCE_LEVEL]))[0]
        if not np.isclose(vectorised, gpd_value_at_risk(*params, CONFIDENCE_LEVEL), rtol=1e-12, atol=0.0):
            raise ValueError(f"[{scenario_key}] {asset}: gpd_tail_quantile differs from gpd_value_at_risk at p = {CONFIDENCE_LEVEL}")


def closed_form_tail_shocks(model: TailModel, level: float) -> np.ndarray:
    """Price shock 1 - exp(-F^{-1}(u_j)) at the tail nodes u_j of level p for h = 1 (closed-form quantiles of Section 11)."""
    return -np.expm1(-gpd_tail_quantile(model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, tail_nodes(level)))


tail_node_lookup: dict[tuple, np.ndarray] = {
    (scenario_key, asset, CONFIDENCE_LEVEL, 1, "closed_form"): closed_form_tail_shocks(tail_models[scenario_key][asset], CONFIDENCE_LEVEL)
    for scenario_key in SCENARIOS
    for asset in ASSETS
}
print(f"Tail nodes: {len(tail_node_lookup)} (scenario, asset) series x {N_TAIL_NODES} nodes at p = {CONFIDENCE_LEVEL}, h = 1")


# %%
def single_asset_lgd_table(comparison: pd.DataFrame, node_lookup: dict[tuple, np.ndarray]) -> pd.DataFrame:
    """Plug-in versus tail-averaged LGD at HF = 1 for every collateral symbol, level and horizon of a break-even comparison.

    Args:
        comparison: Comparison table of Section 17 (the appendix passes the one of Section 22, with all levels and horizons).
        node_lookup: Price shocks at the tail nodes of every (scenario, asset, level, horizon, method) of ``comparison``.
    """
    rows: list[dict[str, object]] = []
    for _, row in comparison.iterrows():
        key = (row["scenario"], row["asset"], row["confidence_level"], row["horizon_days"], row["method"])
        lgd_nodes = lgd_single_asset_hf1(node_lookup[key], row["lt"], row["lb"])
        lgd_tail = float(lgd_nodes.mean())
        share_above = float((lgd_nodes > 0.0).mean())
        if row["method"] == "closed_form":
            model = tail_models[row["scenario"]][row["asset"]]
            semi_closed, share_above = gpd_expected_lgd_hf1(
                model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, row["confidence_level"], row["lt"], row["lb"]
            )
            if abs(semi_closed - lgd_tail) > TAIL_NODE_TOLERANCE:
                raise ValueError(f"{key} {row['aave_symbol']}: node average {lgd_tail:.6f} differs from the semi-closed form {semi_closed:.6f}")
            lgd_tail = semi_closed
        if lgd_tail < row["lgd_hf1"] - TAIL_NODE_TOLERANCE / (row["lt"] * (1.0 + row["lb"])):
            raise ValueError(f"{key} {row['aave_symbol']}: tail-averaged LGD below the plug-in LGD (Jensen)")
        out_of_sample = row["horizon_days"] / (1.0 - tail_nodes(row["confidence_level"])) > losses[row["scenario"]][row["asset"]].size
        rows.append(
            {
                "scenario": row["scenario"], "aave_symbol": row["aave_symbol"], "confidence_level": row["confidence_level"],
                "horizon_days": row["horizon_days"], "method": row["method"], "es_price_shock": row["es_price_shock"],
                "breakeven_with_bonus": row["breakeven_with_bonus"], "tail_share_above_breakeven": share_above,
                "lgd_hf1": row["lgd_hf1"], "lgd_tail_hf1": lgd_tail,
                "share_from_out_of_sample": float(lgd_nodes[out_of_sample].sum() / lgd_nodes.sum()) if lgd_nodes.sum() > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


lgd_tail_df = single_asset_lgd_table(breakeven_comparison_df, tail_node_lookup)
print(
    f"Single-asset LGD at HF = 1: node averages reproduce the semi-closed form within {TAIL_NODE_TOLERANCE:g} "
    "and the tail-averaged LGD is never below the plug-in LGD."
)
headline_lgd = lgd_tail_df[
    (lgd_tail_df["method"] == "closed_form") & np.isclose(lgd_tail_df["confidence_level"], CONFIDENCE_LEVEL)
].set_index(["scenario", "aave_symbol"])
display(
    headline_lgd.drop(columns=["confidence_level", "horizon_days", "method"])
    .style.format("{:.2%}")
    .set_caption(f"Plug-in versus tail-averaged LGD at HF = 1, ES {CONFIDENCE_LEVEL} price shock, h = 1")
)


# %%
def bootstrap_lgd_hf1(model: TailModel, replicates: pd.DataFrame, lt: float, lb: float, p: float) -> pd.DataFrame:
    """Plug-in and tail-averaged LGD at HF = 1 of every valid bootstrap replicate of Section 12 (u* and zeta_u fixed).

    Both are evaluated on the tail nodes, so the plug-in LGD uses the node mean of the price shock.
    """
    valid = replicates.dropna(subset=["es"])
    u = tail_nodes(p)
    rows: list[tuple[float, float]] = []
    for xi_b, sigma_b in zip(valid["xi"], valid["sigma"]):
        shocks = -np.expm1(-gpd_tail_quantile(model.selection.threshold, xi_b, sigma_b, model.zeta_u, u))
        rows.append((float(lgd_single_asset_hf1(shocks.mean(), lt, lb)), float(lgd_single_asset_hf1(shocks, lt, lb).mean())))
    return pd.DataFrame(rows, columns=["lgd_hf1", "lgd_tail_hf1"], index=valid.index)


ci_alpha = 1.0 - CI_LEVEL
lgd_bootstrap: dict[tuple[str, str], pd.DataFrame] = {}
lgd_ci_rows: list[dict[str, object]] = []
for (scenario_key, asset, symbol), row in breakeven_df.iterrows():
    replicates_lgd = bootstrap_lgd_hf1(
        tail_models[scenario_key][asset], bootstrap_replicates[scenario_key][asset], row["lt"], row["lb"], CONFIDENCE_LEVEL
    )
    lgd_bootstrap[(scenario_key, symbol)] = replicates_lgd
    point = headline_lgd.loc[(scenario_key, symbol)]
    lgd_ci_rows.append(
        {
            "scenario": scenario_key, "aave_symbol": symbol,
            "lgd_hf1": point["lgd_hf1"],
            "lgd_hf1_ci_low": replicates_lgd["lgd_hf1"].quantile(ci_alpha / 2),
            "lgd_hf1_ci_high": replicates_lgd["lgd_hf1"].quantile(1.0 - ci_alpha / 2),
            "share_replicates_lgd_hf1_zero": float((replicates_lgd["lgd_hf1"] == 0.0).mean()),
            "lgd_tail_hf1": point["lgd_tail_hf1"],
            "lgd_tail_hf1_ci_low": replicates_lgd["lgd_tail_hf1"].quantile(ci_alpha / 2),
            "lgd_tail_hf1_ci_high": replicates_lgd["lgd_tail_hf1"].quantile(1.0 - ci_alpha / 2),
            "n_replicates": len(replicates_lgd),
        }
    )

lgd_ci_df = pd.DataFrame(lgd_ci_rows).set_index(["scenario", "aave_symbol"])
display(
    lgd_ci_df.style.format({column: ("{:,.0f}" if column == "n_replicates" else "{:.2%}") for column in lgd_ci_df.columns})
    .set_caption(f"Bootstrap {CI_LEVEL:.0%} interval of the plug-in and tail-averaged LGD at HF = 1 (ES {CONFIDENCE_LEVEL}, h = 1, B = {N_BOOTSTRAP_ES})")
)


# %%
def plot_lgd_hockey_stick(symbol: str) -> None:
    """Stop-loss LGD of a one-asset position at HF = 1 against the price-shock distribution over the ES tail."""
    asset = AAVE_SYMBOL_TO_ASSET[symbol]
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 5.2), sharey=True)
    for ax, scenario_key in zip(axes, SCENARIOS):
        model = tail_models[scenario_key][asset]
        parameters = breakeven_df.loc[(scenario_key, asset, symbol)]
        lgd_row = headline_lgd.loc[(scenario_key, symbol)]
        color = SCENARIO_COLORS[scenario_key]

        value_at_risk = gpd_value_at_risk(model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, CONFIDENCE_LEVEL)
        beyond_var_scale = model.fit.sigma + model.fit.xi * (value_at_risk - model.selection.threshold)
        shock_grid = np.linspace(0.05, 0.30, 1001)
        tail_grid = shock_grid[shock_grid > -np.expm1(-value_at_risk)]
        density = genpareto.pdf(-np.log1p(-tail_grid) - value_at_risk, model.fit.xi, loc=0.0, scale=beyond_var_scale) / (1.0 - tail_grid)

        density_ax = ax.twinx()
        density_ax.fill_between(tail_grid, density, color=color, alpha=0.15, label=f"ETH price shock over the worst {1 - CONFIDENCE_LEVEL:.0%} of days")
        beyond = tail_grid >= parameters["breakeven_with_bonus"]
        density_ax.fill_between(
            tail_grid[beyond], density[beyond], color=color, alpha=0.40,
            label=f"beyond the break-even: {lgd_row['tail_share_above_breakeven']:.0%} of the tail",
        )
        density_ax.set_ylim(0.0, 1.8 * density.max())  # keeps the density below the legend
        density_ax.set_yticks([])

        ax.set_zorder(density_ax.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(shock_grid, 100 * lgd_single_asset_hf1(shock_grid, parameters["lt"], parameters["lb"]), color="black", lw=2, label=f"LGD at HF = 1 ({symbol})")
        ax.axvline(parameters["breakeven_with_bonus"], color="dimgrey", ls=":", lw=1.4, label=f"break-even with bonus = {parameters['breakeven_with_bonus']:.2%}")
        ax.axvline(lgd_row["es_price_shock"], color=color, ls="--", lw=1.3, label=f"mean tail shock = {lgd_row['es_price_shock']:.2%}")
        ax.axhline(100 * lgd_row["lgd_hf1"], color=color, ls="--", lw=1.0, label=f"LGD at the mean shock = {lgd_row['lgd_hf1']:.2%}")
        ax.axhline(100 * lgd_row["lgd_tail_hf1"], color=color, ls="-", lw=1.8, label=f"mean LGD over the tail = {lgd_row['lgd_tail_hf1']:.2%}")

        ax.set(title=f"{scenario_key} scenario", xlabel="Collateral price shock s", xlim=(shock_grid[0], shock_grid[-1]), ylim=(0.0, 20.0))
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        handles, labels = ax.get_legend_handles_labels()
        density_handles, density_labels = density_ax.get_legend_handles_labels()
        ax.legend(handles + density_handles, labels + density_labels, fontsize=8, loc="upper left")
    axes[0].set_ylabel("LGD (%)")
    fig.suptitle(f"Second Jensen: LGD at the mean tail shock versus mean LGD over the tail ({symbol}, ES {CONFIDENCE_LEVEL}, h = 1)", fontsize=13, y=1.02)
    fig.tight_layout()
    plt.show()


plot_lgd_hockey_stick(FIGURE_SYMBOL)


# %%
def plot_lgd_bootstrap(symbol: str) -> None:
    """Bootstrap distributions of the plug-in and tail-averaged LGD at HF = 1, one panel per scenario."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 4.5))
    for ax, scenario_key in zip(axes, SCENARIOS):
        replicates_lgd = 100 * lgd_bootstrap[(scenario_key, symbol)]
        summary = lgd_ci_df.loc[(scenario_key, symbol)]
        color = SCENARIO_COLORS[scenario_key]
        bins = np.linspace(0.0, max(float(np.quantile(replicates_lgd.to_numpy(), 0.99)), 0.5), 41)
        ax.hist(
            replicates_lgd["lgd_hf1"].clip(upper=bins[-1]), bins=bins, color="grey", alpha=0.55,
            label=f"LGD at the mean shock ({summary['share_replicates_lgd_hf1_zero']:.0%} of the replicates are 0)",
        )
        ax.hist(replicates_lgd["lgd_tail_hf1"].clip(upper=bins[-1]), bins=bins, color=color, alpha=0.55, label="mean LGD over the tail")
        ax.axvline(100 * summary["lgd_tail_hf1"], color=color, lw=1.6)
        for bound in ("lgd_tail_hf1_ci_low", "lgd_tail_hf1_ci_high"):
            ax.axvline(100 * summary[bound], color=color, ls="--", lw=1.1)
        ax.set(
            title=(
                f"{scenario_key}: mean LGD over the tail {summary['lgd_tail_hf1']:.2%} "
                f"[{summary['lgd_tail_hf1_ci_low']:.2%}; {summary['lgd_tail_hf1_ci_high']:.2%}]"
            ),
            xlabel="LGD at HF = 1 (%)", ylabel="Bootstrap replicates",
        )
        ax.legend(fontsize=8)
    fig.suptitle(f"Bootstrap of the plug-in and tail-averaged LGD ({symbol}, ES {CONFIDENCE_LEVEL}, h = 1, B = {N_BOOTSTRAP_ES})", fontsize=13, y=1.03)
    fig.tight_layout()
    plt.show()


plot_lgd_bootstrap(FIGURE_SYMBOL)


# %% [markdown]
# **How to read the three severities (Sections 17-19).** The LGD of a liquidated position is a stop-loss on the price shock, and the three measures differ in the shock that goes into it: LGD1 evaluates it at the mean tail shock (Section 17), LGD2 averages it over the unconditional tail (Section 18) and LGD3 over the GARCH-EVT conditional tail (Section 19). LGD1 is the reference that shows what the non-linearity does; LGD2 is the unconditional comparison; LGD3 is the main specification, because it sets the level of the shock with the volatility forecast for the day after $t$. All three are a **conservative tail severity** under explicit assumptions (a stylised liquidation that starts from $HF = 1$, a full one-day price move, comonotonic assets), not the expected loss conditional on the liquidation event; Section 19.10 explores that alternative with the observed liquidations. The reason to prefer LGD3 is economic and statistical (the convexity of the payoff and a risk level that follows the volatility), not that another specification happens to give a positive loss. Known limitation: part of the daily fall may have caused the crossing of $HF = 1$ and is applied again from $HF = 1$.
#
# **UNI.** In the UNI residuals no threshold of the band gives a positive shape in the baseline and stress fits (the flattest point of the band is retained and $\hat\xi < 0$, a boundary parameter with a bounded tail), and its losses show no volatility clustering (Section 19.1), so its $\sigma_{t+1}$ is the least reliable of the four assets. Both the boundary parameter and the specification of the variance are limitations of the UNI results. Section 19.11 refits UNI with an asymmetric (GJR) variance as a sensitivity: in the baseline the asymmetry parameter cannot be told apart from zero (95% interval $[-0.47; 0.01]$), and in the stress scenario its interval only just excludes zero ($[-0.56; -0.002]$), with the estimate on the constraint $\alpha + \gamma \ge 0$; the baseline LGD3 of UNI is small (0.43%) and depends on the variance specification (0.00% under the GJR), and no explanation of it by a particular price episode, such as the rise of 2024-02-23, is supported by that comparison.

# %% [markdown]
# ## 19. GARCH-EVT: conditional tail of the one-day loss (McNeil and Frey, 2000)
#
# **Why a conditional model.** Sections 4-12 fit the POT/GPD model to the raw log-losses, which assumes that the 730 losses are i.i.d. Daily crypto losses show volatility clustering, so the unconditional ES is an average over the volatility regimes of the window: it does not react to the volatility on the valuation date, the two windows overlap by about 19 months, and the stress ES can come out below the baseline one (Section 14). The two-stage GARCH-EVT model of McNeil and Frey (2000) keeps the long history only for the parameters and the **shape** of the tail; the **level** of the risk measure is set by the volatility forecast for the day after $t$. The model is fitted on the same 730 losses of Section 3, for every asset and scenario (8 fits).
#
# **Model.** With $X_t$ the daily log-loss,
#
# $$
# X_t = \mu_t + \sigma_t Z_t, \qquad \sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2, \qquad \varepsilon_t = X_t - \mu_t, \qquad Z_t \text{ i.i.d.},\ \mathbb{E}[Z_t] = 0,\ \mathrm{Var}(Z_t) = 1 .
# $$
#
# The base specification has a constant mean, $\mu_t = \mu$; an AR(1) mean, $\mu_t = \varphi X_{t-1}$, is only a robustness check for the assets where the Ljung-Box test on $X_t$ rejects (Section 19.5). $\alpha + \beta$ is the total persistence, a volatility shock has half-life $\ln 0.5 / \ln(\alpha + \beta)$ days and $\sigma^2$ reverts to the long-run variance $\omega / (1 - \alpha - \beta)$.
#
# **Notation.** In Sections 4-18 $\sigma$ is the GPD scale. Here $\sigma_t$ is the **GARCH conditional volatility**, and the GPD scale of the standardised residuals is called $b$ (in the code, `fit.sigma` of the residual `TailModel`); $u_Z$ is the threshold on the residuals and $\zeta_Z = N_u / n$ the share of exceedances. The subscript $t + 1$ always denotes the day after the information set (see Timing below).
#
# **Stationarity and estimation.** Strict stationarity requires $\mathbb{E}[\ln(\beta + \alpha Z^2)] < 0$; since the logarithm is concave and $\mathbb{E}[Z^2] = 1$, Jensen gives $\mathbb{E}[\ln(\beta + \alpha Z^2)] \le \ln(\alpha + \beta)$, so $\alpha + \beta < 1$ is sufficient (and it makes the marginal variance finite); it is asserted on every fit. The parameters are estimated by **quasi-maximum likelihood** with the Gaussian log-likelihood $\ell(\theta) = -\tfrac12 \sum_t [\ln \sigma_t^2 + \varepsilon_t^2 / \sigma_t^2]$ (`arch`, `dist="normal"`). $Z$ is not assumed normal: the QML estimator is consistent and asymptotically normal anyway (Gouriéroux, 1997), and the standard errors reported are the robust ones (Bollerslev-Wooldridge), which do not rely on normality. Normality is used only to estimate the volatility; the tail of $Z$ is modelled with EVT. The fit uses $100\,X_t$ because `arch` converges better on that scale; $\mu$, $\omega$ and their standard errors are reported in that scale (percent, $\omega$ in percent$^2$), while the volatility, the mean forecast and every risk measure are rescaled to daily log-loss units (decimals).
#
# **Two stages.** Stage 1 fits the GARCH and standardises the losses, $\hat z_t = (x_t - \hat\mu_t) / \hat\sigma_t$. Stage 2 fits a GPD to the excesses of $\hat z$ over $u_Z$ with the rule of Section 6 (same band, minimum number of exceedances and stability criterion). For $q > 1 - \zeta_Z$ (the closed forms of Section 11 applied to the residuals):
#
# $$
# z_q = u_Z + \frac{b}{\xi}\Big[\Big(\frac{1-q}{\zeta_Z}\Big)^{-\xi} - 1\Big], \qquad ES_q(Z) = \frac{z_q}{1-\xi} + \frac{b - \xi u_Z}{1-\xi} \quad (\xi < 1),
# $$
#
# and the conditional risk measures of the day after $t$ are
#
# $$
# VaR_{q,t+1} = \mu_{t+1} + \sigma_{t+1} z_q, \qquad ES_{q,t+1} = \mu_{t+1} + \sigma_{t+1}\, ES_q(Z).
# $$
#
# The POT assumption (i.i.d. excesses) is far more credible for the residuals than for the raw losses (McNeil and Frey, 2000, p. 9).
#
# **Conditional price shock and comonotonic nodes.** As in Section 18 all the assets sit at the same quantile $u$ of their own distribution. The conditional price shock at quantile $u$ is $s(u) = 1 - \exp\{-[\mu_{t+1} + \sigma_{t+1}\, z(u)]\}$, with $z(u) = u_Z + \frac{b}{\xi}[((1-u)/\zeta_Z)^{-\xi} - 1]$ the residual quantile, and the conditional ES price shock is the mean of $s(u)$ over the tail nodes of Section 18. It is compared with the unconditional ES price shock of Section 11 and with the break-evens of Section 16.
#
# **Timing (no look-ahead).** The window of Section 3 holds the 730 losses dated $t - 730, \dots, t - 1$; the last one is the return that **closes at 00:00 UTC of $t$**, the information set. `res.forecast(horizon=1)` returns the mean and variance of the next loss in the series, the candle dated $t$ (24 hours starting at the valuation instant): this is the day after the information set, the "$t + 1$" of the formulas, and the loss that the risk measures describe. The candle dated $t$ is never an input: in the stress scenario the crash of 5 August 2024 belongs to it, so it is the event to be forecast and not part of the estimation.
#
# **Uncertainty and backtest.** Sections 19.1-19.6 report point estimates. Section 19.7 quantifies their estimation uncertainty: the bootstrap of the excesses of Section 12 ignores the uncertainty of the GARCH parameters (it is kept as the lower bound), so the interval to use is the parametric bootstrap of both stages, which re-estimates the GARCH and filters the observed series with the replicate parameters. Section 19.8 backtests the one-day $VaR$ of the unconditional EVT, GARCH-normal and GARCH-EVT models (Kupiec, Christoffersen and the exceedance-residual test of the ES).

# %% [markdown]
# ### 19.1 Volatility clustering: ACF and Ljung-Box of $X_t$ and $X_t^2$
#
# The empirical justification of the GARCH is that the losses are (almost) serially uncorrelated while their squares are not (McNeil and Frey, 2000, Figure 2). The figures show the autocorrelation function of $X_t$ and $X_t^2$ up to 20 lags with the 95% white-noise band $\pm 1.96/\sqrt{n}$; the table reports the Ljung-Box statistic and p-value at 10 and 20 lags (`statsmodels.stats.diagnostic.acorr_ljungbox`). A p-value below 5% is shown in bold red. What is expected: flat ACF of $X_t$ (no rejection) and a significant ACF of $X_t^2$ (rejection).

# %%
GARCH_SCALE: float = 100.0  # arch converges better on returns in percent: the GARCH is fitted on 100 * x
DAYS_PER_YEAR: int = 365  # crypto trades every calendar day
ACF_LAGS: int = 20
LJUNG_BOX_LAGS: tuple[int, ...] = (10, 20)
ARCH_LM_LAGS: int = 10
TEST_LEVEL: float = 1.0 - CI_LEVEL  # 5%, the level of every test of this section
GARCH_THRESHOLD_OVERRIDES: dict[tuple[str, str], float] = {}  # manual u_Z quantiles for the residuals, as THRESHOLD_OVERRIDES


def ljung_box(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Ljung-Box statistic and p-value at every lag of LJUNG_BOX_LAGS, as ``{prefix}_lb{lag}`` and ``{prefix}_p{lag}``."""
    result = acorr_ljungbox(np.asarray(values, dtype=float), lags=list(LJUNG_BOX_LAGS), return_df=True)
    row: dict[str, float] = {}
    for lag in LJUNG_BOX_LAGS:
        row[f"{prefix}_lb{lag}"] = float(result.loc[lag, "lb_stat"])
        row[f"{prefix}_p{lag}"] = float(result.loc[lag, "lb_pvalue"])
    return row


def highlight_rejections(value: float) -> str:
    """CSS for a p-value that rejects its null at TEST_LEVEL."""
    return "font-weight: bold; color: #b30000" if value < TEST_LEVEL else ""


def plot_acf_panels(scenario_key: str) -> None:
    """ACF of X_t and X_t^2 (ACF_LAGS lags, 95% white-noise band) of the four assets of one scenario."""
    fig, axes = plt.subplots(len(ASSETS), 2, figsize=(12, 2.6 * len(ASSETS)))
    color = SCENARIO_COLORS[scenario_key]
    lags = np.arange(1, ACF_LAGS + 1)
    for row, asset in enumerate(ASSETS):
        x = losses[scenario_key][asset].to_numpy()
        for col, (values, label) in enumerate(((x, "$X_t$"), (x**2, "$X_t^2$"))):
            ax = axes[row, col]
            band = Z_CRIT / np.sqrt(values.size)
            ax.bar(lags, acf(values, nlags=ACF_LAGS, fft=False)[1:], width=0.6, color=color, alpha=0.85)
            ax.axhline(band, color="black", ls="--", lw=0.9)
            ax.axhline(-band, color="black", ls="--", lw=0.9)
            ax.axhline(0.0, color="dimgrey", lw=0.8)
            ax.set(title=f"{asset}: ACF of {label}", xlabel="Lag (days)", ylabel="Autocorrelation", xticks=list(range(0, ACF_LAGS + 1, 5)))
    fig.suptitle(f"Autocorrelation of the daily loss and of its square - {scenario_key} scenario (dashed: 95% band)", fontsize=14, y=1.005)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_acf_panels(scenario_key)

clustering_df = pd.DataFrame(
    [
        {"scenario": scenario_key, "asset": asset, **ljung_box(loss.to_numpy(), "x"), **ljung_box(loss.to_numpy() ** 2, "x2")}
        for scenario_key, by_asset in losses.items()
        for asset, loss in by_asset.items()
    ]
).set_index(["scenario", "asset"])
clustering_p_columns = [f"{prefix}_p{lag}" for prefix in ("x", "x2") for lag in LJUNG_BOX_LAGS]
display(
    clustering_df.style.format(precision=4)
    .map(highlight_rejections, subset=clustering_p_columns)
    .set_caption("Ljung-Box test on the loss (x) and on its square (x2) at 10 and 20 lags (bold red: rejects no autocorrelation at 5%)")
)

reject_x = clustering_df[[f"x_p{lag}" for lag in LJUNG_BOX_LAGS]].lt(TEST_LEVEL).any(axis=1)
reject_x2 = clustering_df[[f"x2_p{lag}" for lag in LJUNG_BOX_LAGS]].lt(TEST_LEVEL).any(axis=1)
print(f"Ljung-Box on X rejects at {TEST_LEVEL:.0%} in {int(reject_x.sum())}/{len(reject_x)} series: {[k for k, v in reject_x.items() if v]}")
print(f"Ljung-Box on X^2 rejects at {TEST_LEVEL:.0%} in {int(reject_x2.sum())}/{len(reject_x2)} series; no volatility clustering detected in: {[k for k, v in reject_x2.items() if not v]}")


# %% [markdown]
# ### 19.2 GARCH(1,1) by quasi-maximum likelihood
#
# `arch_model(100 * x, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")` with the default robust covariance. The table reports $\mu$, $\omega$, $\alpha$, $\beta$ with their robust standard errors (estimation scale, see above), the persistence $\alpha + \beta$ (asserted $< 1$), the half-life, the annualised long-run volatility $\sqrt{365\,\omega/(1 - \alpha - \beta)}/100$ and the one-step-ahead forecast: $\sigma_{t+1}$ (daily, decimal), its ratio to the daily long-run volatility $\sigma_{LR} = \sqrt{\omega/(1-\alpha-\beta)}/100$ and $\mu_{t+1}$.
#
# **Timing.** The forecast of `res.forecast(horizon=1)` is made with the last observation of the window, the loss dated $t - 1$ (the return that closes at 00:00 UTC of $t$); it is the forecast for the candle dated $t$, the day after the information set. The cell checks that the forecast originates at that date. A ratio $\sigma_{t+1} / \sigma_{LR}$ above 1 means that the valuation date is a higher-volatility moment than the average of the window, and below 1 a calmer one. If the Ljung-Box test on $X_t$ rejects for an asset, the AR(1) mean is fitted as a robustness check (Section 19.5).

# %%
@dataclass(frozen=True)
class GarchFit:
    """GARCH(1,1) QML fit of the daily loss of one asset in one scenario (estimation scale: 100 * x)."""

    scenario: str
    asset: str
    mean_model: str  # "Constant" or "AR" (AR(1))
    params: pd.Series  # estimation scale (percent; omega in percent^2)
    std_err: pd.Series  # robust (Bollerslev-Wooldridge) standard errors
    p_values: pd.Series
    z: pd.Series  # standardised residuals (z_t = (x_t - mu_t) / sigma_t)
    cond_vol: pd.Series  # sigma_t in the estimation scale
    mu_next: float  # one-step-ahead mean, daily log-loss units (the candle dated t)
    sigma_next: float  # one-step-ahead volatility, daily log-loss units (the candle dated t)
    log_likelihood: float

    @property
    def omega(self) -> float:
        return float(self.params["omega"])

    @property
    def alpha(self) -> float:
        return float(self.params["alpha[1]"])

    @property
    def beta(self) -> float:
        return float(self.params["beta[1]"])

    @property
    def persistence(self) -> float:
        """alpha + beta; below 1 is sufficient for strict stationarity (Jensen)."""
        return self.alpha + self.beta

    @property
    def half_life_days(self) -> float:
        """Half-life of a volatility shock, ln 0.5 / ln(alpha + beta)."""
        return float(np.log(0.5) / np.log(self.persistence))

    @property
    def sigma_lr_daily(self) -> float:
        """Long-run daily volatility sqrt(omega / (1 - alpha - beta)) in log-loss units."""
        return float(np.sqrt(self.omega / (1.0 - self.persistence)) / GARCH_SCALE)

    @property
    def sigma_lr_annual(self) -> float:
        """Annualised long-run volatility sqrt(365 * omega / (1 - alpha - beta)) / 100."""
        return float(np.sqrt(DAYS_PER_YEAR * self.omega / (1.0 - self.persistence)) / GARCH_SCALE)

    @property
    def sigma_ratio(self) -> float:
        """sigma_{t+1} over the daily long-run volatility."""
        return self.sigma_next / self.sigma_lr_daily


def fit_garch(x: pd.Series, scenario_key: str, asset: str, mean_model: str = "Constant") -> GarchFit:
    """Fit a GARCH(1,1) with normal QML and one-step-ahead forecast on the loss series x.

    Args:
        x: Daily log-losses (decimals), indexed by candle date.
        scenario_key: Scenario label.
        asset: Asset label (names the residual series).
        mean_model: ``"Constant"`` (base) or ``"AR"`` (AR(1) mean, robustness only).

    Raises:
        RuntimeError: If the optimizer does not converge.
        ValueError: If arch rescaled the data or the forecast does not originate at the last observation.
    """
    model = arch_model((GARCH_SCALE * x).rename("y"), mean=mean_model, lags=1 if mean_model == "AR" else 0, vol="GARCH", p=1, q=1, dist="normal")
    result = model.fit(disp="off")
    if result.convergence_flag != 0:
        raise RuntimeError(f"[{scenario_key}] {asset}: GARCH optimizer did not converge (flag {result.convergence_flag})")
    if result.scale != 1.0:
        raise ValueError(f"[{scenario_key}] {asset}: arch rescaled the data by {result.scale}; the unit conversions assume none")
    forecast = result.forecast(horizon=1)
    if forecast.variance.index[-1] != x.index[-1]:
        raise ValueError(f"[{scenario_key}] {asset}: the forecast originates at {forecast.variance.index[-1]}, not at the last loss {x.index[-1]}")
    return GarchFit(
        scenario=scenario_key,
        asset=asset,
        mean_model=mean_model,
        params=result.params,
        std_err=result.std_err,
        p_values=result.pvalues,
        z=result.std_resid.dropna().rename(asset),
        cond_vol=result.conditional_volatility,
        mu_next=float(forecast.mean.iloc[-1, 0]) / GARCH_SCALE,
        sigma_next=float(np.sqrt(forecast.variance.iloc[-1, 0])) / GARCH_SCALE,
        log_likelihood=float(result.loglikelihood),
    )


garch_fits: dict[str, dict[str, GarchFit]] = {scenario_key: {} for scenario_key in SCENARIOS}
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        garch_fit = fit_garch(losses[scenario_key][asset], scenario_key, asset)
        if not garch_fit.persistence < 1.0:
            raise ValueError(f"[{scenario_key}] {asset}: alpha + beta = {garch_fit.persistence:.4f} >= 1 (not covariance stationary)")
        if garch_fit.z.size != losses[scenario_key][asset].size:
            raise ValueError(f"[{scenario_key}] {asset}: the residual series lost observations")
        if min(garch_fit.alpha, garch_fit.beta) < 1e-4:
            logger.warning(
                "[%s] %s: alpha = %.4f, beta = %.4f at the boundary; the data show little volatility clustering",
                scenario_key, asset, garch_fit.alpha, garch_fit.beta,
            )
        garch_fits[scenario_key][asset] = garch_fit

garch_params_df = pd.DataFrame(
    [
        {
            "scenario": scenario_key,
            "asset": asset,
            "mu": fit.params["mu"], "mu_se": fit.std_err["mu"],
            "omega": fit.omega, "omega_se": fit.std_err["omega"],
            "alpha": fit.alpha, "alpha_se": fit.std_err["alpha[1]"],
            "beta": fit.beta, "beta_se": fit.std_err["beta[1]"],
            "persistence": fit.persistence,
            "half_life_days": fit.half_life_days,
            "sigma_lr_annual": fit.sigma_lr_annual,
            "sigma_lr_daily": fit.sigma_lr_daily,
            "sigma_next": fit.sigma_next,
            "sigma_ratio": fit.sigma_ratio,
            "mu_next": fit.mu_next,
        }
        for scenario_key, by_asset in garch_fits.items()
        for asset, fit in by_asset.items()
    ]
).set_index(["scenario", "asset"])

display(
    garch_params_df.style.format(precision=4)
    .format({"half_life_days": "{:.1f}", "sigma_lr_annual": "{:.1%}", "sigma_ratio": "{:.2f}", "mu_next": "{:.5f}"})
    .set_caption(
        "GARCH(1,1) QML with robust standard errors (mu, omega in the 100 * x scale; sigma_lr_annual = sqrt(365 omega / (1 - alpha - beta)) / 100; "
        "sigma_next, mu_next: forecast for the candle dated t, daily log-loss units)"
    )
)
print(f"alpha + beta < 1 in {sum(fit.persistence < 1.0 for by_asset in garch_fits.values() for fit in by_asset.values())}/{len(garch_params_df)} fits")


# %%
def plot_conditional_volatility() -> None:
    """Annualised GARCH conditional volatility of each asset in both scenarios, the long-run level and sigma_{t+1} at t."""
    annualise = np.sqrt(DAYS_PER_YEAR) / GARCH_SCALE
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, asset in zip(axes.flat, ASSETS):
        for scenario_key in SCENARIOS:
            fit = garch_fits[scenario_key][asset]
            color = SCENARIO_COLORS[scenario_key]
            ax.plot(fit.cond_vol.index, fit.cond_vol * annualise, color=color, lw=1.0, alpha=0.85, label=f"{scenario_key}: $\\sigma_t$")
            ax.axhline(fit.sigma_lr_annual, color=color, ls="--", lw=0.9)
            ax.scatter(
                [pd.Timestamp(VALUATION_DATES[scenario_key])], [fit.sigma_next * np.sqrt(DAYS_PER_YEAR)], color=color, marker="*", s=170,
                edgecolor="black", zorder=5, label=f"{scenario_key}: $\\sigma_{{t+1}}$ = {fit.sigma_ratio:.2f} x long run (dashed)",
            )
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(title=asset, ylabel="Annualised volatility")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("GARCH(1,1) conditional volatility, long-run level and one-step-ahead forecast at t", fontsize=14, y=1.01)
    fig.tight_layout()
    plt.show()


plot_conditional_volatility()


# %% [markdown]
# ### 19.3 Residual diagnostics
#
# If the GARCH is well specified the standardised residuals $\hat z_t$ are i.i.d. with mean 0 and variance 1. The table reports their mean, variance, skewness and excess kurtosis, the Ljung-Box test on $\hat z$ (remaining serial correlation in the mean) and on $\hat z^2$ (remaining conditional heteroskedasticity) at 10 and 20 lags, and Engle's ARCH-LM test with 10 lags (`statsmodels.stats.diagnostic.het_arch`); p-values below 5% are in bold red. If $\hat z^2$ remained autocorrelated, GARCH(1,1) would not be enough (a GJR or EGARCH variance would be the next step). The Q-Q plots compare $\hat z$ with the normal quantiles: points above the 45° line on the right show a heavier upper tail than the normal, which is what the GPD of Section 19.4 models.

# %%
def residual_diagnostics(z: pd.Series) -> dict[str, float]:
    """Moments, Ljung-Box on z and z^2 and ARCH-LM of the standardised residuals."""
    values = z.to_numpy()
    lm_statistic, lm_pvalue, _, _ = het_arch(values, nlags=ARCH_LM_LAGS, result_object=False)
    return {
        "z_mean": float(values.mean()),
        "z_var": float(values.var(ddof=1)),
        "z_skew": float(stats.skew(values, bias=False)),
        "z_excess_kurtosis": float(stats.kurtosis(values, fisher=True, bias=False)),
        **ljung_box(values, "z"),
        **ljung_box(values**2, "z2"),
        "arch_lm_stat": float(lm_statistic),
        "arch_lm_p": float(lm_pvalue),
    }


garch_diagnostics_df = pd.DataFrame(
    [
        {"scenario": scenario_key, "asset": asset, **residual_diagnostics(fit.z)}
        for scenario_key, by_asset in garch_fits.items()
        for asset, fit in by_asset.items()
    ]
).set_index(["scenario", "asset"])
diagnostic_p_columns = [f"{prefix}_p{lag}" for prefix in ("z", "z2") for lag in LJUNG_BOX_LAGS] + ["arch_lm_p"]
display(
    garch_diagnostics_df.style.format(precision=4)
    .map(highlight_rejections, subset=diagnostic_p_columns)
    .set_caption("Standardised residuals: moments, Ljung-Box on z and z^2 (10, 20 lags) and ARCH-LM (10 lags); bold red: rejects at 5%")
)

for column, meaning in (
    ("z", "serial correlation remains in the residuals (mean dynamics)"),
    ("z2", "conditional heteroskedasticity remains (GARCH(1,1) not enough)"),
):
    rejected = garch_diagnostics_df[[f"{column}_p{lag}" for lag in LJUNG_BOX_LAGS]].lt(TEST_LEVEL).any(axis=1)
    print(f"Ljung-Box on {column}: rejects at {TEST_LEVEL:.0%} in {int(rejected.sum())}/{len(rejected)} fits {[k for k, v in rejected.items() if v]} -> {meaning}")
lm_rejected = garch_diagnostics_df["arch_lm_p"] < TEST_LEVEL
print(f"ARCH-LM ({ARCH_LM_LAGS} lags): rejects at {TEST_LEVEL:.0%} in {int(lm_rejected.sum())}/{len(lm_rejected)} fits {[k for k, v in lm_rejected.items() if v]}")


# %%
def plot_residual_normal_qq(scenario_key: str) -> None:
    """Q-Q plot of the standardised residuals against the standard normal for the four assets of one scenario."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    color = SCENARIO_COLORS[scenario_key]
    for ax, asset in zip(axes.flat, ASSETS):
        ordered = np.sort(garch_fits[scenario_key][asset].z.to_numpy())
        theoretical = stats.norm.ppf((np.arange(1, ordered.size + 1) - 0.5) / ordered.size)
        limit = 1.05 * max(np.abs(ordered).max(), np.abs(theoretical).max())
        ax.scatter(theoretical, ordered, s=14, color=color, alpha=0.8, edgecolor="white", linewidth=0.3)
        ax.plot([-limit, limit], [-limit, limit], color="black", ls="--", lw=1)
        diagnostics = garch_diagnostics_df.loc[(scenario_key, asset)]
        ax.text(
            0.04, 0.96, f"skewness = {diagnostics['z_skew']:.2f}\nexcess kurtosis = {diagnostics['z_excess_kurtosis']:.2f}",
            transform=ax.transAxes, va="top", fontsize=10, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), title=asset, xlabel="Normal quantile", ylabel="Standardised residual (ordered)")
    fig.suptitle(f"Q-Q plot of the GARCH standardised residuals against the normal - {scenario_key} scenario", fontsize=15, y=1.01)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_residual_normal_qq(scenario_key)


# %% [markdown]
# ### 19.4 POT/GPD on the upper tail of the residuals
#
# The machinery of Sections 4-10 is applied to $\hat z$ instead of $x$ (the upper tail of $\hat z$ corresponds to the losses): the same grids, the same threshold rule (85th-99th percentile band, at least 30 exceedances, flattest $\hat\xi$ among the candidates with $\hat\xi > 0$), `fit_gpd`, the mean residual life, parameter stability and Q-Q plots of Sections 7-8 and 10, and the Anderson-Darling test with a parametric-bootstrap p-value (new random stream `garch_anderson_darling`, appended to `RNG_STAGES` so that the existing streams do not change). The result is $u_Z$, the GPD $(\hat\xi, b)$ and $\zeta_Z = N_u / n$ of each residual series; $\hat\xi \ge 1$ raises an error (infinite ES) and $\hat\xi \le 0$ is logged.

# %%
def fit_residual_tail(z: pd.Series, scenario_key: str, asset: str, stability: pd.DataFrame | None = None) -> TailModel:
    """Select u_Z with the rule of Section 6 and fit the GPD (xi, b) to the excesses of the standardised residuals.

    Raises:
        RuntimeError: If the GPD MLE fails.
        ValueError: If the fit has xi >= 1 (infinite mean).
    """
    if stability is None:
        stability = parameter_stability(z, STABILITY_QUANTILE_GRID)
    selection = select_threshold(
        loss=z,
        stability=stability,
        band=THRESHOLD_BAND,
        window=STABILITY_WINDOW,
        min_exceedances=MIN_EXCEEDANCES,
        override_quantile=GARCH_THRESHOLD_OVERRIDES.get((scenario_key, asset)),
    )
    excesses = get_exceedances(z, selection.threshold)
    fit = fit_gpd(excesses.to_numpy())
    if fit is None:
        raise RuntimeError(f"[{scenario_key}] {asset}: GPD MLE failed on the residuals at u_Z = {selection.threshold:.5f}")
    if fit.xi >= 1.0:
        raise ValueError(f"[{scenario_key}] {asset}: xi = {fit.xi:.3f} >= 1 on the residuals implies an infinite mean; ES is undefined")
    return TailModel(scenario_key, asset, z.size, selection, excesses, fit)


garch_mrl_tables: dict[str, dict[str, pd.DataFrame]] = {scenario_key: {} for scenario_key in SCENARIOS}
garch_stability_tables: dict[str, dict[str, pd.DataFrame]] = {scenario_key: {} for scenario_key in SCENARIOS}
garch_threshold_selections: dict[str, dict[str, ThresholdSelection]] = {scenario_key: {} for scenario_key in SCENARIOS}
garch_tail_models: dict[str, dict[str, TailModel]] = {scenario_key: {} for scenario_key in SCENARIOS}
garch_residuals: dict[str, dict[str, pd.Series]] = {
    scenario_key: {asset: fit.z for asset, fit in by_asset.items()} for scenario_key, by_asset in garch_fits.items()
}
garch_gpd_rows: list[dict[str, object]] = []

for scenario_key in SCENARIOS:
    for asset in ASSETS:
        z = garch_residuals[scenario_key][asset]
        garch_mrl_tables[scenario_key][asset] = mean_residual_life(z, MRL_QUANTILE_GRID)
        garch_stability_tables[scenario_key][asset] = parameter_stability(z, STABILITY_QUANTILE_GRID)
        tail_model = fit_residual_tail(z, scenario_key, asset, garch_stability_tables[scenario_key][asset])
        garch_tail_models[scenario_key][asset] = tail_model
        garch_threshold_selections[scenario_key][asset] = tail_model.selection

        if tail_model.selection.method == "stability_fallback_xi_nonpositive":
            logger.warning("[%s] %s: no residual threshold yields xi > 0; flattest band point retained", scenario_key, asset)
        if tail_model.fit.xi <= 0:
            logger.warning("[%s] %s: residual GPD has xi = %.4f <= 0", scenario_key, asset, tail_model.fit.xi)

        garch_cov = gpd_asymptotic_cov(tail_model.fit)
        _, xi_lrt_pvalue = xi_zero_lrt(tail_model.excesses.to_numpy(), tail_model.fit)
        garch_gpd_rows.append(
            {
                "scenario": scenario_key,
                "asset": asset,
                "threshold_quantile": tail_model.selection.quantile,
                "u_z": tail_model.selection.threshold,
                "n_exc_z": tail_model.fit.n_exceedances,
                "zeta_z": tail_model.zeta_u,
                "xi_z": tail_model.fit.xi,
                "xi_z_se": float(np.sqrt(garch_cov[0, 0])),
                "xi_z_lrt_pvalue": xi_lrt_pvalue,
                "b_z": tail_model.fit.sigma,
                "selection_method": tail_model.selection.method,
                **anderson_darling_test(
                    tail_model.excesses.to_numpy(), tail_model.fit, N_BOOTSTRAP_AD, make_rng(scenario_key, asset, "garch_anderson_darling")
                ),
            }
        )

garch_gpd_df = pd.DataFrame(garch_gpd_rows).set_index(["scenario", "asset"])
garch_gpd_df = garch_gpd_df.rename(columns={"ad_statistic": "ad_stat_z", "ad_pvalue": "ad_pvalue_z"})
garch_gpd_df["gpd_not_rejected"] = garch_gpd_df["ad_pvalue_z"] >= TEST_LEVEL
for (scenario_key, asset), row in garch_gpd_df.iterrows():
    if not row["gpd_not_rejected"]:
        logger.warning("[%s] %s: Anderson-Darling rejects the GPD on the residuals at 5%% (p = %.3f)", scenario_key, asset, row["ad_pvalue_z"])

display(
    garch_gpd_df.drop(columns=["ad_critical_5pct", "ad_n_valid"])
    .style.format(precision=4)
    .format({"threshold_quantile": "{:.3f}", "n_exc_z": "{:.0f}"})
    .set_caption("GPD fit on the upper tail of the standardised residuals (u_Z, xi, b, zeta_Z) and Anderson-Darling test (parametric bootstrap)")
)
print(
    f"Residual GPD: xi > 0 in {int((garch_gpd_df['xi_z'] > 0).sum())}/{len(garch_gpd_df)} fits; "
    f"Anderson-Darling does not reject at {TEST_LEVEL:.0%} in {int(garch_gpd_df['gpd_not_rejected'].sum())}/{len(garch_gpd_df)}"
)

for scenario_key in SCENARIOS:
    plot_mean_residual_life(
        scenario_key, tables=garch_mrl_tables, selections=garch_threshold_selections, series=garch_residuals,
        title="Mean Residual Life Plot of the GARCH residuals", xlabel="Threshold $u_Z$ (standardised residual)", threshold_label="u_Z",
    )
for scenario_key in SCENARIOS:
    plot_parameter_stability(
        scenario_key, tables=garch_stability_tables, selections=garch_threshold_selections, series=garch_residuals,
        title="GPD parameter stability of the GARCH residuals", xlabel="Threshold $u_Z$ (standardised residual)", threshold_label="u_Z",
    )
for scenario_key in SCENARIOS:
    plot_gpd_qq(
        scenario_key, models=garch_tail_models, gof=garch_gpd_df.rename(columns={"ad_stat_z": "ad_statistic", "ad_pvalue_z": "ad_pvalue"}),
        title="GPD Q-Q plots of the residual excesses",
    )


# %% [markdown]
# ### 19.5 Conditional VaR and ES at $p$ = 0.99, and the conditional price shock
#
# With $z_q$ and $ES_q(Z)$ from `gpd_value_at_risk` and `gpd_expected_shortfall` applied to the residual GPD, $VaR_{0.99,t+1} = \mu_{t+1} + \sigma_{t+1} z_{0.99}$ and $ES_{0.99,t+1} = \mu_{t+1} + \sigma_{t+1} ES_{0.99}(Z)$ (daily log-loss units). The **conditional ES price shock** is the mean of $1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u)]\}$ over the 1,000 tail nodes $u_j$ of Section 18 (`tail_nodes(0.99)`), with $z(u)$ from `gpd_tail_quantile` on the residual GPD; a numerical integration of the same expectation checks it within `TAIL_NODE_TOLERANCE`. The first table puts baseline and stress side by side, unconditional against conditional: ES (log-loss), ES price shock and $\sigma_{t+1} / \sigma_{LR}$. The second one is the difference stress minus baseline: the unconditional ES orders the scenarios by the overlap of the windows, the conditional one by the volatility on the valuation date (read $\sigma_{t+1} / \sigma_{LR}$ first). The third one, as in Section 17, colours the price shocks that exceed the break-evens of Section 16 (red: above the break-even without bonus; orange: only above the break-even with bonus).

# %%
def conditional_tail_shocks(mu: float, sigma: float, model: TailModel, p: float) -> np.ndarray:
    """Conditional price shock 1 - exp(-(mu + sigma * z(u))) at the tail nodes u_j of level p (z(u): residual GPD quantile)."""
    residual_quantiles = gpd_tail_quantile(model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, tail_nodes(p))
    return -np.expm1(-(mu + sigma * residual_quantiles))


def conditional_price_drop_integral(mu: float, sigma: float, model: TailModel, p: float) -> float:
    """E[1 - exp(-(mu + sigma * Z))| Z > z_p] by numerical integration (the beyond-z_p excess of the residual GPD is GPD(xi, b + xi (z_p - u_Z)))."""
    z_p = gpd_value_at_risk(model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, p)
    beyond_scale = model.fit.sigma + model.fit.xi * (z_p - model.selection.threshold)
    discount = genpareto.expect(lambda y: np.exp(-sigma * y), args=(model.fit.xi,), loc=0.0, scale=beyond_scale)
    return float(1.0 - np.exp(-(mu + sigma * z_p)) * discount)


def conditional_risk(garch: GarchFit, model: TailModel, p: float) -> dict[str, float]:
    """Conditional VaR_p, ES_p (log-loss) and the conditional ES price shock of the day after t.

    Raises:
        ValueError: If the measures are not ordered or the node mean differs from the numerical integral.
    """
    params = (model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, p)
    z_p, es_z = gpd_value_at_risk(*params), gpd_expected_shortfall(*params)
    shocks = conditional_tail_shocks(garch.mu_next, garch.sigma_next, model, p)
    var_cond = garch.mu_next + garch.sigma_next * z_p
    es_cond = garch.mu_next + garch.sigma_next * es_z
    integral = conditional_price_drop_integral(garch.mu_next, garch.sigma_next, model, p)
    key = f"[{model.scenario}] {model.asset}"
    if not (model.selection.threshold < z_p < es_z and var_cond < es_cond):
        raise ValueError(f"{key}: u_Z < z_p < ES_p(Z) and VaR < ES do not hold")
    if abs(shocks.mean() - integral) > TAIL_NODE_TOLERANCE:
        raise ValueError(f"{key}: node mean {shocks.mean():.6f} differs from the numerical integral {integral:.6f}")
    if not 0.0 < shocks.mean() <= -np.expm1(-es_cond) + TAIL_NODE_TOLERANCE:
        raise ValueError(f"{key}: conditional price shock {shocks.mean():.6f} is outside (0, 1 - exp(-ES)] (Jensen)")
    return {
        "z_q": z_p,
        "es_z": es_z,
        "var99_cond": var_cond,
        "es99_cond": es_cond,
        "es99_price_shock_cond": float(shocks.mean()),
        "price_shock_integral": integral,
    }


garch_result_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        fit, tail_model = garch_fits[scenario_key][asset], garch_tail_models[scenario_key][asset]
        garch_result_rows.append(
            {
                "scenario": scenario_key,
                "asset": asset,
                **conditional_risk(fit, tail_model, CONFIDENCE_LEVEL),
                "es99_uncond": risk_df.loc[(scenario_key, asset), "es"],
                "es99_price_shock_uncond": risk_df.loc[(scenario_key, asset), "es_price_drop"],
                "sigma_ratio": fit.sigma_ratio,
            }
        )
garch_results_df = pd.DataFrame(garch_result_rows).set_index(["scenario", "asset"])
print(f"Conditional price shocks: node means reproduce the numerical integral within {TAIL_NODE_TOLERANCE:g} for all {len(garch_results_df)} fits")

GARCH_HEADLINE_LABELS: dict[str, str] = {
    "es99_uncond": "ES unconditional",
    "es99_cond": "ES GARCH-EVT",
    "es99_price_shock_uncond": "Price shock unconditional",
    "es99_price_shock_cond": "Price shock GARCH-EVT",
    "sigma_ratio": "sigma_{t+1} / sigma_LR",
}
display(
    garch_results_df[list(GARCH_HEADLINE_LABELS)].rename(columns=GARCH_HEADLINE_LABELS)
    .style.format(precision=4)
    .format({GARCH_HEADLINE_LABELS["es99_price_shock_uncond"]: "{:.2%}", GARCH_HEADLINE_LABELS["es99_price_shock_cond"]: "{:.2%}", GARCH_HEADLINE_LABELS["sigma_ratio"]: "{:.2f}"})
    .set_caption(f"ES {CONFIDENCE_LEVEL} (daily log-loss) and ES price shock, h = 1: unconditional (Section 11) versus GARCH-EVT, baseline and stress")
)

stress_minus_baseline_df = (
    garch_results_df[list(GARCH_HEADLINE_LABELS)].xs("stress", level="scenario") - garch_results_df[list(GARCH_HEADLINE_LABELS)].xs("baseline", level="scenario")
).rename(columns=GARCH_HEADLINE_LABELS)
display(
    stress_minus_baseline_df.style.format(precision=4)
    .format({GARCH_HEADLINE_LABELS["es99_price_shock_uncond"]: "{:+.2%}", GARCH_HEADLINE_LABELS["es99_price_shock_cond"]: "{:+.2%}"})
    .set_caption("Stress minus baseline: does the ES order the scenarios?")
)
for label, column in (("unconditional", "es99_uncond"), ("GARCH-EVT", "es99_cond")):
    print(f"ES {label}: stress above baseline in {int((stress_minus_baseline_df[GARCH_HEADLINE_LABELS[column]] > 0).sum())}/{len(ASSETS)} assets")


# %%
def garch_comparison_wide_table(scenario_key: str) -> pd.DataFrame:
    """Break-evens and ES price shocks (unconditional, GARCH-EVT) of one scenario, one row per Aave symbol."""
    parameters = breakeven_df.xs(scenario_key, level="scenario").droplevel("asset").reindex(list(AAVE_SYMBOL_TO_ASSET))
    parameters = parameters[["lt", "lb", "breakeven_no_bonus", "breakeven_with_bonus"]]
    parameters.columns = pd.MultiIndex.from_tuples(
        [("Break-even", "LT"), ("Break-even", "LB"), ("Break-even", "no bonus"), ("Break-even", "with bonus")]
    )
    group = f"ES p = {CONFIDENCE_LEVEL:.1%}, h = 1"
    shocks = pd.DataFrame(
        {
            (group, "unconditional"): [garch_results_df.loc[(scenario_key, AAVE_SYMBOL_TO_ASSET[symbol]), "es99_price_shock_uncond"] for symbol in parameters.index],
            (group, "GARCH-EVT"): [garch_results_df.loc[(scenario_key, AAVE_SYMBOL_TO_ASSET[symbol]), "es99_price_shock_cond"] for symbol in parameters.index],
        },
        index=parameters.index,
    )
    return pd.concat([parameters, shocks], axis=1)


for scenario_key in SCENARIOS:
    display(style_comparison(garch_comparison_wide_table(scenario_key), scenario_key))


# %%
def plot_conditional_vs_unconditional() -> None:
    """Baseline versus stress, unconditional versus GARCH-EVT: ES (log-loss), ES price shock against the break-evens, and sigma_{t+1} / sigma_LR."""
    fig, (ax_es, ax_shock, ax_ratio) = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={"width_ratios": [1, 1.1, 0.8]})
    positions = np.arange(len(ASSETS))
    bar_width = 0.2
    layout = (  # (scenario, conditional, offset)
        ("baseline", False, -1.5 * bar_width), ("baseline", True, -0.5 * bar_width),
        ("stress", False, 0.5 * bar_width), ("stress", True, 1.5 * bar_width),
    )
    for ax, (uncond_column, cond_column, ylabel, title) in (
        (ax_es, ("es99_uncond", "es99_cond", f"$ES_{{{CONFIDENCE_LEVEL}}}$ (daily log-loss)", "Expected shortfall")),
        (ax_shock, ("es99_price_shock_uncond", "es99_price_shock_cond", "ES price shock", "ES price shock and break-evens")),
    ):
        for scenario_key, conditional, offset in layout:
            column = cond_column if conditional else uncond_column
            values = [garch_results_df.loc[(scenario_key, asset), column] for asset in ASSETS]
            ax.bar(
                positions + offset, values, bar_width, color=SCENARIO_COLORS[scenario_key], alpha=0.95 if conditional else 0.45,
                hatch=None if conditional else "//", edgecolor="white" if conditional else SCENARIO_COLORS[scenario_key],
                label=f"{scenario_key}, {'GARCH-EVT' if conditional else 'unconditional'}",
            )
        ax.set(xticks=positions, xticklabels=ASSETS, ylabel=ylabel, title=title)
    ax_shock.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    for (scenario_key, asset, symbol), row in breakeven_df.iterrows():
        left, right = (-2 * bar_width, 0.0) if scenario_key == "baseline" else (0.0, 2 * bar_width)
        x_center = ASSETS.index(asset)
        for value, style in ((row["breakeven_with_bonus"], ":"), (row["breakeven_no_bonus"], "-.")):
            ax_shock.hlines(value, x_center + left, x_center + right, color="black", ls=style, lw=1.0 if symbol != "wstETH" else 0.7)
    ax_shock.plot([], [], color="black", ls=":", label="break-even with bonus")
    ax_shock.plot([], [], color="black", ls="-.", label="break-even without bonus")

    for offset, scenario_key in zip((-bar_width, bar_width), SCENARIOS):
        values = [garch_results_df.loc[(scenario_key, asset), "sigma_ratio"] for asset in ASSETS]
        ax_ratio.bar(positions + offset, values, 2 * bar_width * 0.95, color=SCENARIO_COLORS[scenario_key], alpha=0.9, label=scenario_key)
    ax_ratio.axhline(1.0, color="black", lw=1.0)
    ax_ratio.set(xticks=positions, xticklabels=ASSETS, ylabel="$\\sigma_{t+1} / \\sigma_{LR}$", title="Volatility on the valuation date")
    for ax in (ax_es, ax_shock, ax_ratio):
        ax.set_ylim(top=ax.get_ylim()[1] * 1.3)  # headroom for the legend
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Unconditional versus GARCH-EVT ES ({CONFIDENCE_LEVEL}, h = 1): baseline and stress", fontsize=14, y=1.02)
    fig.tight_layout()
    plt.show()


plot_conditional_vs_unconditional()


# %%
# Robustness only: AR(1) mean for the assets where the Ljung-Box test on x rejects at 5% (Section 19.1). The base specification stays the constant mean.
ar1_rows: list[dict[str, object]] = []
for (scenario_key, asset), rejects in reject_x.items():
    if not rejects:
        continue
    ar1_fit = fit_garch(losses[scenario_key][asset], scenario_key, asset, mean_model="AR")
    if not ar1_fit.persistence < 1.0:
        raise ValueError(f"[{scenario_key}] {asset}: AR(1)-GARCH alpha + beta = {ar1_fit.persistence:.4f} >= 1")
    ar1_tail = fit_residual_tail(ar1_fit.z, scenario_key, asset)
    ar1_risk = conditional_risk(ar1_fit, ar1_tail, CONFIDENCE_LEVEL)
    base = garch_results_df.loc[(scenario_key, asset)]
    base_fit = garch_fits[scenario_key][asset]
    ar1_rows.append(
        {
            "scenario": scenario_key,
            "asset": asset,
            "phi": float(ar1_fit.params["y[1]"]),
            "phi_se": float(ar1_fit.std_err["y[1]"]),
            "phi_pvalue": float(ar1_fit.p_values["y[1]"]),
            "persistence_const": base_fit.persistence,
            "persistence_ar1": ar1_fit.persistence,
            "sigma_next_const": base_fit.sigma_next,
            "sigma_next_ar1": ar1_fit.sigma_next,
            "mu_next_const": base_fit.mu_next,
            "mu_next_ar1": ar1_fit.mu_next,
            "es99_cond_const": base["es99_cond"],
            "es99_cond_ar1": ar1_risk["es99_cond"],
            "price_shock_const": base["es99_price_shock_cond"],
            "price_shock_ar1": ar1_risk["es99_price_shock_cond"],
        }
    )
if ar1_rows:
    ar1_df = pd.DataFrame(ar1_rows).set_index(["scenario", "asset"])
    display(
        ar1_df.style.format(precision=4)
        .format({"price_shock_const": "{:.2%}", "price_shock_ar1": "{:.2%}", "mu_next_const": "{:.5f}", "mu_next_ar1": "{:.5f}"})
        .set_caption("Robustness: AR(1) mean in the GARCH where Ljung-Box on x rejects (the base specification is the constant mean)")
    )
else:
    print("Ljung-Box on x does not reject in any series: the AR(1) robustness fit is not needed")


# %% [markdown]
# ### 19.6 Tail nodes and single-asset LGD at $HF_{entry}$ = 1
#
# The conditional tail nodes $s(u_j)$, $j = 1, \dots, 1000$, at $p$ = 0.99, $h$ = 1 are built for every scenario and asset (`garch_tail_node_df`; Section 24.3 appends them to the tail-node export as `method = "garch_evt"`). The table reports, for every collateral symbol, the single-asset LGD at $HF_{entry} = 1$ (`lgd_single_asset_hf1`) in four versions that separate the two Jensen effects and the point-in-time effect:
#
# - **LGD1**: the LGD at the unconditional ES price shock (Section 17);
# - **LGD2**: the unconditional tail-averaged LGD (Section 18; second Jensen);
# - **LGD1-cond**: the LGD at the conditional ES price shock (the point-in-time effect on the plug-in LGD);
# - **LGD3**: the LGD averaged over the conditional nodes (second Jensen on the conditional tail). It is never below LGD1-cond, because the LGD is convex in the shock and the mean of the nodes is the conditional ES price shock.
#
# LGD1 $\to$ LGD2 is the second Jensen inequality in the unconditional model; LGD2 $\to$ LGD3 is the effect of conditioning on the volatility of the valuation date, and LGD1-cond isolates it from the second Jensen. `lgd3_share_beyond_sample` is the part of LGD3 that comes from nodes with $u > 1 - 1/n$, whose return period exceeds the 730 observations of the window (an extrapolation of the residual GPD), computed as in Section 18. The figure shows the tail quantile of the price shock against its return period $1/(1-u)$, unconditional and conditional, with the break-evens.

# %%
garch_tail_node_lookup: dict[tuple[str, str], np.ndarray] = {
    (scenario_key, asset): conditional_tail_shocks(
        garch_fits[scenario_key][asset].mu_next, garch_fits[scenario_key][asset].sigma_next, garch_tail_models[scenario_key][asset], CONFIDENCE_LEVEL
    )
    for scenario_key in SCENARIOS
    for asset in ASSETS
}
GARCH_METHOD: str = "garch_evt"
garch_tail_node_df = pd.concat(
    [
        pd.DataFrame(
            {
                "scenario": scenario_key, "asset": asset, "confidence_level": CONFIDENCE_LEVEL, "horizon_days": 1, "method": GARCH_METHOD,
                "node": np.arange(1, N_TAIL_NODES + 1), "u": tail_nodes(CONFIDENCE_LEVEL), "price_shock": garch_tail_node_lookup[(scenario_key, asset)],
            }
        )
        for scenario_key in SCENARIOS
        for asset in ASSETS
    ],
    ignore_index=True,
)
for (scenario_key, asset), shocks in garch_tail_node_lookup.items():
    if abs(shocks.mean() - garch_results_df.loc[(scenario_key, asset), "es99_price_shock_cond"]) > 1e-12:
        raise ValueError(f"[{scenario_key}] {asset}: node mean differs from es99_price_shock_cond")


def garch_lgd_table() -> pd.DataFrame:
    """LGD1, LGD2, LGD1-cond and LGD3 of every collateral symbol (single asset, HF_entry = 1, p = 0.99, h = 1)."""
    rows: list[dict[str, object]] = []
    for (scenario_key, asset, symbol), parameters in breakeven_df.iterrows():
        lt, lb = parameters["lt"], parameters["lb"]
        shock_cond = float(garch_results_df.loc[(scenario_key, asset), "es99_price_shock_cond"])
        nodes = garch_tail_node_lookup[(scenario_key, asset)]
        lgd_nodes = lgd_single_asset_hf1(nodes, lt, lb)
        lgd1_cond, lgd3 = float(lgd_single_asset_hf1(shock_cond, lt, lb)), float(lgd_nodes.mean())
        if lgd3 < 0.0 or lgd3 < lgd1_cond - 1e-12:
            raise ValueError(f"[{scenario_key}] {symbol}: LGD3 = {lgd3:.6f} is negative or below LGD1-cond = {lgd1_cond:.6f} (Jensen)")
        beyond_sample = 1.0 / (1.0 - tail_nodes(CONFIDENCE_LEVEL)) > losses[scenario_key][asset].size
        rows.append(
            {
                "scenario": scenario_key,
                "aave_symbol": symbol,
                "es_price_shock_uncond": headline_lgd.loc[(scenario_key, symbol), "es_price_shock"],
                "es_price_shock_cond": shock_cond,
                "breakeven_with_bonus": parameters["breakeven_with_bonus"],
                "lgd1": headline_lgd.loc[(scenario_key, symbol), "lgd_hf1"],
                "lgd2": headline_lgd.loc[(scenario_key, symbol), "lgd_tail_hf1"],
                "lgd1_cond": lgd1_cond,
                "lgd3": lgd3,
                "tail_share_above_breakeven_cond": float((lgd_nodes > 0.0).mean()),
                "lgd3_share_beyond_sample": float(lgd_nodes[beyond_sample].sum() / lgd_nodes.sum()) if lgd_nodes.sum() > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index(["scenario", "aave_symbol"])


garch_lgd_df = garch_lgd_table()
display(
    garch_lgd_df.style.format("{:.2%}", na_rep="-")
    .set_caption(f"Single-asset LGD at HF = 1: LGD1 and LGD2 (unconditional) versus LGD1-cond and LGD3 (GARCH-EVT), p = {CONFIDENCE_LEVEL}, h = 1")
)
print("LGD3 >= LGD1-cond and LGD3 >= 0 for all collateral symbols")


# %%
def plot_conditional_tail_nodes() -> None:
    """Tail quantile of the price shock against its return period, unconditional and GARCH-EVT, with the break-evens."""
    return_period = 1.0 / (1.0 - tail_nodes(CONFIDENCE_LEVEL))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, asset in zip(axes.flat, ASSETS):
        for scenario_key in SCENARIOS:
            color = SCENARIO_COLORS[scenario_key]
            ax.plot(return_period, tail_node_lookup[(scenario_key, asset, CONFIDENCE_LEVEL, 1, "closed_form")], color=color, ls="-", lw=1.6, label=f"{scenario_key}, unconditional")
            ax.plot(return_period, garch_tail_node_lookup[(scenario_key, asset)], color=color, ls="--", lw=1.6, label=f"{scenario_key}, GARCH-EVT")
        for symbol in [s for s, a in AAVE_SYMBOL_TO_ASSET.items() if a == asset]:
            for scenario_key in SCENARIOS:
                ax.axhline(
                    breakeven_df.loc[(scenario_key, asset, symbol), "breakeven_with_bonus"], color=SCENARIO_COLORS[scenario_key], ls=":", lw=1.0, alpha=0.9,
                )
        ax.axvline(losses[SCENARIOS[0]][asset].size, color="dimgrey", ls="-.", lw=0.9, label="sample size (730 days)")
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(title=f"{asset} (dotted: break-even with bonus, by scenario)", xlabel="Return period 1/(1-u) (days)", ylabel="Price shock")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Tail quantiles of the one-day price shock, p = {CONFIDENCE_LEVEL}: unconditional versus GARCH-EVT", fontsize=14, y=1.01)
    fig.tight_layout()
    plt.show()


plot_conditional_tail_nodes()


# %% [markdown]
# ### 19.7 Estimation uncertainty of the conditional ES, price shock and LGD3
#
# Sections 19.2-19.6 report point estimates. For every asset and scenario, two 95% percentile intervals at $p$ = 0.99 say how much of the conditional $ES_{0.99,t+1}$, of the conditional ES price shock and of the single-asset LGD3 at $HF_{entry} = 1$ (LT and LB of the reserve named after the asset, `LGD_REFERENCE_SYMBOL`; the LGD3 table also has `wstETH`) is estimation noise:
#
# - **(a) Residual-excess bootstrap** ($B$ = `N_BOOTSTRAP_ES`; the lower bound of the uncertainty). It is the bootstrap of Section 12 applied to the $N_u$ residual excesses: they are resampled with replacement at fixed $u_Z$ and $\zeta_Z$ and the GPD $(\xi, b)$ is refitted, while $\mu_{t+1}$ and $\sigma_{t+1}$ stay at their point estimates. It only carries the uncertainty of the tail shape.
# - **(b) Parametric bootstrap of the two stages** ($B$ = `N_BOOTSTRAP_GARCH` = 200, one GARCH refit per replicate). Each replicate (1) simulates a path of 730 days, after a burn-in of `GARCH_BURN_IN` days, from the fitted GARCH, $x^*_s = \hat\mu + \sigma^*_s z^*_s$, with the variance recursion started at the long-run variance and the innovations $z^*_s$ drawn from the fitted residual distribution: with probability $1 - \hat\zeta_Z$ an observation of the empirical body ($\hat z_t \le u_Z$, resampled with replacement), with probability $\hat\zeta_Z$ the value $u_Z + Y$ with $Y \sim GPD(\hat\xi, \hat b)$; (2) refits the GARCH on $100\,x^*$ with the same `arch` call as Section 19.2, and the residual GPD with the threshold at the **same quantile level** as the original fit (the uncertainty of the threshold is **not** propagated); (3) **filters the observed loss series** with the replicate parameters, which gives $\sigma^*_{t+1}$ and $\mu^*_{t+1}$ (`model.fix(params)` of `arch`, same backcast as the fit); and (4) recomputes ES, price shock and LGD3 with the closed forms of Sections 19.5-19.6 on the replicate $(\mu^*_{t+1}, \sigma^*_{t+1}, u^*_Z, \xi^*, b^*, \zeta^*_Z)$. Step (3) is what lets the interval carry the uncertainty of the **level** of the risk measure (the volatility forecast depends on $\hat\alpha$, $\hat\beta$ and $\hat\omega$), not only that of the tail shape. Fits that do not converge, replicates with $\alpha^* + \beta^* \ge 1$, failed GPD fits and $\xi^* \ge 1$ are counted and dropped.
#
# Both are percentile intervals. Neither propagates the uncertainty of the threshold level, and (b) takes the GARCH(1,1) with i.i.d. innovations as the true model. The last table compares the widths with the unconditional interval of Section 12 (and the LGD2 interval of Section 18); the ES widths are relative (width over the point estimate) because the conditional and unconditional ES are on different levels. The unconditional price-shock interval evaluates the replicates of Section 12 on the tail nodes. A figure compares (a) and (b) for the WETH price shock.

# %%
LGD_REFERENCE_SYMBOL: dict[str, str] = {"ETH": "WETH", "BTC": "WBTC", "UNI": "UNI", "LINK": "LINK"}  # reserve whose LT and LB the per-asset LGD columns use
GARCH_BURN_IN: int = 500  # start-up days of a simulated GARCH path that are discarded
LGD_SYMBOLS: dict[tuple[str, str], dict[str, tuple[float, float]]] = {
    (scenario_key, asset): {
        symbol: (float(breakeven_df.loc[(scenario_key, asset, symbol), "lt"]), float(breakeven_df.loc[(scenario_key, asset, symbol), "lb"]))
        for symbol, symbol_asset in AAVE_SYMBOL_TO_ASSET.items()
        if symbol_asset == asset
    }
    for scenario_key in SCENARIOS
    for asset in ASSETS
}


def conditional_measures(
    mu: float, sigma: float, threshold: float, xi: float, scale: float, zeta: float, p: float, lgd_params: dict[str, tuple[float, float]]
) -> dict[str, float]:
    """Conditional ES_p (log-loss), ES price shock and LGD3 of every symbol for one conditional tail.

    Args:
        mu, sigma: One-step-ahead mean and volatility (daily log-loss units).
        threshold, xi, scale, zeta: Residual GPD (u_Z, xi, b) and exceedance share zeta_Z.
        p: Confidence level.
        lgd_params: ``{symbol: (LT, LB)}``.

    Raises:
        ValueError: If xi >= 1 (infinite ES).
    """
    shocks = -np.expm1(-(mu + sigma * gpd_tail_quantile(threshold, xi, scale, zeta, tail_nodes(p))))
    measures = {
        "es99_cond": float(mu + sigma * gpd_expected_shortfall(threshold, xi, scale, zeta, p)),
        "price_shock_cond": float(shocks.mean()),
    }
    for symbol, (lt, lb) in lgd_params.items():
        measures[f"lgd3_{symbol}"] = float(lgd_single_asset_hf1(shocks, lt, lb).mean())
    return measures


def fit_gpd_at_level(values: np.ndarray, level: float) -> tuple[float, GPDFit | None]:
    """GPD fit to the excesses over the empirical quantile of the given level (the threshold level is fixed, not selected)."""
    threshold = float(np.quantile(values, level))
    return threshold, fit_gpd(values[values > threshold] - threshold)


def filter_forecast(x: pd.Series, params: pd.Series) -> tuple[float, float]:
    """mu_{t+1} and sigma_{t+1} (daily log-loss units) of the constant-mean GARCH(1,1) with GIVEN parameters, filtered over the series x."""
    model = arch_model((GARCH_SCALE * x).rename("y"), mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
    forecast = model.fix(params.to_numpy()).forecast(horizon=1)
    return float(forecast.mean.iloc[-1, 0]) / GARCH_SCALE, float(np.sqrt(forecast.variance.iloc[-1, 0])) / GARCH_SCALE


def gpd_excess_draws(xi: float, scale: float, size: int | tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Draws from GPD(xi, scale) by inversion, y = scale / xi (U^(-xi) - 1) (exponential for xi = 0)."""
    uniform = 1.0 - rng.random(size)  # in (0, 1]
    if abs(xi) < XI_ZERO_TOL:
        return -scale * np.log(uniform)
    return scale / xi * (uniform ** (-xi) - 1.0)


def draw_residual_innovations(garch: GarchFit, model: TailModel, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Innovations from the fitted residual distribution: the empirical body (z <= u_Z) with probability 1 - zeta_Z, u_Z + GPD(xi, b) otherwise."""
    z = garch.z.to_numpy()
    innovations = rng.choice(z[z <= model.selection.threshold], size=shape, replace=True)
    in_tail = rng.random(shape) < model.zeta_u
    innovations[in_tail] = model.selection.threshold + gpd_excess_draws(model.fit.xi, model.fit.sigma, int(in_tail.sum()), rng)
    return innovations


def simulate_garch_paths(garch: GarchFit, innovations: np.ndarray) -> np.ndarray:
    """GARCH(1,1) paths (one per row of ``innovations``) started at the long-run variance, in the estimation scale (100 * x)."""
    mu, omega, alpha, beta = float(garch.params["mu"]), garch.omega, garch.alpha, garch.beta
    n_paths, n_days = innovations.shape
    sigma2 = np.full(n_paths, omega / (1.0 - alpha - beta))
    paths = np.empty((n_paths, n_days))
    for day in range(n_days):
        shock = np.sqrt(sigma2) * innovations[:, day]
        paths[:, day] = mu + shock
        sigma2 = omega + alpha * shock**2 + beta * sigma2
    return paths


def bootstrap_residual_excesses(
    garch: GarchFit, model: TailModel, p: float, n_boot: int, rng: np.random.Generator, lgd_params: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """(a) Residual-excess bootstrap: resample the residual excesses at fixed u_Z and zeta_Z, refit the GPD; mu_{t+1} and sigma_{t+1} stay fixed."""
    excesses = model.excesses.to_numpy()
    records: list[dict[str, object]] = []
    for _ in range(n_boot):
        fit = fit_gpd(rng.choice(excesses, size=excesses.size, replace=True))
        if fit is None or fit.xi >= 1.0:
            records.append({"status": "gpd_failed" if fit is None else "xi_ge_1"})
            continue
        records.append(
            {
                "status": "valid", "xi_z": fit.xi, "b_z": fit.sigma,
                **conditional_measures(garch.mu_next, garch.sigma_next, model.selection.threshold, fit.xi, fit.sigma, model.zeta_u, p, lgd_params),
            }
        )
    return pd.DataFrame(records)


def bootstrap_two_stages(
    garch: GarchFit, model: TailModel, x: pd.Series, p: float, n_boot: int, rng: np.random.Generator, lgd_params: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """(b) Parametric bootstrap of the two stages: simulate, refit the GARCH and the residual GPD, filter the OBSERVED series with the replicate parameters."""
    innovations = draw_residual_innovations(garch, model, (n_boot, GARCH_BURN_IN + x.size), rng)
    paths = simulate_garch_paths(garch, innovations)[:, GARCH_BURN_IN:] / GARCH_SCALE
    records: list[dict[str, object]] = []
    for b in range(n_boot):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # arch warns about convergence and scale on some replicates; the flags are checked in fit_garch
                garch_b = fit_garch(pd.Series(paths[b], index=x.index, name=x.name), model.scenario, model.asset)
        except (RuntimeError, ValueError):
            records.append({"status": "garch_failed"})
            continue
        if not garch_b.persistence < 1.0:
            records.append({"status": "nonstationary"})
            continue
        z_b = garch_b.z.to_numpy()
        threshold_b, gpd_b = fit_gpd_at_level(z_b, model.selection.quantile)
        if gpd_b is None or gpd_b.xi >= 1.0:
            records.append({"status": "gpd_failed" if gpd_b is None else "xi_ge_1"})
            continue
        mu_b, sigma_b = filter_forecast(x, garch_b.params)
        records.append(
            {
                "status": "valid", "alpha": garch_b.alpha, "beta": garch_b.beta, "persistence": garch_b.persistence,
                "sigma_next": sigma_b, "xi_z": gpd_b.xi, "b_z": gpd_b.sigma,
                **conditional_measures(mu_b, sigma_b, threshold_b, gpd_b.xi, gpd_b.sigma, gpd_b.n_exceedances / z_b.size, p, lgd_params),
            }
        )
    return pd.DataFrame(records)


# The filter must reproduce the forecast of the fit, and conditional_measures the point estimates of Sections 19.5-19.6.
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        garch_point, tail_point = garch_fits[scenario_key][asset], garch_tail_models[scenario_key][asset]
        mu_filtered, sigma_filtered = filter_forecast(losses[scenario_key][asset], garch_point.params)
        if not (np.isclose(mu_filtered, garch_point.mu_next, rtol=1e-9, atol=0.0) and np.isclose(sigma_filtered, garch_point.sigma_next, rtol=1e-9, atol=0.0)):
            raise ValueError(
                f"[{scenario_key}] {asset}: the fixed-parameter filter ({mu_filtered:.8f}, {sigma_filtered:.8f}) "
                f"differs from the fit forecast ({garch_point.mu_next:.8f}, {garch_point.sigma_next:.8f})"
            )
        point_measures = conditional_measures(
            garch_point.mu_next, garch_point.sigma_next, tail_point.selection.threshold, tail_point.fit.xi, tail_point.fit.sigma, tail_point.zeta_u,
            CONFIDENCE_LEVEL, LGD_SYMBOLS[(scenario_key, asset)],
        )
        reference = {
            "es99_cond": garch_results_df.loc[(scenario_key, asset), "es99_cond"],
            "price_shock_cond": garch_results_df.loc[(scenario_key, asset), "es99_price_shock_cond"],
            **{f"lgd3_{symbol}": garch_lgd_df.loc[(scenario_key, symbol), "lgd3"] for symbol in LGD_SYMBOLS[(scenario_key, asset)]},
        }
        if any(not np.isclose(point_measures[name], reference[name], rtol=1e-10, atol=1e-12) for name in reference):
            raise ValueError(f"[{scenario_key}] {asset}: conditional_measures does not reproduce the point estimates of Sections 19.5-19.6")
print("Fixed-parameter filter and conditional_measures reproduce the point estimates of Sections 19.2-19.6 for all 8 fits")


# %%
garch_boot_excess: dict[tuple[str, str], pd.DataFrame] = {}
garch_boot_two_stage: dict[tuple[str, str], pd.DataFrame] = {}
bootstrap_seconds: dict[str, float] = {}

start_time = time.perf_counter()
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        garch_boot_excess[(scenario_key, asset)] = bootstrap_residual_excesses(
            garch_fits[scenario_key][asset], garch_tail_models[scenario_key][asset], CONFIDENCE_LEVEL, N_BOOTSTRAP_ES,
            make_rng(scenario_key, asset, "garch_excess_bootstrap"), LGD_SYMBOLS[(scenario_key, asset)],
        )
bootstrap_seconds["excess"] = time.perf_counter() - start_time

start_time = time.perf_counter()
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        garch_boot_two_stage[(scenario_key, asset)] = bootstrap_two_stages(
            garch_fits[scenario_key][asset], garch_tail_models[scenario_key][asset], losses[scenario_key][asset], CONFIDENCE_LEVEL,
            N_BOOTSTRAP_GARCH, make_rng(scenario_key, asset, "garch_two_stage_bootstrap"), LGD_SYMBOLS[(scenario_key, asset)],
        )
bootstrap_seconds["two_stage"] = time.perf_counter() - start_time
logger.info("GARCH-EVT bootstrap: (a) %.1f s, (b) %.1f s", bootstrap_seconds["excess"], bootstrap_seconds["two_stage"])
print(
    f"Bootstrap (a) residual excesses, B = {N_BOOTSTRAP_ES}: {bootstrap_seconds['excess']:.1f} s | "
    f"(b) two stages, B = {N_BOOTSTRAP_GARCH}: {bootstrap_seconds['two_stage']:.1f} s (8 series each)"
)

BOOTSTRAP_STATUSES: tuple[str, ...] = ("garch_failed", "nonstationary", "gpd_failed", "xi_ge_1", "valid")
replicate_count_df = pd.DataFrame(
    [
        {
            "method": method, "scenario": scenario_key, "asset": asset, "n_requested": len(replicates),
            **{status: int((replicates["status"] == status).sum()) for status in BOOTSTRAP_STATUSES},
            "share_xi_positive": float((replicates.loc[replicates["status"] == "valid", "xi_z"] > 0).mean()),
        }
        for method, store in (("(a) excesses", garch_boot_excess), ("(b) two stages", garch_boot_two_stage))
        for (scenario_key, asset), replicates in store.items()
    ]
).set_index(["method", "scenario", "asset"])
display(
    replicate_count_df.style.format({"share_xi_positive": "{:.1%}"})
    .set_caption("Bootstrap replicates: requested, dropped by reason (failed GARCH fit, alpha + beta >= 1, failed GPD fit, xi >= 1) and valid")
)
for (method, scenario_key, asset), row in replicate_count_df.iterrows():
    if row["valid"] < 0.9 * row["n_requested"]:
        logger.warning("[%s] %s, %s: only %d/%d valid GARCH-EVT bootstrap replicates", scenario_key, asset, method, row["valid"], row["n_requested"])


# %%
def percentile_interval(values: pd.Series | np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile interval of the replicates at ``level`` (linear interpolation).

    Non-finite replicates are dropped; ``(nan, nan)`` if none is left. It is the only definition in this notebook:
    Sections 19.7 and 19.10 both use it.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan)
    alpha = 1.0 - level
    return float(np.percentile(values, 100.0 * alpha / 2)), float(np.percentile(values, 100.0 * (1.0 - alpha / 2)))


garch_ci_rows: list[dict[str, object]] = []
for method, store in (("two_stage", garch_boot_two_stage), ("excess", garch_boot_excess)):
    for (scenario_key, asset), replicates in store.items():
        valid = replicates[replicates["status"] == "valid"]
        targets = [
            ("es99_cond", "es99_cond", np.nan, garch_results_df.loc[(scenario_key, asset), "es99_cond"]),
            ("price_shock_cond", "price_shock_cond", np.nan, garch_results_df.loc[(scenario_key, asset), "es99_price_shock_cond"]),
            *[("lgd3", f"lgd3_{symbol}", symbol, garch_lgd_df.loc[(scenario_key, symbol), "lgd3"]) for symbol in LGD_SYMBOLS[(scenario_key, asset)]],
        ]
        for measure, column, symbol, point in targets:
            low, high = percentile_interval(valid[column])
            garch_ci_rows.append(
                {
                    "scenario": scenario_key, "asset": asset, "measure": measure, "aave_symbol": symbol, "method": method,
                    "point": float(point), "lo": low, "hi": high, "n_valid": int(valid.shape[0]),
                }
            )
garch_ci_df = pd.DataFrame(garch_ci_rows)


def ci_wide_table(measure: str) -> pd.DataFrame:
    """Point estimate with the two-stage (b) and residual-excess (a) intervals of one measure."""
    rows = garch_ci_df[garch_ci_df["measure"] == measure]
    key = ["scenario", "aave_symbol"] if measure == "lgd3" else ["scenario", "asset"]
    table = rows[rows["method"] == "two_stage"].set_index(key)[["point", "lo", "hi"]].rename(columns={"lo": "lo_b_two_stage", "hi": "hi_b_two_stage"})
    return table.join(rows[rows["method"] == "excess"].set_index(key)[["lo", "hi"]].rename(columns={"lo": "lo_a_excess", "hi": "hi_a_excess"}))


display(
    ci_wide_table("es99_cond").style.format(precision=4)
    .set_caption(f"Conditional ES {CONFIDENCE_LEVEL} (daily log-loss): point estimate and 95% intervals of (b) the two-stage and (a) the residual-excess bootstrap")
)
display(ci_wide_table("price_shock_cond").style.format("{:.2%}").set_caption("Conditional ES price shock: point estimate and 95% intervals of (b) and (a)"))
display(ci_wide_table("lgd3").style.format("{:.2%}").set_caption("LGD3 at HF = 1: point estimate and 95% intervals of (b) and (a)"))


# %%
def unconditional_price_shock_replicates(scenario_key: str, asset: str) -> np.ndarray:
    """Unconditional ES price shock (node mean) of every valid replicate of the Section 12 bootstrap."""
    model = tail_models[scenario_key][asset]
    valid = bootstrap_replicates[scenario_key][asset].dropna(subset=["es"])
    nodes = tail_nodes(CONFIDENCE_LEVEL)
    return np.array(
        [-np.expm1(-gpd_tail_quantile(model.selection.threshold, xi_b, sigma_b, model.zeta_u, nodes)).mean() for xi_b, sigma_b in zip(valid["xi"], valid["sigma"])]
    )


def ci_bounds(scenario_key: str, asset: str, measure: str, method: str, symbol: str | float = np.nan) -> tuple[float, float, float]:
    """(point, lo, hi) of the garch_ci_df row of a conditional measure."""
    mask = (garch_ci_df["scenario"] == scenario_key) & (garch_ci_df["asset"] == asset) & (garch_ci_df["measure"] == measure) & (garch_ci_df["method"] == method)
    if measure == "lgd3":
        mask &= garch_ci_df["aave_symbol"] == symbol
    row = garch_ci_df[mask].iloc[0]
    return float(row["point"]), float(row["lo"]), float(row["hi"])


width_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        reference_symbol = LGD_REFERENCE_SYMBOL[asset]
        es_summary = bootstrap_summary_df.loc[(scenario_key, asset)]
        shock_low, shock_high = percentile_interval(pd.Series(unconditional_price_shock_replicates(scenario_key, asset)))
        width_row: dict[str, object] = {
            "scenario": scenario_key, "asset": asset,
            "es_rel_width_uncond": (es_summary["es_ci_high"] - es_summary["es_ci_low"]) / risk_df.loc[(scenario_key, asset), "es"],
        }
        for method, label in (("excess", "a"), ("two_stage", "b")):
            point, low, high = ci_bounds(scenario_key, asset, "es99_cond", method)
            width_row[f"es_rel_width_{label}"] = (high - low) / point
        width_row["es_width_ratio_b_over_a"] = width_row["es_rel_width_b"] / width_row["es_rel_width_a"]
        width_row["price_shock_width_uncond"] = shock_high - shock_low
        for method, label in (("excess", "a"), ("two_stage", "b")):
            _, low, high = ci_bounds(scenario_key, asset, "price_shock_cond", method)
            width_row[f"price_shock_width_{label}"] = high - low
        width_row["lgd2_width_uncond"] = (
            lgd_ci_df.loc[(scenario_key, reference_symbol), "lgd_tail_hf1_ci_high"] - lgd_ci_df.loc[(scenario_key, reference_symbol), "lgd_tail_hf1_ci_low"]
        )
        for method, label in (("excess", "a"), ("two_stage", "b")):
            _, low, high = ci_bounds(scenario_key, asset, "lgd3", method, reference_symbol)
            width_row[f"lgd3_width_{label}"] = high - low
        width_rows.append(width_row)
garch_width_df = pd.DataFrame(width_rows).set_index(["scenario", "asset"])
display(
    garch_width_df.style.format("{:.1%}").format({"es_width_ratio_b_over_a": "{:.2f}"})
    .set_caption(
        "Width of the 95% interval: unconditional (Section 12; LGD2 of Section 18) versus (a) residual excesses versus (b) two stages. "
        "ES: width / point estimate; price shock and LGD: absolute width (LGD3 for (a) and (b), reserve named after the asset)"
    )
)
print(
    f"Median width ratio (b) / (a): ES {garch_width_df['es_width_ratio_b_over_a'].median():.2f}, "
    f"price shock {(garch_width_df['price_shock_width_b'] / garch_width_df['price_shock_width_a']).median():.2f}, "
    f"LGD3 {(garch_width_df['lgd3_width_b'] / garch_width_df['lgd3_width_a']).median():.2f}"
)


# %%
def plot_price_shock_replicates(symbol: str) -> None:
    """Replicates of the conditional ES price shock of (a) and (b), one panel per scenario."""
    asset = AAVE_SYMBOL_TO_ASSET[symbol]
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 4.5))
    for ax, scenario_key in zip(axes, SCENARIOS):
        color = SCENARIO_COLORS[scenario_key]
        point = float(garch_results_df.loc[(scenario_key, asset), "es99_price_shock_cond"])
        draws = {
            "(a) residual excesses": garch_boot_excess[(scenario_key, asset)].query("status == 'valid'")["price_shock_cond"],
            "(b) two stages": garch_boot_two_stage[(scenario_key, asset)].query("status == 'valid'")["price_shock_cond"],
        }
        bins = np.linspace(min(v.quantile(0.005) for v in draws.values()), max(v.quantile(0.995) for v in draws.values()), 41)
        for (label, values), fill, style in zip(draws.items(), ("grey", color), ("-", "--")):
            low, high = percentile_interval(values)
            ax.hist(values.clip(bins[0], bins[-1]), bins=bins, density=True, color=fill, alpha=0.55 if label.startswith("(a)") else 0.40, label=f"{label}: [{low:.1%}; {high:.1%}]")
            ax.axvline(low, color="black", ls=style, lw=1.0)
            ax.axvline(high, color="black", ls=style, lw=1.0)
        ax.axvline(point, color="black", lw=1.8, label=f"point estimate = {point:.1%}")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(title=f"{scenario_key} scenario", xlabel=f"Conditional ES price shock ({asset})", ylabel="Density")
        ax.legend(fontsize=8)
    fig.suptitle(f"Estimation uncertainty of the GARCH-EVT ES price shock ({asset}): residual-excess bootstrap (a) versus two-stage bootstrap (b)", fontsize=12, y=1.03)
    fig.tight_layout()
    plt.show()


plot_price_shock_replicates(FIGURE_SYMBOL)


# %% [markdown]
# **Reading (full-data run).**
#
# - **(b) is wider than (a)** in every series: the median ratio of the widths is 1.25 for the relative ES width and 1.29 for the price shock, with an ES ratio between 1.03 (stress LINK) and 2.65 (stress UNI). The excess is largest for UNI, whose losses show no volatility clustering (Section 19.1), so $\sigma_{t+1}$ is poorly determined by the GARCH; for the other assets the extra width is 3% to 30%. The residual-excess bootstrap alone would therefore understate the uncertainty, as expected: it ignores the one thing that sets the level, the volatility forecast.
# - **Against the unconditional interval** of Section 12, the interval (a) is narrower in all eight series, but (b) is not: its relative ES width is smaller in 5 of 8 series and its price-shock width in 4 of 8. Conditioning on the volatility moves the point estimate to where the data say the risk is on day $t$, but it does not buy precision once the uncertainty of the GARCH parameters is propagated. Every relative width is large: the 95% interval of the conditional $ES_{0.99}$ is 42% to 61% of the point estimate.
# - **WETH.** The conditional ES price shock is 10.4% [8.1%; 12.7%] in the baseline and 13.9% [9.5%; 17.3%] in the stress scenario, so the two intervals overlap; LGD3 at $HF = 1$ is 0.33% [0.00%; 1.50%] and 1.91% [0.03%; 5.09%]. The LGD intervals are bounded below by 0 and their lower end is at or near 0 in most series. The ordering of baseline and stress for a single asset is therefore not firm; a paired bootstrap would be needed to test the difference, because both windows share most of their data.
# - **Dropped replicates.** (b) loses 7 of 1,600 replicates, all with $\alpha^* + \beta^* \ge 1$ (none failed to converge); (a) loses 3 of 8,000 (stress LINK, $\xi^* \ge 1$).


# %% [markdown]
# ### 19.8 Backtest of the one-day VaR (McNeil and Frey, 2000, Sections 3 and 4.3)
#
# **Design.** For every asset, the one-day $VaR_q$ of three models is forecast for each day from `BACKTEST_START` (2022-03-16) to `BACKTEST_END` (2024-08-04), with $q \in \{0.95, 0.99\}$. The forecast of day $d$ uses the **rolling window of the 730 losses dated $d - 730, \dots, d - 1$** (the same window length as Section 3), so nothing after the information set enters. The models are refitted every `BACKTEST_REFIT_DAYS` = 7 days; between refits the GARCH volatility is updated with the recursion $\sigma_d^2 = \omega + \alpha (x_{d-1} - \mu)^2 + \beta \sigma_{d-1}^2$ at the parameters of the last refit, and the unconditional VaR stays at the value of the last refit. UNI starts on its first day with 730 prior losses (its listing is on 2020-09-17). The full close series is loaded here, separately from the 730-loss window of the main analysis (the stress extract, the longest one, checked against the baseline one on the shared dates).
#
# - **(i) Unconditional EVT:** POT/GPD on the raw losses of the window, $VaR_q = u + \frac{\sigma}{\xi}[((1-q)/\zeta_u)^{-\xi} - 1]$ (Section 11).
# - **(ii) GARCH-normal:** $VaR_{q,d} = \mu + \sigma_d \Phi^{-1}(q)$ and $ES_{q,d} = \mu + \sigma_d \varphi(\Phi^{-1}(q))/(1 - q)$.
# - **(iii) GARCH-EVT:** $VaR_{q,d} = \mu + \sigma_d z_q$ with the residual GPD (Section 19.4) and $ES_{q,d} = \mu + \sigma_d ES_q(Z)$.
#
# **Threshold level.** As McNeil and Frey fix the number of exceedances $k$, the threshold is a **fixed quantile level per asset** in every window, equal to the level chosen by the main fit (Section 6 for (i), Section 19.4 for (iii)). The main fit chooses a level per scenario, and the backtest spans both windows, so the level used is the **mean of the two scenarios' levels rounded half up to the 0.5-point grid of Section 5**; the table below reports the levels. The GARCH is the same `arch` call as in Section 19.2 (constant mean, normal QML).
#
# **Tests** (violation: $x_d > VaR_{q,d}$; $n$ forecasts, $p = 1 - q$, $x$ violations).
#
# - **Kupiec proportion-of-failures (unconditional coverage):** $LR_{uc} = -2\ln[(1-p)^{n-x} p^x] + 2\ln[(1-x/n)^{n-x} (x/n)^x] \sim \chi^2_1$.
# - **Christoffersen independence:** the first-order Markov chain of the violation indicator, with $n_{ij}$ the number of days with state $i$ followed by $j$, $\pi_{01} = n_{01}/(n_{00} + n_{01})$, $\pi_{11} = n_{11}/(n_{10} + n_{11})$ and $\pi = (n_{01} + n_{11})/(n_{00} + n_{01} + n_{10} + n_{11})$: $LR_{ind} = -2\ln[(1-\pi)^{n_{00}+n_{10}} \pi^{n_{01}+n_{11}}] + 2\ln[(1-\pi_{01})^{n_{00}} \pi_{01}^{n_{01}} (1-\pi_{11})^{n_{10}} \pi_{11}^{n_{11}}] \sim \chi^2_1$. **Conditional coverage:** $LR_{cc} = LR_{uc} + LR_{ind} \sim \chi^2_2$.
# - **Exceedance-residual test of the ES** (McNeil and Frey, 2000, Section 4.3; $q$ = 0.99 only). On the violation days, the residuals $r_d = (x_d - ES_{q,d})/\sigma_d$ of the models (ii) and (iii) should have mean zero when the ES is right, and a positive mean when the ES is too low; model (i) has no volatility forecast, so its residuals are the unscaled $x_d - ES_{q,d}$. The one-sided test of mean zero is a bootstrap that does not assume normal residuals: the studentised mean $\bar r / (s_r/\sqrt{m})$ is compared with its distribution over `N_BOOTSTRAP_BACKTEST_ES` = 1,000 resamples of the centred residuals, and $p = (1 + \#\{t^* \ge t\}) / (B + 1)$. It needs at least two violations.
#
# The table gives, for every asset, model and $q$, the number of forecasts, the expected and observed violations and the p-values (bold red: rejects at 5%). The figure shows the ETH losses and the $VaR_{0.99}$ of the three models, with the violations marked.

# %%
BACKTEST_START: str = "2022-03-16"
BACKTEST_END: str = "2024-08-04"
BACKTEST_REFIT_DAYS: int = 7
BACKTEST_LEVELS: tuple[float, ...] = (0.95, 0.99)
BACKTEST_MODELS: dict[str, str] = {"evt_unconditional": "Unconditional EVT", "garch_normal": "GARCH-normal", "garch_evt": "GARCH-EVT"}
BACKTEST_COLORS: dict[str, str] = {"evt_unconditional": "#2ca02c", "garch_normal": "#ff7f0e", "garch_evt": "#9467bd"}
THRESHOLD_LEVEL_STEP: float = 0.005  # the quantile grid of Section 5


def level_label(q: float) -> str:
    """'95' or '99' for the column names of the backtest frames."""
    return f"{round(100 * q):d}"


def load_backtest_losses() -> dict[str, pd.Series]:
    """Daily losses of every asset over the whole price extract up to BACKTEST_END (the stress extract, checked against the baseline one).

    Raises:
        ValueError: If a loss series has calendar gaps (a rolling window of 730 losses would then not be 730 days).
    """
    series: dict[str, pd.Series] = {}
    for asset in ASSETS:
        closes, shared = close_prices["stress"][asset], close_prices["baseline"][asset]
        gap = float((np.log(closes.reindex(shared.index)) - np.log(shared)).abs().max())
        if gap > 1e-9:
            logger.warning("%s: the baseline and stress close extracts differ on their shared dates (max |log ratio| = %.2e)", asset, gap)
        loss = compute_log_losses(closes).loc[:BACKTEST_END]
        if not (loss.index.to_series().diff().dropna() == ONE_DAY).all():
            raise ValueError(f"{asset}: the full loss series has calendar gaps")
        series[asset] = loss
    return series


def fixed_threshold_level(models: dict[str, dict[str, TailModel]], asset: str) -> float:
    """Mean over the scenarios of the quantile level chosen by the main fit, rounded half up to the 0.5-point grid."""
    mean_level = float(np.mean([models[scenario_key][asset].selection.quantile for scenario_key in SCENARIOS]))
    return round(float(np.floor(mean_level / THRESHOLD_LEVEL_STEP + 0.5) * THRESHOLD_LEVEL_STEP), 4)


def run_var_backtest(asset: str, loss: pd.Series, level_x: float, level_z: float) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rolling one-day VaR (and ES at 0.99) of the three models for every forecast day of one asset.

    Args:
        asset: Asset label.
        loss: Full daily loss series (decimals) of the asset.
        level_x: Fixed quantile level of the GPD threshold for the raw losses (model i).
        level_z: Fixed quantile level of the GPD threshold for the standardised residuals (model iii).

    Returns:
        The forecast frame (indexed by forecast day: ``loss``, ``mu``, ``sigma``, ``refit``, ``var_{model}_{95|99}``, ``es_{model}``) and the
        counts of refits and of fits that failed (the previous parameters are then kept).

    Raises:
        RuntimeError: If the first refit fails.
    """
    window = EVT_WINDOW_RETURNS
    if max(level_x, level_z) >= min(BACKTEST_LEVELS):
        raise ValueError(f"{asset}: the threshold levels ({level_x}, {level_z}) must lie below every confidence level {BACKTEST_LEVELS}")
    first_day = max(pd.Timestamp(BACKTEST_START), loss.index[0] + window * ONE_DAY)
    first_pos = loss.index.get_loc(first_day)
    days = loss.loc[first_day:BACKTEST_END].index
    n_days = len(days)
    values = loss.to_numpy()

    frame = {"loss": values[first_pos : first_pos + n_days], "mu": np.full(n_days, np.nan), "sigma": np.full(n_days, np.nan), "refit": np.zeros(n_days, dtype=bool)}
    for model_key in BACKTEST_MODELS:
        for q in BACKTEST_LEVELS:
            frame[f"var_{model_key}_{level_label(q)}"] = np.full(n_days, np.nan)
        frame[f"es_{model_key}"] = np.full(n_days, np.nan)
    counts = {"refits": 0, "garch_failed": 0, "nonstationary": 0, "gpd_x_failed": 0, "gpd_z_failed": 0, "xi_x_ge_1": 0, "xi_z_ge_1": 0}

    tail_x = tail_z = state = None  # (u, xi, scale, zeta) of models (i) and (iii); GARCH parameters (decimals) and the next-day variance
    z_normal = {q: float(stats.norm.ppf(q)) for q in BACKTEST_LEVELS}
    es_normal_factor = float(np.exp(-0.5 * z_normal[CONFIDENCE_LEVEL] ** 2) / np.sqrt(2.0 * np.pi) / (1.0 - CONFIDENCE_LEVEL))
    for i in range(n_days):
        pos = first_pos + i
        refitted = False
        if i % BACKTEST_REFIT_DAYS == 0:
            counts["refits"] += 1
            window_losses = loss.iloc[pos - window : pos]
            threshold_x, gpd_x = fit_gpd_at_level(window_losses.to_numpy(), level_x)
            if gpd_x is None:
                counts["gpd_x_failed"] += 1
            else:
                tail_x = (threshold_x, gpd_x.xi, gpd_x.sigma, gpd_x.n_exceedances / window)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    garch_fit_i = fit_garch(window_losses, "backtest", asset)
            except (RuntimeError, ValueError):
                counts["garch_failed"] += 1
                garch_fit_i = None
            if garch_fit_i is not None:
                counts["nonstationary"] += int(not garch_fit_i.persistence < 1.0)
                threshold_z, gpd_z = fit_gpd_at_level(garch_fit_i.z.to_numpy(), level_z)
                if gpd_z is None:
                    counts["gpd_z_failed"] += 1
                else:
                    tail_z = (threshold_z, gpd_z.xi, gpd_z.sigma, gpd_z.n_exceedances / window)
                state = {
                    "mu": garch_fit_i.mu_next, "omega": garch_fit_i.omega / GARCH_SCALE**2, "alpha": garch_fit_i.alpha, "beta": garch_fit_i.beta,
                    "sigma2": garch_fit_i.sigma_next**2,
                }
                last_sigma2 = float(garch_fit_i.cond_vol.iloc[-1]) ** 2 / GARCH_SCALE**2  # the recursion used between refits must reproduce the forecast of arch
                recursion = state["omega"] + state["alpha"] * (values[pos - 1] - state["mu"]) ** 2 + state["beta"] * last_sigma2
                if not np.isclose(recursion, state["sigma2"], rtol=1e-8, atol=0.0):
                    raise ValueError(f"{asset}: the GARCH recursion ({recursion:.3e}) differs from the forecast of arch ({state['sigma2']:.3e}) at {days[i].date()}")
                refitted = True
            frame["refit"][i] = True
        if state is None or tail_x is None or tail_z is None:
            raise RuntimeError(f"{asset}: the first refit at {days[i].date()} failed")
        if not refitted:  # GARCH recursion at the parameters of the last refit, with the loss of the previous day
            state["sigma2"] = state["omega"] + state["alpha"] * (values[pos - 1] - state["mu"]) ** 2 + state["beta"] * state["sigma2"]
        mu, sigma = state["mu"], float(np.sqrt(state["sigma2"]))
        frame["mu"][i], frame["sigma"][i] = mu, sigma

        for q in BACKTEST_LEVELS:
            label = level_label(q)
            frame[f"var_evt_unconditional_{label}"][i] = gpd_value_at_risk(*tail_x, q)
            frame[f"var_garch_normal_{label}"][i] = mu + sigma * z_normal[q]
            frame[f"var_garch_evt_{label}"][i] = mu + sigma * gpd_value_at_risk(*tail_z, q)
        frame["es_garch_normal"][i] = mu + sigma * es_normal_factor
        if tail_x[1] < 1.0:
            frame["es_evt_unconditional"][i] = gpd_expected_shortfall(*tail_x, CONFIDENCE_LEVEL)
        else:
            counts["xi_x_ge_1"] += 1
        if tail_z[1] < 1.0:
            frame["es_garch_evt"][i] = mu + sigma * gpd_expected_shortfall(*tail_z, CONFIDENCE_LEVEL)
        else:
            counts["xi_z_ge_1"] += 1
    return pd.DataFrame(frame, index=days), counts


def _xlogy(count: float, value: float) -> float:
    """count * ln(value) with the convention 0 * ln(0) = 0."""
    return float(count * np.log(value)) if count > 0 else 0.0


def kupiec_pof(n: int, violations: int, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures statistic and chi-square(1) p-value for ``violations`` in ``n`` forecasts at violation probability p."""
    rate = violations / n
    log_null = _xlogy(n - violations, 1.0 - p) + _xlogy(violations, p)
    log_alternative = _xlogy(n - violations, 1.0 - rate) + _xlogy(violations, rate)
    statistic = max(2.0 * (log_alternative - log_null), 0.0)
    return statistic, float(stats.chi2.sf(statistic, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen first-order Markov independence statistic of the violation indicator and its chi-square(1) p-value."""
    previous, current = hits[:-1], hits[1:]
    n00, n01 = int(((previous == 0) & (current == 0)).sum()), int(((previous == 0) & (current == 1)).sum())
    n10, n11 = int(((previous == 1) & (current == 0)).sum()), int(((previous == 1) & (current == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_independent = _xlogy(n00 + n10, 1.0 - pi) + _xlogy(n01 + n11, pi)
    log_markov = _xlogy(n00, 1.0 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1.0 - pi11) + _xlogy(n11, pi11)
    statistic = max(2.0 * (log_markov - log_independent), 0.0)
    return statistic, float(stats.chi2.sf(statistic, 1))


def es_exceedance_test(residuals: np.ndarray, rng: np.random.Generator, n_boot: int) -> float:
    """One-sided bootstrap p-value of H0: mean of the exceedance residuals = 0 against H1: mean > 0 (McNeil and Frey, 2000, Section 4.3).

    The studentised mean is compared with its distribution over resamples of the centred residuals; NaN with fewer than two residuals.
    """
    residuals = residuals[np.isfinite(residuals)]
    n = residuals.size
    if n < 2 or residuals.std(ddof=1) == 0.0:
        return float("nan")
    statistic = residuals.mean() / (residuals.std(ddof=1) / np.sqrt(n))
    draws = rng.choice(residuals - residuals.mean(), size=(n_boot, n), replace=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        replicate_statistics = draws.mean(axis=1) / (draws.std(axis=1, ddof=1) / np.sqrt(n))
    replicate_statistics = replicate_statistics[~np.isnan(replicate_statistics)]
    return float((1.0 + np.sum(replicate_statistics >= statistic)) / (1.0 + replicate_statistics.size))


def backtest_table(series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Coverage tests and the ES exceedance-residual test of every asset x model x q."""
    rows: list[dict[str, object]] = []
    for asset, frame in series.items():
        rng = make_rng(SCENARIOS[-1], asset, "backtest_es_test")  # a single stream per asset: the backtest has no scenario, the key only names the stream
        n = len(frame)
        for model_key in BACKTEST_MODELS:
            for q in BACKTEST_LEVELS:
                hits = (frame["loss"] > frame[f"var_{model_key}_{level_label(q)}"]).to_numpy().astype(int)
                p = 1.0 - q
                lr_uc, p_uc = kupiec_pof(n, int(hits.sum()), p)
                lr_ind, p_ind = christoffersen_independence(hits)
                row = {
                    "asset": asset, "model": model_key, "q": q, "n": n, "expected": n * p, "observed": int(hits.sum()),
                    "p_kupiec": p_uc, "p_independence": p_ind, "p_cc": float(stats.chi2.sf(lr_uc + lr_ind, 2)),
                    "p_es_test": np.nan, "violation_rate": float(hits.mean()), "n_es_residuals": 0, "es_residual_mean": np.nan,
                }
                if np.isclose(q, CONFIDENCE_LEVEL):
                    violated = hits.astype(bool)
                    es = frame.loc[violated, f"es_{model_key}"].to_numpy()
                    residuals = frame.loc[violated, "loss"].to_numpy() - es
                    if model_key != "evt_unconditional":
                        residuals = residuals / frame.loc[violated, "sigma"].to_numpy()
                    row["p_es_test"] = es_exceedance_test(residuals, rng, N_BOOTSTRAP_BACKTEST_ES)
                    row["n_es_residuals"] = int(np.isfinite(residuals).sum())
                    row["es_residual_mean"] = float(np.nanmean(residuals)) if np.isfinite(residuals).any() else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


backtest_start_time = time.perf_counter()
backtest_losses = load_backtest_losses()
backtest_levels_df = pd.DataFrame(
    {
        "level_x_unconditional": {asset: fixed_threshold_level(tail_models, asset) for asset in ASSETS},
        "level_z_garch_evt": {asset: fixed_threshold_level(garch_tail_models, asset) for asset in ASSETS},
        **{f"level_{label}_{scenario_key}": {asset: model_set[scenario_key][asset].selection.quantile for asset in ASSETS}
           for label, model_set in (("x", tail_models), ("z", garch_tail_models)) for scenario_key in SCENARIOS},
    }
)
backtest_series: dict[str, pd.DataFrame] = {}
backtest_counts: dict[str, dict[str, int]] = {}
for asset in ASSETS:
    asset_start = time.perf_counter()
    backtest_series[asset], backtest_counts[asset] = run_var_backtest(
        asset, backtest_losses[asset], backtest_levels_df.loc[asset, "level_x_unconditional"], backtest_levels_df.loc[asset, "level_z_garch_evt"]
    )
    logger.info("VaR backtest %s: %d forecasts, %d refits in %.1f s", asset, len(backtest_series[asset]), backtest_counts[asset]["refits"], time.perf_counter() - asset_start)
backtest_df = backtest_table(backtest_series)
backtest_seconds = time.perf_counter() - backtest_start_time
print(f"VaR backtest: 4 assets x 3 models x {len(BACKTEST_LEVELS)} levels in {backtest_seconds:.1f} s (including the {N_BOOTSTRAP_BACKTEST_ES}-draw bootstrap of the ES test)")

backtest_setup_df = pd.DataFrame(
    {
        "first_forecast": {asset: frame.index[0].date() for asset, frame in backtest_series.items()},
        "last_forecast": {asset: frame.index[-1].date() for asset, frame in backtest_series.items()},
        "n_forecasts": {asset: len(frame) for asset, frame in backtest_series.items()},
        **{key: {asset: counts[key] for asset, counts in backtest_counts.items()} for key in next(iter(backtest_counts.values()))},
    }
).join(backtest_levels_df)
display(
    backtest_setup_df.style.format({column: "{:.3f}" for column in backtest_levels_df.columns})
    .set_caption("Backtest set-up: forecast days, refits and failed fits (previous parameters kept), and the fixed threshold levels (mean of the two scenarios, rounded to the 0.5-point grid)")
)
for asset, counts in backtest_counts.items():
    problems = {key: value for key, value in counts.items() if key != "refits" and value}
    if problems:
        logger.warning("%s: backtest refits with problems %s of %d", asset, problems, counts["refits"])

# %%
backtest_p_columns = ["p_kupiec", "p_independence", "p_cc", "p_es_test"]
display(
    backtest_df.set_index(["asset", "model", "q"])
    .style.format(precision=3, na_rep="-")
    .format({"expected": "{:.1f}", "observed": "{:.0f}", "n_es_residuals": "{:.0f}", "violation_rate": "{:.2%}", "n": "{:.0f}"})
    .map(highlight_rejections, subset=backtest_p_columns)
    .set_caption("VaR backtest, 2022-03-16 to 2024-08-04: violations and p-values (Kupiec, Christoffersen independence and conditional coverage, ES exceedance-residual test at q = 0.99; bold red: rejects at 5%)")
)

backtest_summary = (
    backtest_df.assign(
        rejects_kupiec=backtest_df["p_kupiec"] < TEST_LEVEL, rejects_independence=backtest_df["p_independence"] < TEST_LEVEL,
        rejects_cc=backtest_df["p_cc"] < TEST_LEVEL, rejects_es=backtest_df["p_es_test"] < TEST_LEVEL,
    )
    .groupby(["q", "model"])[["rejects_kupiec", "rejects_independence", "rejects_cc", "rejects_es"]]
    .sum()
)
display(backtest_summary.style.set_caption(f"Number of assets (out of {len(ASSETS)}) for which each test rejects at {TEST_LEVEL:.0%}"))


# %%
def plot_backtest_var(asset: str) -> None:
    """Daily losses and VaR 0.99 of the three models over the forecast days, one panel per model, with the violations marked."""
    frame = backtest_series[asset]
    label = level_label(CONFIDENCE_LEVEL)
    fig, axes = plt.subplots(len(BACKTEST_MODELS), 1, figsize=(14, 3.5 * len(BACKTEST_MODELS)), sharex=True, sharey=True)
    for ax, (model_key, model_label) in zip(axes, BACKTEST_MODELS.items()):
        var = frame[f"var_{model_key}_{label}"]
        hits = frame["loss"] > var
        ax.plot(frame.index, frame["loss"], color="grey", lw=0.6, alpha=0.8, label="daily loss $x_d$")
        ax.plot(frame.index, var, color=BACKTEST_COLORS[model_key], lw=1.5, label=f"$VaR_{{{CONFIDENCE_LEVEL}}}$")
        ax.scatter(frame.index[hits], frame.loc[hits, "loss"], color="#d62728", marker="o", s=26, zorder=5, edgecolor="black", linewidth=0.4, label="violation")
        row = backtest_df[(backtest_df["asset"] == asset) & (backtest_df["model"] == model_key) & np.isclose(backtest_df["q"], CONFIDENCE_LEVEL)].iloc[0]
        ax.set(
            title=(
                f"{model_label}: {int(row['observed'])} violations in {int(row['n'])} days (expected {row['expected']:.1f}); "
                f"Kupiec p = {row['p_kupiec']:.3f}, independence p = {row['p_independence']:.3f}"
            ),
            ylabel="Daily log-loss",
        )
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"One-day $VaR_{{{CONFIDENCE_LEVEL}}}$ backtest of {asset}: losses and forecasts of the three models (730-day rolling window, refit every {BACKTEST_REFIT_DAYS} days)", fontsize=13, y=1.005)
    fig.tight_layout()
    plt.show()


plot_backtest_var("ETH")


# %% [markdown]
# **Reading (full-data run; 24 tests of each kind, no multiplicity correction).**
#
# - **$q$ = 0.99.** The **unconditional EVT** has too few violations (5, 4, 5 and 5 for ETH, BTC, UNI and LINK against 8.7, 8.7, 6.9 and 8.7 expected): Kupiec does not reject, but the violations come in clusters (independence rejects for ETH, UNI and LINK, conditional coverage for ETH and LINK), because a 730-day window keeps the VaR almost flat while the volatility moves (see the figure). The **GARCH-normal** has too many (15, 16, 9 and 7): Kupiec rejects for BTC (p = 0.027; ETH 0.053) and the ES test rejects for ETH and BTC (p = 0.011 and 0.008): on the violation days the loss exceeds the normal ES by 0.35 and 0.37 conditional standard deviations on average. The **GARCH-EVT** has 8, 7, 5 and 3: Kupiec rejects only for LINK (3 violations, p = 0.024), conditional coverage does not reject for any asset, the ES test rejects only for LINK (p = 0.037, on 3 residuals) and independence rejects for BTC and UNI (p = 0.042 and 0.024). It is the only model with a calibrated number of violations for ETH, BTC and UNI together with exceedance residuals that are not rejected.
# - **$q$ = 0.95.** The unconditional EVT is too conservative for the four assets (22 to 30 violations against 34 to 44 expected; Kupiec p = 0.025, 0.025, 0.021 and 0.003). The two GARCH models are not rejected by Kupiec (p between 0.12 and 0.96); independence rejects for UNI under both (p = 0.003 and 0.0003) and for LINK under the GARCH-EVT (p = 0.028).
# - **Power.** At $q$ = 0.99 each test rests on 3 to 16 violations, and the ES test on the same few exceedance residuals, so a non-rejection is weak evidence; what the backtest does show is that the volatility forecast is what the unconditional model lacks, and that the normal tail is too thin where the GPD residuals are not. The backtest supports conditioning on the volatility; it does not by itself validate the ES or the LGD, which rest on the extrapolated tail.


# %% [markdown]
# ### 19.8.1 The exceedance-residual test of the ES: definition, procedure and results by asset
#
# This subsection documents and tabulates the ES test that Section 19.8 already runs; it chooses nothing and draws nothing new. The p-values below are the ones stored in `backtest_df`; the studentised statistic, the standard deviation of the residuals and the violation table are recomputed deterministically from the stored forecasts.
#
# **Definition.** Take a model $m$ of Section 19.8 and the confidence level $q$ = `CONFIDENCE_LEVEL` = 0.99 (the ES of the backtest is only forecast at this level). On every forecast day $d$ the model gives, with the losses dated up to $d-1$, a $VaR_{q,d}^{m}$ and an $ES_{q,d}^{m}$; the **violation days** of the model are $V_m = \{d : x_d > VaR_{q,d}^{m}\}$, so each model is tested on its own days. The **exceedance residual** of a violation day is
#
# $$
# r_d^{(i)} = x_d - ES_{q,d}^{(i)}, \qquad r_d^{(m)} = \frac{x_d - ES_{q,d}^{(m)}}{\sigma_d} \quad (m = \text{ii, iii}),
# $$
#
# where (i) is the unconditional EVT, (ii) the GARCH-normal and (iii) the GARCH-EVT, and $\sigma_d$ is the one-day-ahead volatility forecast of the GARCH models (the one in $ES_{q,d} = \mu_d + \sigma_d\, ES_q(Z)$, so the conditional residual is the standardised loss minus the ES of the innovation). The unconditional EVT has no volatility forecast, so its residuals are in **loss units** (daily log-loss) and are **not scaled**; the other two are in conditional standard deviations, and the two kinds are not comparable. A violation day whose ES is not finite (a refit with $\hat\xi \ge 1$) has no residual and is dropped from the test, but counts as a violation.
#
# With $k$ = $|V_m|$ residuals (minus the non-finite ones), mean $\bar r$ and standard deviation $s$ (denominator $k - 1$), the hypotheses and the **studentised statistic** are
#
# $$
# H_0: \mathbb{E}[r_d \mid d \in V_m] = 0, \qquad H_1: \mathbb{E}[r_d \mid d \in V_m] > 0, \qquad T = \frac{\bar r}{s/\sqrt{k}}.
# $$
#
# Under $H_0$ the ES is correct on average given a violation; under $H_1$ the exceedances are larger than the ES says, i.e. the ES is too low (the test is one-sided and has no power against an ES that is too high). The **bootstrap** does not assume normal residuals: the residuals are centred, $\tilde r_j = r_j - \bar r$, and for $b = 1, \dots, B$ with $B$ = `N_BOOTSTRAP_BACKTEST_ES` = 1,000 a sample of $k$ values is drawn from $\{\tilde r_j\}$ with replacement and its statistic $T^*_b = \bar r^*_b / (s^*_b/\sqrt{k})$ is computed (a resample with $s^*_b = 0$ has no statistic and is discarded; $B^*$ replicates remain). The p-value is
#
# $$
# p = \frac{1 + \#\{b : T^*_b \ge T\}}{1 + B^*}.
# $$
#
# The test needs **at least two finite residuals** and $s > 0$; otherwise it returns NaN. The smallest possible p-value is $1/(B + 1) \approx 0.001$, and with $k$ residuals there are at most $k^k$ different resamples (27 for $k$ = 3), so for small $k$ the bootstrap distribution is coarse.
#
# **What is held fixed (as implemented in Section 19.8).** Level $q$ = 0.99. Forecast of day $d$ from the rolling window of the 730 losses dated $d - 730, \dots, d - 1$. GARCH(1,1), the GPD of the losses (i) and the GPD of the standardised residuals (iii) are refitted every `BACKTEST_REFIT_DAYS` = 7 days at a fixed threshold quantile per asset; between refits $\sigma_d$ follows the GARCH recursion at the last-refit parameters, and the unconditional VaR and ES stay at the last-refit values. Backtest period: `BACKTEST_START` = 2022-03-16 to `BACKTEST_END` = 2024-08-04 (UNI starts on its first day with 730 prior losses; the set-up table of Section 19.8 gives each first day). The last forecast day is 2024-08-04, one day before the valuation date of the stress scenario ($t$ = 2024-08-05): the loss dated 2024-08-04 is the return that closes at 00:00 UTC of $t$, the last loss of the stress window, and the candle dated $t$ (the crash of 5 August) is never used; the cell below asserts it. The backtest spans both windows, so for the baseline scenario ($t$ = 2024-03-15) it also uses days after $t$: it checks the method and is not an input of any estimate.
#
# **Procedure.**
#
# 1. For each asset, `run_var_backtest` builds the table of forecast days with the loss $x_d$, $\mu_d$, $\sigma_d$, $VaR_{0.95,d}$, $VaR_{0.99,d}$ and, for each model, $ES_{0.99,d}$ (the 730-day rolling window, refit every 7 days).
# 2. For each model, the violation days are those with $x_d > VaR_{0.99,d}^{m}$.
# 3. On each violation day the residual is computed as above: scaled by $\sigma_d$ for (ii) and (iii), unscaled for (i); non-finite residuals are dropped.
# 4. $\bar r$, $s$ and $T$ are computed from the $k$ residuals.
# 5. `es_exceedance_test` resamples the centred residuals $B$ times and returns $p$. There is one generator per asset (`make_rng("stress", asset, "backtest_es_test")`; the backtest has no scenario, the key only names the stream), consumed in the order (i), (ii), (iii); the $q$ = 0.95 rows draw nothing.
# 6. `backtest_table` stores $p$, $k$ and $\bar r$ in `backtest_df` (Section 19.8). The cells below do not draw again: they take $p$ from `backtest_df`, rebuild every residual from the stored forecasts (second table), compute $s$ and $T$ with `studentised_mean` and check that $k$ and $\bar r$ agree with `backtest_df`.
#
# The first table gives the results by asset and model (bold red: $p <$ 5%); the second lists every violation behind the test.

# %%
def studentised_mean(residuals: np.ndarray) -> float:
    """Studentised mean mean / (s / sqrt(k)) of the finite residuals, with s the sample standard deviation (ddof = 1).

    It is the statistic of ``es_exceedance_test``; NaN with fewer than two finite residuals or a zero standard deviation.
    """
    finite = np.asarray(residuals, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2 or finite.std(ddof=1) == 0.0:
        return float("nan")
    return float(finite.mean() / (finite.std(ddof=1) / np.sqrt(finite.size)))


def es_exceedance_residuals(loss: np.ndarray, es: np.ndarray, sigma: np.ndarray, conditional: bool) -> np.ndarray:
    """Exceedance residuals of the violation days: (x - ES) / sigma for the GARCH models, the unscaled x - ES for the unconditional EVT."""
    residuals = np.asarray(loss, dtype=float) - np.asarray(es, dtype=float)
    return residuals / np.asarray(sigma, dtype=float) if conditional else residuals


ES_TEST_VIOLATION_COLUMNS: list[str] = ["asset", "model", "date", "loss", "var_99", "es_99", "sigma", "residual"]
ES_TEST_KEY_COLUMNS: list[str] = ["asset", "model", "date"]


def es_test_violation_table(asset: str, frame: pd.DataFrame) -> pd.DataFrame:
    """One row per model and violation day (x_d > VaR_0.99) of one asset, with the VaR, ES, volatility forecast and residual behind the ES test.

    ``sigma`` is NaN for the unconditional EVT, whose residual is unscaled; ``date`` is the ISO date of the forecast day.
    """
    label = level_label(CONFIDENCE_LEVEL)
    parts: list[pd.DataFrame] = []
    for model_key in BACKTEST_MODELS:
        conditional = model_key != "evt_unconditional"
        violated = (frame["loss"] > frame[f"var_{model_key}_{label}"]).to_numpy()
        days = frame.loc[violated]
        parts.append(
            pd.DataFrame(
                {
                    "asset": asset, "model": model_key, "date": days.index.strftime("%Y-%m-%d"), "loss": days["loss"].to_numpy(),
                    "var_99": days[f"var_{model_key}_{label}"].to_numpy(), "es_99": days[f"es_{model_key}"].to_numpy(),
                    "sigma": days["sigma"].to_numpy() if conditional else np.nan,
                    "residual": es_exceedance_residuals(days["loss"].to_numpy(), days[f"es_{model_key}"].to_numpy(), days["sigma"].to_numpy(), conditional),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)[ES_TEST_VIOLATION_COLUMNS]


def es_test_results_table(backtest: pd.DataFrame, violations: pd.DataFrame) -> pd.DataFrame:
    """Results of the ES test by asset and model at q = 0.99: counts, mean, standard deviation and studentised statistic of the residuals, and the stored p-value.

    The p-value is taken from ``backtest`` (no new draws); ``k`` and the mean are checked against the stored ones.

    Raises:
        ValueError: If the number of residuals or their mean differ from the values stored in ``backtest``.
    """
    rows: list[dict[str, object]] = []
    for _, stored in backtest[np.isclose(backtest["q"], CONFIDENCE_LEVEL)].iterrows():
        residuals = violations.loc[(violations["asset"] == stored["asset"]) & (violations["model"] == stored["model"]), "residual"].to_numpy()
        finite = residuals[np.isfinite(residuals)]
        mean = float(finite.mean()) if finite.size else float("nan")
        if finite.size != stored["n_es_residuals"] or not np.isclose(mean, stored["es_residual_mean"], rtol=1e-9, atol=1e-12, equal_nan=True):
            raise ValueError(f"{stored['asset']} {stored['model']}: the residuals differ from the stored ones ({finite.size}, {mean} vs {stored['n_es_residuals']}, {stored['es_residual_mean']})")
        rows.append(
            {
                "asset": stored["asset"], "model": stored["model"], "n_days": int(stored["n"]), "expected": float(stored["expected"]), "observed": int(stored["observed"]),
                "n_residuals": int(finite.size), "mean": mean, "std": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
                "statistic": studentised_mean(finite), "p_es_test": float(stored["p_es_test"]),
            }
        )
    return pd.DataFrame(rows)


assert all(frame.index.max() < pd.Timestamp(VALUATION_DATES["stress"]) for frame in backtest_series.values()), "the backtest must end before the stress valuation date"
assert pd.Timestamp(BACKTEST_END) < pd.Timestamp(VALUATION_DATES["stress"])
es_test_last_date = max(frame.index.max() for frame in backtest_series.values()).date()
es_test_violations_df = pd.concat([es_test_violation_table(asset, frame) for asset, frame in backtest_series.items()], ignore_index=True)
assert es_test_violations_df["date"].max() < VALUATION_DATES["stress"]
es_test_results_df = es_test_results_table(backtest_df, es_test_violations_df)
print(f"Last forecast day of the backtest: {es_test_last_date} (valuation date of the stress scenario: {VALUATION_DATES['stress']}); {len(es_test_violations_df)} violation days in total")

display(
    es_test_results_df.set_index(["asset", "model"])
    .style.format(precision=3, na_rep="-")
    .format({"n_days": "{:.0f}", "expected": "{:.1f}", "observed": "{:.0f}", "n_residuals": "{:.0f}", "mean": "{:.4f}", "std": "{:.4f}", "statistic": "{:.2f}", "p_es_test": "{:.3f}"})
    .map(highlight_rejections, subset=["p_es_test"])
    .set_caption(
        "ES exceedance-residual test at q = 0.99 by asset and model: forecast days, expected and observed violations, residuals (mean and standard deviation in loss units for the unconditional EVT, "
        f"in conditional standard deviations for the GARCH models), studentised statistic and stored bootstrap p-value (B = {N_BOOTSTRAP_BACKTEST_ES}; bold red: rejects at 5%)"
    )
)

# %%
display(
    es_test_violations_df.set_index(ES_TEST_KEY_COLUMNS)
    .style.format(precision=4, na_rep="-")
    .set_caption("Every violation behind the ES test: loss, VaR and ES of the model, volatility forecast (GARCH models) and residual (unscaled for the unconditional EVT)")
)

# %% [markdown]
# The figure shows, for every asset and model, the exceedance residuals of the violation days behind the test (one dot per day), their mean and the number of residuals and bootstrap $p$-value of the test; groups that reject at 5% against $H_1$: mean $> 0$ (the ES is too low) are drawn in red. The top row has the two GARCH models in conditional standard deviations and the bottom row the unconditional EVT in loss units, so the two rows are not comparable.

# %%
def plot_es_test_residuals(violations: pd.DataFrame, results: pd.DataFrame) -> None:
    """Exceedance residuals of the ES test by asset (columns) and model (x axis): GARCH models in the top row, unconditional EVT in the bottom row."""
    rows: list[tuple[list[str], str]] = [
        (["garch_normal", "garch_evt"], r"Residual $(x_d - ES_d)/\sigma_d$ (conditional std. dev.)"),
        (["evt_unconditional"], "Residual $x_d - ES_d$ (loss units)"),
    ]
    fig, axes = plt.subplots(len(rows), len(ASSETS), figsize=(14, 8), sharey="row", squeeze=False)
    for i, (model_keys, ylabel) in enumerate(rows):
        for j, asset in enumerate(ASSETS):
            ax = axes[i, j]
            ax.axhline(0.0, color="black", lw=0.8)
            for k, model_key in enumerate(model_keys):
                values = violations.loc[(violations["asset"] == asset) & (violations["model"] == model_key), "residual"].to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                stored = results[(results["asset"] == asset) & (results["model"] == model_key)].iloc[0]
                rejects = bool(stored["p_es_test"] < TEST_LEVEL)
                color = "#d62728" if rejects else "#7f7f7f"
                offsets = np.linspace(-0.18, 0.18, values.size) if values.size > 1 else np.zeros(values.size)  # deterministic spread, no random numbers
                ax.scatter(k + offsets, np.sort(values), color=color, s=22, alpha=0.8, edgecolor="black", linewidth=0.3, zorder=3)
                ax.hlines(stored["mean"], k - 0.3, k + 0.3, color=color, lw=2.5, zorder=4)
                p_text = "NaN" if np.isnan(stored["p_es_test"]) else f"{stored['p_es_test']:.3f}"
                ax.annotate(
                    f"n = {int(stored['n_residuals'])}\np = {p_text}", xy=(k, 0.02), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", fontsize=8, color=color, fontweight="bold" if rejects else "normal",
                )
            ax.set_xlim(-0.6, len(model_keys) - 0.4)
            ax.set_xticks(range(len(model_keys)), [BACKTEST_MODELS[key] for key in model_keys], fontsize=8)
            if i == 0:
                ax.set_title(asset)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
        low, high = axes[i, 0].get_ylim()
        axes[i, 0].set_ylim(low - 0.2 * (high - low), high)  # room under the dots for the "n, p" labels (the y axis is shared along the row)
    fig.suptitle(
        f"Exceedance residuals of the ES test on the violation days at q = {CONFIDENCE_LEVEL} (line: mean; red: rejects at {TEST_LEVEL:.0%}); H1: mean > 0 (ES too low)",
        fontsize=13, y=1.005,
    )
    fig.tight_layout()
    plt.show()


plot_es_test_residuals(es_test_violations_df, es_test_results_df)


# %% [markdown]
# **Reading (full-data run; 12 tests at $q$ = 0.99 on 89 violation days, no multiplicity correction).**
#
# - **Results.** Three of the 12 tests reject at 5%: the **GARCH-normal** for ETH ($p$ = 0.011; mean residual 0.35 conditional standard deviations on 15 residuals) and BTC ($p$ = 0.008; 0.37 on 16), and the **GARCH-EVT** for LINK ($p$ = 0.037; 0.65 on 3). The GARCH-EVT is not rejected for ETH, BTC and UNI ($p$ = 0.71, 0.42 and 0.72; mean residuals $-$0.18, 0.02 and $-$0.13). The **unconditional EVT** is not rejected for any asset ($p$ between 0.34 and 1.00): its mean residuals are $-$0.024, 0.008, $-$0.018 and $-$0.027 in loss units, and the studentised statistic is negative for three of the four assets (the loss exceeds the VaR by less than the ES says), which a one-sided test does not flag.
# - **What it can support.** On the violation days of the normal model the loss goes beyond its ES for ETH and BTC, so the normal tail is too thin there; on those of the GARCH-EVT the exceedances are not larger than its ES on average for three of the four assets. This agrees with the VaR backtest, which supports conditioning on the volatility. **What it cannot support:** it does not by itself validate the ES or the LGD. It looks at the mean exceedance beyond the VaR on the days when the VaR fails, one day ahead at $q$ = 0.99, in 2022-2024. The LGD of Sections 18-19 also depends on tail nodes beyond the 730 observations of the window, which a test with a handful of violations does not reach.
# - **Few residuals.** Each test rests on 3 to 16 residuals (GARCH-EVT: 8, 7, 5 and 3 for ETH, BTC, UNI and LINK; unconditional EVT: 5, 4, 5 and 5; GARCH-normal: 15, 16, 9 and 7), so a non-rejection is weak evidence, and the rejection of LINK rests on 3 residuals (at most 27 different resamples). The violation days are also shared across assets and cluster in time (the 23 GARCH-EVT violation days fall on 13 different dates, 7 of them hit more than one asset), so the tests are not independent of each other and the bootstrap treats the residuals of an asset as independent.
# - **Units.** The residuals of the unconditional model are in loss units (between $-$0.045 and 0.043) and those of the GARCH models in conditional standard deviations (between $-$0.78 and 2.27 for the GARCH-EVT): their means and standard deviations are not comparable across the two groups. Only the studentised statistic is free of the scale.
# - **Multiplicity.** Twelve assets-and-models are tested (and 24 tests of each other kind in Section 19.8), so with all the null hypotheses true about 0.6 rejections at 5% are expected by chance; an isolated rejection is therefore weak evidence of a mis-specified ES. None of the three $p$-values is below $0.05/12 \approx 0.004$, the threshold of a Bonferroni correction over the 12 tests.


# %% [markdown]
# ### 19.9 Sensitivity of LGD2 and LGD3 to the GPD shape $\xi$
#
# Most of LGD2 and LGD3 comes from tail nodes whose return period exceeds the 730 observations (`share_from_out_of_sample` in Section 18, `lgd3_share_beyond_sample` in Section 19.6), and the Wald interval of $\hat\xi$ includes zero in most fits (Section 9). This section refits every tail with the shape fixed and recomputes the tail nodes and the single-asset LGD at $HF_{entry} = 1$, keeping the threshold and $\zeta_u$ of the base fit:
#
# - **Cases:** `mle` (the base fit), `zero` ($\xi = 0$, the exponential tail of the Gumbel domain), `ci_low` and `ci_high` (the bounds of the 95% Wald interval, $\hat\xi \pm z_{0.975}\,\mathrm{se}(\hat\xi)$, with the standard errors of Sections 9 and 19.4).
# - **Scale:** for every fixed shape the scale is re-estimated by profile maximum likelihood (`fit_gpd_fixed_xi`), so each case is the best GPD with that shape and not a mechanical change of one parameter.
# - **Both tails:** the GPD of the losses (the unconditional nodes of LGD2, `closed_form`) and the GPD of the standardised GARCH residuals (the conditional nodes of LGD3, `garch_evt`, with the same $\mu_{t+1}$ and $\sigma_{t+1}$).
#
# The range of $\xi$ is a **sensitivity exercise** (the bounds of a Wald interval, with every asset moved at once), not a confidence interval for the LGD. Every asset is moved to its own bound at the same time, which is the conservative reading for a portfolio. The `mle` case reproduces the nodes of Sections 18 and 19.6 exactly (asserted), and at the MLE shape the profile fit recovers the MLE scale (its likelihood is never below that of the `fit_gpd` optimizer and the scales agree within 0.1%, asserted). Section 24.6 exports the nodes; notebook 04 turns them into ECL (Section 8.6).

# %%
XI_CASES: list[str] = ["mle", "zero", "ci_low", "ci_high"]
XI_SENSITIVITY_METHODS: list[str] = ["closed_form", GARCH_METHOD]  # LGD2 nodes, LGD3 nodes


def shape_cases(fit: GPDFit, xi_se: float) -> dict[str, float]:
    """Shape of every sensitivity case: the MLE, zero and the bounds of the 95% Wald interval.

    Raises:
        ValueError: If the Wald standard error is not finite (xi <= -0.5).
    """
    if not np.isfinite(xi_se):
        raise ValueError(f"xi = {fit.xi:.4f} has no Wald standard error")
    return {"mle": fit.xi, "zero": 0.0, "ci_low": fit.xi - Z_CRIT * xi_se, "ci_high": fit.xi + Z_CRIT * xi_se}


def refit_with_shape(model: TailModel, xi: float, case: str) -> TailModel:
    """The tail model with the shape fixed at ``xi`` and the scale re-estimated; the ``mle`` case returns the base model itself.

    Raises:
        ValueError: If xi >= 1 (infinite ES).
        RuntimeError: If the profile fit fails.
    """
    if case == "mle":
        return model
    if xi >= 1.0:
        raise ValueError(f"[{model.scenario}] {model.asset}: xi = {xi:.3f} >= 1 gives an infinite ES")
    fit = fit_gpd_fixed_xi(model.excesses.to_numpy(), xi)
    if fit is None:
        raise RuntimeError(f"[{model.scenario}] {model.asset}: profile GPD fit failed at xi = {xi:.4f}")
    return replace(model, fit=fit)


xi_node_lookup: dict[tuple[str, str, str, str], np.ndarray] = {}
xi_case_rows: list[dict[str, object]] = []
profile_gaps: list[float] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        garch = garch_fits[scenario_key][asset]
        bases = {
            "closed_form": (tail_models[scenario_key][asset], float(xi_verification_df.loc[(scenario_key, asset), "xi_se"])),
            GARCH_METHOD: (garch_tail_models[scenario_key][asset], float(garch_gpd_df.loc[(scenario_key, asset), "xi_z_se"])),
        }
        for method, (base_model, xi_se) in bases.items():
            # at the MLE shape the profile fit must be at least as good as the optimizer of fit_gpd and give (almost) the same scale
            profile = fit_gpd_fixed_xi(base_model.excesses.to_numpy(), base_model.fit.xi)
            if profile is None or profile.log_likelihood < base_model.fit.log_likelihood - 1e-8 or abs(profile.sigma / base_model.fit.sigma - 1.0) > 1e-3:
                raise ValueError(f"[{scenario_key}] {asset} ({method}): the profile fit does not recover the MLE scale at the MLE shape")
            profile_gaps.append(abs(profile.sigma / base_model.fit.sigma - 1.0))
            for case, xi in shape_cases(base_model.fit, xi_se).items():
                model = refit_with_shape(base_model, xi, case)
                if method == "closed_form":
                    nodes = closed_form_tail_shocks(model, CONFIDENCE_LEVEL)
                else:
                    nodes = conditional_tail_shocks(garch.mu_next, garch.sigma_next, model, CONFIDENCE_LEVEL)
                if not (np.all(np.diff(nodes) >= -1e-12) and np.all((nodes >= 0.0) & (nodes < 1.0))):
                    raise ValueError(f"[{scenario_key}] {asset} ({method}, {case}): tail shocks outside [0, 1) or decreasing")
                xi_node_lookup[(scenario_key, asset, method, case)] = nodes
                xi_case_rows.append(
                    {
                        "scenario": scenario_key, "asset": asset, "method": method, "xi_case": case,
                        "xi": model.fit.xi, "scale": model.fit.sigma, "log_likelihood": model.fit.log_likelihood, "es99_price_shock": float(nodes.mean()),
                    }
                )
        if not np.array_equal(xi_node_lookup[(scenario_key, asset, "closed_form", "mle")], tail_node_lookup[(scenario_key, asset, CONFIDENCE_LEVEL, 1, "closed_form")]):
            raise ValueError(f"[{scenario_key}] {asset}: the mle case differs from the unconditional nodes of Section 18")
        if not np.array_equal(xi_node_lookup[(scenario_key, asset, GARCH_METHOD, "mle")], garch_tail_node_lookup[(scenario_key, asset)]):
            raise ValueError(f"[{scenario_key}] {asset}: the mle case differs from the GARCH-EVT nodes of Section 19.6")

print(f"Profile fit at the MLE shape: likelihood never below the fit_gpd optimum; max relative gap of the scale {max(profile_gaps):.1e}")
xi_case_df = pd.DataFrame(xi_case_rows).set_index(["scenario", "asset", "method", "xi_case"])
display(
    xi_case_df[["xi", "es99_price_shock"]].unstack("xi_case").reindex(columns=XI_CASES, level="xi_case")
    .style.format("{:.4f}").format("{:.2%}", subset=pd.IndexSlice[:, pd.IndexSlice["es99_price_shock", :]])
    .set_caption("Shape xi and ES 0.99 price shock (mean of the tail nodes) of every sensitivity case; closed_form = losses (LGD2), garch_evt = residuals (LGD3)")
)


def xi_sensitivity_lgd_table() -> pd.DataFrame:
    """Single-asset LGD2 and LGD3 at HF = 1 of every collateral symbol under every shape case."""
    rows: list[dict[str, object]] = []
    for (scenario_key, asset, symbol), parameters in breakeven_df.iterrows():
        row: dict[str, object] = {"scenario": scenario_key, "aave_symbol": symbol}
        for method, label in zip(XI_SENSITIVITY_METHODS, ["LGD2", "LGD3"]):
            for case in XI_CASES:
                row[(label, case)] = float(lgd_single_asset_hf1(xi_node_lookup[(scenario_key, asset, method, case)], parameters["lt"], parameters["lb"]).mean())
        rows.append(row)
    table = pd.DataFrame(rows).set_index(["scenario", "aave_symbol"])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


xi_lgd_df = xi_sensitivity_lgd_table()
# Section 18 reports the semi-closed form of LGD2, which agrees with the node average within TAIL_NODE_TOLERANCE; LGD3 is a node average in both places
gap_lgd2 = (xi_lgd_df[("LGD2", "mle")] - headline_lgd.loc[xi_lgd_df.index, "lgd_tail_hf1"]).abs().max()
gap_lgd3 = (xi_lgd_df[("LGD3", "mle")] - garch_lgd_df.loc[xi_lgd_df.index, "lgd3"]).abs().max()
if gap_lgd2 > TAIL_NODE_TOLERANCE or gap_lgd3 > 1e-12:
    raise ValueError(f"The mle case does not reproduce LGD2 / LGD3 of Sections 18 and 19.6 (gaps {gap_lgd2:.2e}, {gap_lgd3:.2e})")
display(
    xi_lgd_df.style.format("{:.2%}")
    .set_caption(f"Single-asset LGD2 and LGD3 at HF = 1 under every shape case (p = {CONFIDENCE_LEVEL}, h = 1); mle = Sections 18 and 19.6")
)
print(
    f"The mle case reproduces the tail nodes of Sections 18 and 19.6 exactly, the single-asset LGD3 exactly and LGD2 within {TAIL_NODE_TOLERANCE:g} "
    f"(Section 18 reports its semi-closed form; max gap {gap_lgd2:.1e})."
)


# %% [markdown]
# **Reading (full-data run).**
#
# - **The shape is poorly determined.** The 95% Wald intervals of the unconditional $\hat\xi$ span about $-0.21$ to $0.41$ and those of the residual $\hat\xi$ about $-0.35$ to $0.44$. Moving $\xi$ across them changes the ES price shock moderately (ETH baseline: 14.07% at the MLE, 12.34% with $\xi = 0$, 12.09% to 18.75% across the interval) but the LGD much more, because the LGD is convex and lives in the far tail.
# - **Level.** WETH at $HF = 1$: LGD2 in the baseline is 2.32% at the MLE, 0.85% with $\xi = 0$ and 0.63% to 6.95% across the interval; LGD3 in stress is 1.91%, 1.17% and 0.64% to 5.39%. The level of the tail-averaged LGD is uncertain by a factor of about 2 to 3 downwards and 3 upwards.
# - **Ranking.** The ranking of the scenarios under LGD3 holds in every case (WETH, stress against baseline: 1.17% against 0.22% with $\xi = 0$, 0.64% against 0.02% at the lower bound, 5.39% against 1.80% at the upper bound), and LGD2 keeps the baseline above the stress in every case. Within these four exercises the ranking is stable (a stability within them, not a general proof of robustness); the shape moves the level, not that ranking; notebook 04 (Section 8.6) gives the effect on the ECL of the portfolios.

# %% [markdown]
# ### 19.10 Liquidation days and severity conditional on liquidation (exploratory)
#
# **Question.** LGD3 is a tail severity: it averages the loss over the worst 1% of the conditional distribution of the day after $t$, whatever the day of a liquidation looks like. The alternative is the expected severity **conditional on a liquidation**,
#
# $$
# \mathbb{E}[\mathrm{LGD}_w \mid \text{liquidation}] = \int_0^1 \mathrm{LGD}_w\big(s_t(u)\big)\, dG(u),
# $$
#
# where $s_t(u) = 1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u)]\}$ is the comonotonic price shock at the quantile $u$ of the **full** conditional distribution of the day after $t$ (the empirical body of the standardised residuals below the POT threshold and the GPD of Section 19.4 above it) and $G$ is the distribution of that market quantile on the days with liquidations. LGD3 is the case $G$ = uniform on $(0.99, 1)$. This section estimates $G$ from the liquidations observed before $t$ and asks whether the data support using it instead of the tail.
#
# **Information.** Only the `liquidationCall` events dated in $[t - 60, t - 1]$ are used (asserted when the inputs are loaded): an event dated $d$ happens between the snapshots of $d$ and $d + 1$, and the valuation instant is 00:00 UTC of $t$, so an event dated $t$ or later is after it. The days after $t$ belong to the out-of-time validation of notebook 02. The quantile of each day uses the GARCH volatility filtered for that day with the model fitted to the losses dated $t - 730, \dots, t - 1$ (Section 19.2); the candle dated $t$ is not used.
#
# **Inputs.** Two files that notebook 02 exports to the interim folder (the notebook stops with a message if they are missing): `markov_liquidation_observations_not_for_prod.csv`, one row per wallet $\times$ day $\times$ collateral group with the collateral seized and the debt covered (valued with the Aave oracle price of the event date), and the wallet's debt and collateral in the snapshots of $d$ (before) and $d + 1$ (after); and `markov_liquidation_daily_risk_not_for_prod.csv`, the wallets at risk and the wallets liquidated by calendar day and collateral group. The `*_price_usd` fields of the event extract are not used (they are 0 in a fifth of the rows).
#
# **Observation unit.** One observation per wallet, day and collateral group (ETH and LSTs, WBTC, UNI, LINK), with the quantile $u_d = F_Z\big((x_d - \hat\mu)/\hat\sigma_d\big)$ of the liquidated asset, $F_Z$ the semi-parametric distribution of the residuals (empirical up to $u_Z$, GPD above it); several calls of one wallet on one day with the same collateral count once. $G$ pools all the protocol's liquidations with those collaterals, one $G$ per scenario; the liquidations of wallets of profiles A and B alone are a check when they reach the minimum.
#
# **Variants and data minimum (per scenario).**
#
# - **G (empirical):** $G$ is the empirical distribution of the $u_d$. Minimum: at least 30 observations on at least 10 distinct days.
# - **L (logistic):** $P(\text{liquidation} \mid z)$ is a grouped binomial logit of the liquidated wallets over the wallets at risk of each day and group, on the standardised residual $z$ of the day (common intercept and slope; at risk: debt of at least USD 100 and at least USD 1 of the group as collateral at the snapshot of $d$). It is integrated against the day-$t$ law of $u$: $G_L(du) \propto \sum_g \bar N_g\,\pi(z_g(u))\,du$ on a fine grid of $v = -\ln(1 - u)$ that includes the GPD tail. Minimum: at least 20 calendar days with a liquidation and 10 without, a converged fit and a positive slope whose bootstrap interval excludes 0.
# - **Uncertainty:** day-block bootstrap ($B$ = `N_BOOTSTRAP_SEVERITY`): whole dates are resampled, because liquidations cluster by date (G resamples the dates with observations, L the 60 calendar dates). It does not include the estimation uncertainty of the GARCH-EVT, which Section 19.7 reports.
#
# **Break-even quantile.** $u^*$ is the quantile at which a wallet that holds only WETH at $HF = 1$ starts to lose, $s_{ETH}(u^*) = 1 - LT(1 + LB)$ (Section 16). The mass of $G$ above $u^*$ is the probability of a positive loss that the variant implies.
#
# **Realised uncovered debt.** For every observation with a snapshot on $d$ and on $d + 1$ ($d + 1 \le t$ always holds), the wallet is *uncovered* if its debt after is above USD 1 and its collateral is below that debt. The share of observations that are uncovered is what happened before $t$; it is not a loss measure of the model (it does not isolate the price move, and the wallet can repay or withdraw between the snapshots), but a variant that gives a probability of positive loss far from it is not consistent with the data.
#
# **Selection (in this order).** (1) Minimum of data in both scenarios. (2) Information in the loss region: the mass above $u^*$ is positive and its interval is not $[0, 0]$; a variant with no observation there does not say that the loss is zero, it says that the window is silent about it. (3) Consistency: the realised uncovered share lies inside the bootstrap interval of the mass above $u^*$. (4) Among the survivors, the smaller relative width of the ECL/EAD interval (it needs the wallets, so it is computed in notebook 04 from the nodes exported in Section 24.7; the empirical variant wins a tie). (5) If none passes, none is adopted and LGD3 remains the severity. The summary exported in Section 24.7 carries the outcome of steps 1 to 3.
#
# **Known limitation.** Like LGD3, the variants apply the full daily move from $HF = 1$; part of that fall may have caused the crossing of $HF = 1$ and is counted twice.

# %%
SEVERITY_WINDOW_DAYS: int = 60  # liquidations dated in [t - 60, t - 1]
N_BOOTSTRAP_SEVERITY: int = 1000
SEVERITY_SEED: int = 20241112
SEVERITY_GROUP_ASSET: dict[str, str] = {"eth_core": "ETH", "wbtc": "BTC", "uni": "UNI", "link": "LINK"}  # collateral group -> EVT asset; the rest is "other"
SEVERITY_MIN_G_OBS, SEVERITY_MIN_G_DAYS = 30, 10
SEVERITY_MIN_L_DAYS_WITH, SEVERITY_MIN_L_DAYS_WITHOUT = 20, 10
SEVERITY_GRID_V_MAX, SEVERITY_GRID_NODES = 20.0, 4000  # grid of variant L: v = -ln(1 - u) in (0, 20), cells with exact probabilities
SEVERITY_INPUT_DIR: Path = Path(os.environ.get("EVT_INTERIM_DATA_DIR", "../data/02_interim"))
SEVERITY_OBS_PATH: Path = SEVERITY_INPUT_DIR / "markov_liquidation_observations_not_for_prod.csv"
SEVERITY_RISK_PATH: Path = SEVERITY_INPUT_DIR / "markov_liquidation_daily_risk_not_for_prod.csv"
SEVERITY_OBS_COLUMNS: list[str] = [
    "scenario", "date", "user_id", "group", "n_calls", "collateral_symbols", "seized_usd", "covered_usd", "has_before", "has_after", "debt_before",
    "collateral_before", "hf_before", "debt_after", "collateral_after", "uncovered_flag", "uncovered_usd", "loss_rate", "profile_ab_before",
]  # fmt: skip
SEVERITY_RISK_COLUMNS: list[str] = ["scenario", "date", "group", "wallets_at_risk", "wallets_liquidated"]


def load_severity_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liquidation observations and daily at-risk counts of notebook 02, checked against the information rule of the valuation instant.

    Raises:
        FileNotFoundError: If notebook 02 has not exported the files to the interim folder.
        ValueError: If a column is missing or a date lies outside [t - 60, t - 1] (an event dated t or later is after the valuation instant).
    """
    missing = [path for path in (SEVERITY_OBS_PATH, SEVERITY_RISK_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Section 19.10 needs the liquidation inputs that notebook 02 exports to the interim folder; run notebook 02 first. Missing: "
            + ", ".join(str(path.resolve()) for path in missing)
        )
    observations = pd.read_csv(SEVERITY_OBS_PATH, parse_dates=["date"])
    daily_risk = pd.read_csv(SEVERITY_RISK_PATH, parse_dates=["date"])
    for name, table, columns in (("observations", observations, SEVERITY_OBS_COLUMNS), ("daily risk", daily_risk, SEVERITY_RISK_COLUMNS)):
        absent = [column for column in columns if column not in table.columns]
        if absent:
            raise ValueError(f"Liquidation {name} file lacks the columns {absent}")
    for scenario_key in SCENARIOS:
        valuation = pd.Timestamp(VALUATION_DATES[scenario_key])
        folder = next(folder for folder, key in SCENARIO_KEY.items() if key == scenario_key)
        for name, table in (("observations", observations), ("daily risk", daily_risk)):
            dates = table.loc[table["scenario"] == folder, "date"]
            if dates.empty:
                raise ValueError(f"Liquidation {name} file has no rows for {folder}")
            if dates.max() >= valuation or dates.min() < valuation - SEVERITY_WINDOW_DAYS * ONE_DAY:
                raise ValueError(f"[{scenario_key}] liquidation {name}: dates {dates.min().date()} to {dates.max().date()} are not inside [t - 60, t - 1] = [{(valuation - SEVERITY_WINDOW_DAYS * ONE_DAY).date()}, {(valuation - ONE_DAY).date()}]")
    return observations, daily_risk


def residual_quantile(model: TailModel, sample: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Quantile function of the standardised residuals: empirical (inverse of the empirical cdf) up to 1 - zeta_Z, GPD above it."""
    u = np.atleast_1d(np.asarray(u, dtype=float))
    ordered, n = np.sort(np.asarray(sample, dtype=float)), np.asarray(sample).size
    out = np.empty_like(u)
    body = u <= 1.0 - model.zeta_u
    out[body] = ordered[np.clip(np.ceil(n * u[body] - 1e-9).astype(int) - 1, 0, n - 1)]
    if (~body).any():
        out[~body] = gpd_tail_quantile(model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, u[~body])
    return out


def conditional_shock_at(scenario_key: str, asset: str, u: np.ndarray) -> np.ndarray:
    """Comonotonic price shock 1 - exp(-(mu + sigma z(u))) of the day after t at the quantile u of the full conditional distribution."""
    fit = garch_fits[scenario_key][asset]
    z = residual_quantile(garch_tail_models[scenario_key][asset], fit.z.to_numpy(), u)
    return -np.expm1(-(fit.mu_next + fit.sigma_next * z))


def semiparametric_cdf(values: np.ndarray, sample: np.ndarray, model: TailModel) -> np.ndarray:
    """F(v): the empirical distribution of ``sample`` up to the threshold and the GPD tail of ``model`` above it."""
    values = np.asarray(values, dtype=float)
    empirical = np.searchsorted(np.sort(sample), values, side="right") / sample.size
    excess = np.maximum(values - model.selection.threshold, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(model.fit.xi) < XI_ZERO_TOL:
            survival = np.exp(-excess / model.fit.sigma)
        else:
            survival = np.maximum(1.0 + model.fit.xi * excess / model.fit.sigma, 0.0) ** (-1.0 / model.fit.xi)
    return np.where(values > model.selection.threshold, 1.0 - model.zeta_u * survival, empirical)


def breakeven_quantile(scenario_key: str) -> tuple[float, float]:
    """Break-even shock of a WETH-only wallet at HF = 1 and its quantile u* in the day-t conditional distribution of ETH."""
    shock = float(breakeven_df.loc[(scenario_key, "ETH", "WETH"), "breakeven_with_bonus"])
    fit = garch_fits[scenario_key]["ETH"]
    z_star = (-np.log1p(-shock) - fit.mu_next) / fit.sigma_next
    return shock, float(semiparametric_cdf(np.array([z_star]), fit.z.to_numpy(), garch_tail_models[scenario_key]["ETH"])[0])


def fit_binomial_logit(x: np.ndarray, successes: np.ndarray, trials: np.ndarray, max_iter: int = 100, tol: float = 1e-10) -> dict[str, object]:
    """Grouped binomial logistic regression by IRLS with step halving (``converged`` is False under separation: any |coefficient| > 25)."""
    keep = trials > 0
    x, k, n = np.asarray(x, dtype=float)[keep], np.asarray(successes, dtype=float)[keep], np.asarray(trials, dtype=float)[keep]
    rate = np.clip(k.sum() / n.sum(), 1e-9, 1 - 1e-9)
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(rate / (1.0 - rate))

    def deviance(b: np.ndarray) -> float:
        eta = x @ b
        return float(-2.0 * np.sum(k * eta - n * np.logaddexp(0.0, eta)))

    current, converged = deviance(beta), False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -35, 35)))
        w = n * p * (1.0 - p)
        if not np.all(np.isfinite(w)) or w.sum() <= 0:
            break
        try:
            step = np.linalg.solve((x * w[:, None]).T @ x + 1e-12 * np.eye(x.shape[1]), x.T @ (k - n * p))
        except np.linalg.LinAlgError:
            break
        scale = 1.0
        while scale > 1e-8 and deviance(beta + scale * step) > current + 1e-12:
            scale /= 2.0
        new = deviance(beta + scale * step)
        beta = beta + scale * step
        if abs(current - new) < tol * (abs(current) + 1.0) and np.max(np.abs(scale * step)) < 1e-7:
            current, converged = new, True
            break
        current = new
    separated = bool(np.any(np.abs(beta) > 25.0))
    return {"coef": beta, "converged": converged and not separated}


def severity_grid() -> tuple[np.ndarray, np.ndarray]:
    """Quantile grid u_j = 1 - exp(-v_j) with the exact probability of each cell of v (the grid reaches 1 - u ~ 2e-9, deep in the GPD tail)."""
    edges = np.linspace(0.0, SEVERITY_GRID_V_MAX, SEVERITY_GRID_NODES + 1)
    return -np.expm1(-0.5 * (edges[:-1] + edges[1:])), np.exp(-edges[:-1]) - np.exp(-edges[1:])


def u_quantile_summary(u: np.ndarray) -> dict[str, float]:
    return {**{f"q{int(100 * p):02d}": float(np.quantile(u, p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}, "max": float(u.max()),
            "share>0.95": float((u > 0.95).mean()), "share>0.99": float((u > 0.99).mean())}  # fmt: skip


def empirical_g(scenario_key: str, observations: pd.DataFrame, scenario_index: int, stage: int) -> dict[str, object]:
    """Variant G of one scenario: quantiles of the observations, u*, the mass above it and its day-block bootstrap interval."""
    block = observations.loc[observations["group"].isin(SEVERITY_GROUP_ASSET)].sort_values(["date", "user_id", "group"]).reset_index(drop=True)
    valuation = pd.Timestamp(VALUATION_DATES[scenario_key])
    u = np.full(len(block), np.nan)
    for group, asset in SEVERITY_GROUP_ASSET.items():
        mask = (block["group"] == group).to_numpy()
        z = garch_fits[scenario_key][asset].z.reindex(block.loc[mask, "date"])
        if z.isna().any():
            raise ValueError(f"[{scenario_key}] {asset}: a liquidation day has no standardised residual")
        u[mask] = semiparametric_cdf(z.to_numpy(), garch_fits[scenario_key][asset].z.to_numpy(), garch_tail_models[scenario_key][asset])
    if not (block["date"] < valuation).all() or not np.isfinite(u).all():
        raise ValueError(f"[{scenario_key}] observations must be dated before t and have a quantile")
    shock_star, u_star = breakeven_quantile(scenario_key)
    codes, dates = pd.factorize(block["date"], sort=True)
    above = (u > u_star).astype(float)
    rng = np.random.default_rng([SEVERITY_SEED, scenario_index, stage])
    mass = np.empty(N_BOOTSTRAP_SEVERITY)
    for b in range(N_BOOTSTRAP_SEVERITY):
        multiplicity = np.bincount(rng.integers(0, len(dates), size=len(dates)), minlength=len(dates)).astype(float)[codes]
        mass[b] = float((multiplicity / multiplicity.sum()) @ above)
    crossed = block.loc[block["has_before"] & block["has_after"]]
    return {
        "block": block, "u": u, "n_obs": len(block), "n_days": len(dates), "shock_star": shock_star, "u_star": u_star, "mass": float(above.mean()),
        "mass_ci": percentile_interval(mass), "summary": u_quantile_summary(u), "realised_n": len(crossed),
        "realised_k": int(crossed["uncovered_flag"].sum()), "realised_share": float(crossed["uncovered_flag"].mean()) if len(crossed) else np.nan,
    }  # fmt: skip


def logistic_l(scenario_key: str, observations: pd.DataFrame, daily_risk: pd.DataFrame, g: dict[str, object], scenario_index: int) -> dict[str, object]:
    """Variant L of one scenario: the data minimum, the logistic fit, its day-block bootstrap and the weights G_L on the quantile grid."""
    folder = next(folder for folder, key in SCENARIO_KEY.items() if key == scenario_key)
    valuation = pd.Timestamp(VALUATION_DATES[scenario_key])
    days = pd.date_range(valuation - SEVERITY_WINDOW_DAYS * ONE_DAY, valuation - ONE_DAY, freq="D")
    risk = daily_risk.loc[(daily_risk["scenario"] == folder) & daily_risk["group"].isin(SEVERITY_GROUP_ASSET)]
    days_with = int(g["block"]["date"].nunique())
    out: dict[str, object] = {"days_with": days_with, "days_without": SEVERITY_WINDOW_DAYS - days_with, "estimable": False}
    if days_with < SEVERITY_MIN_L_DAYS_WITH or out["days_without"] < SEVERITY_MIN_L_DAYS_WITHOUT:
        return out
    trials, successes, zs = {}, {}, {}
    for group, asset in SEVERITY_GROUP_ASSET.items():
        part = risk.loc[risk["group"] == group].set_index("date").reindex(days)
        if part["wallets_at_risk"].isna().any():
            raise ValueError(f"[{scenario_key}] {group}: the daily risk file misses a calendar day of [t - 60, t - 1]")
        trials[group], successes[group] = part["wallets_at_risk"].to_numpy(dtype=float), part["wallets_liquidated"].to_numpy(dtype=float)
        zs[group] = garch_fits[scenario_key][asset].z.reindex(days).to_numpy()
    groups = list(SEVERITY_GROUP_ASSET)
    date_code = np.tile(np.arange(len(days)), len(groups))
    z_cells = np.concatenate([zs[group] for group in groups])
    n_cells, k_cells = np.concatenate([trials[group] for group in groups]), np.concatenate([successes[group] for group in groups])
    design = np.column_stack([np.ones(z_cells.size), z_cells])
    pivot_n = np.column_stack([trials[group] for group in groups])  # (days, groups)

    def fit(multiplicity: np.ndarray | None = None) -> dict[str, object]:
        m = np.ones(z_cells.size) if multiplicity is None else multiplicity[date_code]
        return fit_binomial_logit(design, k_cells * m, n_cells * m)

    point = fit()
    out.update(slope=float(point["coef"][1]), intercept=float(point["coef"][0]), converged=bool(point["converged"]), cells_with=int((k_cells > 0).sum()), cells_without=int((k_cells == 0).sum()))
    u_grid, probs = severity_grid()
    z_grid = {group: residual_quantile(garch_tail_models[scenario_key][asset], garch_fits[scenario_key][asset].z.to_numpy(), u_grid) for group, asset in SEVERITY_GROUP_ASSET.items()}

    def weights(coef: np.ndarray, nbar: np.ndarray) -> np.ndarray:
        mixture = sum(nbar[i] / (1.0 + np.exp(-np.clip(coef[0] + coef[1] * z_grid[group], -35, 35))) for i, group in enumerate(groups))
        w = probs * mixture
        return w / w.sum()

    if not (point["converged"] and point["coef"][1] > 0):
        return out
    above = (u_grid > g["u_star"]).astype(float)
    g_point = weights(point["coef"], pivot_n.mean(axis=0))
    rng = np.random.default_rng([SEVERITY_SEED, scenario_index, 2])
    slopes, mass, failed = [], [], 0
    for _ in range(N_BOOTSTRAP_SEVERITY):
        multiplicity = np.bincount(rng.integers(0, len(days), size=len(days)), minlength=len(days)).astype(float)
        refit = fit(multiplicity)
        if not refit["converged"]:
            failed += 1
            continue
        slopes.append(float(refit["coef"][1]))
        mass.append(float(weights(refit["coef"], (multiplicity @ pivot_n) / multiplicity.sum()) @ above))
    slope_ci = percentile_interval(np.array(slopes))
    out.update(
        slope_ci=slope_ci, boot_failed=failed, u_grid=u_grid, weights=g_point, mass=float(g_point @ above), mass_ci=percentile_interval(np.array(mass)),
        estimable=bool(slope_ci[0] > 0), n_obs=g["n_obs"], n_days=g["n_days"],
    )  # fmt: skip
    return out


severity_obs, severity_risk = load_severity_inputs()
severity_g: dict[str, dict[str, object]] = {}
severity_l: dict[str, dict[str, object]] = {}
severity_ab_rows: list[dict[str, object]] = []
for scenario_index, scenario_key in enumerate(SCENARIOS):
    folder = next(folder for folder, key in SCENARIO_KEY.items() if key == scenario_key)
    scenario_obs = severity_obs.loc[severity_obs["scenario"] == folder]
    severity_g[scenario_key] = empirical_g(scenario_key, scenario_obs, scenario_index, 1)
    severity_l[scenario_key] = logistic_l(scenario_key, scenario_obs, severity_risk, severity_g[scenario_key], scenario_index)
    ab = scenario_obs.loc[scenario_obs["group"].isin(SEVERITY_GROUP_ASSET) & scenario_obs["profile_ab_before"]]
    severity_ab_rows.append({"scenario": scenario_key, "obs_profiles_A_B": len(ab), "days_profiles_A_B": int(ab["date"].nunique()),
                             "minimum_met": bool(len(ab) >= SEVERITY_MIN_G_OBS and ab["date"].nunique() >= SEVERITY_MIN_G_DAYS)})  # fmt: skip

# ---- data check: events, wallets and collateral groups, and the quantile of the liquidation days ------------------------------------------------
check_rows = []
for scenario_key in SCENARIOS:
    folder = next(folder for folder, key in SCENARIO_KEY.items() if key == scenario_key)
    block = severity_obs.loc[severity_obs["scenario"] == folder]
    for group in [*SEVERITY_GROUP_ASSET, "other"]:
        part = block.loc[block["group"] == group]
        check_rows.append({"scenario": scenario_key, "group": group, "calls": int(part["n_calls"].sum()), "wallet_days": len(part), "wallets": part["user_id"].nunique(), "days": part["date"].nunique(),
                           "seized / covered (median)": float((part["seized_usd"] / part["covered_usd"]).median()) if len(part) else np.nan})  # fmt: skip
severity_check_df = pd.DataFrame(check_rows).set_index(["scenario", "group"])
display(severity_check_df.style.format({"seized / covered (median)": "{:.3f}"}).set_caption("Liquidations dated in [t - 60, t - 1] by collateral group (the seized / covered ratio is about 1 + the liquidation bonus, not a loss measure)"))

g_rows = []
for scenario_key, g in severity_g.items():
    g_rows.append({"scenario": scenario_key, "observations": g["n_obs"], "days": g["n_days"], **g["summary"], "u*": g["u_star"], "mass > u*": g["mass"], "mass lo": g["mass_ci"][0], "mass hi": g["mass_ci"][1]})
severity_g_df = pd.DataFrame(g_rows).set_index("scenario")
display(severity_g_df.style.format({c: "{:.4f}" for c in severity_g_df.columns if c not in ("observations", "days")}).set_caption("Variant G: quantile u of each (wallet, day, group) observation in the conditional distribution of its day, and the mass above the WETH break-even u*"))
display(pd.DataFrame(severity_ab_rows).set_index("scenario").style.set_caption("Check: observations of wallets of profiles A and B alone (estimated only if the minimum of G is met)"))

l_rows = []
for scenario_key, entry in severity_l.items():
    l_rows.append({"scenario": scenario_key, "days with": entry["days_with"], "days without": entry["days_without"], "estimable": entry["estimable"],
                   **({"slope": entry["slope"], "slope lo": entry["slope_ci"][0], "slope hi": entry["slope_ci"][1], "mass > u*": entry["mass"], "mass lo": entry["mass_ci"][0], "mass hi": entry["mass_ci"][1]} if "slope_ci" in entry else {})})  # fmt: skip
severity_l_df = pd.DataFrame(l_rows).set_index("scenario")
display(severity_l_df.style.format("{:.4f}", subset=[c for c in severity_l_df.columns if c not in ("days with", "days without", "estimable")], na_rep="-").set_caption("Variant L: data minimum, logistic slope on the standardised residual (bootstrap interval) and the mass above u*"))
for scenario_key, entry in severity_l.items():
    if not entry["estimable"]:
        print(f"[{scenario_key}] variant L not estimated: {entry['days_with']} days with / {entry['days_without']} days without liquidations (minimum {SEVERITY_MIN_L_DAYS_WITH} / {SEVERITY_MIN_L_DAYS_WITHOUT}) or an unusable fit")


# %%
def severity_selection() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outcome of steps 1 to 3 per variant and scenario (rows of the exported summary) and the evidence table of the variants."""
    rows, evidence = [], []
    for variant in ("G", "L"):
        for scenario_key in SCENARIOS:
            g, entry = severity_g[scenario_key], severity_l[scenario_key]
            if variant == "G":
                step1 = bool(g["n_obs"] >= SEVERITY_MIN_G_OBS and g["n_days"] >= SEVERITY_MIN_G_DAYS)
                mass, lo, hi = g["mass"], g["mass_ci"][0], g["mass_ci"][1]
            else:
                step1 = bool(entry["estimable"])
                mass, lo, hi = (entry["mass"], *entry["mass_ci"]) if step1 else (np.nan, np.nan, np.nan)
            step2 = bool(step1 and mass > 0 and hi > 0)
            share = g["realised_share"]
            step3 = bool(step2 and (g["realised_n"] == 0 or lo <= share <= hi))  # no crossing: not assessable, it does not exclude
            rows.append(
                {"scenario": SCENARIO_FOLDER_BY_KEY[scenario_key], "variant": variant, "n_obs": int(g["n_obs"]), "n_days": int(g["n_days"]), "u_star": g["u_star"], "mass_above_u_star": mass,
                 "mass_lo": lo, "mass_hi": hi, "realised_uncovered_share": share, "step1": step1, "step2": step2, "step3": step3}
            )  # fmt: skip
            evidence.append({"variant": variant, "scenario": scenario_key, "1 data minimum": "pass" if step1 else "fail",
                             "2 loss region": ("pass" if step2 else "fail") if step1 else "-", "3 realised share": ("pass" if step3 else "fail") if step2 else "-",
                             "mass above u*": f"{mass:.4f} [{lo:.4f}, {hi:.4f}]" if step1 else "-", "realised uncovered": f"{g['realised_k']} / {g['realised_n']} = {share:.4f}"})  # fmt: skip
    summary = pd.DataFrame(rows)
    survivors = summary.groupby("variant")[["step1", "step2", "step3"]].all().all(axis=1)  # a variant must pass steps 1-3 in both scenarios
    summary["adopted"] = summary["variant"].map(survivors).astype(bool)
    return summary, pd.DataFrame(evidence).set_index(["variant", "scenario"])


SCENARIO_FOLDER_BY_KEY: dict[str, str] = {key: folder for folder, key in SCENARIO_KEY.items()}
severity_summary_df, severity_evidence_df = severity_selection()
display(severity_evidence_df.style.set_caption("Selection steps 1 to 3 (a variant has to pass each step in both scenarios; step 4, the width of the ECL/EAD interval, is evaluated in notebook 04 for the survivors)"))
if severity_summary_df["adopted"].any():
    print("Variants that pass steps 1-3 in both scenarios (candidates for step 4 in notebook 04):", sorted(severity_summary_df.loc[severity_summary_df["adopted"], "variant"].unique()))
else:
    print("No variant passes steps 1-3 in both scenarios: none is adopted and LGD3 remains the tail severity.")


def plot_liquidation_quantiles() -> None:
    """Empirical cdf of the quantile u of the liquidation observations on the return-period scale, with the break-even u* of each scenario."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for scenario_key in SCENARIOS:
        g, color = severity_g[scenario_key], SCENARIO_COLORS[scenario_key]
        u = np.sort(g["u"])
        ax.step(1.0 / (1.0 - u), np.arange(1, u.size + 1) / u.size, where="post", color=color, lw=1.6, label=f"{scenario_key}: G ({g['n_obs']} observations, {g['n_days']} days)")
        ax.axvline(1.0 / (1.0 - g["u_star"]), color=color, ls="--", lw=1.0, label=f"{scenario_key}: u* = {g['u_star']:.4f}")
    ax.set_xscale("log")
    ax.set(xlabel="Return period 1/(1 - u) of the conditional quantile of the liquidation day (days)", ylabel="Share of observations", title="Quantile of the liquidation days in [t - 60, t - 1] (u* = break-even of a WETH-only wallet at HF = 1)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()


plot_liquidation_quantiles()

# %% [markdown]
# **Reading (full-data run).**
#
# - **Where the liquidations fall.** In the baseline, 113 observations (wallet $\times$ day $\times$ group) on 41 days: median $u$ 0.82, 17% of the observations above 0.95, none above 0.99 and a maximum of 0.978. In the stress scenario, 832 observations on 50 days: median 0.87, 45% above 0.95, none above 0.99 and a maximum of 0.989. UNI has no baseline liquidation. Before $t$ the liquidations happen on days that do not reach the loss threshold.
# - **The loss region is empty for G.** The break-even quantile of a WETH-only wallet at $HF = 1$ is $u^* = 0.9987$ in the baseline and 0.9950 in the stress scenario; no observation is above it, so the mass above $u^*$ is 0 with the interval $[0, 0]$, in the profiles A and B alone as well. The window does not inform about the loss region: it does not say that the loss is zero.
# - **L fills the region by extrapolation.** The logistic slope on the standardised residual is 1.02 (bootstrap interval 0.34 to 1.25) in the baseline and 1.07 (0.60 to 1.76) in the stress scenario, and the mass above $u^*$ is 0.23 [0.01; 0.35] and 0.33 [0.07; 0.65]. That mass comes from carrying an exponential logit slope into the GPD tail, where there is no observation; the stress scenario has exactly the 10 calendar days without liquidations that the minimum asks for.
# - **Realised uncovered debt.** 3 of 106 observations with both snapshots (2.8%) leave debt that the collateral does not cover on the next snapshot in the baseline, and 7 of 811 (0.9%) in the stress scenario. G, with an interval $[0, 0]$, is outside in both; L is inside in the baseline and outside in the stress scenario (its interval $[0.07; 0.65]$ lies above 0.9%).
# - **Result.** G passes step 1 and fails step 2; L passes steps 1 and 2 and fails step 3. No variant is adopted and **LGD3 remains the tail severity**. Within $[t - 60, t - 1]$ liquidations happen on days that do not reach the loss threshold and leave almost no uncovered debt; the window supports neither a zero conditional severity nor the extrapolated positive one, which is the reason to keep a conservative tail severity with its assumptions stated.

# %% [markdown]
# ### 19.11 Sensitivity: an asymmetric (GJR) variance for UNI
#
# The symmetric GARCH(1,1) of Section 19.2 lets a rise and a fall of the same size move the next-day variance by the same amount. For UNI, whose losses show no volatility clustering (Section 19.1) and whose residual tail has a shape at the boundary (Section 19.4), this section asks whether an **asymmetric** variance changes the UNI result. It is a **sensitivity**, specified before it was computed (on 2026-11-14): LGD3 and every number of Sections 1-19.10 stay as they are, only UNI is refitted, and nothing here is a correction of them.
#
# **Model.** The GJR-GARCH(1,1) (Glosten, Jagannathan and Runkle, 1993) with a constant mean, on the same 730 losses of UNI of each scenario (dates $t - 730, \dots, t - 1$), by normal quasi-maximum likelihood with robust standard errors, as in Section 19.2:
#
# $$
# \sigma_t^2 = \omega + \big(\alpha + \gamma\,\mathbb{1}\{\varepsilon_{t-1} < 0\}\big)\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2, \qquad \varepsilon_t = X_t - \mu .
# $$
#
# It is `arch_model(100 * x, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal")`; the persistence is $\alpha + \gamma/2 + \beta$ (the indicator has probability 1/2 for a symmetric $Z$) and is asserted $< 1$.
#
# **Sign convention (read it before the table).** The model is fitted on the **losses** $X_t = -r_t$, not on the returns, and the asymmetric term of `arch` acts on the **negative** innovations of $X$: $\varepsilon_{t-1} < 0$ means that the loss was below its mean, i.e. the **price rose** more than its average. Therefore:
#
# - $\gamma = 0$: symmetric (the model of Section 19.2).
# - $\gamma > 0$: a price **rise** raises the next-day variance by $\alpha + \gamma$ per unit of squared innovation and a price **fall** only by $\alpha$, so rises matter more than falls.
# - $\gamma < 0$ (allowed while $\alpha + \gamma \ge 0$): falls matter more than rises, the usual leverage effect of equity returns, which in this convention shows up with a negative sign.
#
# **What is reported.** By scenario, symmetric versus GJR: $\omega$, $\alpha$, $\gamma$, $\beta$ with robust standard errors (the estimation scale of Section 19.2: $100\,X$), the 95% interval of $\gamma$ ($\hat\gamma \pm z_{0.975}\,\mathrm{se}(\hat\gamma)$), the persistence, the log-likelihood, AIC and BIC (informative only: they decide nothing) and the residual diagnostics of Section 19.3 for the GJR residuals. Then exactly the LGD3 chain of Sections 19.4-19.6 on the GJR residuals: POT/GPD with the threshold rule in force (`fit_residual_tail`), $\sigma_{t+1}$ (the one-step forecast of `arch`, checked against the manual recursion $\sigma_{t+1}^2 = \omega + (\alpha + \gamma\,\mathbb{1}\{\varepsilon_t < 0\})\,\varepsilon_t^2 + \beta\,\sigma_t^2$), the conditional $VaR_{0.99}$ and $ES_{0.99}$, the conditional ES price shock, and the single-asset LGD at $HF_{entry} = 1$ with the $LT$ and $LB$ of the UNI reserve (LGD1-cond at the ES price shock, LGD3 averaged over the 1,000 conditional tail nodes). The symmetric rows are recomputed with the same functions and must reproduce Sections 19.5-19.6 exactly (the cell checks it). The GJR tail nodes are exported in Section 24.9 for notebook 04.
#
# **Reading rule (fixed beforehand, applied scenario by scenario).** If the 95% interval of $\gamma$ includes 0, the asymmetry cannot be told apart from zero with these data. If it excludes 0, the change of the UNI LGD under the GJR is reported as a sensitivity and not as a correction.
#
# **Limitations kept.** 730 observations, so one extreme observation can dominate the estimate of $\gamma$; the boundary value of $\beta$ in the stress scenario (Section 19.2); and no bootstrap interval for the GJR chain (the intervals of Section 19.7 refer to the symmetric model).

# %%
GJR_ASSET: str = "UNI"
GJR_METHOD: str = "gjr_evt"  # the `method` label of the exported nodes (the symmetric conditional nodes are "garch_evt")


def information_criteria(log_likelihood: float, n_params: int, n_obs: int) -> tuple[float, float]:
    """Akaike and Bayesian information criteria, AIC = 2k - 2 logL and BIC = k ln(n) - 2 logL."""
    return 2.0 * n_params - 2.0 * log_likelihood, n_params * float(np.log(n_obs)) - 2.0 * log_likelihood


def wald_interval(estimate: float, std_err: float, z_crit: float = Z_CRIT) -> tuple[float, float]:
    """Wald interval estimate +- z_crit * std_err."""
    return estimate - z_crit * std_err, estimate + z_crit * std_err


def gjr_next_variance(omega: float, alpha: float, gamma: float, beta: float, eps_last: float, sigma2_last: float) -> float:
    """One-step GJR variance omega + (alpha + gamma 1{eps < 0}) eps^2 + beta sigma^2 from the last innovation and the last variance."""
    return omega + (alpha + gamma * float(eps_last < 0.0)) * eps_last**2 + beta * sigma2_last


@dataclass(frozen=True)
class GjrFit(GarchFit):
    """GJR-GARCH(1,1) QML fit of the daily loss (estimation scale: 100 * x); ``persistence`` is alpha + gamma / 2 + beta."""

    aic: float
    bic: float

    @property
    def gamma(self) -> float:
        """Asymmetric term; it acts on the negative innovations of the loss, i.e. on price rises (see the sign convention above)."""
        return float(self.params["gamma[1]"])

    @property
    def persistence(self) -> float:
        """alpha + gamma / 2 + beta (a symmetric innovation is negative with probability 1/2)."""
        return self.alpha + 0.5 * self.gamma + self.beta


def fit_gjr(x: pd.Series, scenario_key: str, asset: str) -> GjrFit:
    """Fit a GJR-GARCH(1,1) (constant mean, normal QML, robust errors) and the one-step-ahead forecast on the loss series x.

    Args:
        x: Daily log-losses (decimals), indexed by candle date; the model is fitted on the losses, not on the returns.
        scenario_key: Scenario label.
        asset: Asset label (names the residual series).

    Raises:
        RuntimeError: If the optimizer does not converge.
        ValueError: If arch rescaled the data, the forecast does not originate at the last observation, the manual one-step variance
            differs from the forecast of arch or the information criteria differ from those of arch.
    """
    model = arch_model((GARCH_SCALE * x).rename("y"), mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal")
    result = model.fit(disp="off")
    key = f"[{scenario_key}] {asset} GJR"
    if result.convergence_flag != 0:
        raise RuntimeError(f"{key}: optimizer did not converge (flag {result.convergence_flag})")
    if result.scale != 1.0:
        raise ValueError(f"{key}: arch rescaled the data by {result.scale}; the unit conversions assume none")
    forecast = result.forecast(horizon=1)
    if forecast.variance.index[-1] != x.index[-1]:
        raise ValueError(f"{key}: the forecast originates at {forecast.variance.index[-1]}, not at the last loss {x.index[-1]}")
    params = result.params
    manual = gjr_next_variance(
        float(params["omega"]), float(params["alpha[1]"]), float(params["gamma[1]"]), float(params["beta[1]"]),
        GARCH_SCALE * float(x.iloc[-1]) - float(params["mu"]), float(result.conditional_volatility.iloc[-1]) ** 2,
    )
    if not np.isclose(manual, float(forecast.variance.iloc[-1, 0]), rtol=1e-8, atol=0.0):
        raise ValueError(f"{key}: the manual one-step variance ({manual:.6e}) differs from the forecast of arch ({float(forecast.variance.iloc[-1, 0]):.6e})")
    aic, bic = information_criteria(float(result.loglikelihood), len(params), x.size)
    if not (np.isclose(aic, result.aic, rtol=1e-10, atol=0.0) and np.isclose(bic, result.bic, rtol=1e-10, atol=0.0)):
        raise ValueError(f"{key}: the information criteria differ from those of arch")
    return GjrFit(
        scenario=scenario_key, asset=asset, mean_model="Constant", params=params, std_err=result.std_err, p_values=result.pvalues,
        z=result.std_resid.dropna().rename(asset), cond_vol=result.conditional_volatility,
        mu_next=float(forecast.mean.iloc[-1, 0]) / GARCH_SCALE, sigma_next=float(np.sqrt(forecast.variance.iloc[-1, 0])) / GARCH_SCALE,
        log_likelihood=float(result.loglikelihood), aic=aic, bic=bic,
    )


def parameter_row(fit: GarchFit) -> dict[str, float]:
    """omega, alpha, gamma, beta with robust standard errors, the interval of gamma, persistence, log-likelihood, AIC and BIC of a symmetric or GJR fit."""
    is_gjr = isinstance(fit, GjrFit)
    gamma = fit.gamma if is_gjr else np.nan
    gamma_se = float(fit.std_err["gamma[1]"]) if is_gjr else np.nan
    gamma_low, gamma_high = wald_interval(gamma, gamma_se) if is_gjr else (np.nan, np.nan)
    aic, bic = (fit.aic, fit.bic) if is_gjr else information_criteria(fit.log_likelihood, len(fit.params), fit.z.size)
    return {
        "omega": fit.omega, "omega_se": float(fit.std_err["omega"]), "alpha": fit.alpha, "alpha_se": float(fit.std_err["alpha[1]"]),
        "gamma": gamma, "gamma_se": gamma_se, "gamma_low": gamma_low, "gamma_high": gamma_high, "alpha_plus_gamma": fit.alpha + gamma,
        "beta": fit.beta, "beta_se": float(fit.std_err["beta[1]"]), "persistence": fit.persistence,
        "log_likelihood": fit.log_likelihood, "aic": aic, "bic": bic,
    }


def gjr_chain_row(scenario_key: str, fit: GarchFit, tail: TailModel) -> dict[str, float]:
    """The LGD3 chain of Sections 19.5-19.6 for UNI: sigma_{t+1}, conditional VaR, ES and price shock, and the single-asset LGD at HF = 1.

    Raises:
        ValueError: If a conditional risk check fails or LGD3 is negative or below LGD1-cond (Jensen).
    """
    risk = conditional_risk(fit, tail, CONFIDENCE_LEVEL)
    nodes = conditional_tail_shocks(fit.mu_next, fit.sigma_next, tail, CONFIDENCE_LEVEL)
    lt, lb = (float(value) for value in breakeven_df.loc[(scenario_key, GJR_ASSET, GJR_ASSET), ["lt", "lb"]])
    lgd1_cond, lgd3 = float(lgd_single_asset_hf1(risk["es99_price_shock_cond"], lt, lb)), float(lgd_single_asset_hf1(nodes, lt, lb).mean())
    if lgd3 < 0.0 or lgd3 < lgd1_cond - 1e-12:
        raise ValueError(f"[{scenario_key}] {GJR_ASSET}: LGD3 = {lgd3:.6f} is negative or below LGD1-cond = {lgd1_cond:.6f} (Jensen)")
    return {
        "sigma_next": fit.sigma_next, "sigma_ratio": fit.sigma_ratio, "mu_next": fit.mu_next, "u_z": tail.selection.threshold,
        "threshold_quantile": tail.selection.quantile, "n_exc_z": float(tail.fit.n_exceedances), "xi_z": tail.fit.xi, "b_z": tail.fit.sigma,
        "var99_cond": risk["var99_cond"], "es99_cond": risk["es99_cond"], "es99_price_shock_cond": risk["es99_price_shock_cond"],
        "lgd1_cond": lgd1_cond, "lgd3": lgd3,
    }


gjr_fits: dict[str, GjrFit] = {scenario_key: fit_gjr(losses[scenario_key][GJR_ASSET], scenario_key, GJR_ASSET) for scenario_key in SCENARIOS}
for scenario_key, gjr_fit in gjr_fits.items():
    if not gjr_fit.persistence < 1.0:
        raise ValueError(f"[{scenario_key}] {GJR_ASSET}: GJR persistence alpha + gamma/2 + beta = {gjr_fit.persistence:.4f} >= 1")
    if gjr_fit.z.size != losses[scenario_key][GJR_ASSET].size:
        raise ValueError(f"[{scenario_key}] {GJR_ASSET}: the GJR residual series lost observations")
    if min(gjr_fit.alpha, gjr_fit.beta) < 1e-4:
        logger.warning("[%s] %s GJR: alpha = %.4f, beta = %.4f at the boundary", scenario_key, GJR_ASSET, gjr_fit.alpha, gjr_fit.beta)
    if abs(gjr_fit.alpha + gjr_fit.gamma) < 1e-4:
        logger.warning(
            "[%s] %s GJR: alpha + gamma = %.2e, the arch constraint alpha + gamma >= 0 binds (price rises do not move the next-day variance); the Wald interval of gamma is not reliable at that point",
            scenario_key, GJR_ASSET, gjr_fit.alpha + gjr_fit.gamma,
        )
gjr_tails: dict[str, TailModel] = {scenario_key: fit_residual_tail(gjr_fits[scenario_key].z, scenario_key, GJR_ASSET) for scenario_key in SCENARIOS}
for scenario_key, gjr_tail in gjr_tails.items():
    if gjr_tail.selection.method == "stability_fallback_xi_nonpositive":
        logger.warning("[%s] %s GJR: no residual threshold yields xi > 0; flattest band point retained", scenario_key, GJR_ASSET)

SPEC_LABELS: dict[str, str] = {"symmetric": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)"}
gjr_models: dict[str, dict[str, tuple[GarchFit, TailModel]]] = {
    scenario_key: {"symmetric": (garch_fits[scenario_key][GJR_ASSET], garch_tail_models[scenario_key][GJR_ASSET]), "gjr": (gjr_fits[scenario_key], gjr_tails[scenario_key])}
    for scenario_key in SCENARIOS
}
gjr_params_df = pd.DataFrame(
    [{"scenario": scenario_key, "spec": spec, **parameter_row(fit)} for scenario_key, by_spec in gjr_models.items() for spec, (fit, _) in by_spec.items()]
).set_index(["scenario", "spec"])
gjr_chain_df = pd.DataFrame(
    [{"scenario": scenario_key, "spec": spec, **gjr_chain_row(scenario_key, fit, tail)} for scenario_key, by_spec in gjr_models.items() for spec, (fit, tail) in by_spec.items()]
).set_index(["scenario", "spec"])

for scenario_key in SCENARIOS:  # the symmetric rows must reproduce Sections 19.5-19.6
    symmetric = gjr_chain_df.loc[(scenario_key, "symmetric")]
    reference = garch_results_df.loc[(scenario_key, GJR_ASSET)]
    if not (
        np.isclose(symmetric["es99_price_shock_cond"], reference["es99_price_shock_cond"], rtol=0.0, atol=1e-12)
        and np.isclose(symmetric["es99_cond"], reference["es99_cond"], rtol=0.0, atol=1e-12)
        and np.isclose(symmetric["lgd3"], garch_lgd_df.loc[(scenario_key, GJR_ASSET), "lgd3"], rtol=0.0, atol=1e-12)
    ):
        raise ValueError(f"[{scenario_key}] {GJR_ASSET}: the symmetric rows of Section 19.11 differ from Sections 19.5-19.6")
print(f"Symmetric UNI rows reproduce Sections 19.5-19.6 exactly; GJR one-step variance equals the manual recursion in {len(gjr_fits)}/{len(SCENARIOS)} fits")

display(
    gjr_params_df.style.format(precision=4, na_rep="-").format({"log_likelihood": "{:.2f}", "aic": "{:.2f}", "bic": "{:.2f}"})
    .set_caption(
        "UNI: symmetric GARCH(1,1) versus GJR-GARCH(1,1), robust standard errors (omega in the 100 * x scale squared; gamma acts on price rises, see the sign convention; "
        "persistence = alpha + gamma / 2 + beta; AIC and BIC informative only)"
    )
)

# %%
gjr_diagnostics_df = pd.DataFrame(
    [{"scenario": scenario_key, "spec": spec, **residual_diagnostics(fit.z)} for scenario_key, by_spec in gjr_models.items() for spec, (fit, _) in by_spec.items()]
).set_index(["scenario", "spec"])
display(
    gjr_diagnostics_df.style.format(precision=4).map(highlight_rejections, subset=diagnostic_p_columns)
    .set_caption("UNI standardised residuals, symmetric versus GJR: moments, Ljung-Box on z and z^2 (10, 20 lags) and ARCH-LM (10 lags); bold red: rejects at 5%")
)

# %%
display(
    gjr_chain_df.style.format(precision=4)
    .format({"threshold_quantile": "{:.3f}", "n_exc_z": "{:.0f}", "sigma_ratio": "{:.2f}", "mu_next": "{:.5f}", "es99_price_shock_cond": "{:.2%}", "lgd1_cond": "{:.2%}", "lgd3": "{:.2%}"})
    .set_caption(
        f"UNI, symmetric versus GJR: residual GPD (u_Z, xi, b), sigma_(t+1), conditional VaR and ES at p = {CONFIDENCE_LEVEL} (daily log-loss), conditional ES price shock "
        "and single-asset LGD at HF = 1 with the LT and LB of the UNI reserve"
    )
)
gjr_change_df = pd.DataFrame(
    {
        scenario_key: {
            "gamma": gjr_params_df.loc[(scenario_key, "gjr"), "gamma"], "gamma_low": gjr_params_df.loc[(scenario_key, "gjr"), "gamma_low"],
            "gamma_high": gjr_params_df.loc[(scenario_key, "gjr"), "gamma_high"],
            "sigma_next_ratio_gjr_to_symmetric": gjr_chain_df.loc[(scenario_key, "gjr"), "sigma_next"] / gjr_chain_df.loc[(scenario_key, "symmetric"), "sigma_next"],
            "price_shock_change": gjr_chain_df.loc[(scenario_key, "gjr"), "es99_price_shock_cond"] - gjr_chain_df.loc[(scenario_key, "symmetric"), "es99_price_shock_cond"],
            "lgd3_symmetric": gjr_chain_df.loc[(scenario_key, "symmetric"), "lgd3"], "lgd3_gjr": gjr_chain_df.loc[(scenario_key, "gjr"), "lgd3"],
            "lgd3_change": gjr_chain_df.loc[(scenario_key, "gjr"), "lgd3"] - gjr_chain_df.loc[(scenario_key, "symmetric"), "lgd3"],
        }
        for scenario_key in SCENARIOS
    }
).T
gjr_change_df["gamma_interval_excludes_zero"] = (gjr_change_df["gamma_low"] > 0.0) | (gjr_change_df["gamma_high"] < 0.0)
display(
    gjr_change_df.style.format(precision=4, subset=["gamma", "gamma_low", "gamma_high", "sigma_next_ratio_gjr_to_symmetric"])
    .format("{:+.2%}", subset=["price_shock_change", "lgd3_change"]).format("{:.2%}", subset=["lgd3_symmetric", "lgd3_gjr"])
    .set_caption("UNI: gamma with its 95% interval (the reading rule) and the change of the conditional price shock and of LGD3 under the GJR (sensitivity, not a correction)")
)
for scenario_key, row in gjr_change_df.iterrows():
    if row["gamma_interval_excludes_zero"]:
        print(f"[{scenario_key}] the 95% interval of gamma [{row['gamma_low']:.3f}; {row['gamma_high']:.3f}] excludes 0: the change of the UNI LGD3 under the GJR is reported ({row['lgd3_change']:+.4%}), as a sensitivity")
    else:
        print(f"[{scenario_key}] the 95% interval of gamma [{row['gamma_low']:.3f}; {row['gamma_high']:.3f}] includes 0: the asymmetry cannot be told apart from zero with these data")


# %%
def plot_gjr_volatility() -> None:
    """Annualised conditional volatility of UNI under the symmetric and the GJR variance in both scenarios, with sigma_{t+1} at t."""
    annualise = np.sqrt(DAYS_PER_YEAR) / GARCH_SCALE
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(15, 4.6), sharey=True)
    for ax, scenario_key in zip(axes, SCENARIOS):
        for spec, color in (("symmetric", "grey"), ("gjr", SCENARIO_COLORS[scenario_key])):
            fit, _ = gjr_models[scenario_key][spec]
            ax.plot(fit.cond_vol.index, fit.cond_vol * annualise, color=color, lw=1.0, alpha=0.9, label=f"{SPEC_LABELS[spec]}: $\\sigma_t$")
            ax.scatter([pd.Timestamp(VALUATION_DATES[scenario_key])], [fit.sigma_next * np.sqrt(DAYS_PER_YEAR)], color=color, marker="*", s=150, edgecolor="black", zorder=5)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(title=f"UNI, {scenario_key} (stars: $\\sigma_{{t+1}}$)", ylabel="Annualised volatility")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("UNI: conditional volatility of the symmetric GARCH(1,1) and of the GJR-GARCH(1,1)", fontsize=13, y=1.02)
    fig.tight_layout()
    plt.show()


plot_gjr_volatility()

# %% [markdown]
# **Reading (full-data run; UNI only, sensitivity).**
#
# - **Asymmetry (the reading rule).** *Baseline:* $\hat\gamma$ = $-$0.230 (robust s.e. 0.122), 95% interval $[-0.469; 0.009]$: it **includes 0, so the asymmetry cannot be told apart from zero with these data**. *Stress:* $\hat\gamma$ = $-$0.283 (s.e. 0.143), interval $[-0.564; -0.002]$: it excludes 0, by a small margin. In both scenarios the point estimate is negative, i.e. in this convention a price **fall** raises the next-day variance more than a rise, the opposite sign of the one that would make rises matter more. Both fits sit on the constraint $\alpha + \gamma \ge 0$ of `arch` ($\hat\alpha + \hat\gamma$ = 0 up to $10^{-6}$): the model says that a price rise does not move the next-day variance at all, and at that point the Wald interval is not a reliable measure of the uncertainty of $\gamma$, so the exclusion of 0 in the stress scenario is weak evidence.
# - **Parameters.** Baseline, symmetric against GJR: $\alpha$ 0.068 (s.e. 0.040) against 0.230 (0.114), $\beta$ 0.835 (0.111) against 0.648 (0.139), persistence 0.903 against 0.763. Stress: $\alpha$ 0.139 (0.081) against 0.283 (0.141), $\beta$ 0.000 (0.120) against 0.233 (0.210), persistence 0.139 against 0.374; the symmetric fit has $\beta$ on its boundary and the GJR fit does not. AIC (4,351.96 and 4,288.84 against 4,340.96 and 4,270.95) and BIC (4,370.33 and 4,307.22 against 4,363.92 and 4,293.92) are lower for the GJR, with one more parameter; they are informative and decide nothing.
# - **Residual diagnostics.** The GJR residuals look like the symmetric ones: no rejection of Ljung-Box on $\hat z$ or $\hat z^2$ nor of ARCH-LM (all p-values above 0.43), skewness $-$1.62 and $-$1.72 and excess kurtosis 16.4 and 17.1 (baseline and stress), so the heavy tail is still in the residuals and the GPD of the next step is still needed.
# - **The LGD3 chain.** The residual GPD keeps a negative shape in both scenarios, with the threshold rule at its fallback (the flattest point of the band): $\hat\xi$ = $-$0.308 at the 0.935 quantile (48 exceedances) in the baseline, against $-$0.074 at 0.880 (88) for the symmetric model, and $-$0.119 at 0.890 (81) in the stress scenario, against $-$0.201 at 0.855 (106). Baseline, symmetric against GJR: $\sigma_{t+1}$ 0.0496 against 0.0433 (ratio 0.87), conditional ES price shock 13.81% against 11.49%, LGD1-cond 0 in both, **LGD3 0.43% against 0.00%**. Stress: $\sigma_{t+1}$ 0.0513 against 0.0586 (ratio 1.14), price shock 13.72% against 15.39%, **LGD3 0.003% against 0.138%**. All the LGD3 values are close to 0 for a position liquidated at $HF = 1$ with the UNI reserve parameters; the change in percentage points is small and the relative change is large only because the base is near 0.
# - **Which branch applies.** Baseline: the interval includes 0, so the text says that the asymmetry cannot be told apart from zero with these data; the table shows that the baseline LGD3 of UNI goes from 0.43% to 0.00% under the GJR, but with an interval that includes 0 this is not read as the effect of an asymmetry. Stress: the interval excludes 0 (with the caveat above), so the change is reported as a **sensitivity, not as a correction**: LGD3 of UNI +0.13 percentage points (0.003% to 0.138%) and a conditional ES price shock 1.7 points higher. LGD3 and every number of the previous sections stay as they are.
# - **What the comparison supports.** The baseline LGD3 of UNI is small and it depends on how the variance specification treats the rise in the window: the symmetric $\sigma_{t+1}$ is 15% higher than the GJR one. That is all. The direction of the point estimates is the one that such a story would need ($\hat\gamma < 0$: a rise would not raise the next-day variance, and the baseline $\sigma_{t+1}$ is lower under the GJR), but the comparison does not support attributing the baseline LGD of UNI to a particular price episode, such as the rise of 2024-02-23: the asymmetry is not distinguishable from zero in the baseline, the estimate sits on a constraint, and no comparison specific to that episode was made.
# - **Limitations kept.** 730 observations, so a single extreme observation can dominate $\hat\gamma$; the boundary value of $\beta$ of the symmetric fit in the stress scenario and the binding constraint $\alpha + \gamma \ge 0$ of the GJR fits; the residual shape $\hat\xi < 0$ at the fallback threshold in all four fits; and no bootstrap interval for the GJR chain, so the differences above are point estimates without a sampling interval (the intervals of Section 19.7 refer to the symmetric model).


# %% [markdown]
# ## Appendix: discarded alternatives (higher confidence levels and multi-day horizons)
#
# These sections keep the sensitivities that are not carried forward: the ES at $p = 0.995$ and $0.999$ (Section 20), the Monte Carlo ES of the $h$-day loss (Section 21) and the break-even and tail-averaged LGD comparisons at those levels and horizons (Sections 22-23). They are not LGD candidates. The main LGD alternatives are LGD1 (the price shock $\mathbb{E}[1 - e^{-X} \mid X > VaR_{0.99}]$ evaluated in the LGD formula; Sections 16-17) and LGD2 (the tail-averaged LGD; Section 18); LGD3 (the tail-averaged LGD over the GARCH-EVT conditional quantiles) is in Section 19. The appendix also builds the full shock grid and tail node table that Section 24 exports.

# %% [markdown]
# ### 20. Expected Shortfall at higher confidence levels ($p$ = 0.99, 0.995, 0.999)
#
# Sections 11-12 report $ES_{0.99}$. With the fitted model unchanged ($u^*$, $\hat\xi$, $\hat\sigma$, $\zeta_u$), this section reports, for $p \in \{0.99, 0.995, 0.999\}$, the daily $VaR_p$, the daily $ES_p$ (log-loss units) and the arithmetic price shock $\mathbb{E}[1 - e^{-X} \mid X > VaR_p]$, reusing `gpd_value_at_risk`, `gpd_expected_shortfall` and `gpd_expected_price_drop` of Section 11.
#
# The 95% interval of $ES_p$ is the bootstrap of Section 12 (`bootstrap_expected_shortfall`, same $B$ = `N_BOOTSTRAP_ES`, same random stream `es_bootstrap`). The $B$ replicates $(\xi^*_b, \sigma^*_b)$ stored in `bootstrap_replicates` are re-evaluated with the closed-form $ES_p$ at each level; this is identical to calling `bootstrap_expected_shortfall` again with the same stream for each $p$ (the resamples and refits do not depend on $p$), without repeating the MLE refits. The replicates are therefore paired across levels, and the $p = 0.99$ rows must reproduce Sections 11-12 exactly; the cell below checks it. The interval refers to `es` (log-loss units), not to the price shock.
#
# **$p = 0.999$ is an out-of-sample extrapolation.** The return period of a $p$-level daily loss is $1/(1-p)$ days: 100 days for $p$ = 0.99, 200 for 0.995 and **1,000 for 0.999, which exceeds the 730 observations of each window** (the expected number of sample days beyond $VaR_{0.999}$ is 0.73). The figure rests entirely on the GPD shape $\hat\xi$ extrapolated beyond the data and cannot be checked against history. The bootstrap interval only captures the sampling error of $(\hat\xi, \hat\sigma)$ **given** that the GPD form holds, so it understates the model risk at this level. The column `out_of_sample` is `True` when the return period exceeds the number of observations, and the rows are shaded.

# %%
ES_LEVELS: tuple[float, ...] = (0.99, 0.995, 0.999)
if CONFIDENCE_LEVEL not in ES_LEVELS:
    raise ValueError(f"ES_LEVELS {ES_LEVELS} must include CONFIDENCE_LEVEL = {CONFIDENCE_LEVEL}")


def return_period_days(p: float, horizon_days: int = 1) -> float:
    """Mean number of days between two exceedances of VaR_p of the h-day loss, h / (1 - p)."""
    return horizon_days / (1.0 - p)


def is_out_of_sample(p: float, n_obs: int, horizon_days: int = 1) -> bool:
    """Flag a risk level whose return period exceeds the number of daily observations of the window."""
    return return_period_days(p, horizon_days) > n_obs


def bootstrap_es_at_level(model: TailModel, replicates: pd.DataFrame, p: float) -> pd.Series:
    """ES_p of every bootstrap replicate of Section 12; failed fits and replicates with xi* >= 1 stay NaN."""
    es_at_level = pd.Series(np.nan, index=replicates.index, name="es")
    for b in replicates.index[replicates["es"].notna()]:
        es_at_level[b] = gpd_expected_shortfall(
            model.selection.threshold, replicates.at[b, "xi"], replicates.at[b, "sigma"], model.zeta_u, p
        )
    return es_at_level


multilevel_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        for level in ES_LEVELS:
            params = (model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u, level)
            valid_es = bootstrap_es_at_level(model, bootstrap_replicates[scenario_key][asset], level).dropna()
            if valid_es.size < 0.95 * N_BOOTSTRAP_ES:
                logger.warning(
                    "[%s] %s p=%s: only %d/%d valid ES bootstrap replicates",
                    scenario_key, asset, level, valid_es.size, N_BOOTSTRAP_ES,
                )
            multilevel_rows.append(
                {
                    "scenario": scenario_key,
                    "asset": asset,
                    "confidence_level": level,
                    "var": gpd_value_at_risk(*params),
                    "es": gpd_expected_shortfall(*params),
                    "es_ci_low": valid_es.quantile(ci_alpha / 2),
                    "es_ci_high": valid_es.quantile(1.0 - ci_alpha / 2),
                    "es_price_drop": gpd_expected_price_drop(*params),
                    "return_period_days": return_period_days(level),
                    "n_obs": model.n_obs,
                    "out_of_sample": is_out_of_sample(level, model.n_obs),
                }
            )

multilevel_df = pd.DataFrame(multilevel_rows).set_index(["scenario", "asset", "confidence_level"])

# The p = 0.99 rows must reproduce Sections 11-12 (same model, same bootstrap stream).
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        reference = pd.concat(
            [
                risk_df.loc[(scenario_key, asset), ["var", "es", "es_price_drop"]],
                bootstrap_summary_df.loc[(scenario_key, asset), ["es_ci_low", "es_ci_high"]],
            ]
        ).astype(float)
        current = multilevel_df.loc[(scenario_key, asset, CONFIDENCE_LEVEL), reference.index].astype(float)
        if not np.allclose(current, reference, rtol=1e-12, atol=0.0):
            raise ValueError(f"[{scenario_key}] {asset}: p = {CONFIDENCE_LEVEL} row differs from Sections 11-12")
print(f"p = {CONFIDENCE_LEVEL} rows reproduce Sections 11-12 (VaR, ES, price drop and bootstrap CI) for all scenarios and assets")

out_of_sample_levels = sorted(
    multilevel_df.index.get_level_values("confidence_level")[multilevel_df["out_of_sample"].to_numpy()].unique()
)
logger.warning(
    "%d/%d (scenario, asset, p) rows are out-of-sample extrapolations (return period > n_obs): p = %s",
    int(multilevel_df["out_of_sample"].sum()), len(multilevel_df), out_of_sample_levels,
)


def shade_out_of_sample(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise CSS that shades the out-of-sample rows of a Styler."""
    css = np.where(frame["out_of_sample"].to_numpy()[:, None], "background-color: #fde0dd", "")
    return pd.DataFrame(np.broadcast_to(css, frame.shape), index=frame.index, columns=frame.columns)


display(
    multilevel_df.style.format(precision=4)
    .format({"es_price_drop": "{:.2%}", "return_period_days": "{:,.0f}"})
    .apply(shade_out_of_sample, axis=None)
    .set_caption(
        f"GPD-POT VaR_p, ES_p (daily log-loss) and ES price shock; {CI_LEVEL:.0%} bootstrap CI of ES (B = {N_BOOTSTRAP_ES}); "
        "shaded: out-of-sample extrapolation"
    )
)


# %% [markdown]
# ### 21. Expected Shortfall of the $h$-day loss (Monte Carlo)
#
# The collateral can keep falling between the liquidation trigger and the moment the position is closed. The loss over $h$ days is the sum of the daily log-losses, $X^{(h)} = \sum_{i=1}^{h} X_{t+i}$, and the matching arithmetic price shock is $1 - e^{-X^{(h)}}$. The sum of $h$ GPD-tailed variables has no closed form, so $VaR_p^{(h)}$, $ES_p^{(h)} = \mathbb{E}[X^{(h)} \mid X^{(h)} > VaR_p^{(h)}]$ and $\mathbb{E}[1 - e^{-X^{(h)}} \mid X^{(h)} > VaR_p^{(h)}]$ are obtained by simulation from the fitted daily model, for $h \in \{1, 2, 3, 5\}$ and $p \in \{0.99, 0.995\}$.
#
# **Daily model (semi-parametric, consistent with $\zeta_u$).** Each daily loss is drawn independently from the distribution that the POT estimator of Section 11 describes:
#
# - with probability $1 - \zeta_u$: a uniform draw from the **empirical** losses $X \le u^*$ (the body, which includes the days with gains);
# - with probability $\zeta_u$: $u^* + Y$ with $Y \sim GPD(\hat\xi, \hat\sigma)$ (the tail).
#
# For $h = 1$ and $1 - p < \zeta_u$, the $p$-quantile and the tail mean of this mixture are the closed forms of Section 11, so the simulation must reproduce them up to Monte Carlo error. The second cell below checks it (all $|z| < $ `MC_CHECK_MAX_Z`).
#
# **Simulation.** `N_MC_PATHS` paths of 5 daily losses per (scenario, asset) with a fixed seed (stream `horizon_mc` of `make_rng`); the sums for $h$ = 1, 2, 3, 5 are partial sums of the same paths (common random numbers, so the differences between horizons are not blurred by sampling noise). The Monte Carlo standard error of $ES$ uses $ES = VaR + \mathbb{E}[(X - VaR)^+]/(1-p)$: it is the sample standard deviation of $VaR + (X - VaR)^+/(1-p)$ divided by $\sqrt{N}$, which accounts for the estimation of the VaR. Both columns `*_mc_se` quantify only the simulation error, not the estimation error of $(\hat\xi, \hat\sigma)$ (that is the bootstrap of Section 20 for $h = 1$).
#
# **The i.i.d. assumption understates multi-day risk.** As in the rest of the notebook, the daily losses are independent. Real crypto returns show **volatility clustering**: a large loss is followed by large losses more often than an i.i.d. draw would suggest, which fattens the tail of the $h$-day sum. The simulated $ES^{(h)}$ for $h > 1$ should therefore be read as a lower reference, not as a conservative figure; the conditional GARCH-EVT model of Section 19 covers only $h = 1$. In addition, the body is resampled from the same window, so its sample drift (a negative mean loss in a rising market) slightly lowers the $h$-day sums.
#
# The return period of the $h$-day loss is $h/(1-p)$ days, and the `out_of_sample` flag uses the same rule as Section 20 (return period > number of daily observations): for $p = 0.995$, $h = 5$ the return period is 1,000 days.
#
# While the paths are in memory, the loop also keeps the empirical quantiles of the $h$-day price shock at the tail nodes $u_j$ of Section 18 (`mc_tail_nodes`, for $h > 1$). They are the input of the tail-averaged LGD for multi-day horizons.

# %%
HORIZONS_DAYS: tuple[int, ...] = (1, 2, 3, 5)
HORIZON_LEVELS: tuple[float, ...] = (0.99, 0.995)
N_MC_PATHS: int = 1_000_000
MC_CHECK_MAX_Z: float = 4.0

if N_MC_PATHS < 200_000:
    raise ValueError(f"N_MC_PATHS = {N_MC_PATHS} is too small for stable ES estimates at p = {max(HORIZON_LEVELS)}")


def simulate_daily_losses(
    model: TailModel, loss: pd.Series, n_paths: int, n_days: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw i.i.d. daily losses from the empirical body below u* plus the fitted GPD tail above u*.

    Args:
        model: Fitted tail model; supplies u*, (xi, sigma) and zeta_u.
        loss: Daily log-losses of the window, whose values <= u* form the empirical body.
        n_paths: Number of simulated paths.
        n_days: Number of consecutive days per path.
        rng: Random generator.

    Returns:
        Array of shape (n_paths, n_days).

    Raises:
        ValueError: If the body and the exceedances do not add up to the sample size.
    """
    values = loss.to_numpy()
    threshold = model.selection.threshold
    body = values[values <= threshold]
    if body.size + model.fit.n_exceedances != values.size:
        raise ValueError(f"[{model.scenario}] {model.asset}: body and exceedances do not partition the sample")

    draws = rng.choice(body, size=(n_paths, n_days), replace=True)
    is_tail = rng.random((n_paths, n_days)) < model.zeta_u
    draws[is_tail] = threshold + genpareto.rvs(
        model.fit.xi, loc=0.0, scale=model.fit.sigma, size=int(is_tail.sum()), random_state=rng
    )
    return draws


def expected_shortfall_with_se(values: np.ndarray, p: float) -> tuple[float, float, float]:
    """Sample VaR_p, ES_p = E[X | X > VaR_p] and the Monte Carlo standard error of ES_p."""
    value_at_risk = float(np.quantile(values, p))
    expected_shortfall = float(values[values > value_at_risk].mean())
    ru_terms = value_at_risk + np.maximum(values - value_at_risk, 0.0) / (1.0 - p)
    return value_at_risk, expected_shortfall, float(ru_terms.std(ddof=1) / np.sqrt(values.size))


horizon_rows: list[dict[str, object]] = []
mc_tail_nodes: dict[tuple[str, str, float, int], np.ndarray] = {}
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        daily_losses = simulate_daily_losses(
            model, losses[scenario_key][asset], N_MC_PATHS, max(HORIZONS_DAYS), make_rng(scenario_key, asset, "horizon_mc")
        )
        cumulative_losses = daily_losses.cumsum(axis=1)
        for horizon in HORIZONS_DAYS:
            horizon_loss = cumulative_losses[:, horizon - 1]
            horizon_price_shock = -np.expm1(-horizon_loss)  # 1 - exp(-X^(h))
            for level in HORIZON_LEVELS:
                value_at_risk, es_log, es_log_se = expected_shortfall_with_se(horizon_loss, level)
                _, es_shock, es_shock_se = expected_shortfall_with_se(horizon_price_shock, level)
                if horizon > 1:
                    mc_tail_nodes[(scenario_key, asset, level, horizon)] = np.quantile(horizon_price_shock, tail_nodes(level))
                horizon_rows.append(
                    {
                        "scenario": scenario_key,
                        "asset": asset,
                        "confidence_level": level,
                        "horizon_days": horizon,
                        "var_log_loss": value_at_risk,
                        "es_log_loss": es_log,
                        "es_log_loss_mc_se": es_log_se,
                        "es_price_shock": es_shock,
                        "es_price_shock_mc_se": es_shock_se,
                        "n_paths": N_MC_PATHS,
                        "return_period_days": return_period_days(level, horizon),
                        "out_of_sample": is_out_of_sample(level, model.n_obs, horizon),
                    }
                )
        del daily_losses, cumulative_losses

horizon_df = pd.DataFrame(horizon_rows).set_index(["scenario", "asset", "confidence_level", "horizon_days"]).sort_index()
if min(HORIZONS_DAYS) != 1:
    raise ValueError("HORIZONS_DAYS must include h = 1, the base of es_ratio_vs_h1 and of the closed-form check")
horizon_df["es_ratio_vs_h1"] = horizon_df.groupby(level=["scenario", "asset", "confidence_level"])["es_log_loss"].transform(
    lambda es: es / es.iloc[0]  # rows are sorted by horizon, so iloc[0] is h = 1
)
print(f"Monte Carlo: {N_MC_PATHS:,} paths x {max(HORIZONS_DAYS)} days per (scenario, asset); {len(horizon_df)} result rows")


# %%
# Check: h = 1 must reproduce the closed forms of Sections 11 and 20 within Monte Carlo error.
consistency_rows: list[dict[str, object]] = []
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        for level in HORIZON_LEVELS:
            simulated = horizon_df.loc[(scenario_key, asset, level, 1)]
            closed_form = multilevel_df.loc[(scenario_key, asset, level)]
            consistency_rows.append(
                {
                    "scenario": scenario_key,
                    "asset": asset,
                    "confidence_level": level,
                    "var_closed_form": closed_form["var"],
                    "var_mc": simulated["var_log_loss"],
                    "es_closed_form": closed_form["es"],
                    "es_mc": simulated["es_log_loss"],
                    "es_z": (simulated["es_log_loss"] - closed_form["es"]) / simulated["es_log_loss_mc_se"],
                    "shock_closed_form": closed_form["es_price_drop"],
                    "shock_mc": simulated["es_price_shock"],
                    "shock_z": (simulated["es_price_shock"] - closed_form["es_price_drop"]) / simulated["es_price_shock_mc_se"],
                }
            )

consistency_df = pd.DataFrame(consistency_rows).set_index(["scenario", "asset", "confidence_level"])
max_abs_z = float(consistency_df[["es_z", "shock_z"]].abs().to_numpy().max())
display(
    consistency_df.style.format(precision=4)
    .format({"shock_closed_form": "{:.3%}", "shock_mc": "{:.3%}", "es_z": "{:+.2f}", "shock_z": "{:+.2f}"})
    .set_caption("Check: h = 1 Monte Carlo versus closed form (z = difference / Monte Carlo standard error)")
)
if max_abs_z > MC_CHECK_MAX_Z:
    raise ValueError(f"h = 1 Monte Carlo does not reproduce the closed form: max |z| = {max_abs_z:.2f} > {MC_CHECK_MAX_Z}")
print(f"h = 1 Monte Carlo reproduces the closed form for all {len(consistency_df)} cases: max |z| = {max_abs_z:.2f} <= {MC_CHECK_MAX_Z}")


# %%
RESULT_ROW_ORDER = pd.MultiIndex.from_product([SCENARIOS, ASSETS], names=["scenario", "asset"])
for level in HORIZON_LEVELS:
    at_level = horizon_df.xs(level, level="confidence_level")
    display(
        at_level["es_price_shock"].unstack("horizon_days").reindex(RESULT_ROW_ORDER)
        .style.format("{:.2%}")
        .set_caption(f"ES price shock of the h-day loss, p = {level} (columns: horizon h in days)")
    )
    display(
        at_level["es_log_loss"].unstack("horizon_days").reindex(RESULT_ROW_ORDER)
        .style.format(precision=4)
        .set_caption(f"ES of the h-day log-loss, p = {level} (columns: horizon h in days)")
    )
    display(
        at_level["es_ratio_vs_h1"].unstack("horizon_days").reindex(RESULT_ROW_ORDER)
        .style.format(precision=2)
        .set_caption(f"ES(h) / ES(1), p = {level} (square-root-of-time reference: " + ", ".join(f"h={h}: {np.sqrt(h):.2f}" for h in HORIZONS_DAYS) + ")")
    )


# %% [markdown]
# ### 22. ES price shocks versus break-even shocks at all levels and horizons
#
# Section 17 compares the $ES_{0.99}$ price shock at $h = 1$ with the break-evens of Section 16. This section repeats the comparison, through the same function `compare_with_breakeven`, for every level and horizon of the appendix: the closed form for $h = 1$ ($p$ = 0.99, 0.995, 0.999; Section 20) and the Monte Carlo for $h = 2, 3, 5$ ($p$ = 0.99, 0.995; Section 21). The colour code is that of Section 17 (red: the shock exceeds the break-even without bonus; orange: it exceeds only the break-even with bonus).
#
# `shock_grid_df` stacks all the closed-form and Monte Carlo ES results in one long grid; it is the table that Section 24.2 exports. `breakeven_comparison_all_df` adds the break-even columns and `lgd_hf1`. The Monte Carlo rows inherit the i.i.d. limitation of Section 21, and the $p$ = 0.999 column is an extrapolation (Section 20).

# %%
SHOCK_GRID_COLUMNS: list[str] = [
    "scenario", "asset", "confidence_level", "horizon_days", "method",
    "es_log_loss", "es_price_shock", "ci_low", "ci_high", "out_of_sample_flag",
]
METHOD_ORDER: dict[str, int] = {"closed_form": 0, "monte_carlo": 1}


def build_shock_grid() -> pd.DataFrame:
    """Stack the closed-form (h = 1) and Monte Carlo (h >= 1) ES results into one long grid.

    ``ci_low`` / ``ci_high`` are the bootstrap percentile interval of ``es_log_loss`` of Section 20 and are NaN
    for the Monte Carlo rows.
    """
    closed_form = (
        multilevel_df.reset_index()
        .assign(horizon_days=1, method="closed_form")
        .rename(
            columns={
                "es": "es_log_loss", "es_price_drop": "es_price_shock",
                "es_ci_low": "ci_low", "es_ci_high": "ci_high", "out_of_sample": "out_of_sample_flag",
            }
        )
    )
    monte_carlo = (
        horizon_df.reset_index()
        .assign(method="monte_carlo", ci_low=np.nan, ci_high=np.nan)
        .rename(columns={"out_of_sample": "out_of_sample_flag"})
    )
    grid = pd.concat([closed_form[SHOCK_GRID_COLUMNS], monte_carlo[SHOCK_GRID_COLUMNS]], ignore_index=True)
    order = grid.assign(
        _scenario=grid["scenario"].map(SCENARIOS.index),
        _asset=grid["asset"].map(ASSETS.index),
        _method=grid["method"].map(METHOD_ORDER),
    ).sort_values(["_scenario", "_asset", "_method", "confidence_level", "horizon_days"], kind="stable")
    return order[SHOCK_GRID_COLUMNS].reset_index(drop=True)


shock_grid_df = build_shock_grid()

is_compared = (shock_grid_df["method"] == "closed_form") | (shock_grid_df["horizon_days"] > 1)
breakeven_comparison_all_df = compare_with_breakeven(shock_grid_df.loc[is_compared])

for scenario_key in SCENARIOS:
    display(style_comparison(comparison_wide_table(scenario_key, breakeven_comparison_all_df), scenario_key))


# %%
def plot_shock_vs_horizon(scenario_key: str) -> None:
    """Plot the Monte Carlo ES price shock against the horizon, with the Aave break-even shocks of each asset."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    color = SCENARIO_COLORS[scenario_key]
    for ax, asset in zip(axes.flat, ASSETS):
        monte_carlo = shock_grid_df[
            (shock_grid_df["scenario"] == scenario_key) & (shock_grid_df["asset"] == asset) & (shock_grid_df["method"] == "monte_carlo")
        ]
        for level, line_style in zip(HORIZON_LEVELS, ("-", "--")):
            at_level = monte_carlo[monte_carlo["confidence_level"] == level]
            ax.plot(at_level["horizon_days"], at_level["es_price_shock"], marker="o", ls=line_style, color=color, lw=1.8, label=f"ES {level} price shock (MC)")
        for symbol, line_width in zip([s for s, a in AAVE_SYMBOL_TO_ASSET.items() if a == asset], (1.4, 0.9)):
            row = breakeven_df.loc[(scenario_key, asset, symbol)]
            ax.axhline(row["breakeven_with_bonus"], color="black", ls=":", lw=line_width, label=f"{symbol} break-even, with bonus")
            ax.axhline(row["breakeven_no_bonus"], color="dimgrey", ls="-.", lw=line_width, label=f"{symbol} break-even, no bonus")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set(title=asset, xticks=list(HORIZONS_DAYS), xlabel="Horizon h (days)", ylabel="Price shock")
        ax.legend(fontsize=7, loc="center right")

    fig.suptitle(f"ES price shock of the h-day loss vs break-even shocks - {scenario_key} scenario (i.i.d. daily losses)", fontsize=14, y=1.01)
    fig.tight_layout()
    plt.show()


for scenario_key in SCENARIOS:
    plot_shock_vs_horizon(scenario_key)


# %% [markdown]
# ### 23. Tail-averaged LGD at all levels and horizons
#
# The tail-averaged LGD of Section 18 is evaluated here for every series of the shock grid of Section 22. The nodes $u_j$ of a series are the closed-form quantiles of Section 11 for $h = 1$ ($p$ = 0.99, 0.995, 0.999) and the empirical quantiles of the Monte Carlo $h$-day price shock of Section 21 for $h > 1$, which is the comonotonic coupling of the simulated sums (same rank). `build_tail_node_table` stacks all the series (it is the table that Section 24.3 exports) and `single_asset_lgd_table` of Section 18 is applied to the comparison of Section 22: for the closed-form rows the node average must reproduce the semi-closed form at every level, and the tail-averaged LGD is never below the plug-in LGD.
#
# `share_from_out_of_sample` is the part of `lgd_tail_hf1` that comes from nodes whose return period $h/(1-u)$ exceeds the number of daily observations; it grows with the level and the horizon, so the tail-averaged LGD of the far levels rests on the extrapolated $\hat\xi$.

# %%
TAIL_GROUP_COLUMNS: list[str] = ["scenario", "asset", "confidence_level", "horizon_days", "method"]
TAIL_NODE_KEY_COLUMNS: list[str] = TAIL_GROUP_COLUMNS + ["node"]


# The vectorised quantile must reproduce the scalar VaR of Section 11 at every level of ES_LEVELS.
for scenario_key in SCENARIOS:
    for asset in ASSETS:
        model = tail_models[scenario_key][asset]
        params = (model.selection.threshold, model.fit.xi, model.fit.sigma, model.zeta_u)
        for level in ES_LEVELS:
            vectorised = gpd_tail_quantile(*params, np.array([level]))[0]
            if not np.isclose(vectorised, gpd_value_at_risk(*params, level), rtol=1e-12, atol=0.0):
                raise ValueError(f"[{scenario_key}] {asset}: gpd_tail_quantile differs from gpd_value_at_risk at p = {level}")


def build_tail_node_table() -> pd.DataFrame:
    """Price shock at the tail nodes of every (scenario, asset, level, horizon, method) of the tail-averaged LGD.

    Closed form for h = 1 at every level of ES_LEVELS; Monte Carlo quantiles of Section 21 for h > 1.
    """
    blocks: list[pd.DataFrame] = []
    for scenario_key in SCENARIOS:
        for asset in ASSETS:
            model = tail_models[scenario_key][asset]
            series: list[tuple[float, int, str, np.ndarray]] = [
                (
                    level, 1, "closed_form",
                    closed_form_tail_shocks(model, level),
                )
                for level in ES_LEVELS
            ]
            series += [
                (level, horizon, "monte_carlo", mc_tail_nodes[(scenario_key, asset, level, horizon)])
                for level in HORIZON_LEVELS
                for horizon in HORIZONS_DAYS
                if horizon > 1
            ]
            for level, horizon, method, shocks in series:
                blocks.append(
                    pd.DataFrame(
                        {
                            "scenario": scenario_key, "asset": asset, "confidence_level": level, "horizon_days": horizon,
                            "method": method, "node": np.arange(1, N_TAIL_NODES + 1), "u": tail_nodes(level), "price_shock": shocks,
                        }
                    )
                )
    return pd.concat(blocks, ignore_index=True)


tail_node_df = build_tail_node_table()
tail_node_lookup_all: dict[tuple, np.ndarray] = {
    key: group.sort_values("node")["price_shock"].to_numpy() for key, group in tail_node_df.groupby(TAIL_GROUP_COLUMNS)
}
print(f"Tail nodes: {len(tail_node_lookup_all)} (scenario, asset, level, horizon, method) series x {N_TAIL_NODES} nodes = {len(tail_node_df):,} rows")


# %%
lgd_tail_all_df = single_asset_lgd_table(breakeven_comparison_all_df, tail_node_lookup_all)
print(
    f"Single-asset LGD at HF = 1 at every level and horizon: node averages reproduce the semi-closed form within {TAIL_NODE_TOLERANCE:g} "
    "and the tail-averaged LGD is never below the plug-in LGD."
)
display(
    lgd_tail_all_df.pivot_table(index=["scenario", "aave_symbol"], columns=["method", "confidence_level", "horizon_days"], values="lgd_tail_hf1")
    .style.format("{:.2%}", na_rep="-")
    .set_caption("Tail-averaged LGD at HF = 1 by level and horizon (columns: method, p, h)")
)


# %% [markdown]
# ## 24. Exports (manual test dumps, not for production)
#
# This is the only section of the notebook that writes to disk, and it comes last because two of the files need the appendix tables (the full shock grid and the full tail node table) and five need the GARCH-EVT results of Section 19. The eleven files follow the same pattern and carry the same disclaimer: validate, write, reload and compare exactly with the in-memory table; they are manual test dumps of this notebook, not the official artefact of the automated pipeline, and must not be consumed in production; each one is overwritten on every run. The objects built in the previous sections are only read, never modified. Scenarios are labelled by their raw-data folder (`baseline_mar2024`, `stress_aug2024`).
#
# - Section 24.1: `notebook_export_evt_shocks_not_for_prod.csv`, the $ES_{0.99}$ collateral shocks.
# - Section 24.2: `evt_shock_grid_not_for_prod.csv` and `evt_breakeven_not_for_prod.csv`, the ES shock grid and the break-even shocks.
# - Section 24.3: `evt_tail_shock_nodes_not_for_prod.csv`, the tail shock nodes that notebook 04 reads: the unconditional nodes of the appendix and, appended after them, the GARCH-EVT nodes of Section 19.6 (`method = "garch_evt"`).
# - Section 24.4: `evt_garch_params_not_for_prod.csv`, the GARCH-EVT parameters, residual GPD fit, conditional risk measures and, at the end, the bootstrap intervals of Section 19.7.
# - Section 24.5: `evt_garch_backtest_not_for_prod.csv`, the VaR backtest of Section 19.8.
# - Section 24.6: `evt_xi_sensitivity_nodes_not_for_prod.csv`, the tail nodes of the shape sensitivity of Section 19.9.
# - Section 24.7: `evt_conditional_severity_nodes_not_for_prod.csv` and `evt_conditional_severity_summary_not_for_prod.csv`, the nodes of the distribution $G$ of the liquidation-conditional severity and the outcome of its selection steps (Section 19.10).
# - Section 24.8: `evt_es_test_residuals_not_for_prod.csv`, the exceedance residuals of the ES test of the VaR backtest, one row per asset, model and violation day (Section 19.8.1).
# - Section 24.9: `evt_gjr_uni_nodes_not_for_prod.csv`, the conditional tail nodes of UNI under the GJR variance, in the layout of the `garch_evt` nodes of Section 24.3 (Section 19.11).

# %% [markdown]
# ### 24.1 Manual export of $ES_{0.99}$ collateral shocks (test dump, not for production)
#
# It dumps the parametric $ES_{0.99}$ shock of every collateral asset and market regime to `data/02_interim/notebook_export_evt_shocks_not_for_prod.csv`, in long format with one row per `(scenario, asset)`; scenarios are labelled by their raw-data folder (`baseline_mar2024`, `stress_aug2024`). The file name flags it as a manual test dump of this notebook: it is **not** the official artefact of the automated pipeline and must not be consumed in production.
#
# Exported columns:
#
# - `es_price_shock`: the $ES_{0.99}$ tail event expressed as an arithmetic price decline, $\mathbb{E}[1 - e^{-X} \mid X > VaR_{0.99}]$, i.e. the multiplicative shock $P_{t+1} = P_t\,(1 - \text{shock})$ to apply to the collateral price (Section 11).
# - `es_log_loss`, `es_log_loss_ci_low`, `es_log_loss_ci_high`: $ES_{0.99}$ in daily log-loss units with its bootstrap 95% percentile interval (Section 12).
# - `var_log_loss`, `u_star`, `threshold_quantile`, `n_exceedances`, `zeta_u`, `xi`, `sigma`, `ad_pvalue`: the POT/GPD fit behind each shock, kept for traceability.
# - `n_obs`, `window_start`, `window_end`: number of daily losses and calendar span of the price sample behind them: the candle dated $t - 731$ (whose close starts the first return) to the candle dated $t - 1$ (the return that closes at 00:00 UTC of $t$).
#
# Before writing, every row is checked for finite values, $\xi < 1$, the ordering $u^* < VaR_{0.99} < ES_{0.99}$, a well-ordered bootstrap interval, and the bounds $1 - e^{-VaR_{0.99}} \le$ `es_price_shock` $\le 1 - e^{-ES_{0.99}}$ (the upper bound follows from Jensen's inequality, because $1 - e^{-x}$ is concave). After writing, the file is read back and compared exactly with the in-memory table. The file is overwritten on every run, and the objects built in Sections 1-13 are only read, never modified.

# %%
INTERIM_DATA_DIR: Path = Path(os.environ.get("EVT_INTERIM_DATA_DIR", "../data/02_interim"))
EVT_SHOCKS_EXPORT_PATH: Path = INTERIM_DATA_DIR / "notebook_export_evt_shocks_not_for_prod.csv"
SHOCK_TOLERANCE: float = 1e-9
SHOCK_KEY_COLUMNS: list[str] = ["scenario", "asset"]
SHOCK_COLUMN_MAP: dict[str, str] = {
    "confidence_level": "confidence_level",
    "es_price_drop": "es_price_shock",
    "es": "es_log_loss",
    "es_ci_low": "es_log_loss_ci_low",
    "es_ci_high": "es_log_loss_ci_high",
    "var": "var_log_loss",
    "u_star": "u_star",
    "threshold_quantile": "threshold_quantile",
    "n_exceedances": "n_exceedances",
    "zeta_u": "zeta_u",
    "xi": "xi",
    "sigma": "sigma",
    "ad_pvalue": "ad_pvalue",
}


def build_shock_export_table(
    results: dict[str, pd.DataFrame],
    prices: dict[str, dict[str, pd.Series]],
    loss_series: dict[str, dict[str, pd.Series]],
) -> pd.DataFrame:
    """Stack the ES_p collateral shocks of every scenario into one long table keyed by (scenario, asset).

    Args:
        results: Consolidated EVT tables of Section 13, keyed by scenario and indexed by asset.
        prices: Close prices behind each EVT window (``window_prices`` of Section 3), used to record the sample window.
        loss_series: Daily log-losses of Section 3, used to record the sample size.

    Returns:
        One row per (scenario, asset), with scenarios labelled by their raw-data folder name.

    Raises:
        KeyError: If a scenario, a required column or an asset is missing from the inputs.
    """
    blocks: list[pd.DataFrame] = []
    for scenario_folder in SCENARIO_DIRS:
        key = SCENARIO_KEY[scenario_folder]
        if key not in results or key not in prices or key not in loss_series:
            raise KeyError(f"EVT inputs missing for scenario '{key}'")
        scenario_table = results[key]
        missing_columns = sorted(set(SHOCK_COLUMN_MAP) - set(scenario_table.columns))
        if missing_columns:
            raise KeyError(f"[{key}] EVT results are missing columns: {missing_columns}")
        missing_assets = sorted(set(ASSETS) - set(scenario_table.index))
        if missing_assets:
            raise KeyError(f"[{key}] EVT results are missing assets: {missing_assets}")

        block = scenario_table.loc[ASSETS, list(SHOCK_COLUMN_MAP)].rename(columns=SHOCK_COLUMN_MAP)
        block = block.rename_axis("asset").reset_index()
        block.insert(0, "scenario", scenario_folder)
        block["n_obs"] = [loss_series[key][name].size for name in ASSETS]
        block["window_start"] = [prices[key][name].index.min().strftime("%Y-%m-%d") for name in ASSETS]
        block["window_end"] = [prices[key][name].index.max().strftime("%Y-%m-%d") for name in ASSETS]
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def _failing_keys(shocks: pd.DataFrame, mask: pd.Series | np.ndarray) -> list[tuple[str, str]]:
    """Return the (scenario, asset) keys of the rows selected by a boolean mask."""
    return list(shocks.loc[mask, SHOCK_KEY_COLUMNS].itertuples(index=False, name=None))


def validate_shock_table(shocks: pd.DataFrame, tolerance: float = SHOCK_TOLERANCE) -> None:
    """Check that every exported shock is finite and consistent with the POT/GPD model.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(SCENARIO_DIRS) * len(ASSETS)
    if len(shocks) != expected_rows:
        raise ValueError(f"Expected {expected_rows} shock rows, found {len(shocks)}")
    if shocks.duplicated(SHOCK_KEY_COLUMNS).any():
        raise ValueError("Shock table contains duplicated (scenario, asset) keys")

    numeric_columns = list(SHOCK_COLUMN_MAP.values()) + ["n_obs"]
    is_finite = np.isfinite(shocks[numeric_columns].to_numpy(dtype=float)).all(axis=1)
    if not is_finite.all():
        raise ValueError(f"Non-finite shock parameters for: {_failing_keys(shocks, ~is_finite)}")

    rules: dict[str, pd.Series] = {
        f"confidence_level == {CONFIDENCE_LEVEL}": pd.Series(
            np.isclose(shocks["confidence_level"], CONFIDENCE_LEVEL), index=shocks.index
        ),
        "xi < 1 (finite ES)": shocks["xi"] < 1.0,
        "u* < VaR < ES": (shocks["u_star"] < shocks["var_log_loss"]) & (shocks["var_log_loss"] < shocks["es_log_loss"]),
        "ES CI low <= ES CI high": shocks["es_log_loss_ci_low"] <= shocks["es_log_loss_ci_high"],
        "0 < price shock < 1": shocks["es_price_shock"].between(0.0, 1.0, inclusive="neither"),
        "1 - exp(-VaR) <= price shock <= 1 - exp(-ES)": shocks["es_price_shock"].between(
            -np.expm1(-shocks["var_log_loss"]) - tolerance, -np.expm1(-shocks["es_log_loss"]) + tolerance
        ),
    }
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"Shock validation failed ({rule}) for: {_failing_keys(shocks, ~passed)}")

    outside_ci = ~shocks["es_log_loss"].between(shocks["es_log_loss_ci_low"], shocks["es_log_loss_ci_high"])
    for scenario_label, asset_label in _failing_keys(shocks, outside_ci):
        logger.warning("[%s] %s: ES point estimate lies outside its bootstrap CI", scenario_label, asset_label)


def export_shock_table(shocks: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write the shock table to CSV and verify an exact round trip.

    Returns:
        The table as reloaded from disk.

    Raises:
        OSError: If the file cannot be written or read back.
        ValueError: If the reloaded file differs from the in-memory table.
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            logger.info("Overwriting existing notebook dump %s", repo_relative(output_path))
        shocks.to_csv(output_path, index=False)
        reloaded = pd.read_csv(output_path, float_precision="round_trip")
    except OSError as exc:
        raise OSError(f"Failed to write or reload {output_path.resolve()}: {exc}") from exc

    try:
        pd.testing.assert_frame_equal(reloaded, shocks, check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"Round-trip verification failed for {output_path.resolve()}: {exc}") from exc
    return reloaded


evt_shocks_export_df = build_shock_export_table(evt_results, window_prices, losses)
validate_shock_table(evt_shocks_export_df)
evt_shocks_reloaded_df = export_shock_table(evt_shocks_export_df, EVT_SHOCKS_EXPORT_PATH)
logger.info(
    "ES %s collateral shocks written to %s (%d rows; manual notebook dump, NOT for production)",
    CONFIDENCE_LEVEL, repo_relative(EVT_SHOCKS_EXPORT_PATH), len(evt_shocks_reloaded_df),
)

display(
    evt_shocks_reloaded_df.set_index(SHOCK_KEY_COLUMNS)
    .style.format(precision=4)
    .format({"es_price_shock": "{:.2%}", "confidence_level": "{:.2f}", "threshold_quantile": "{:.3f}"})
    .set_caption(f"ES {CONFIDENCE_LEVEL} collateral shocks reloaded from {EVT_SHOCKS_EXPORT_PATH.name}")
)


# %% [markdown]
# ### 24.2 Manual export of the ES shock grid and the break-even shocks (test dump, not for production)
#
# Two further manual test dumps follow the same pattern and carry the same disclaimer as Section 24.1: validate, write, reload and compare exactly with the in-memory table; not the official artefact of the automated pipeline; overwritten on every run. The Section 24.1 file is not modified. Scenarios are labelled by their raw-data folder.
#
# **`data/02_interim/evt_shock_grid_not_for_prod.csv`** (long format, one row per `(scenario, asset, confidence_level, horizon_days, method)`; 88 rows = 2 scenarios $\times$ 4 assets $\times$ (3 closed-form levels at $h = 1$ + 4 horizons $\times$ 2 levels by Monte Carlo)):
#
# - `method`: `closed_form` (Sections 11 and 20, $h = 1$, $p$ = 0.99, 0.995, 0.999) or `monte_carlo` (Section 21, $h$ = 1, 2, 3, 5, $p$ = 0.99, 0.995; the $h = 1$ rows repeat the closed-form check).
# - `es_log_loss`, `es_price_shock`: $ES_p$ of the $h$-day log-loss and the matching arithmetic price shock $\mathbb{E}[1 - e^{-X^{(h)}} \mid X^{(h)} > VaR_p^{(h)}]$.
# - `ci_low`, `ci_high`: bootstrap 95% percentile interval of **`es_log_loss`** (Section 20; it does not refer to `es_price_shock`); NaN for the Monte Carlo rows, where the simulation error is reported in Section 21 but the estimation error of $(\hat\xi, \hat\sigma)$ is not propagated.
# - `out_of_sample_flag`: `True` when the return period `horizon_days / (1 - confidence_level)` exceeds the number of daily observations of the window (730): $p$ = 0.999 at $h = 1$ and $p$ = 0.995 at $h = 5$. These values extrapolate beyond the data.
#
# **`data/02_interim/evt_breakeven_not_for_prod.csv`** (one row per `(scenario, asset, aave_symbol)`; 10 rows): `lt` and `lb` from `load_reserve_params` at $t$, and `breakeven_no_bonus` $= 1 - LT$, `breakeven_with_bonus` $= 1 - LT\,(1 + LB)$ (Section 16).
#
# Before writing, the grid is checked for the expected number of rows and unique keys, finite values, $0 <$ `es_price_shock` $< 1$ and `es_price_shock` $\le 1 - e^{-\text{es\_log\_loss}}$ (Jensen), a bootstrap interval present exactly for the closed-form rows and well ordered, strictly increasing ES in $p$, and an `out_of_sample_flag` consistent with its definition. The break-even table is checked for finite values, $LT \in (0,1)$, $LB \in [0,1)$, the two formulas and the ordering $0 <$ with bonus $\le$ no bonus $< 1$.

# %%
EVT_SHOCK_GRID_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_shock_grid_not_for_prod.csv"
EVT_BREAKEVEN_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_breakeven_not_for_prod.csv"
GRID_KEY_COLUMNS: list[str] = ["scenario", "asset", "confidence_level", "horizon_days", "method"]
BREAKEVEN_EXPORT_COLUMNS: list[str] = [
    "scenario", "asset", "aave_symbol", "lt", "lb", "breakeven_no_bonus", "breakeven_with_bonus",
]
SCENARIO_FOLDER: dict[str, str] = {key: folder for folder, key in SCENARIO_KEY.items()}


def build_shock_grid_export_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Label the scenarios of the shock grid of Section 22 by their raw-data folder and fix the column dtypes.

    Raises:
        KeyError: If a required column is missing or a scenario has no folder.
    """
    missing_columns = sorted(set(SHOCK_GRID_COLUMNS) - set(grid.columns))
    if missing_columns:
        raise KeyError(f"Shock grid is missing columns: {missing_columns}")
    table = grid[SHOCK_GRID_COLUMNS].copy()
    unknown_scenarios = sorted(set(table["scenario"]) - set(SCENARIO_FOLDER))
    if unknown_scenarios:
        raise KeyError(f"Shock grid has scenarios without a raw-data folder: {unknown_scenarios}")
    table["scenario"] = table["scenario"].map(SCENARIO_FOLDER)
    table["horizon_days"] = table["horizon_days"].astype("int64")
    table["out_of_sample_flag"] = table["out_of_sample_flag"].astype(bool)
    return table.reset_index(drop=True)


def build_breakeven_export_table(breakeven: pd.DataFrame) -> pd.DataFrame:
    """Label the scenarios of the break-even table of Section 16 by their raw-data folder.

    Raises:
        KeyError: If a scenario has no raw-data folder.
    """
    table = breakeven.reset_index()[BREAKEVEN_EXPORT_COLUMNS].copy()
    unknown_scenarios = sorted(set(table["scenario"]) - set(SCENARIO_FOLDER))
    if unknown_scenarios:
        raise KeyError(f"Break-even table has scenarios without a raw-data folder: {unknown_scenarios}")
    table["scenario"] = table["scenario"].map(SCENARIO_FOLDER)
    return table


def _failing_rows(table: pd.DataFrame, key_columns: list[str], mask: pd.Series | np.ndarray) -> list[tuple]:
    """Return the key tuples of the rows selected by a boolean mask."""
    return list(table.loc[mask, key_columns].itertuples(index=False, name=None))


def validate_shock_grid_table(grid: pd.DataFrame, tolerance: float = SHOCK_TOLERANCE) -> None:
    """Check that every row of the ES shock grid is finite and consistent with the model and its definitions.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(SCENARIO_DIRS) * len(ASSETS) * (len(ES_LEVELS) + len(HORIZONS_DAYS) * len(HORIZON_LEVELS))
    if len(grid) != expected_rows:
        raise ValueError(f"Expected {expected_rows} shock-grid rows, found {len(grid)}")
    if grid.duplicated(GRID_KEY_COLUMNS).any():
        raise ValueError(f"Shock grid contains duplicated keys {GRID_KEY_COLUMNS}")
    unknown_methods = sorted(set(grid["method"]) - set(METHOD_ORDER))
    if unknown_methods:
        raise ValueError(f"Unknown methods in the shock grid: {unknown_methods}")

    value_columns = ["confidence_level", "horizon_days", "es_log_loss", "es_price_shock"]
    is_finite = np.isfinite(grid[value_columns].to_numpy(dtype=float)).all(axis=1)
    if not is_finite.all():
        raise ValueError(f"Non-finite shock-grid values for: {_failing_rows(grid, GRID_KEY_COLUMNS, ~is_finite)}")

    is_closed_form = grid["method"] == "closed_form"
    has_ci = grid["ci_low"].notna() & grid["ci_high"].notna()
    no_ci = grid["ci_low"].isna() & grid["ci_high"].isna()
    n_obs = np.array([losses[SCENARIO_KEY[scenario]][asset].size for scenario, asset in zip(grid["scenario"], grid["asset"])])
    expected_flag = grid["horizon_days"].to_numpy() / (1.0 - grid["confidence_level"].to_numpy()) > n_obs

    rules: dict[str, pd.Series] = {
        "0 < confidence_level < 1": grid["confidence_level"].between(0.0, 1.0, inclusive="neither"),
        "horizon_days >= 1": grid["horizon_days"] >= 1,
        "closed_form only at horizon_days == 1": ~is_closed_form | (grid["horizon_days"] == 1),
        "es_log_loss > 0": grid["es_log_loss"] > 0.0,
        "0 < price shock < 1": grid["es_price_shock"].between(0.0, 1.0, inclusive="neither"),
        "price shock <= 1 - exp(-ES) (Jensen)": grid["es_price_shock"] <= -np.expm1(-grid["es_log_loss"]) + tolerance,
        "CI present and ordered for closed_form, NaN for monte_carlo": (is_closed_form & has_ci & (grid["ci_low"] <= grid["ci_high"]))
        | (~is_closed_form & no_ci),
        "out_of_sample_flag == (horizon_days / (1 - p) > n_obs)": grid["out_of_sample_flag"] == pd.Series(expected_flag, index=grid.index),
    }
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"Shock-grid validation failed ({rule}) for: {_failing_rows(grid, GRID_KEY_COLUMNS, ~passed)}")

    by_level = grid.sort_values(["scenario", "asset", "method", "horizon_days", "confidence_level"])
    group_keys = ["scenario", "asset", "method", "horizon_days"]
    for column in ("es_log_loss", "es_price_shock"):
        step = by_level.groupby(group_keys)[column].diff()
        not_increasing = step.notna() & (step <= 0.0)
        if not_increasing.any():
            raise ValueError(f"{column} must increase with confidence_level; failing: {_failing_rows(by_level, GRID_KEY_COLUMNS, not_increasing)}")

    outside_ci = is_closed_form & ~grid["es_log_loss"].between(grid["ci_low"], grid["ci_high"])
    for scenario_label, asset_label, level in grid.loc[outside_ci, ["scenario", "asset", "confidence_level"]].itertuples(index=False, name=None):
        logger.warning("[%s] %s p=%s: ES point estimate lies outside its bootstrap CI", scenario_label, asset_label, level)


def validate_breakeven_table(table: pd.DataFrame, tolerance: float = 1e-12) -> None:
    """Check that the break-even table is complete, finite and consistent with the two break-even formulas.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(SCENARIO_DIRS) * len(AAVE_SYMBOL_TO_ASSET)
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} break-even rows, found {len(table)}")
    if table.duplicated(BREAKEVEN_KEY_COLUMNS).any():
        raise ValueError(f"Break-even table contains duplicated keys {BREAKEVEN_KEY_COLUMNS}")

    value_columns = ["lt", "lb", "breakeven_no_bonus", "breakeven_with_bonus"]
    is_finite = np.isfinite(table[value_columns].to_numpy(dtype=float)).all(axis=1)
    if not is_finite.all():
        raise ValueError(f"Non-finite break-even values for: {_failing_rows(table, BREAKEVEN_KEY_COLUMNS, ~is_finite)}")

    rules: dict[str, pd.Series] = {
        "asset matches aave_symbol": table["asset"] == table["aave_symbol"].map(AAVE_SYMBOL_TO_ASSET),
        "0 < lt < 1": table["lt"].between(0.0, 1.0, inclusive="neither"),
        "0 <= lb < 1": table["lb"].between(0.0, 1.0, inclusive="left"),
        "breakeven_no_bonus == 1 - lt": pd.Series(
            np.isclose(table["breakeven_no_bonus"], 1.0 - table["lt"], rtol=0.0, atol=tolerance), index=table.index
        ),
        "breakeven_with_bonus == 1 - lt * (1 + lb)": pd.Series(
            np.isclose(table["breakeven_with_bonus"], 1.0 - table["lt"] * (1.0 + table["lb"]), rtol=0.0, atol=tolerance),
            index=table.index,
        ),
        "0 < with bonus <= no bonus < 1": (table["breakeven_with_bonus"] > 0.0)
        & (table["breakeven_with_bonus"] <= table["breakeven_no_bonus"])
        & (table["breakeven_no_bonus"] < 1.0),
    }
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"Break-even validation failed ({rule}) for: {_failing_rows(table, BREAKEVEN_KEY_COLUMNS, ~passed)}")


evt_shock_grid_export_df = build_shock_grid_export_table(shock_grid_df)
validate_shock_grid_table(evt_shock_grid_export_df)
evt_shock_grid_reloaded_df = export_shock_table(evt_shock_grid_export_df, EVT_SHOCK_GRID_EXPORT_PATH)
logger.info(
    "ES shock grid written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(EVT_SHOCK_GRID_EXPORT_PATH), len(evt_shock_grid_reloaded_df),
)

evt_breakeven_export_df = build_breakeven_export_table(breakeven_df)
validate_breakeven_table(evt_breakeven_export_df)
evt_breakeven_reloaded_df = export_shock_table(evt_breakeven_export_df, EVT_BREAKEVEN_EXPORT_PATH)
logger.info(
    "Break-even shocks written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(EVT_BREAKEVEN_EXPORT_PATH), len(evt_breakeven_reloaded_df),
)

display(
    evt_shock_grid_reloaded_df.pivot_table(
        index=["scenario", "asset"],
        columns=["method", "confidence_level", "horizon_days"],
        values="es_price_shock",
    )
    .style.format("{:.2%}", na_rep="-")
    .set_caption(f"ES price shock reloaded from {EVT_SHOCK_GRID_EXPORT_PATH.name} (columns: method, p, h)")
)
display(
    evt_breakeven_reloaded_df.set_index(BREAKEVEN_KEY_COLUMNS)
    .style.format(precision=4)
    .format({"breakeven_no_bonus": "{:.2%}", "breakeven_with_bonus": "{:.2%}"})
    .set_caption(f"Break-even shocks reloaded from {EVT_BREAKEVEN_EXPORT_PATH.name}")
)


# %% [markdown]
# ### 24.3 Manual export of the tail shock nodes (test dump, not for production)
#
# `data/02_interim/evt_tail_shock_nodes_not_for_prod.csv`: long format, one row per `(scenario, asset, confidence_level, horizon_days, method, node)`, with columns `u` and `price_shock`. It holds two blocks, in this order: 72,000 rows of the unconditional nodes built in Section 23 (2 scenarios $\times$ 4 assets $\times$ (3 closed-form levels at $h = 1$ + 3 horizons $h > 1$ $\times$ 2 levels by Monte Carlo) $\times$ 1,000 nodes), and 8,000 rows with `method = "garch_evt"` (2 scenarios $\times$ 4 assets $\times$ 1,000 nodes, `confidence_level` 0.99, `horizon_days` 1: the conditional price shocks $1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u)]\}$ of Section 19.6), 80,000 rows in all; the first block is the same table as before the GARCH-EVT rows existed. Notebook 04 reads the file to compute the tail-averaged LGD of every wallet and must filter it by `method`. Before writing, each block is checked for the expected rows and unique keys, finite values, $u$ strictly increasing inside $(p, 1)$ and a non-decreasing price shock in $(0, 1)$; the unconditional nodes have a node mean equal to `es_price_shock` of the shock grid of Section 24.2 within `TAIL_NODE_TOLERANCE`, and the GARCH-EVT nodes a node mean equal to `es99_price_shock_cond` of Section 19.5 within the same tolerance (Section 24.4 repeats that check on the reloaded files). After writing, the file is read back and compared exactly. Same disclaimer as Sections 24.1-24.2.

# %%
TAIL_NODES_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_tail_shock_nodes_not_for_prod.csv"


def build_tail_node_export_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Label the scenarios of the tail node table by their raw-data folder and fix the column dtypes.

    Raises:
        KeyError: If a scenario has no raw-data folder.
    """
    table = nodes[TAIL_NODE_KEY_COLUMNS + ["u", "price_shock"]].copy()
    unknown_scenarios = sorted(set(table["scenario"]) - set(SCENARIO_FOLDER))
    if unknown_scenarios:
        raise KeyError(f"Tail node table has scenarios without a raw-data folder: {unknown_scenarios}")
    table["scenario"] = table["scenario"].map(SCENARIO_FOLDER)
    table["horizon_days"] = table["horizon_days"].astype("int64")
    table["node"] = table["node"].astype("int64")
    return table.reset_index(drop=True)


def validate_tail_node_table(nodes: pd.DataFrame, grid: pd.DataFrame, tolerance: float = TAIL_NODE_TOLERANCE) -> None:
    """Check the tail node table against its definition and against the ES price shocks of the shock grid of Section 24.2.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    n_series = len(SCENARIO_DIRS) * len(ASSETS) * (len(ES_LEVELS) + len(HORIZON_LEVELS) * sum(h > 1 for h in HORIZONS_DAYS))
    if len(nodes) != n_series * N_TAIL_NODES:
        raise ValueError(f"Expected {n_series * N_TAIL_NODES} tail node rows, found {len(nodes)}")
    if nodes.duplicated(TAIL_NODE_KEY_COLUMNS).any():
        raise ValueError(f"Tail node table contains duplicated keys {TAIL_NODE_KEY_COLUMNS}")
    if not np.isfinite(nodes[["confidence_level", "u", "price_shock"]].to_numpy(dtype=float)).all():
        raise ValueError("Tail node table contains non-finite values")
    if not nodes["price_shock"].between(0.0, 1.0, inclusive="neither").all():
        raise ValueError("A tail node price shock lies outside (0, 1)")

    for key, series in nodes.sort_values(TAIL_NODE_KEY_COLUMNS).groupby(TAIL_GROUP_COLUMNS):
        u, shocks = series["u"].to_numpy(), series["price_shock"].to_numpy()
        if not (np.all(np.diff(u) > 0.0) and u[0] > key[2] and u[-1] < 1.0):
            raise ValueError(f"{key}: nodes u are not strictly increasing inside (p, 1)")
        if np.any(np.diff(shocks) < -1e-12):
            raise ValueError(f"{key}: the price shock decreases along the tail")
        reference = grid.loc[
            (grid["scenario"] == key[0]) & (grid["asset"] == key[1]) & np.isclose(grid["confidence_level"], key[2])
            & (grid["horizon_days"] == key[3]) & (grid["method"] == key[4]), "es_price_shock"
        ]  # fmt: skip
        if len(reference) != 1:
            raise ValueError(f"{key}: expected one matching row in the shock grid, found {len(reference)}")
        if abs(shocks.mean() - float(reference.iloc[0])) > tolerance:
            raise ValueError(f"{key}: node mean {shocks.mean():.6f} differs from es_price_shock {float(reference.iloc[0]):.6f}")


def validate_garch_tail_node_table(nodes: pd.DataFrame, reference_shocks: pd.Series, tolerance: float = TAIL_NODE_TOLERANCE) -> None:
    """Check the GARCH-EVT tail nodes against their definition and against the conditional ES price shock of each series.

    Args:
        nodes: Node rows with ``method == "garch_evt"``, scenarios labelled by their raw-data folder.
        reference_shocks: ``es99_price_shock_cond`` indexed by (scenario folder, asset).
        tolerance: Maximum absolute difference between a node mean and its reference.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(SCENARIO_DIRS) * len(ASSETS) * N_TAIL_NODES
    if len(nodes) != expected_rows:
        raise ValueError(f"Expected {expected_rows} GARCH-EVT tail node rows, found {len(nodes)}")
    if nodes.duplicated(TAIL_NODE_KEY_COLUMNS).any():
        raise ValueError(f"GARCH-EVT tail node table contains duplicated keys {TAIL_NODE_KEY_COLUMNS}")
    if set(nodes["method"]) != {GARCH_METHOD}:
        raise ValueError(f"GARCH-EVT tail node rows must have method {GARCH_METHOD!r}, found {sorted(set(nodes['method']))}")
    if not (np.isclose(nodes["confidence_level"], CONFIDENCE_LEVEL).all() and (nodes["horizon_days"] == 1).all()):
        raise ValueError(f"GARCH-EVT tail nodes must have confidence_level {CONFIDENCE_LEVEL} and horizon_days 1")
    if not np.isfinite(nodes[["u", "price_shock"]].to_numpy(dtype=float)).all():
        raise ValueError("GARCH-EVT tail node table contains non-finite values")
    if not nodes["price_shock"].between(0.0, 1.0, inclusive="neither").all():
        raise ValueError("A GARCH-EVT tail node price shock lies outside (0, 1)")

    for (scenario_label, asset_label), series in nodes.sort_values(TAIL_NODE_KEY_COLUMNS).groupby(["scenario", "asset"]):
        u, shocks = series["u"].to_numpy(), series["price_shock"].to_numpy()
        if not (np.all(np.diff(u) > 0.0) and u[0] > CONFIDENCE_LEVEL and u[-1] < 1.0):
            raise ValueError(f"{(scenario_label, asset_label)}: nodes u are not strictly increasing inside (p, 1)")
        if np.any(np.diff(shocks) < -1e-12):
            raise ValueError(f"{(scenario_label, asset_label)}: the price shock decreases along the tail")
        reference = float(reference_shocks.loc[(scenario_label, asset_label)])
        if abs(shocks.mean() - reference) > tolerance:
            raise ValueError(f"{(scenario_label, asset_label)}: node mean {shocks.mean():.6f} differs from es99_price_shock_cond {reference:.6f}")


garch_shock_reference = garch_results_df["es99_price_shock_cond"].rename(index=SCENARIO_FOLDER, level="scenario")

evt_tail_nodes_export_df = build_tail_node_export_table(tail_node_df)
evt_garch_nodes_export_df = build_tail_node_export_table(garch_tail_node_df)
validate_tail_node_table(evt_tail_nodes_export_df, evt_shock_grid_export_df)
validate_garch_tail_node_table(evt_garch_nodes_export_df, garch_shock_reference)
evt_all_nodes_export_df = pd.concat([evt_tail_nodes_export_df, evt_garch_nodes_export_df], ignore_index=True)  # the GARCH-EVT rows go after the existing ones
evt_tail_nodes_reloaded_df = export_shock_table(evt_all_nodes_export_df, TAIL_NODES_EXPORT_PATH)
reloaded_is_garch = evt_tail_nodes_reloaded_df["method"] == GARCH_METHOD
validate_tail_node_table(evt_tail_nodes_reloaded_df[~reloaded_is_garch].reset_index(drop=True), evt_shock_grid_reloaded_df)
validate_garch_tail_node_table(evt_tail_nodes_reloaded_df[reloaded_is_garch].reset_index(drop=True), garch_shock_reference)
logger.info(
    "Tail shock nodes written to %s (%d rows, %d of them garch_evt; manual notebook dump, NOT for production)",
    repo_relative(TAIL_NODES_EXPORT_PATH), len(evt_tail_nodes_reloaded_df), int(reloaded_is_garch.sum()),
)
node_means = (
    evt_tail_nodes_reloaded_df[~reloaded_is_garch].groupby(TAIL_GROUP_COLUMNS)["price_shock"].mean().rename("node_mean").reset_index()
)
node_gap = node_means.merge(evt_shock_grid_reloaded_df, on=TAIL_GROUP_COLUMNS, how="left", validate="one_to_one")
garch_node_means = evt_tail_nodes_reloaded_df[reloaded_is_garch].groupby(["scenario", "asset"])["price_shock"].mean()
garch_node_gap = (garch_node_means - garch_shock_reference.reindex(garch_node_means.index)).abs().max()
print(
    f"Tail node file reloaded: {len(evt_tail_nodes_reloaded_df):,} rows ({int(reloaded_is_garch.sum()):,} garch_evt); "
    f"max |node mean - es_price_shock| = {(node_gap['node_mean'] - node_gap['es_price_shock']).abs().max():.2e}; "
    f"max |garch_evt node mean - es99_price_shock_cond| = {garch_node_gap:.2e}"
)


# %% [markdown]
# ### 24.4 Manual export of the GARCH-EVT parameters and conditional risk measures (test dump, not for production)
#
# `data/02_interim/evt_garch_params_not_for_prod.csv`: one row per `(scenario, asset)` (8 rows), same pattern and disclaimer as Sections 24.1-24.3 (validate, write, reload and compare exactly; overwritten on every run). Scenarios are labelled by their raw-data folder. Columns:
#
# - `mu`, `omega`, `alpha`, `beta` and `mu_se`, `omega_se`, `alpha_se`, `beta_se`: the GARCH(1,1) QML estimates and their robust standard errors in the estimation scale ($100\,X_t$: `mu` in percent, `omega` in percent$^2$); `persistence` $= \alpha + \beta$ and `half_life_days` $= \ln 0.5 / \ln(\alpha + \beta)$.
# - `sigma_lr_daily` $= \sqrt{\omega/(1-\alpha-\beta)}/100$, `sigma_next` ($\sigma_{t+1}$) and `mu_next` ($\mu_{t+1}$): daily log-loss units (decimals). `sigma_next` and `mu_next` are the forecast for the candle dated $t$ made from the information set at 00:00 UTC of $t$.
# - `u_z`, `n_exc_z`, `xi_z`, `b_z`, `zeta_z`, `ad_pvalue_z`: the POT/GPD fit on the standardised residuals ($u_Z$, number of exceedances, $\xi$, GPD scale $b$, $\zeta_Z = N_u / n$) and the Anderson-Darling bootstrap p-value.
# - `var99_cond`, `es99_cond`: $VaR_{0.99,t+1}$ and $ES_{0.99,t+1}$ in daily log-loss units; `es99_price_shock_cond`: the conditional ES price shock (the mean of the `garch_evt` nodes of Section 24.3).
# - `lgd1_cond_hf1`, `lgd3_hf1`: the single-asset LGD at $HF_{entry} = 1$ at the conditional ES price shock and averaged over the conditional nodes (Section 19.6), with the LT and LB of the asset's own reserve (`WETH` for ETH, `WBTC` for BTC, `UNI` and `LINK`; `wstETH` appears only in the notebook table).
# - `es99_cond_lo`, `es99_cond_hi`, `es99_price_shock_cond_lo`, `es99_price_shock_cond_hi`, `lgd3_hf1_lo`, `lgd3_hf1_hi`: the 95% percentile intervals of the **parametric bootstrap of the two stages** (Section 19.7, $B$ = `N_BOOTSTRAP_GARCH`) for the conditional ES, the conditional ES price shock and LGD3. The same six columns with the suffix `_exc` (`es99_cond_lo_exc`, ..., `lgd3_hf1_hi_exc`) are the intervals of the residual-excess bootstrap ($B$ = `N_BOOTSTRAP_ES`), the lower bound of the uncertainty. These twelve columns are appended after the others, which are unchanged.
#
# Before writing, the table is checked for 8 rows with unique keys, finite values, $\omega > 0$, $\alpha > 0$, $\beta \ge 0$, positive standard errors, $\alpha + \beta < 1$ and equal to `persistence`, $\xi < 1$, the exceedance share $\zeta_Z = N_u / 730$, ordered risk measures, $0 <$ price shock $\le 1 - e^{-ES}$ and $0 \le$ LGD1-cond $\le$ LGD3 $\le 1$; each interval must be finite and well ordered ($0 <$ ES lower bound $<$ upper bound; $0 <$ price shock lower bound $<$ upper bound $< 1$; $0 \le$ LGD3 lower bound $\le$ upper bound $\le 1$). After reloading, the file is compared with the nodes of Section 24.3: the node mean of every `garch_evt` series must equal `es99_price_shock_cond` within `TAIL_NODE_TOLERANCE`.

# %%
EVT_GARCH_PARAMS_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_garch_params_not_for_prod.csv"
GARCH_PARAMS_KEY_COLUMNS: list[str] = ["scenario", "asset"]
GARCH_PARAMS_EXPORT_COLUMNS: list[str] = [
    "scenario", "asset",
    "mu", "mu_se", "omega", "omega_se", "alpha", "alpha_se", "beta", "beta_se",
    "persistence", "half_life_days", "sigma_lr_daily", "sigma_next", "mu_next",
    "u_z", "n_exc_z", "xi_z", "b_z", "zeta_z", "ad_pvalue_z",
    "var99_cond", "es99_cond", "es99_price_shock_cond", "lgd1_cond_hf1", "lgd3_hf1",
]
# Bootstrap intervals of Section 19.7, appended at the end: no suffix = parametric bootstrap of the two stages, "_exc" = residual-excess bootstrap.
GARCH_CI_INTERVALS: list[tuple[str, str, bool]] = [  # (export name, measure of garch_ci_df, uses the LT and LB of the asset's own reserve)
    ("es99_cond", "es99_cond", False), ("es99_price_shock_cond", "price_shock_cond", False), ("lgd3_hf1", "lgd3", True),
]
GARCH_CI_SUFFIX: dict[str, str] = {"two_stage": "", "excess": "_exc"}  # bootstrap method -> column suffix
GARCH_CI_COLUMNS: list[str] = [
    f"{name}_{bound}{suffix}" for suffix in GARCH_CI_SUFFIX.values() for name, _, _ in GARCH_CI_INTERVALS for bound in ("lo", "hi")
]
GARCH_PARAMS_EXPORT_COLUMNS = GARCH_PARAMS_EXPORT_COLUMNS + GARCH_CI_COLUMNS


def garch_ci_export_values(scenario_key: str, asset: str) -> dict[str, float]:
    """Bounds of the Section 19.7 intervals of one (scenario, asset), named as in ``GARCH_CI_COLUMNS`` (LGD3 of the asset's own reserve)."""
    values: dict[str, float] = {}
    for method, suffix in GARCH_CI_SUFFIX.items():
        for name, measure, own_reserve in GARCH_CI_INTERVALS:
            _, low, high = ci_bounds(scenario_key, asset, measure, method, LGD_REFERENCE_SYMBOL[asset] if own_reserve else np.nan)
            values[f"{name}_lo{suffix}"], values[f"{name}_hi{suffix}"] = low, high
    return values


def build_garch_params_export_table() -> pd.DataFrame:
    """One row per (scenario, asset) with the GARCH(1,1) fit, the residual GPD, the conditional risk measures and the LGDs of Section 19.

    The LGD columns use the LT and LB of the reserve named after the asset (``LGD_REFERENCE_SYMBOL``). Scenarios are labelled by their raw-data folder.
    """
    rows: list[dict[str, object]] = []
    for scenario_key in SCENARIOS:
        for asset in ASSETS:
            fit = garch_fits[scenario_key][asset]
            tail_model = garch_tail_models[scenario_key][asset]
            result = garch_results_df.loc[(scenario_key, asset)]
            lgd = garch_lgd_df.loc[(scenario_key, LGD_REFERENCE_SYMBOL[asset])]
            rows.append(
                {
                    "scenario": SCENARIO_FOLDER[scenario_key], "asset": asset,
                    "mu": float(fit.params["mu"]), "mu_se": float(fit.std_err["mu"]),
                    "omega": fit.omega, "omega_se": float(fit.std_err["omega"]),
                    "alpha": fit.alpha, "alpha_se": float(fit.std_err["alpha[1]"]),
                    "beta": fit.beta, "beta_se": float(fit.std_err["beta[1]"]),
                    "persistence": fit.persistence, "half_life_days": fit.half_life_days,
                    "sigma_lr_daily": fit.sigma_lr_daily, "sigma_next": fit.sigma_next, "mu_next": fit.mu_next,
                    "u_z": tail_model.selection.threshold, "n_exc_z": int(tail_model.fit.n_exceedances),
                    "xi_z": tail_model.fit.xi, "b_z": tail_model.fit.sigma, "zeta_z": tail_model.zeta_u,
                    "ad_pvalue_z": float(garch_gpd_df.loc[(scenario_key, asset), "ad_pvalue_z"]),
                    "var99_cond": float(result["var99_cond"]), "es99_cond": float(result["es99_cond"]),
                    "es99_price_shock_cond": float(result["es99_price_shock_cond"]),
                    "lgd1_cond_hf1": float(lgd["lgd1_cond"]), "lgd3_hf1": float(lgd["lgd3"]),
                    **garch_ci_export_values(scenario_key, asset),
                }
            )
    return pd.DataFrame(rows)[GARCH_PARAMS_EXPORT_COLUMNS]


def validate_garch_params_table(table: pd.DataFrame, tolerance: float = TAIL_NODE_TOLERANCE) -> None:
    """Check that the GARCH-EVT parameter table is complete, finite and consistent with the model and its definitions.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(SCENARIO_DIRS) * len(ASSETS)
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} GARCH parameter rows, found {len(table)}")
    if table.duplicated(GARCH_PARAMS_KEY_COLUMNS).any():
        raise ValueError(f"GARCH parameter table contains duplicated keys {GARCH_PARAMS_KEY_COLUMNS}")
    numeric_columns = [column for column in GARCH_PARAMS_EXPORT_COLUMNS if column not in GARCH_PARAMS_KEY_COLUMNS]
    is_finite = np.isfinite(table[numeric_columns].to_numpy(dtype=float)).all(axis=1)
    if not is_finite.all():
        raise ValueError(f"Non-finite GARCH parameters for: {_failing_rows(table, GARCH_PARAMS_KEY_COLUMNS, ~is_finite)}")

    rules: dict[str, pd.Series] = {
        "omega > 0": table["omega"] > 0.0,
        "alpha > 0 and beta >= 0": (table["alpha"] > 0.0) & (table["beta"] >= 0.0),
        "robust standard errors > 0": (table[["mu_se", "omega_se", "alpha_se", "beta_se"]] > 0.0).all(axis=1),
        "persistence == alpha + beta < 1": pd.Series(
            np.isclose(table["persistence"], table["alpha"] + table["beta"], rtol=0.0, atol=1e-12), index=table.index
        )
        & (table["persistence"] < 1.0),
        "half_life_days > 0": table["half_life_days"] > 0.0,
        "sigma_lr_daily > 0 and sigma_next > 0": (table["sigma_lr_daily"] > 0.0) & (table["sigma_next"] > 0.0),
        "u_z > 0 and b_z > 0": (table["u_z"] > 0.0) & (table["b_z"] > 0.0),
        f"n_exc_z >= {MIN_EXCEEDANCES}": table["n_exc_z"] >= MIN_EXCEEDANCES,
        "zeta_z == n_exc_z / n_obs": pd.Series(
            np.isclose(table["zeta_z"], table["n_exc_z"] / EVT_WINDOW_RETURNS, rtol=0.0, atol=1e-12), index=table.index
        ),
        "xi_z < 1 (finite ES)": table["xi_z"] < 1.0,
        "0 <= ad_pvalue_z <= 1": table["ad_pvalue_z"].between(0.0, 1.0),
        "var99_cond < es99_cond": table["var99_cond"] < table["es99_cond"],
        "0 < price shock <= 1 - exp(-ES)": (table["es99_price_shock_cond"] > 0.0)
        & (table["es99_price_shock_cond"] <= -np.expm1(-table["es99_cond"]) + tolerance),
        "0 <= lgd1_cond_hf1 <= lgd3_hf1 <= 1": (table["lgd1_cond_hf1"] >= 0.0)
        & (table["lgd1_cond_hf1"] <= table["lgd3_hf1"] + 1e-12)
        & (table["lgd3_hf1"] <= 1.0),
    }
    for suffix in GARCH_CI_SUFFIX.values():
        es_low, es_high = table[f"es99_cond_lo{suffix}"], table[f"es99_cond_hi{suffix}"]
        shock_low, shock_high = table[f"es99_price_shock_cond_lo{suffix}"], table[f"es99_price_shock_cond_hi{suffix}"]
        lgd_low, lgd_high = table[f"lgd3_hf1_lo{suffix}"], table[f"lgd3_hf1_hi{suffix}"]
        rules[f"0 < es99_cond_lo < es99_cond_hi (suffix {suffix!r})"] = (es_low > 0.0) & (es_low < es_high)
        rules[f"0 < price shock lo < hi < 1 (suffix {suffix!r})"] = (shock_low > 0.0) & (shock_low < shock_high) & (shock_high < 1.0)
        rules[f"0 <= lgd3_hf1 lo <= hi <= 1 (suffix {suffix!r})"] = (lgd_low >= 0.0) & (lgd_low <= lgd_high) & (lgd_high <= 1.0)
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"GARCH parameter validation failed ({rule}) for: {_failing_rows(table, GARCH_PARAMS_KEY_COLUMNS, ~passed)}")


evt_garch_params_export_df = build_garch_params_export_table()
validate_garch_params_table(evt_garch_params_export_df)
evt_garch_params_reloaded_df = export_shock_table(evt_garch_params_export_df, EVT_GARCH_PARAMS_EXPORT_PATH)
validate_garch_params_table(evt_garch_params_reloaded_df)
logger.info(
    "GARCH-EVT parameters written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(EVT_GARCH_PARAMS_EXPORT_PATH), len(evt_garch_params_reloaded_df),
)

# The conditional ES price shock of the parameter file must be the node mean of the garch_evt rows of the tail-node file.
reloaded_garch_nodes = evt_tail_nodes_reloaded_df[evt_tail_nodes_reloaded_df["method"] == GARCH_METHOD]
reloaded_node_means = reloaded_garch_nodes.groupby(["scenario", "asset"])["price_shock"].mean()
parameter_shocks = evt_garch_params_reloaded_df.set_index(GARCH_PARAMS_KEY_COLUMNS)["es99_price_shock_cond"]
cross_gap = (reloaded_node_means - parameter_shocks.reindex(reloaded_node_means.index)).abs()
if not (cross_gap <= TAIL_NODE_TOLERANCE).all():
    raise ValueError(f"garch_evt node means differ from es99_price_shock_cond in evt_garch_params: {cross_gap[cross_gap > TAIL_NODE_TOLERANCE].to_dict()}")
print(f"garch_evt node means match es99_price_shock_cond of the parameter file: max gap {cross_gap.max():.2e} <= {TAIL_NODE_TOLERANCE:g}")

display(
    evt_garch_params_reloaded_df.set_index(GARCH_PARAMS_KEY_COLUMNS)
    .style.format(precision=4)
    .format({"n_exc_z": "{:.0f}", **{column: "{:.2%}" for column in ["es99_price_shock_cond", "lgd1_cond_hf1", "lgd3_hf1"] + [c for c in GARCH_CI_COLUMNS if not c.startswith("es99_cond")]}})
    .set_caption(f"GARCH-EVT parameters reloaded from {EVT_GARCH_PARAMS_EXPORT_PATH.name}")
)


# %% [markdown]
# ### 24.5 Manual export of the VaR backtest (test dump, not for production)
#
# `data/02_interim/evt_garch_backtest_not_for_prod.csv`: one row per `(asset, model, q)` (24 rows = 4 assets $\times$ 3 models $\times$ 2 levels), the table of Section 19.8; same pattern and disclaimer as Sections 24.1-24.4 (validate, write, reload and compare exactly; overwritten on every run). The backtest has no scenario: it spans both valuation windows. Columns:
#
# - `asset`, `model` (`evt_unconditional`, `garch_normal`, `garch_evt`) and `q` (0.95, 0.99).
# - `n`: number of forecast days (2022-03-16 to 2024-08-04; UNI from its first day with 730 prior losses); `expected` $= n (1 - q)$; `observed`: number of violations $x_d > VaR_{q,d}$.
# - `p_kupiec`, `p_independence`, `p_cc`: p-values of the Kupiec proportion-of-failures test ($\chi^2_1$), the Christoffersen independence test ($\chi^2_1$) and the conditional coverage test ($\chi^2_2$).
# - `p_es_test`: one-sided bootstrap p-value of the exceedance-residual test of the ES (McNeil and Frey, 2000, Section 4.3; $B$ = `N_BOOTSTRAP_BACKTEST_ES`); empty (NaN) for $q$ = 0.95, where the ES is not tested, and when there are fewer than two violations.
#
# Before writing, the table is checked for 24 rows with unique keys, finite counts and coverage p-values, $n > 0$, `expected` equal to $n(1-q)$, $0 \le$ `observed` $\le n$, p-values in $[0, 1]$ and `p_es_test` present exactly at $q$ = 0.99 with at least two violations.

# %%
EVT_GARCH_BACKTEST_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_garch_backtest_not_for_prod.csv"
GARCH_BACKTEST_KEY_COLUMNS: list[str] = ["asset", "model", "q"]
GARCH_BACKTEST_EXPORT_COLUMNS: list[str] = ["asset", "model", "q", "n", "expected", "observed", "p_kupiec", "p_independence", "p_cc", "p_es_test"]


def build_backtest_export_table(table: pd.DataFrame) -> pd.DataFrame:
    """Select the exported columns of the backtest table of Section 19.8 and fix the integer dtypes.

    Raises:
        KeyError: If a required column is missing.
    """
    missing_columns = sorted(set(GARCH_BACKTEST_EXPORT_COLUMNS) - set(table.columns))
    if missing_columns:
        raise KeyError(f"Backtest table is missing columns: {missing_columns}")
    export = table[GARCH_BACKTEST_EXPORT_COLUMNS].copy()
    export["n"] = export["n"].astype("int64")
    export["observed"] = export["observed"].astype("int64")
    return export.reset_index(drop=True)


def validate_backtest_table(table: pd.DataFrame) -> None:
    """Check that the backtest table is complete and consistent with the definitions of Section 19.8.

    Raises:
        ValueError: If rows are missing or duplicated, values are non-finite or a consistency rule fails.
    """
    expected_rows = len(ASSETS) * len(BACKTEST_MODELS) * len(BACKTEST_LEVELS)
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} backtest rows, found {len(table)}")
    if table.duplicated(GARCH_BACKTEST_KEY_COLUMNS).any():
        raise ValueError(f"Backtest table contains duplicated keys {GARCH_BACKTEST_KEY_COLUMNS}")
    if set(table["asset"]) != set(ASSETS) or set(table["model"]) != set(BACKTEST_MODELS):
        raise ValueError("Backtest table does not cover every asset and model")
    finite_columns = ["q", "n", "expected", "observed", "p_kupiec", "p_independence", "p_cc"]
    is_finite = np.isfinite(table[finite_columns].to_numpy(dtype=float)).all(axis=1)
    if not is_finite.all():
        raise ValueError(f"Non-finite backtest values for: {_failing_rows(table, GARCH_BACKTEST_KEY_COLUMNS, ~is_finite)}")

    at_es_level = np.isclose(table["q"], CONFIDENCE_LEVEL)
    rules: dict[str, pd.Series] = {
        "q in the backtest levels": table["q"].apply(lambda q: any(np.isclose(q, level) for level in BACKTEST_LEVELS)),
        "n > 0": table["n"] > 0,
        "expected == n (1 - q)": pd.Series(np.isclose(table["expected"], table["n"] * (1.0 - table["q"]), rtol=0.0, atol=1e-9), index=table.index),
        "0 <= observed <= n": table["observed"].between(0, table["n"]),
        "coverage p-values in [0, 1]": table[["p_kupiec", "p_independence", "p_cc"]].apply(lambda column: column.between(0.0, 1.0)).all(axis=1),
        "p_es_test in [0, 1] when present": table["p_es_test"].isna() | table["p_es_test"].between(0.0, 1.0),
        "p_es_test absent at q = 0.95 and present at q = 0.99 with >= 2 violations": table["p_es_test"].isna() == (~at_es_level | (table["observed"] < 2)),
    }
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"Backtest validation failed ({rule}) for: {_failing_rows(table, GARCH_BACKTEST_KEY_COLUMNS, ~passed)}")


evt_garch_backtest_export_df = build_backtest_export_table(backtest_df)
validate_backtest_table(evt_garch_backtest_export_df)
evt_garch_backtest_reloaded_df = export_shock_table(evt_garch_backtest_export_df, EVT_GARCH_BACKTEST_EXPORT_PATH)
validate_backtest_table(evt_garch_backtest_reloaded_df)
logger.info(
    "GARCH-EVT VaR backtest written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(EVT_GARCH_BACKTEST_EXPORT_PATH), len(evt_garch_backtest_reloaded_df),
)

display(
    evt_garch_backtest_reloaded_df.set_index(GARCH_BACKTEST_KEY_COLUMNS)
    .style.format(precision=3, na_rep="-")
    .format({"expected": "{:.1f}", "n": "{:.0f}", "observed": "{:.0f}"})
    .map(highlight_rejections, subset=["p_kupiec", "p_independence", "p_cc", "p_es_test"])
    .set_caption(f"VaR backtest reloaded from {EVT_GARCH_BACKTEST_EXPORT_PATH.name} (bold red: rejects at 5%)")
)


# %% [markdown]
# ### 24.6 Manual export of the shape-sensitivity tail nodes (test dump, not for production)
#
# `data/02_interim/evt_xi_sensitivity_nodes_not_for_prod.csv`: the tail nodes of Section 19.9, one row per `(scenario, asset, method, xi_case, node)` (2 scenarios $\times$ 4 assets $\times$ 2 methods $\times$ 4 cases $\times$ 1,000 nodes = 64,000 rows); same pattern and disclaimer as Sections 24.1-24.5. Notebook 04 reads it in Section 8.6 (optional: it skips the section if the file is absent). Columns:
#
# - `scenario` (raw-data folder), `asset`, `method` (`closed_form`: GPD of the losses, the nodes of LGD2; `garch_evt`: GPD of the GARCH residuals, the nodes of LGD3) and `xi_case` (`mle`, `zero`, `ci_low`, `ci_high`).
# - `xi` and `scale`: the GPD shape and scale of the case (the scale of the losses for `closed_form`, the residual scale $b$ for `garch_evt`).
# - `confidence_level` (0.99), `horizon_days` (1), `node`, `u` (the nodes of Section 18) and `price_shock`.
#
# Before writing, the table is checked for complete and unique keys, finite values, shocks in $[0, 1)$ that do not decrease along the nodes, the nodes $u_j$ of Section 18, and `mle` rows equal to the nodes exported in Section 24.3.

# %%
XI_NODES_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_xi_sensitivity_nodes_not_for_prod.csv"
XI_NODE_KEY_COLUMNS: list[str] = ["scenario", "asset", "method", "xi_case", "node"]


def build_xi_node_export_table() -> pd.DataFrame:
    """Long table of the shape-sensitivity nodes of Section 19.9, with the scenarios labelled by their raw-data folder."""
    blocks = []
    for (scenario_key, asset, method, case), nodes in xi_node_lookup.items():
        parameters = xi_case_df.loc[(scenario_key, asset, method, case)]
        blocks.append(
            pd.DataFrame(
                {
                    "scenario": SCENARIO_FOLDER[scenario_key], "asset": asset, "method": method, "xi_case": case,
                    "xi": float(parameters["xi"]), "scale": float(parameters["scale"]), "confidence_level": CONFIDENCE_LEVEL, "horizon_days": 1,
                    "node": np.arange(1, N_TAIL_NODES + 1), "u": tail_nodes(CONFIDENCE_LEVEL), "price_shock": nodes,
                }
            )
        )
    table = pd.concat(blocks, ignore_index=True)
    table["horizon_days"] = table["horizon_days"].astype("int64")
    table["node"] = table["node"].astype("int64")
    return table


def validate_xi_node_table(table: pd.DataFrame, reference_nodes: pd.DataFrame) -> None:
    """Check the shape-sensitivity nodes against the definitions of Section 19.9 and the nodes of Section 24.3.

    Raises:
        ValueError: If rows are missing or duplicated, a value is out of range or the mle rows differ from the exported nodes.
    """
    expected_rows = len(SCENARIO_DIRS) * len(ASSETS) * len(XI_SENSITIVITY_METHODS) * len(XI_CASES) * N_TAIL_NODES
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} shape-sensitivity node rows, found {len(table)}")
    if table.duplicated(XI_NODE_KEY_COLUMNS).any():
        raise ValueError(f"Shape-sensitivity nodes contain duplicated keys {XI_NODE_KEY_COLUMNS}")
    if set(table["xi_case"]) != set(XI_CASES) or set(table["method"]) != set(XI_SENSITIVITY_METHODS):
        raise ValueError("Shape-sensitivity nodes do not cover every case and method")
    values = table[["xi", "scale", "u", "price_shock"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not (table["scale"] > 0).all() or not table["price_shock"].between(0.0, 1.0, inclusive="left").all():
        raise ValueError("Shape-sensitivity nodes have non-finite values, a non-positive scale or shocks outside [0, 1)")
    group_columns = ["scenario", "asset", "method", "xi_case"]
    ordered = table.sort_values(XI_NODE_KEY_COLUMNS)
    if (ordered.groupby(group_columns)["price_shock"].diff().dropna() < -1e-12).any():
        raise ValueError("Shape-sensitivity shocks decrease along the nodes")
    u_range = ordered.groupby("node")["u"].agg(["min", "max"]).to_numpy()
    if not np.allclose(u_range, np.column_stack([tail_nodes(CONFIDENCE_LEVEL)] * 2), rtol=0.0, atol=1e-15):
        raise ValueError("Shape-sensitivity nodes u differ from the nodes of Section 18")
    mle = table.loc[table["xi_case"] == "mle"].merge(
        reference_nodes.loc[np.isclose(reference_nodes["confidence_level"], CONFIDENCE_LEVEL) & (reference_nodes["horizon_days"] == 1)],
        on=["scenario", "asset", "method", "node"], how="left", suffixes=("", "_reference"), validate="one_to_one",
    )
    gap = (mle["price_shock"] - mle["price_shock_reference"]).abs().max()
    if not gap <= 1e-15:
        raise ValueError(f"The mle shape-sensitivity nodes differ from the exported tail nodes (max gap {gap:.2e})")


evt_xi_nodes_export_df = build_xi_node_export_table()
validate_xi_node_table(evt_xi_nodes_export_df, evt_tail_nodes_reloaded_df)
evt_xi_nodes_reloaded_df = export_shock_table(evt_xi_nodes_export_df, XI_NODES_EXPORT_PATH)
validate_xi_node_table(evt_xi_nodes_reloaded_df, evt_tail_nodes_reloaded_df)
logger.info(
    "Shape-sensitivity tail nodes written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(XI_NODES_EXPORT_PATH), len(evt_xi_nodes_reloaded_df),
)
display(
    evt_xi_nodes_reloaded_df.groupby(["scenario", "asset", "method", "xi_case"], sort=False)[["xi", "scale", "price_shock"]]
    .agg({"xi": "first", "scale": "first", "price_shock": "mean"}).unstack("xi_case")
    .style.format("{:.4f}")
    .set_caption(f"Shape-sensitivity nodes reloaded from {XI_NODES_EXPORT_PATH.name} (price_shock: node mean = ES 0.99 price shock)")
)


# %% [markdown]
# ### 24.7 Manual export of the liquidation-conditional severity (test dump, not for production)
#
# Two files from Section 19.10, same pattern and disclaimer as Sections 24.1-24.6. Notebook 04 reads the first one to compute a wallet-level LGD for every variant that is estimated.
#
# `data/02_interim/evt_conditional_severity_nodes_not_for_prod.csv`: the distribution $G$ of the market quantile as weighted nodes, with the comonotonic conditional price shock of the day after $t$ at each node. Columns: `scenario` (raw-data folder), `variant` (`G`: one node per observation, `weight` = $1/n$; `L`: the quantile grid of the logistic variant with its normalised weights, written only for the scenarios where L meets its data minimum), `node`, `u`, `weight`, `asset` (ETH, BTC, UNI, LINK) and `price_shock` = $1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u)]\}$ with $z(u)$ the quantile function of the full residual distribution (Section 19.10). For each scenario, variant and asset the weights sum to 1; the LGD of a wallet under a variant is the weighted mean of its LGD at the nodes, with one $u$ for all the assets.
#
# `data/02_interim/evt_conditional_severity_summary_not_for_prod.csv`: one row per scenario $\times$ variant with `n_obs`, `n_days`, `u_star` (break-even quantile of a WETH-only wallet at $HF = 1$), `mass_above_u_star` and its bootstrap interval `mass_lo`, `mass_hi` (empty for L when it is not estimable), `realised_uncovered_share` (observations with uncovered debt over those with both snapshots), `step1`, `step2`, `step3` (the outcome of the selection steps of Section 19.10 in that scenario; a scenario without a crossing counts as not assessable and passes step 3) and `adopted` (the variant passes steps 1 to 3 in both scenarios, so it goes to step 4 of the selection in notebook 04; it is `False` for both variants when none passes). The file carries the day-block bootstrap uncertainty only, not the estimation uncertainty of the GARCH-EVT.
#
# Before writing, the tables are checked for complete and unique keys, finite values, quantiles in $(0, 1)$, shocks below 1 and weights that sum to 1.

# %%
SEVERITY_NODES_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_conditional_severity_nodes_not_for_prod.csv"
SEVERITY_SUMMARY_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_conditional_severity_summary_not_for_prod.csv"
SEVERITY_NODE_KEY_COLUMNS: list[str] = ["scenario", "variant", "asset", "node"]
SEVERITY_SUMMARY_COLUMNS: list[str] = [
    "scenario", "variant", "n_obs", "n_days", "u_star", "mass_above_u_star", "mass_lo", "mass_hi", "realised_uncovered_share", "step1", "step2", "step3", "adopted",
]  # fmt: skip


def build_severity_node_table() -> pd.DataFrame:
    """Long table of the nodes of G (one per observation) and of L (the quantile grid), with the conditional shock of every asset."""
    blocks = []
    for scenario_key in SCENARIOS:
        sources = [("G", severity_g[scenario_key]["u"], np.full(severity_g[scenario_key]["n_obs"], 1.0 / severity_g[scenario_key]["n_obs"]))]
        if severity_l[scenario_key]["estimable"]:
            sources.append(("L", severity_l[scenario_key]["u_grid"], severity_l[scenario_key]["weights"]))
        for variant, u, weight in sources:
            for asset in ASSETS:
                blocks.append(
                    pd.DataFrame(
                        {"scenario": SCENARIO_FOLDER[scenario_key], "variant": variant, "node": np.arange(1, len(u) + 1), "u": u, "weight": weight, "asset": asset,
                         "price_shock": conditional_shock_at(scenario_key, asset, u)}
                    )  # fmt: skip
                )
    table = pd.concat(blocks, ignore_index=True)
    table["node"] = table["node"].astype("int64")
    return table


def validate_severity_tables(nodes: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Check the severity nodes and summary against their definitions.

    Raises:
        ValueError: If keys are missing or duplicated, a value is out of range or the weights of a (scenario, variant, asset) do not sum to 1.
    """
    if nodes.duplicated(SEVERITY_NODE_KEY_COLUMNS).any():
        raise ValueError(f"Severity nodes contain duplicated keys {SEVERITY_NODE_KEY_COLUMNS}")
    if not np.isfinite(nodes[["u", "weight", "price_shock"]].to_numpy(dtype=float)).all():
        raise ValueError("Severity nodes have non-finite values")
    if not nodes["u"].between(0.0, 1.0, inclusive="neither").all() or not (nodes["weight"] > 0).all() or not (nodes["price_shock"] < 1.0).all():
        raise ValueError("Severity nodes have a quantile outside (0, 1), a non-positive weight or a shock of 1 or more")
    if set(nodes["asset"]) != set(ASSETS) or not set(nodes["variant"]) <= {"G", "L"} or not {"G"} <= set(nodes["variant"]):
        raise ValueError("Severity nodes do not cover the four assets and the variant G")
    totals = nodes.groupby(["scenario", "variant", "asset"])["weight"].sum()
    if not np.allclose(totals.to_numpy(), 1.0, rtol=0.0, atol=1e-9):
        raise ValueError(f"Severity weights do not sum to 1 (max gap {np.abs(totals - 1.0).max():.2e})")
    if list(summary.columns) != SEVERITY_SUMMARY_COLUMNS or len(summary) != len(SCENARIO_DIRS) * 2 or summary.duplicated(["scenario", "variant"]).any():
        raise ValueError("Severity summary must have one row per scenario and variant and the documented columns")
    if summary[["step1", "step2", "step3", "adopted"]].isna().any().any():
        raise ValueError("Severity summary has an undefined step")


evt_severity_nodes_export_df = build_severity_node_table()
evt_severity_summary_export_df = severity_summary_df[SEVERITY_SUMMARY_COLUMNS].copy()
for column in ("n_obs", "n_days"):
    evt_severity_summary_export_df[column] = evt_severity_summary_export_df[column].astype("int64")
validate_severity_tables(evt_severity_nodes_export_df, evt_severity_summary_export_df)
evt_severity_nodes_reloaded_df = export_shock_table(evt_severity_nodes_export_df, SEVERITY_NODES_EXPORT_PATH)
evt_severity_summary_reloaded_df = export_shock_table(evt_severity_summary_export_df, SEVERITY_SUMMARY_EXPORT_PATH)
validate_severity_tables(evt_severity_nodes_reloaded_df, evt_severity_summary_reloaded_df)
logger.info(
    "Conditional severity nodes (%d rows) and summary (%d rows) written to %s and %s (manual notebook dump, NOT for production)",
    len(evt_severity_nodes_reloaded_df), len(evt_severity_summary_reloaded_df), repo_relative(SEVERITY_NODES_EXPORT_PATH), repo_relative(SEVERITY_SUMMARY_EXPORT_PATH),
)
display(evt_severity_summary_reloaded_df.set_index(["scenario", "variant"]).style.format("{:.4f}", subset=["u_star", "mass_above_u_star", "mass_lo", "mass_hi", "realised_uncovered_share"], na_rep="-").set_caption(f"Severity summary reloaded from {SEVERITY_SUMMARY_EXPORT_PATH.name}"))


# %% [markdown]
# ### 24.8 Manual export of the residuals of the ES test (test dump, not for production)
#
# `data/02_interim/evt_es_test_residuals_not_for_prod.csv`: one row per `(asset, model, date)` with a violation of the $VaR_{0.99}$ of the backtest of Section 19.8, i.e. the second table of Section 19.8.1 (89 rows in the full-data run); same pattern and disclaimer as Sections 24.1-24.7. The backtest has no scenario. The existing `evt_garch_backtest_not_for_prod.csv` (Section 24.5) is not changed. Columns:
#
# - `asset`, `model` (`evt_unconditional`, `garch_normal`, `garch_evt`) and `date` (ISO date of the forecast day, between the first forecast day and `BACKTEST_END`, always before the valuation date of the stress scenario).
# - `loss`: the daily log-loss $x_d$; `var_99` and `es_99`: the $VaR_{0.99,d}$ and $ES_{0.99,d}$ of the model; empty `es_99` if the refit behind it had $\hat\xi \ge 1$.
# - `sigma`: the volatility forecast $\sigma_d$ of the GARCH models (decimal units); empty for `evt_unconditional`.
# - `residual`: $(x_d - ES_{0.99,d})/\sigma_d$ for the GARCH models and the unscaled $x_d - ES_{0.99,d}$ for `evt_unconditional` (loss units; not comparable with the others); empty when `es_99` is empty.
#
# Before writing, the table is checked for the documented columns and unique keys, a count of rows per `(asset, model)` equal to the `observed` violations of the backtest at $q$ = 0.99, a count of finite residuals equal to `n_es_residuals`, dates inside the backtest period and before the stress valuation date, `loss` $>$ `var_99`, `es_99` $>$ `var_99` when present, `sigma` positive for the GARCH models and empty for the unconditional EVT, and `residual` consistent with its definition.

# %%
EVT_ES_TEST_RESIDUALS_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_es_test_residuals_not_for_prod.csv"


def validate_es_test_residuals(table: pd.DataFrame, backtest: pd.DataFrame, first_days: dict[str, str]) -> None:
    """Check the residual table of the ES test against the backtest table and the definitions of Section 19.8.1.

    Args:
        table: The residual table (one row per asset, model and violation day).
        backtest: The backtest table of Section 19.8 (``observed`` and ``n_es_residuals`` at q = 0.99).
        first_days: First forecast day (ISO date) of every asset.

    Raises:
        ValueError: If the columns, keys, counts, dates or values break a rule.
    """
    if list(table.columns) != ES_TEST_VIOLATION_COLUMNS:
        raise ValueError(f"ES-test residual table must have the columns {ES_TEST_VIOLATION_COLUMNS}, found {list(table.columns)}")
    if table.duplicated(ES_TEST_KEY_COLUMNS).any():
        raise ValueError(f"ES-test residual table contains duplicated keys {ES_TEST_KEY_COLUMNS}")
    if not set(table["asset"]) <= set(ASSETS) or not set(table["model"]) <= set(BACKTEST_MODELS):
        raise ValueError("ES-test residual table has an unknown asset or model")
    at_es_level = backtest[np.isclose(backtest["q"], CONFIDENCE_LEVEL)].set_index(["asset", "model"])
    row_counts = table.groupby(["asset", "model"]).size().reindex(at_es_level.index, fill_value=0)
    residual_counts = table.groupby(["asset", "model"])["residual"].apply(lambda column: int(np.isfinite(column).sum())).reindex(at_es_level.index, fill_value=0)
    if not (row_counts.to_numpy() == at_es_level["observed"].to_numpy()).all():
        raise ValueError(f"The violations per (asset, model) differ from the backtest: {(row_counts - at_es_level['observed'])[row_counts != at_es_level['observed']].to_dict()}")
    if not (residual_counts.to_numpy() == at_es_level["n_es_residuals"].to_numpy()).all():
        raise ValueError("The finite residuals per (asset, model) differ from n_es_residuals of the backtest")

    conditional = table["model"] != "evt_unconditional"
    has_es = table["es_99"].notna()
    first_day = table["asset"].map(first_days)
    dates_ok = (table["date"] >= first_day) & (table["date"] <= BACKTEST_END) & (table["date"] < VALUATION_DATES["stress"])
    sigma = table["sigma"].to_numpy(dtype=float)
    expected_residual = (table["loss"] - table["es_99"]) / table["sigma"].where(conditional, 1.0)
    rules: dict[str, pd.Series] = {
        "date in [first forecast day, BACKTEST_END] and before the stress valuation date": dates_ok,
        "loss and var_99 finite, loss > var_99": np.isfinite(table[["loss", "var_99"]].to_numpy(dtype=float)).all(axis=1) & (table["loss"] > table["var_99"]),
        "es_99 > var_99 when present": ~has_es | (table["es_99"] > table["var_99"]),
        "sigma finite and positive for the GARCH models, empty for the unconditional EVT": pd.Series(np.where(conditional, np.isfinite(sigma) & (sigma > 0.0), np.isnan(sigma)), index=table.index),
        "residual present exactly when es_99 is present": table["residual"].notna() == has_es,
        "residual == (loss - es_99) / sigma (unscaled for the unconditional EVT)": ~has_es | pd.Series(np.isclose(table["residual"], expected_residual, rtol=1e-9, atol=1e-12), index=table.index),
    }
    for rule, passed in rules.items():
        if not passed.all():
            raise ValueError(f"ES-test residual validation failed ({rule}) for: {_failing_rows(table, ES_TEST_KEY_COLUMNS, ~passed)}")


es_test_first_days: dict[str, str] = {asset: frame.index[0].strftime("%Y-%m-%d") for asset, frame in backtest_series.items()}
evt_es_test_residuals_export_df = es_test_violations_df[ES_TEST_VIOLATION_COLUMNS].copy()
validate_es_test_residuals(evt_es_test_residuals_export_df, backtest_df, es_test_first_days)
evt_es_test_residuals_reloaded_df = export_shock_table(evt_es_test_residuals_export_df, EVT_ES_TEST_RESIDUALS_EXPORT_PATH)
validate_es_test_residuals(evt_es_test_residuals_reloaded_df, backtest_df, es_test_first_days)
logger.info(
    "ES-test residuals written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(EVT_ES_TEST_RESIDUALS_EXPORT_PATH), len(evt_es_test_residuals_reloaded_df),
)
display(
    evt_es_test_residuals_reloaded_df.groupby(["asset", "model"]).agg(n_violations=("date", "size"), first_date=("date", "min"), last_date=("date", "max"), mean_residual=("residual", "mean"))
    .style.format({"mean_residual": "{:.4f}"}).set_caption(f"ES-test residuals reloaded from {EVT_ES_TEST_RESIDUALS_EXPORT_PATH.name}: violations per asset and model")
)


# %% [markdown]
# ### 24.9 Manual export of the GJR tail nodes of UNI (test dump, not for production)
#
# `data/02_interim/evt_gjr_uni_nodes_not_for_prod.csv`: the conditional tail nodes of UNI under the GJR variance of Section 19.11, 2,000 rows (2 scenarios $\times$ 1,000 nodes); same pattern and disclaimer as Sections 24.1-24.8. It has **the layout of the `garch_evt` rows of `evt_tail_shock_nodes_not_for_prod.csv`** (Section 24.3, the LGD3 nodes that notebook 04 reads): the same columns in the same order, `scenario` (raw-data folder), `asset` (always `UNI`), `confidence_level` (0.99), `horizon_days` (1), `method`, `node`, `u` (the nodes of Section 18) and `price_shock` $= 1 - \exp\{-[\mu_{t+1} + \sigma_{t+1} z(u)]\}$ with the GJR $\mu_{t+1}$, $\sigma_{t+1}$ and the residual GPD of the GJR fit. The only difference is the label `method = "gjr_evt"` (instead of `garch_evt`), so that the two sets of UNI nodes cannot be mixed by mistake: notebook 04 swaps them by taking the `garch_evt` rows of the other three assets from Section 24.3 and the `gjr_evt` rows of UNI from this file (relabelled `garch_evt`). The file carries no uncertainty and is a sensitivity, not a replacement of LGD3. The file of Section 24.3 is not changed.
#
# Before writing, the table is checked for the same columns as the node file of Section 24.3, the expected rows and unique keys, a single asset (UNI), a single method, finite values, $u$ equal to the nodes of Section 18 and to the UNI `garch_evt` rows of Section 24.3, a price shock in $(0, 1)$ that does not decrease along the nodes, a node mean equal to the conditional ES price shock of Section 19.11 within `TAIL_NODE_TOLERANCE`, and a mean LGD over the nodes (with the LT and LB of the UNI reserve) equal to the LGD3 of Section 19.11.

# %%
GJR_NODES_EXPORT_PATH: Path = INTERIM_DATA_DIR / "evt_gjr_uni_nodes_not_for_prod.csv"


def build_gjr_node_table() -> pd.DataFrame:
    """Long table of the GJR conditional tail nodes of UNI, with the layout of the ``garch_evt`` rows of Section 24.3."""
    nodes = pd.concat(
        [
            pd.DataFrame(
                {
                    "scenario": scenario_key, "asset": GJR_ASSET, "confidence_level": CONFIDENCE_LEVEL, "horizon_days": 1, "method": GJR_METHOD,
                    "node": np.arange(1, N_TAIL_NODES + 1), "u": tail_nodes(CONFIDENCE_LEVEL),
                    "price_shock": conditional_tail_shocks(gjr_fits[scenario_key].mu_next, gjr_fits[scenario_key].sigma_next, gjr_tails[scenario_key], CONFIDENCE_LEVEL),
                }
            )
            for scenario_key in SCENARIOS
        ],
        ignore_index=True,
    )
    return build_tail_node_export_table(nodes)


def validate_gjr_node_table(nodes: pd.DataFrame, reference: pd.DataFrame, reference_nodes: pd.DataFrame, tolerance: float = TAIL_NODE_TOLERANCE) -> None:
    """Check the GJR nodes of UNI against their definition, the node file of Section 24.3 and the results of Section 19.11.

    Args:
        nodes: The GJR node table, scenarios labelled by their raw-data folder.
        reference: ``gjr_chain_df`` rows of the GJR specification, indexed by the scenario folder (``es99_price_shock_cond`` and ``lgd3``).
        reference_nodes: The reloaded node file of Section 24.3 (layout and the UNI ``garch_evt`` grid ``u``).
        tolerance: Maximum absolute difference between the node mean and the conditional ES price shock.

    Raises:
        ValueError: If the layout, the rows, the keys, the values or a consistency rule fail.
    """
    if list(nodes.columns) != list(reference_nodes.columns):
        raise ValueError(f"GJR node table must have the columns of the node file {list(reference_nodes.columns)}, found {list(nodes.columns)}")
    expected_rows = len(SCENARIO_DIRS) * N_TAIL_NODES
    if len(nodes) != expected_rows:
        raise ValueError(f"Expected {expected_rows} GJR node rows, found {len(nodes)}")
    if nodes.duplicated(TAIL_NODE_KEY_COLUMNS).any():
        raise ValueError(f"GJR node table contains duplicated keys {TAIL_NODE_KEY_COLUMNS}")
    if set(nodes["scenario"]) != set(SCENARIO_DIRS) or set(nodes["asset"]) != {GJR_ASSET} or set(nodes["method"]) != {GJR_METHOD}:
        raise ValueError(f"GJR node table must cover the scenarios {SCENARIO_DIRS} for the asset {GJR_ASSET} and the method {GJR_METHOD!r}")
    if not (np.isclose(nodes["confidence_level"], CONFIDENCE_LEVEL).all() and (nodes["horizon_days"] == 1).all()):
        raise ValueError(f"GJR nodes must have confidence_level {CONFIDENCE_LEVEL} and horizon_days 1")
    if not np.isfinite(nodes[["u", "price_shock"]].to_numpy(dtype=float)).all() or not nodes["price_shock"].between(0.0, 1.0, inclusive="neither").all():
        raise ValueError("GJR nodes have non-finite values or a price shock outside (0, 1)")
    grid_in_file = reference_nodes.loc[(reference_nodes["method"] == GARCH_METHOD) & (reference_nodes["asset"] == GJR_ASSET)]
    for scenario_label, series in nodes.sort_values(TAIL_NODE_KEY_COLUMNS).groupby("scenario"):
        u, shocks = series["u"].to_numpy(), series["price_shock"].to_numpy()
        key = f"[{scenario_label}] {GJR_ASSET}"
        if not np.allclose(u, tail_nodes(CONFIDENCE_LEVEL), rtol=0.0, atol=1e-15):
            raise ValueError(f"{key}: nodes u differ from the nodes of Section 18")
        if not np.allclose(u, grid_in_file.loc[grid_in_file["scenario"] == scenario_label].sort_values("node")["u"].to_numpy(), rtol=0.0, atol=1e-15):
            raise ValueError(f"{key}: nodes u differ from the UNI garch_evt rows of the node file")
        if np.any(np.diff(shocks) < -1e-12):
            raise ValueError(f"{key}: the price shock decreases along the tail")
        if abs(shocks.mean() - float(reference.loc[scenario_label, "es99_price_shock_cond"])) > tolerance:
            raise ValueError(f"{key}: node mean {shocks.mean():.6f} differs from es99_price_shock_cond {float(reference.loc[scenario_label, 'es99_price_shock_cond']):.6f}")
        lt, lb = (float(value) for value in breakeven_df.loc[(SCENARIO_KEY[scenario_label], GJR_ASSET, GJR_ASSET), ["lt", "lb"]])
        if abs(float(lgd_single_asset_hf1(shocks, lt, lb).mean()) - float(reference.loc[scenario_label, "lgd3"])) > 1e-12:
            raise ValueError(f"{key}: the mean LGD over the nodes differs from lgd3 of Section 19.11")


gjr_reference = gjr_chain_df.xs("gjr", level="spec").rename(index=SCENARIO_FOLDER)
evt_gjr_nodes_export_df = build_gjr_node_table()
validate_gjr_node_table(evt_gjr_nodes_export_df, gjr_reference, evt_tail_nodes_reloaded_df)
evt_gjr_nodes_reloaded_df = export_shock_table(evt_gjr_nodes_export_df, GJR_NODES_EXPORT_PATH)
validate_gjr_node_table(evt_gjr_nodes_reloaded_df, gjr_reference, evt_tail_nodes_reloaded_df)
logger.info(
    "GJR tail nodes of UNI written to %s (%d rows; manual notebook dump, NOT for production)",
    repo_relative(GJR_NODES_EXPORT_PATH), len(evt_gjr_nodes_reloaded_df),
)
display(
    evt_gjr_nodes_reloaded_df.groupby(["scenario", "asset", "method"])["price_shock"].agg(nodes="size", node_mean="mean", node_max="max")
    .style.format({"node_mean": "{:.4%}", "node_max": "{:.4%}"})
    .set_caption(f"GJR tail nodes of UNI reloaded from {GJR_NODES_EXPORT_PATH.name} (node mean = conditional ES price shock of Section 19.11)")
)
