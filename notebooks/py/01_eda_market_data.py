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
# # Exploratory Data Analysis: Binance Daily Market Prices
#
# This notebook validates the raw daily OHLCV extracts for **BTCUSDT**, **ETHUSDT**, **LINKUSDT**, and **UNIUSDT** under two actuarial valuation windows:
#
# - **Baseline scenario:** window ending 15 March 2024 (`data/01_raw/baseline_mar2024/`)
# - **Stress scenario:** window ending 5 August 2024 (`data/01_raw/stress_aug2024/`)
#
# Each series is expected to contain approximately **731** daily observations (`days_back=730` inclusive of the end date). The key visual check is whether the close-price paths are continuous, correctly aligned in calendar time, and consistent with the intended market regimes across all four assets.

# %% [markdown]
# ## 1. Imports and configuration

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (12, 8),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.frameon": True,
        "axes.spines.top": False,
    }
)

EXPECTED_ROWS = 731
CLOSE_COL = "close"

# %% [markdown]
# ## 2. Data loading
#
# Both scenarios are read from the long-format file `prices/binance_daily.csv` (one row per ticker and day), resolved relative to this notebook (`notebooks/`) through `../data/01_raw/...`. Each series is selected by its Binance symbol (BTCUSDT, ETHUSDT, LINKUSDT, UNIUSDT), the `ticker` column is dropped, and the `date` column is parsed as datetime and set as the index. Eight series are built: BTC, ETH, LINK, and UNI for both the baseline and stress folders.

# %%
RAW_DATA_DIR = Path(os.environ.get("ECL_RAW_DATA_DIR", "../data/01_raw"))
BASELINE_DIR = RAW_DATA_DIR / "baseline_mar2024"
STRESS_DIR = RAW_DATA_DIR / "stress_aug2024"
BINANCE_DAILY_FILE = Path("prices") / "binance_daily.csv"


def load_binance_daily(scenario_dir: Path) -> pd.DataFrame:
    """Read the long-format Binance daily extract (all tickers) of one scenario."""
    return pd.read_csv(scenario_dir / BINANCE_DAILY_FILE, parse_dates=["date"])


def select_ticker(long_frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return one ticker's daily rows indexed by calendar date."""
    frame = long_frame.loc[long_frame["ticker"] == ticker].drop(columns="ticker")
    if frame.empty:
        raise ValueError(f"Ticker {ticker} not found in the Binance daily extract.")
    return frame.set_index("date").sort_index()


baseline_long = load_binance_daily(BASELINE_DIR)
stress_long = load_binance_daily(STRESS_DIR)

btc_baseline = select_ticker(baseline_long, "BTCUSDT")
eth_baseline = select_ticker(baseline_long, "ETHUSDT")
link_baseline = select_ticker(baseline_long, "LINKUSDT")
uni_baseline = select_ticker(baseline_long, "UNIUSDT")
btc_stress = select_ticker(stress_long, "BTCUSDT")
eth_stress = select_ticker(stress_long, "ETHUSDT")
link_stress = select_ticker(stress_long, "LINKUSDT")
uni_stress = select_ticker(stress_long, "UNIUSDT")

series_catalog = {
    "BTC baseline (Mar 2024)": btc_baseline,
    "ETH baseline (Mar 2024)": eth_baseline,
    "LINK baseline (Mar 2024)": link_baseline,
    "UNI baseline (Mar 2024)": uni_baseline,
    "BTC stress (Aug 2024)": btc_stress,
    "ETH stress (Aug 2024)": eth_stress,
    "LINK stress (Aug 2024)": link_stress,
    "UNI stress (Aug 2024)": uni_stress,
}

for label, frame in series_catalog.items():
    start_date = frame.index.min().date()
    end_date = frame.index.max().date()
    print(f"{label}: {start_date} to {end_date}")

# %% [markdown]
# ## 3. Data quality check
#
# Confirm that each extract (BTC, ETH, LINK, and UNI in both scenarios) has approximately 731 rows, no missing values in the OHLCV fields, and no duplicate index dates.

# %%
print("Shape check (rows, columns)")
print("-" * 56)
for label, frame in series_catalog.items():
    n_rows, _ = frame.shape
    row_status = "OK" if abs(n_rows - EXPECTED_ROWS) <= 1 else "CHECK"
    print(f"{label:<28} {frame.shape!s:<12} expected~{EXPECTED_ROWS} [{row_status}]")

print("\nMissing values by column")
print("-" * 56)
null_report = pd.concat(
    {label: frame.isna().sum() for label, frame in series_catalog.items()},
    axis=1,
)
display(null_report)

print("\nDuplicate index dates")
print("-" * 56)
for label, frame in series_catalog.items():
    n_duplicates = int(frame.index.duplicated().sum())
    print(f"{label:<28} duplicates={n_duplicates}")

# %% [markdown]
# ## 4. Time-series visualization (key validation test)
#
# BTC, ETH, LINK, and UNI trade at very different nominal price levels, so raw closes on a single axis are hard to read. Each series is re-scaled to **base 100** at the first observation in the window ($P_t / P_0 \times 100$), which preserves relative trajectories and makes co-movement visible on one panel per scenario.
#
# The baseline panel should cover the March 2024 window; the stress panel should cover the August 2024 window, including the post-ETF drawdown regime.

# %%
ASSET_COLORS = {
    "BTC": "#f7931a",
    "ETH": "#1f77b4",
    "LINK": "#375bd2",
    "UNI": "#d62728",
}


def normalize_close_to_base100(frame: pd.DataFrame) -> pd.Series:
    """Re-scale daily close prices so the first observation equals 100."""
    close = frame[CLOSE_COL]
    base_price = close.iloc[0]
    if base_price == 0:
        raise ValueError("Cannot normalize a series whose first close price is zero.")
    return (close / base_price) * 100.0


def plot_normalized_closes(
    ax: plt.Axes,
    asset_frames: dict[str, pd.DataFrame],
    title: str,
) -> None:
    """Plot BTC, ETH, LINK, and UNI closes on a common base-100 scale."""
    for asset, frame in asset_frames.items():
        normalized_close = normalize_close_to_base100(frame)
        ax.plot(
            frame.index,
            normalized_close,
            color=ASSET_COLORS[asset],
            linewidth=1.6,
            label=f"{asset} close (base 100)",
        )

    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized close (start = 100)")
    ax.legend(loc="upper left", framealpha=0.9)


fig, axes = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)

plot_normalized_closes(
    axes[0],
    {
        "BTC": btc_baseline,
        "ETH": eth_baseline,
        "LINK": link_baseline,
        "UNI": uni_baseline,
    },
    title="Baseline scenario (window ending 15 Mar 2024): BTC, ETH, LINK, UNI",
)
plot_normalized_closes(
    axes[1],
    {
        "BTC": btc_stress,
        "ETH": eth_stress,
        "LINK": link_stress,
        "UNI": uni_stress,
    },
    title="Stress scenario (window ending 5 Aug 2024): BTC, ETH, LINK, UNI",
)

fig.suptitle(
    "Normalized daily close prices from Binance extracts (P_t / P_0 x 100)",
    fontsize=14,
    fontweight="bold",
)
plt.show()

# %% [markdown]
# ## 5. Market regime at each valuation date
#
# **Why.** The two valuation dates are meant to be a calm episode (15 March 2024) and a stressed one (5 August 2024). This section checks that with indicators that are **observable at the valuation date**: every figure uses only the daily candles up to the one of day $t-1$ (the candle dated $d$ closes at 23:59 UTC of $d$, so the candle of $t$ is excluded) and only the liquidation calls dated before $t$. Nothing computed here is an input of the model; it documents why one date is called baseline and the other stress.
#
# **Price indicators** (Binance daily closes of ETH, UNI, LINK and BTC; BTC is the proxy of WBTC, which Aave prices from the BTC feed):
#
# - **30-day realised volatility**: the standard deviation of the last 30 daily log-returns (the returns of the days $t-30, \dots, t-1$, which use the closes of $t-31, \dots, t-1$), annualised with $\sqrt{365}$ because the crypto market trades every day.
# - **Percentile of that volatility** in the history of the same rolling statistic from the start of the series up to $t-1$ (share of rolling values at or below the current one; the windows overlap, so the percentile describes a level, it is not a test).
# - **Worst daily log-return** and **maximum drawdown** (largest peak-to-trough fall of the daily close, as a negative fraction) over $[t-30, t-1]$ and $[t-60, t-1]$.
#
# **Liquidation indicators.** The raw `liquidationCall` events of Aave v3 on Ethereum dated in $[t-60, t-1]$: number of calls, distinct liquidated wallets and the **debt covered in USD**, valued with the **daily Aave oracle price of the repaid asset** (the USD fields of the subgraph are zero in 20-27% of the calls and are not used).
#
# **Cross-check with the literature.** Chiu and Danisman (2026, Table 6) report three liquidation waves on Aave v3: 2024-03-19 (USD 14 M, 82 liquidations), 2024-07-10 (USD 32 M, 359) and 2024-08-07 (USD 258 M, 2,169). Only the 10 July wave lies **before** a valuation date (the stress one), so it is the only one compared here with the extract. The other two are dated after their $t$ (the 19 March wave four days after the baseline date, the 7 August wave two days after the stress date) and are quoted as constants: no figure is computed from data posterior to $t$.

# %%
VALUATION_DATES = {"baseline_mar2024": pd.Timestamp("2024-03-15"), "stress_aug2024": pd.Timestamp("2024-08-05")}
REGIME_TICKERS = {"ETH": "ETHUSDT", "UNI": "UNIUSDT", "LINK": "LINKUSDT", "BTC": "BTCUSDT"}
VOL_WINDOW = 30  # daily log-returns in the rolling volatility
ANNUALISATION_DAYS = 365
LOOKBACKS = (30, 60)
EVENTS_FILE = Path("thegraph_events") / "liquidation_calls.csv"
ORACLE_FILE = Path("prices") / "aave_oracle_daily.csv"

INTERIM_DATA_DIR = Path(os.environ.get("ECL_INTERIM_DATA_DIR", "../data/02_interim"))
REGIME_EXPORT_PATH = INTERIM_DATA_DIR / "eda_market_regime_not_for_prod.csv"
LIQUIDATIONS_EXPORT_PATH = INTERIM_DATA_DIR / "eda_liquidations_daily_not_for_prod.csv"
REPO_ROOT = Path("..").resolve()  # the notebooks run from notebooks/

# Chiu and Danisman (2026), Table 6: liquidation waves on Aave v3 (quoted constants, not computed here).
CHIU_DANISMAN_WAVES = {
    "2024-03-19": {"usd": 14e6, "liquidations": 82},
    "2024-07-10": {"usd": 32e6, "liquidations": 359},
    "2024-08-07": {"usd": 258e6, "liquidations": 2169},
}


def repo_relative(path: Path) -> str:
    """Path relative to the repository root, for messages (the outputs carry no machine-specific prefix)."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else Path(path).as_posix()


def rolling_vol_annualised(close: pd.Series) -> pd.Series:
    """30-day realised volatility of the daily log-returns, annualised (NaN until 30 returns exist)."""
    log_returns = np.log(close).diff()
    return log_returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=1) * np.sqrt(ANNUALISATION_DAYS)


def max_drawdown(close: pd.Series) -> float:
    """Largest peak-to-trough fall of a price path, as a non-positive fraction."""
    return float((close / close.cummax() - 1.0).min())


def regime_row(scenario: str, asset: str, close_full: pd.Series, t: pd.Timestamp) -> dict:
    """Regime indicators of one asset at ``t`` from the candles dated up to t-1 only."""
    close = close_full.loc[close_full.index <= t - pd.DateOffset(days=1)]
    assert close.index.max() == t - pd.DateOffset(days=1), f"{scenario} {asset}: the candle of t-1 is missing."
    vol = rolling_vol_annualised(close).dropna()
    log_returns = np.log(close).diff()
    row = {
        "scenario": scenario,
        "asset": asset,
        "valuation_date": t.date().isoformat(),
        "last_candle_date": close.index.max().date().isoformat(),
        "history_start": close.index.min().date().isoformat(),
        "vol30_annualised": float(vol.iloc[-1]),
        "vol30_percentile": float((vol <= vol.iloc[-1]).mean() * 100.0),
        "vol30_rolling_obs": int(len(vol)),
    }
    for days in LOOKBACKS:
        start = t - pd.DateOffset(days=days)
        row[f"worst_log_return_{days}d"] = float(log_returns.loc[log_returns.index >= start].min())
        row[f"max_drawdown_{days}d"] = max_drawdown(close.loc[close.index >= start])
    return row


regime_rows = []
vol_paths = {}
for scenario, long_frame in (("baseline_mar2024", baseline_long), ("stress_aug2024", stress_long)):
    for asset, ticker in REGIME_TICKERS.items():
        close_full = select_ticker(long_frame, ticker)[CLOSE_COL]
        regime_rows.append(regime_row(scenario, asset, close_full, VALUATION_DATES[scenario]))
        vol_paths[(scenario, asset)] = rolling_vol_annualised(
            close_full.loc[close_full.index <= VALUATION_DATES[scenario] - pd.DateOffset(days=1)]
        ).dropna()

market_regime = pd.DataFrame(regime_rows)
assert (pd.to_datetime(market_regime["last_candle_date"]) < pd.to_datetime(market_regime["valuation_date"])).all()
display(
    market_regime.set_index(["scenario", "asset"]).drop(columns=["valuation_date", "last_candle_date"]).style.format(
        {
            "vol30_annualised": "{:.1%}",
            "vol30_percentile": "{:.0f}",
            "worst_log_return_30d": "{:.1%}",
            "worst_log_return_60d": "{:.1%}",
            "max_drawdown_30d": "{:.1%}",
            "max_drawdown_60d": "{:.1%}",
        }
    )
)

# %% [markdown]
# ### 5.1 Liquidations in the 60 days before each valuation date
#
# The events are read from `thegraph_events/liquidation_calls.csv` and kept only if their `date` falls in $[t-60, t-1]$. The debt covered is `principal_amount` (in the token's own units, divided by $10^{\text{decimals}}$) times the Aave oracle price of the repaid asset on the same date. Days without any call appear as zero.

# %%
def load_liquidations_before_t(scenario_dir: Path, t: pd.Timestamp) -> pd.DataFrame:
    """Raw liquidation calls dated in [t-60, t-1] with the debt covered valued at the daily oracle price."""
    events = pd.read_csv(scenario_dir / EVENTS_FILE, parse_dates=["date"])
    oracle = pd.read_csv(scenario_dir / ORACLE_FILE, parse_dates=["date"], usecols=["date", "symbol", "price_usd"])
    first, last = t - pd.DateOffset(days=max(LOOKBACKS)), t - pd.DateOffset(days=1)
    events = events.loc[(events["date"] >= first) & (events["date"] <= last)].copy()
    prices = oracle.rename(columns={"symbol": "principal_symbol", "price_usd": "principal_price_oracle"})
    events = events.merge(prices, on=["date", "principal_symbol"], how="left", validate="many_to_one")
    assert events["principal_price_oracle"].notna().all(), "A repaid asset has no oracle price on its date."
    events["debt_covered_usd"] = events["principal_amount"].astype(float) / 10.0 ** events["principal_decimals"] * events["principal_price_oracle"]
    return events


def liquidations_by_day(events: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Calls, distinct wallets and USD of debt covered for every day of [t-60, t-1] (zeros included)."""
    days = pd.date_range(t - pd.DateOffset(days=max(LOOKBACKS)), t - pd.DateOffset(days=1), freq="D", name="date")
    grouped = events.groupby("date").agg(
        n_liquidations=("id", "size"), n_wallets=("user_id", "nunique"), debt_covered_usd=("debt_covered_usd", "sum")
    )
    return grouped.reindex(days, fill_value=0).astype({"n_liquidations": int, "n_wallets": int})


events_before_t = {}
liquidation_frames = []
for scenario, scenario_dir in (("baseline_mar2024", BASELINE_DIR), ("stress_aug2024", STRESS_DIR)):
    t = VALUATION_DATES[scenario]
    events_before_t[scenario] = load_liquidations_before_t(scenario_dir, t)
    assert (events_before_t[scenario]["date"] < t).all()
    daily = liquidations_by_day(events_before_t[scenario], t).reset_index()
    daily.insert(0, "scenario", scenario)
    liquidation_frames.append(daily)
    print(f"\n{scenario}: valuation date {t.date()}, days {daily['date'].min().date()} to {daily['date'].max().date()}")
    print(
        f"  total: {int(daily['n_liquidations'].sum()):,} calls, {events_before_t[scenario]['user_id'].nunique():,} distinct wallets, "
        f"USD {daily['debt_covered_usd'].sum():,.0f} of debt covered"
    )
    print("  five days with the largest debt covered:")
    display(daily.nlargest(5, "debt_covered_usd").set_index("date").style.format({"debt_covered_usd": "{:,.0f}"}))

liquidations_daily = pd.concat(liquidation_frames, ignore_index=True)

# %% [markdown]
# **Scope of the extract.** The liquidation file has no user filter (its `metadata.json` carries only the subgraph id, the window and the counts), so it is expected to hold the liquidation calls of the whole of Aave v3 on Ethereum, not only those of the wallets of the model's universe. The next cell checks it against the daily positions panel, which covers every borrower of the market: the share of the (wallet, day) liquidations whose wallet appears in the positions of the previous day. On `data/sample/` the positions are a subsample and that share is not informative.

# %%
for scenario, scenario_dir in (("baseline_mar2024", BASELINE_DIR), ("stress_aug2024", STRESS_DIR)):
    wallets_by_day = events_before_t[scenario].groupby("date")["user_id"].agg(set)
    in_panel = total = 0
    for day, wallets in wallets_by_day.items():
        positions_file = scenario_dir / "thegraph_daily" / f"positions_{(day - pd.DateOffset(days=1)).date()}.csv.gz"
        if not positions_file.is_file():
            continue
        panel_users = set(pd.read_csv(positions_file, usecols=["user_id"])["user_id"])
        in_panel += len(wallets & panel_users)
        total += len(wallets)
    share = in_panel / total if total else float("nan")
    print(
        f"{scenario}: {in_panel:,} of {total:,} (wallet, day) liquidations are of wallets present in the positions "
        f"of the previous day ({share:.1%}); source {repo_relative(scenario_dir / EVENTS_FILE)}"
    )

# %% [markdown]
# **Comparison with the wave of 10 July 2024** (the only wave of Chiu and Danisman, Table 6, dated before a valuation date). The extract is shown for 10 July and for the six days on each side (so the days of the early-July spike are visible), all of them before $t$ = 5 August.

# %%
wave_day = pd.Timestamp("2024-07-10")
neighbourhood = liquidations_daily.loc[
    (liquidations_daily["scenario"] == "stress_aug2024")
    & liquidations_daily["date"].between(wave_day - pd.DateOffset(days=6), wave_day + pd.DateOffset(days=6))
].set_index("date")
assert neighbourhood.index.max() < VALUATION_DATES["stress_aug2024"]
reference = CHIU_DANISMAN_WAVES["2024-07-10"]
display(neighbourhood[["n_liquidations", "n_wallets", "debt_covered_usd"]].style.format({"debt_covered_usd": "{:,.0f}"}))
extract_day = neighbourhood.loc[wave_day]
print(
    f"Chiu and Danisman (2026), Table 6, 2024-07-10: USD {reference['usd'] / 1e6:.0f} M, {reference['liquidations']} liquidations. "
    f"Extract, same day: USD {extract_day['debt_covered_usd'] / 1e6:.2f} M, {int(extract_day['n_liquidations'])} liquidations "
    f"(thirteen days around it: USD {neighbourhood['debt_covered_usd'].sum() / 1e6:.2f} M, {int(neighbourhood['n_liquidations'].sum())} calls)."
)
peak_day = neighbourhood["debt_covered_usd"].idxmax()
print(
    f"Largest day of the extract in that neighbourhood: {peak_day.date()}, USD {neighbourhood.loc[peak_day, 'debt_covered_usd'] / 1e6:.2f} M, "
    f"{int(neighbourhood.loc[peak_day, 'n_liquidations'])} calls ({(peak_day - wave_day).days:+d} days from the date of Table 6)."
)

# %% [markdown]
# **Reading (full raw extracts).** The price indicators do not separate the two dates by volatility alone: the 30-day realised volatility of ETH at $t-1$ sits at the 18th percentile of its own history for the baseline and at the 37th for the stress date, and UNI is in fact more volatile before the baseline date (the 92nd percentile) than before the stress date (the 21st). What separates them is the **path of the prices and the liquidations**: in the 60 days before 5 August the maximum drawdown of ETH is -29.5% (-14.3% before 15 March), of LINK -37% (-15%) and of UNI -49% (-16%), and the debt covered by liquidations in $[t-60, t-1]$ is about USD 63 M in 1,106 calls against USD 12.6 M in 208 calls. The stress date is therefore preceded by a falling market with a visible liquidation activity (the day before $t$, 4 August, has 255 calls and USD 14 M), while 15 March follows a rising market with isolated liquidation days, in January.
#
# **Scope and the 10 July wave.** The extract is the whole of Aave v3 on Ethereum, not the model's universe: 98-99% of the (wallet, day) liquidations before $t$ belong to wallets present in the positions panel of the previous day. For the wave of 10 July 2024 of Table 6 (USD 32 M, 359 liquidations) the extract has **no call dated that day** (nor on 9 July); the spike it does contain is five days earlier, on 5 July (252 calls, USD 25.5 M, preceded by 78 calls on 4 July), of the same order of magnitude but not the same date. The dates are reported as they are in the extract (UTC date of the block timestamp), without adjusting them to the reference.

# %% [markdown]
# ### 5.2 Figures and exports

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
for column, (scenario, label) in enumerate((("baseline_mar2024", "baseline (t = 15 Mar 2024)"), ("stress_aug2024", "stress (t = 5 Aug 2024)"))):
    t = VALUATION_DATES[scenario]
    ax = axes[0, column]
    for asset in ("ETH", "UNI", "LINK"):
        path = vol_paths[(scenario, asset)].loc[lambda s: s.index >= t - pd.DateOffset(days=365)]
        ax.plot(path.index, 100 * path, color=ASSET_COLORS[asset], linewidth=1.4, label=asset)
    ax.set_title(f"30-day realised volatility up to t-1, {label}")
    ax.set_ylabel("Annualised (%)")
    ax.legend(loc="upper left")
    ax = axes[1, column]
    daily = liquidations_daily.loc[liquidations_daily["scenario"] == scenario]
    ax.bar(daily["date"], daily["debt_covered_usd"] / 1e6, color="#d62728", width=0.8)
    ax.set_title(f"Debt covered by liquidations per day, {label}")
    ax.set_ylabel("USD million (oracle prices)")
    ax.set_xlabel("Date")
plt.show()

INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
market_regime.to_csv(REGIME_EXPORT_PATH, index=False)
liquidations_daily.to_csv(LIQUIDATIONS_EXPORT_PATH, index=False, date_format="%Y-%m-%d")
print(f"Written {repo_relative(REGIME_EXPORT_PATH)} ({len(market_regime)} rows) and {repo_relative(LIQUIDATIONS_EXPORT_PATH)} ({len(liquidations_daily)} rows).")
