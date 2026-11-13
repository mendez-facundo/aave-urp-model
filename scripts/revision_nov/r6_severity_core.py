"""R6 core: pure functions of the liquidation-conditional severity E[LGD_w | liquidation] (no notebook run, no file reads except loaders).

Specification (``docs/decisions.md``, entry of 2026-11-12, "Pre-registro: severidad condicionada a la liquidacion"):

    E[LGD_w | liquidation] = integral_0^1 LGD_w(s_t(u)) dG(u)

where ``s_t(u) = 1 - exp(-(mu_{t+1} + sigma_{t+1} z(u)))`` is the comonotone price shock at the quantile ``u`` of the FULL conditional
GARCH-EVT distribution of the day after t (empirical body of the standardised residuals below the POT threshold, GPD above)
and ``G`` is the distribution of the market quantile on the days with liquidations. LGD3 (notebook code ``V7t``) is the case
``G = uniform(0.99, 1)``.

Information rule. The valuation instant is 00:00 UTC of t. An event dated d happens between the snapshots of d and d + 1, so
events dated t or later are after valuation: :func:`filter_event_window` keeps dates in [t - 60, t - 1] at load time and
:func:`assert_no_post_valuation` is the guard that fails if anything dated t or later is present.

Contents: residual distribution (quantile / cdf), shocks and wallet LGD, day-block bootstrap, binomial logit (IRLS), loaders
of the liquidation events, the oracle prices and the (user, day) snapshots, and the data-check helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

ONE_DAY = pd.Timedelta(1, unit="D")
WINDOW_DAYS = 60  # liquidation window [t - 60, t - 1]
XI_ZERO_TOL = 1e-8

ETH_CORE = {"WETH", "wstETH", "rETH", "cbETH", "weETH", "osETH", "ETHx"}  # the ``eth_core`` group of notebook 02
SYMBOL_GROUP: dict[str, str] = {**{s: "eth_core" for s in ETH_CORE}, "WBTC": "wbtc", "UNI": "uni", "LINK": "link"}
GROUP_ASSET: dict[str, str] = {"eth_core": "ETH", "wbtc": "BTC", "uni": "UNI", "link": "LINK"}
G_GROUPS: tuple[str, ...] = ("eth_core", "wbtc", "uni", "link")
GROUP_LABEL = {"eth_core": "ETH and LST", "wbtc": "WBTC", "uni": "UNI", "link": "LINK", "other": "other"}
WALLET_GROUP_COLUMNS: tuple[str, ...] = ("eth_core_usd", "wbtc_usd", "uni_usd", "link_usd", "stable_usd")  # as in notebook 04
WALLET_GROUP_ASSET: tuple[str | None, ...] = ("ETH", "BTC", "UNI", "LINK", None)  # stablecoin collateral is not shocked (parity)
SCENARIO_T = {"baseline_mar2024": pd.Timestamp("2024-03-15"), "stress_aug2024": pd.Timestamp("2024-08-05")}
MIN_G_OBS, MIN_G_DAYS = 30, 10  # pre-registered minimum for G
MIN_L_DAYS_WITH, MIN_L_DAYS_WITHOUT = 20, 10  # pre-registered minimum for L


# ---------------------------------------------------------------------------------------------------------------------
# Information rule
# ---------------------------------------------------------------------------------------------------------------------


def assert_no_post_valuation(dates: Iterable, valuation: pd.Timestamp, what: str = "events") -> None:
    """Raise ``ValueError`` if any date is t or later (those happen after the valuation instant 00:00 UTC of t)."""
    values = pd.to_datetime(pd.Series(list(dates)))
    if len(values) and values.max() >= valuation:
        raise ValueError(f"{what}: found a date {values.max().date()} >= t = {valuation.date()} (after the valuation instant)")


def filter_event_window(frame: pd.DataFrame, valuation: pd.Timestamp, window_days: int = WINDOW_DAYS, date_column: str = "date") -> pd.DataFrame:
    """Keep the rows dated in [t - window_days, t - 1]; rows dated t or later are dropped (never counted)."""
    dates = pd.to_datetime(frame[date_column])
    keep = (dates >= valuation - window_days * ONE_DAY) & (dates <= valuation - ONE_DAY)
    out = frame.loc[keep].copy()
    out[date_column] = pd.to_datetime(out[date_column])
    assert_no_post_valuation(out[date_column], valuation)
    return out


def load_liquidation_events(path: Path, valuation: pd.Timestamp, window_days: int = WINDOW_DAYS, chunk_rows: int = 100_000) -> pd.DataFrame:
    """Read ``liquidation_calls.csv`` in chunks and keep only the events dated in [t - window_days, t - 1].

    Each chunk is filtered before it is kept, so nothing dated t or later is stored, counted or printed. The two ``*_price_usd``
    columns of the extract are unreliable (0 in 20-27% of the rows) and are never read.
    """
    usecols = [
        "id", "tx_hash", "timestamp", "date", "user_id", "collateral_symbol", "collateral_underlying_asset", "collateral_decimals",
        "principal_symbol", "principal_underlying_asset", "principal_decimals", "collateral_amount", "principal_amount",
    ]  # fmt: skip
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype={"date": str, "collateral_amount": str, "principal_amount": str}, chunksize=chunk_rows):
        kept.append(filter_event_window(chunk, valuation, window_days))
    events = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=usecols)
    assert_no_post_valuation(events["date"], valuation)
    assert events["date"].min() >= valuation - window_days * ONE_DAY
    events["collateral_amount"] = events["collateral_amount"].astype(float)
    events["principal_amount"] = events["principal_amount"].astype(float)
    events["user_id"] = events["user_id"].str.lower()
    return events.reset_index(drop=True)


def load_oracle_prices(path: Path, valuation: pd.Timestamp, window_days: int = WINDOW_DAYS) -> pd.DataFrame:
    """Aave oracle prices of the days [t - window_days, t - 1] (``date, underlying_asset, price_usd``); later days are dropped."""
    prices = pd.read_csv(path, usecols=["date", "underlying_asset", "price_usd"], dtype={"date": str, "underlying_asset": str})
    prices = filter_event_window(prices, valuation, window_days)
    prices["underlying_asset"] = prices["underlying_asset"].str.lower()
    assert not prices.duplicated(["date", "underlying_asset"]).any()
    return prices


# ---------------------------------------------------------------------------------------------------------------------
# Residual distribution, shocks, wallet LGD
# ---------------------------------------------------------------------------------------------------------------------


def tail_nodes(p: float, n_nodes: int = 1000) -> np.ndarray:
    """Midpoint nodes of the tail (p, 1), as in notebook 03."""
    return p + (1.0 - p) * (np.arange(n_nodes) + 0.5) / n_nodes


def gpd_quantile(threshold: float, xi: float, scale: float, zeta: float, u: np.ndarray) -> np.ndarray:
    """POT quantile F^{-1}(u) for 1 - zeta < u < 1 (same formula as ``gpd_tail_quantile`` of notebook 03)."""
    ratio = (1.0 - np.asarray(u, dtype=float)) / zeta
    if np.any((ratio <= 0.0) | (ratio >= 1.0)):
        raise ValueError("u must lie in (1 - zeta, 1)")
    if abs(xi) < XI_ZERO_TOL:
        return threshold - scale * np.log(ratio)
    return threshold + scale / xi * (ratio ** (-xi) - 1.0)


@dataclass(frozen=True)
class ResidualDistribution:
    """Semi-parametric distribution of the standardised GARCH residuals of one asset.

    Below the POT threshold probability ``1 - zeta`` the quantile function is the empirical one (inverse of the empirical cdf);
    above it, the GPD quantile. ``cdf`` is the notebook's ``semiparametric_cdf``. ``sample`` is the full 730-day residual series.
    """

    sample: np.ndarray
    threshold: float
    xi: float
    scale: float
    zeta: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample", np.sort(np.asarray(self.sample, dtype=float)))
        if not 0.0 < self.zeta < 1.0:
            raise ValueError("zeta must lie in (0, 1)")

    @property
    def p_threshold(self) -> float:
        return 1.0 - self.zeta

    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        """Quantile function: empirical (inverse ecdf) for u <= 1 - zeta, GPD above; non-decreasing in u."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        if np.any((u <= 0.0) | (u >= 1.0)):
            raise ValueError("u must lie in (0, 1)")
        n = self.sample.size
        out = np.empty_like(u)
        body = u <= self.p_threshold
        index = np.clip(np.ceil(n * u[body] - 1e-9).astype(int) - 1, 0, n - 1)
        out[body] = self.sample[index]
        if (~body).any():
            out[~body] = gpd_quantile(self.threshold, self.xi, self.scale, self.zeta, u[~body])
        return out

    def cdf(self, z: np.ndarray | float) -> np.ndarray:
        """F(z): empirical up to the threshold, 1 - zeta * GPD survival above (``semiparametric_cdf`` of notebook 03)."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        empirical = np.searchsorted(self.sample, z, side="right") / self.sample.size
        excess = np.maximum(z - self.threshold, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            if abs(self.xi) < XI_ZERO_TOL:
                survival = np.exp(-excess / self.scale)
            else:
                survival = np.maximum(1.0 + self.xi * excess / self.scale, 0.0) ** (-1.0 / self.xi)
        return np.where(z > self.threshold, 1.0 - self.zeta * survival, empirical)


def price_shock(u: np.ndarray, dist: ResidualDistribution, mu_next: float, sigma_next: float) -> np.ndarray:
    """Comonotone price shock s(u) = 1 - exp(-(mu + sigma z(u))) at the quantile u of the day-t conditional distribution."""
    return -np.expm1(-(mu_next + sigma_next * dist.ppf(u)))


def group_shock_matrix(u: np.ndarray, models: Mapping[str, Mapping[str, object]]) -> np.ndarray:
    """(5, n) shocks of the wallet collateral groups (ETH core, WBTC, UNI, LINK, stable = 0) at the same quantile u (comonotone).

    ``models[asset]`` has ``dist`` (:class:`ResidualDistribution`), ``mu_next`` and ``sigma_next``.
    """
    u = np.atleast_1d(np.asarray(u, dtype=float))
    rows = []
    for asset in WALLET_GROUP_ASSET:
        if asset is None:
            rows.append(np.zeros(u.size))
        else:
            m = models[asset]
            rows.append(price_shock(u, m["dist"], m["mu_next"], m["sigma_next"]))  # type: ignore[arg-type]
    return np.vstack(rows)


def lgd_matrix(shares: np.ndarray, lt: np.ndarray, lb: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    """LGD of every wallet (rows) at every shock column, with HF_entry = 1: max(0, 1 - retention / (LT (1 + LB)))."""
    retention = shares @ (1.0 - shocks)
    return np.maximum(0.0, 1.0 - retention / (lt[:, None] * (1.0 + lb[:, None])))


def wallet_shares(frame: pd.DataFrame) -> np.ndarray:
    """Collateral shares of the five groups (rows sum to 1 up to rounding)."""
    values = frame[list(WALLET_GROUP_COLUMNS)].to_numpy(dtype=float)
    return values / frame[["total_collateral_usd"]].to_numpy(dtype=float)


def expected_lgd(shares: np.ndarray, lt: np.ndarray, lb: np.ndarray, shocks: np.ndarray, weights: np.ndarray | None = None, chunk: int = 2000) -> np.ndarray:
    """sum_j weights_j LGD_w(shocks_j) per wallet (default weights: equal, i.e. the mean over the columns)."""
    n = shocks.shape[1]
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    out = np.empty(shares.shape[0])
    for start in range(0, shares.shape[0], chunk):
        sl = slice(start, start + chunk)
        out[sl] = lgd_matrix(shares[sl], lt[sl], lb[sl], shocks) @ w
    return out


def weighted_columns(shares: np.ndarray, lt: np.ndarray, lb: np.ndarray, shocks: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """H = LGD^T A with A = ``columns`` (wallets x m): H[j, c] = sum_w A[w, c] LGD_w(shock_j); shape (n_shocks, m)."""
    return lgd_matrix(shares, lt, lb, shocks).T @ columns


def breakeven_shock(lt: float, lb: float) -> float:
    """Price shock above which a one-asset wallet at HF = 1 has LGD > 0: 1 - LT (1 + LB)."""
    return 1.0 - lt * (1.0 + lb)


def breakeven_quantile(shock: float, dist: ResidualDistribution, mu_next: float, sigma_next: float) -> float:
    """u* with s(u*) = ``shock`` (the quantile at which a one-asset wallet at HF = 1 starts to lose): u* = F_Z((x* - mu) / sigma)."""
    if shock >= 1.0:
        return 1.0
    loss = -np.log1p(-shock)
    return float(dist.cdf((loss - mu_next) / sigma_next)[0])


# ---------------------------------------------------------------------------------------------------------------------
# Day-block bootstrap and logistic regression
# ---------------------------------------------------------------------------------------------------------------------


def day_block_weights(date_codes: np.ndarray, n_dates: int, rng: np.random.Generator) -> np.ndarray:
    """Multiplicity of every observation in one day-block resample.

    ``date_codes`` (0..n_dates-1) gives the date of each observation; ``n_dates`` dates are drawn with replacement and every
    observation of a drawn date is drawn with it, so whole dates are resampled (liquidations cluster by date).
    """
    drawn = rng.integers(0, n_dates, size=n_dates)
    multiplicity = np.bincount(drawn, minlength=n_dates)
    return multiplicity[date_codes].astype(float)


def fit_binomial_logit(x: np.ndarray, successes: np.ndarray, trials: np.ndarray, max_iter: int = 100, tol: float = 1e-10) -> dict[str, object]:
    """Grouped binomial logistic regression by IRLS with step halving.

    Returns ``coef``, ``converged`` and ``separated`` (any |coefficient| > 25 or a fitted probability numerically 0 / 1 with
    deviance ~ 0, which signals separation). ``x`` includes the intercept column.
    """
    x = np.asarray(x, dtype=float)
    k, n = np.asarray(successes, dtype=float), np.asarray(trials, dtype=float)
    keep = n > 0
    x, k, n = x[keep], k[keep], n[keep]
    beta = np.zeros(x.shape[1])
    rate = np.clip(k.sum() / n.sum(), 1e-9, 1 - 1e-9)
    beta[0] = np.log(rate / (1.0 - rate))

    def deviance(b: np.ndarray) -> float:
        eta = x @ b
        # binomial log-likelihood in a numerically stable form: k * eta - n * log(1 + exp(eta))
        return float(-2.0 * np.sum(k * eta - n * np.logaddexp(0.0, eta)))

    current = deviance(beta)
    converged = False
    for _ in range(max_iter):
        eta = x @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        w = n * p * (1.0 - p)
        if not np.all(np.isfinite(w)) or w.sum() <= 0:
            break
        gradient = x.T @ (k - n * p)
        hessian = (x * w[:, None]).T @ x + 1e-12 * np.eye(x.shape[1])
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        scale = 1.0
        while scale > 1e-8:
            candidate = beta + scale * step
            if deviance(candidate) <= current + 1e-12:
                break
            scale /= 2.0
        new = deviance(beta + scale * step)
        beta = beta + scale * step
        if abs(current - new) < tol * (abs(current) + 1.0) and np.max(np.abs(scale * step)) < 1e-7:
            current, converged = new, True
            break
        current = new
    separated = bool(np.any(np.abs(beta) > 25.0))
    return {"coef": beta, "converged": converged and not separated, "separated": separated, "deviance": current}


def expit(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))


# ---------------------------------------------------------------------------------------------------------------------
# Data-check helpers
# ---------------------------------------------------------------------------------------------------------------------


def collateral_group_of(symbols: pd.Series) -> pd.Series:
    """Collateral group of the seized asset (``eth_core``, ``wbtc``, ``uni``, ``link``) or ``other`` (stablecoins, AAVE, governance, cbBTC...)."""
    return symbols.map(SYMBOL_GROUP).fillna("other")


def value_events(events: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add ``seized_usd`` and ``covered_usd``: raw amounts scaled by the decimals and valued with the oracle price of the event date.

    The ``*_price_usd`` columns of the extract are not used. Events whose asset has no oracle price that day get NaN.
    """
    prices = prices[["date", "underlying_asset", "price_usd"]]
    work = events.copy()
    work["collateral_underlying_asset"] = work["collateral_underlying_asset"].str.lower()
    work["principal_underlying_asset"] = work["principal_underlying_asset"].str.lower()
    work = work.merge(
        prices.rename(columns={"underlying_asset": "collateral_underlying_asset", "price_usd": "collateral_price"}),
        on=["date", "collateral_underlying_asset"], how="left", validate="many_to_one",
    )  # fmt: skip
    work = work.merge(
        prices.rename(columns={"underlying_asset": "principal_underlying_asset", "price_usd": "principal_price"}),
        on=["date", "principal_underlying_asset"], how="left", validate="many_to_one",
    )  # fmt: skip
    work["seized_usd"] = work["collateral_amount"] / 10.0 ** work["collateral_decimals"].astype(float) * work["collateral_price"]
    work["covered_usd"] = work["principal_amount"] / 10.0 ** work["principal_decimals"].astype(float) * work["principal_price"]
    return work.drop(columns=["collateral_price", "principal_price"])


def snapshot_crossing(obs: pd.DataFrame, user_day: pd.DataFrame, valuation: pd.Timestamp) -> pd.DataFrame:
    """Attach the wallet's snapshot of d (before) and d + 1 (after): debt, collateral, HF and profile flags.

    ``user_day`` must hold no day after t (checked); ``d + 1 <= t`` always holds because d <= t - 1. Adds ``has_before``,
    ``has_after``, ``debt_before``, ``collateral_before``, ``hf_before``, ``debt_after``, ``collateral_after``,
    ``uncovered_usd`` (max(0, debt - collateral) when the wallet ends with debt above USD 1, else 0), ``uncovered_flag``
    (debt_after > 1 and collateral_after < debt_after) and ``loss_rate`` (uncovered / debt_before).
    """
    assert_no_post_valuation(user_day["date"].unique(), valuation + ONE_DAY, "snapshots")  # snapshots up to t itself are allowed
    cols = ["user_id", "date", "total_debt_usd", "total_collateral_usd", "health_factor", "is_profile_a", "is_profile_b"]
    snap = user_day[cols]
    before = snap.rename(columns={"total_debt_usd": "debt_before", "total_collateral_usd": "collateral_before", "health_factor": "hf_before",
                                  "is_profile_a": "profile_a_before", "is_profile_b": "profile_b_before"})  # fmt: skip
    after = snap[["user_id", "date", "total_debt_usd", "total_collateral_usd"]].rename(
        columns={"total_debt_usd": "debt_after", "total_collateral_usd": "collateral_after"}
    )
    after = after.assign(date=after["date"] - ONE_DAY)  # the snapshot of d + 1 is matched on d
    out = obs.merge(before, on=["user_id", "date"], how="left", validate="many_to_one")
    out = out.merge(after, on=["user_id", "date"], how="left", validate="many_to_one")
    out["has_before"] = out["debt_before"].notna()
    out["has_after"] = out["debt_after"].notna()
    ends_with_debt = out["debt_after"] > 1.0
    out["uncovered_flag"] = (ends_with_debt & (out["collateral_after"] < out["debt_after"])).where(out["has_after"], False)
    out["uncovered_usd"] = np.where(out["uncovered_flag"], out["debt_after"] - out["collateral_after"], 0.0)
    out["loss_rate"] = np.where(out["has_before"] & (out["debt_before"] > 0), out["uncovered_usd"] / out["debt_before"].where(out["debt_before"] > 0), np.nan)
    return out


def quantiles_dict(values: Sequence[float], probs: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, float]:
    """Quantiles of ``values`` plus the maximum, keyed ``q05 ... q95`` and ``max``."""
    arr = np.asarray(values, dtype=float)
    out = {f"q{int(round(p * 100)):02d}": float(np.quantile(arr, p)) for p in probs}
    out["max"] = float(arr.max())
    return out
