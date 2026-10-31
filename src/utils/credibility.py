"""Generic Buhlmann-Straub credibility for rows of a transition matrix.

The module is deliberately generic: it knows nothing about Aave, wallets or
Health Factor states. A "risk" is any class (contract, policy, collateral
class, ...), a "period" is any repeated observation of that class (a day, a
block of days, ...), and a "row" is a probability vector over ``K`` outcomes.

Pieces
------
``buhlmann_straub(weights, values, risk_ids)``
    Variance components of the Buhlmann-Straub model for ONE scalar quantity
    observed in long format: one record per (risk c, period d) with weight
    ``w_cd > 0`` and value ``X_cd``. With ``C`` risks, ``D_c`` periods for risk
    ``c``, ``w_c = sum_d w_cd`` and ``w = sum_c w_c``::

        m_c = sum_d w_cd X_cd / w_c                     (risk mean)
        m_w = sum_c w_c m_c / w                         (exposure-weighted mean)
        s2  = sum_c sum_d w_cd (X_cd - m_c)^2 / sum_c (D_c - 1)        (EPV)
        a   = [sum_c w_c (m_c - m_w)^2 - (C - 1) s2] / [w - sum_c w_c^2 / w]  (VHM)
        k   = s2 / a,       Z_c = w_c / (w_c + k)
        m   = sum_c Z_c m_c / sum_c Z_c                 (credibility-weighted mean)

    ``s2`` is unbiased for the expected process variance and ``a`` is the
    unbiased (untruncated) estimator of the variance of hypothetical means.
    A risk observed in a single period contributes 0 to the numerator and
    ``D_c - 1 = 0`` to the denominator of ``s2`` (it still counts in ``C``,
    ``w_c`` and the VHM). If ``a <= 0`` (or is undefined), the data show no
    detectable heterogeneity between risks: ``Z_c = 0`` for every risk,
    ``k = inf``, the flag ``vhm_nonpositive`` is set, and the collective mean
    falls back to ``m_w``.

``credibility_factor(n, k)``
    ``Z = n / (n + k)``, with ``Z = 0`` when ``n = 0`` or ``k = inf``.

``collective_rows(empirical_rows, z, counts=None)``
    Collective probability row of ONE origin state: ``sum_c Z_c P_c / sum_c Z_c``
    (the standard Buhlmann-Straub collective, weighted by Z and not by
    exposure). If every ``Z_c`` is 0, the pooled row ``sum_c N_c / sum N_c`` built
    from ``counts`` is returned instead.

``credibility_matrix(counts, k, collective, transient_rows, absorbing_rows)``
    Credibility transition matrix of ONE class in the fictitious-transitions
    (Dirichlet-multinomial) form, for each transient row ``i``::

        P_cred[i] = (N[i] + k_i * P_col[i]) / (n_i + k_i),      n_i = sum_j N[i, j]

    which equals ``Z_i P_emp[i] + (1 - Z_i) P_col[i]`` with ``Z_i = n_i / (n_i + k_i)``.
    Absorbing states keep identity rows.

Edge-case rules (each one is tested)
------------------------------------
* ``k_i = inf`` -> the row is exactly the collective row (``Z_i = 0``).
* ``n_i = 0`` -> the row is the collective row, whatever ``k_i`` is (including
  ``k_i = 0``, where the formula is ``0/0``): a row with no own experience has
  no credibility, consistent with ``credibility_factor(0, k) = 0``.
* ``k_i = 0`` and ``n_i > 0`` -> the empirical row.
* Rows must be probability vectors (finite, non-negative, sum 1 within
  ``ROW_SUM_TOL``); every returned row is checked.

Reference check
---------------
``tests/test_credibility.py`` reproduces the Buhlmann-Straub estimators on the
Hachemeister (1975) data set with the figures published in the ``actuar``
package vignette (``cm`` output) and in Buhlmann & Gisler (2005), Section 4.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

# Absolute tolerance used when checking that rows of probabilities sum to 1.
ROW_SUM_TOL: float = 1e-9


@dataclass(frozen=True, eq=False)
class BuhlmannStraubResult:
    """Output of :func:`buhlmann_straub`; per-risk arrays are aligned with ``risk_ids``.

    Attributes
    ----------
    risk_ids:
        Sorted unique risk labels (length ``C``).
    exposure:
        ``w_c``, total weight of each risk.
    n_periods:
        ``D_c``, number of records (periods) of each risk.
    risk_mean:
        ``m_c``, weighted mean of each risk.
    z:
        ``Z_c = w_c / (w_c + k)``; all zeros when ``vhm_nonpositive``.
    collective_mean:
        ``m = sum Z_c m_c / sum Z_c``; equals ``pooled_mean`` when all ``Z_c`` are 0.
    pooled_mean:
        ``m_w``, the exposure-weighted mean of all records.
    epv:
        ``s2``, expected process variance; ``nan`` if no risk has two or more periods.
    vhm:
        ``a``, raw (untruncated) variance of hypothetical means; it can be <= 0,
        and is ``nan`` when ``epv`` is undefined.
    k:
        ``s2 / a``; ``inf`` when ``vhm_nonpositive``.
    vhm_nonpositive:
        True when ``a <= 0`` or undefined, i.e. full pooling (``Z = 0``) was applied.
    epv_dof:
        ``sum_c (D_c - 1)``, degrees of freedom of the EPV estimate.
    """

    risk_ids: np.ndarray
    exposure: np.ndarray
    n_periods: np.ndarray
    risk_mean: np.ndarray
    z: np.ndarray
    collective_mean: float
    pooled_mean: float
    epv: float
    vhm: float
    k: float
    vhm_nonpositive: bool
    epv_dof: int

    @property
    def n_risks(self) -> int:
        """Number of risks ``C``."""
        return int(len(self.risk_ids))

    def to_frame(self) -> pd.DataFrame:
        """Per-risk table indexed by risk id: ``w_c``, ``D_c``, ``m_c`` and ``Z_c``."""
        return pd.DataFrame(
            {
                "w_c": self.exposure,
                "D_c": self.n_periods,
                "m_c": self.risk_mean,
                "Z_c": self.z,
            },
            index=pd.Index(self.risk_ids, name="risk_id"),
        )


def _as_float_1d(name: str, values: ArrayLike) -> np.ndarray:
    """Convert to a 1-D float64 array or raise ``ValueError``."""
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    return arr


def _check_probability_rows(name: str, rows: np.ndarray) -> None:
    """Raise ``ValueError`` unless every row of ``rows`` is a probability vector."""
    if not np.all(np.isfinite(rows)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(rows < 0.0):
        raise ValueError(f"{name} contains negative probabilities")
    sums = rows.sum(axis=1)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=ROW_SUM_TOL):
        worst = float(np.max(np.abs(sums - 1.0)))
        raise ValueError(f"{name}: rows must sum to 1 (largest deviation {worst:.3e})")


def credibility_factor(n: ArrayLike, k: ArrayLike) -> float | np.ndarray:
    """Credibility factor ``Z = n / (n + k)`` with explicit limit rules.

    Parameters
    ----------
    n:
        Exposure (finite, ``>= 0``); scalar or array.
    k:
        Credibility constant (``>= 0``, ``inf`` allowed); scalar or array,
        broadcast against ``n``.

    Returns
    -------
    ``Z`` in ``[0, 1]``. ``Z = 0`` if ``n = 0`` (no own experience, even when
    ``k = 0``) or ``k = inf``; ``Z = 1`` if ``k = 0`` and ``n > 0``. A float is
    returned for scalar inputs.
    """
    n_arr = np.asarray(n, dtype=float)
    k_arr = np.asarray(k, dtype=float)
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr < 0.0):
        raise ValueError("n must be finite and >= 0")
    if np.any(np.isnan(k_arr)) or np.any(k_arr < 0.0):
        raise ValueError("k must be >= 0 (inf allowed) and not NaN")
    n_b, k_b = np.broadcast_arrays(n_arr, k_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.isinf(k_b), 0.0, n_b / (n_b + k_b))
    z = np.where(n_b == 0.0, 0.0, z)
    return float(z) if z.ndim == 0 else z


def buhlmann_straub(
    weights: ArrayLike,
    values: ArrayLike,
    risk_ids: ArrayLike,
) -> BuhlmannStraubResult:
    """Estimate the Buhlmann-Straub variance components and credibility factors.

    Parameters
    ----------
    weights:
        ``w_cd > 0`` for each (risk, period) record.
    values:
        ``X_cd``, the observed value of each record (finite).
    risk_ids:
        Risk label of each record (any hashable, sortable labels; no nulls).
        The three inputs are aligned long-format columns; row order is irrelevant.
        Records with zero weight must be dropped by the caller.

    Returns
    -------
    :class:`BuhlmannStraubResult` (formulas in the module docstring).

    Raises
    ------
    ValueError
        If the inputs differ in length, are empty, contain non-finite numbers,
        weights ``<= 0`` or null risk labels, or if fewer than 2 risks are given.
    """
    w = _as_float_1d("weights", weights)
    x = _as_float_1d("values", values)
    ids_raw = pd.Series(np.asarray(risk_ids, dtype=object).ravel())
    if not (len(w) == len(x) == len(ids_raw)):
        raise ValueError(
            f"weights, values and risk_ids must have the same length, got "
            f"{len(w)}, {len(x)}, {len(ids_raw)}"
        )
    if len(w) == 0:
        raise ValueError("no observations")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(x)):
        raise ValueError("weights and values must be finite")
    if np.any(w <= 0.0):
        raise ValueError("weights must be > 0 (drop zero-weight records before calling)")
    if ids_raw.isna().any():
        raise ValueError("risk_ids contains null labels")

    codes, uniques = pd.factorize(ids_raw, sort=True)
    n_risks = int(len(uniques))
    if n_risks < 2:
        raise ValueError(f"at least 2 risks are required, got {n_risks}")

    w_c = np.bincount(codes, weights=w, minlength=n_risks)
    d_c = np.bincount(codes, minlength=n_risks).astype(np.int64)
    m_c = np.bincount(codes, weights=w * x, minlength=n_risks) / w_c
    w_total = float(w_c.sum())
    pooled_mean = float((w_c * m_c).sum() / w_total)

    # EPV: a single-period risk contributes exactly 0 (no float residual) to numerator and denominator.
    ss_c = np.bincount(codes, weights=w * (x - m_c[codes]) ** 2, minlength=n_risks)
    ss_c[d_c == 1] = 0.0
    epv_dof = int((d_c - 1).sum())

    if epv_dof == 0:
        epv = float("nan")
        vhm = float("nan")
    else:
        epv = float(ss_c.sum() / epv_dof)
        between = float((w_c * (m_c - pooled_mean) ** 2).sum())
        denom = w_total - float((w_c**2).sum()) / w_total
        vhm = (between - (n_risks - 1) * epv) / denom

    vhm_nonpositive = not (vhm > 0.0)  # also True for NaN
    if vhm_nonpositive:
        k = float("inf")
        z = np.zeros(n_risks)
        collective_mean = pooled_mean
        logger.debug(
            "Buhlmann-Straub: VHM %s <= 0 or undefined (C=%d, EPV dof=%d); using Z = 0 for all risks",
            vhm, n_risks, epv_dof,
        )
    else:
        k = epv / vhm
        z = np.asarray(credibility_factor(w_c, k))
        collective_mean = float((z * m_c).sum() / z.sum())

    return BuhlmannStraubResult(
        risk_ids=np.asarray(uniques),
        exposure=w_c,
        n_periods=d_c,
        risk_mean=m_c,
        z=z,
        collective_mean=collective_mean,
        pooled_mean=pooled_mean,
        epv=epv,
        vhm=float(vhm),
        k=float(k),
        vhm_nonpositive=bool(vhm_nonpositive),
        epv_dof=epv_dof,
    )


def collective_rows(
    empirical_rows: ArrayLike,
    z: ArrayLike,
    counts: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Collective probability row of one origin state.

    Parameters
    ----------
    empirical_rows:
        ``(C, K)`` empirical probability rows of the ``C`` classes for this origin
        state. Rows of classes with ``Z = 0`` are ignored, so they may hold NaN or
        zeros (undefined empirical row); rows with ``Z > 0`` must be probability
        vectors.
    z:
        ``(C,)`` credibility factors in ``[0, 1]``.
    counts:
        Optional ``(C, K)`` transition counts of the same rows. Used (a) to check
        that every class with zero exposure has ``Z = 0`` and (b) to build the
        pooled row when all ``Z`` are 0. Required in case (b).

    Returns
    -------
    ``(K,)`` row ``sum_c Z_c P_c / sum_c Z_c``; or, if all ``Z`` are 0,
    ``sum_c N_c / sum N`` (pooled over classes). Always sums to 1.

    Raises
    ------
    ValueError
        On shape mismatches, invalid ``Z``, a class with zero exposure but
        ``Z > 0``, ``Z`` all 0 without usable ``counts``, or invalid rows.
    """
    rows = np.asarray(empirical_rows, dtype=float)
    if rows.ndim != 2:
        raise ValueError(f"empirical_rows must be 2-D (C, K), got shape {rows.shape}")
    z_arr = _as_float_1d("z", z)
    if len(z_arr) != rows.shape[0]:
        raise ValueError(f"z has length {len(z_arr)} but empirical_rows has {rows.shape[0]} rows")
    if not np.all(np.isfinite(z_arr)) or np.any(z_arr < 0.0) or np.any(z_arr > 1.0):
        raise ValueError("z must be finite and within [0, 1]")

    counts_arr: Optional[np.ndarray] = None
    if counts is not None:
        counts_arr = np.asarray(counts, dtype=float)
        if counts_arr.shape != rows.shape:
            raise ValueError(f"counts shape {counts_arr.shape} differs from empirical_rows {rows.shape}")
        if not np.all(np.isfinite(counts_arr)) or np.any(counts_arr < 0.0):
            raise ValueError("counts must be finite and >= 0")
        no_exposure = counts_arr.sum(axis=1) == 0.0
        if np.any(z_arr[no_exposure] > 0.0):
            raise ValueError("classes with zero exposure must have Z = 0")

    positive = z_arr > 0.0
    if positive.any():
        used = rows[positive]
        _check_probability_rows("empirical_rows (classes with Z > 0)", used)
        z_pos = z_arr[positive]
        row = (z_pos[:, None] * used).sum(axis=0) / z_pos.sum()
    else:
        if counts_arr is None:
            raise ValueError("all Z are 0: counts are required to build the pooled row")
        total = float(counts_arr.sum())
        if total <= 0.0:
            raise ValueError("all Z are 0 and counts are empty: the pooled row is undefined")
        row = counts_arr.sum(axis=0) / total
        logger.debug("collective_rows: all Z = 0, returning the pooled row of %.0f transitions", total)

    _check_probability_rows("collective row", row[None, :])
    return row


def credibility_matrix(
    counts: ArrayLike,
    k: ArrayLike,
    collective: ArrayLike,
    transient_rows: Sequence[int],
    absorbing_rows: Sequence[int],
) -> np.ndarray:
    """Credibility transition matrix of one class (fictitious-transitions form).

    Parameters
    ----------
    counts:
        ``(K, K)`` transition counts ``N`` of the class (non-negative).
    k:
        Credibility constant of each transient row, length ``len(transient_rows)``
        and aligned with ``transient_rows`` (a scalar is broadcast). ``inf`` and
        ``0`` are allowed.
    collective:
        ``(len(transient_rows), K)`` collective rows, aligned with ``transient_rows``.
    transient_rows:
        Indices (0-based) of the transient states, whose rows are smoothed.
    absorbing_rows:
        Indices of the absorbing states, which get identity rows. Together with
        ``transient_rows`` they must partition ``range(K)``.

    Returns
    -------
    ``(K, K)`` row-stochastic matrix with, for each transient row ``i`` with
    ``n_i = sum_j N[i, j]``: ``(N[i] + k_i P_col[i]) / (n_i + k_i)``; the collective
    row if ``k_i = inf`` or ``n_i = 0`` (see the module docstring); identity rows
    for absorbing states. Every row is checked to sum to 1 (``ROW_SUM_TOL``).

    Raises
    ------
    ValueError
        On inconsistent shapes or index sets, negative or non-finite counts,
        invalid ``k`` or collective rows, or rows that fail to sum to 1.
    """
    n_mat = np.asarray(counts, dtype=float)
    if n_mat.ndim != 2 or n_mat.shape[0] != n_mat.shape[1]:
        raise ValueError(f"counts must be a square matrix, got shape {n_mat.shape}")
    n_states = n_mat.shape[0]
    if not np.all(np.isfinite(n_mat)) or np.any(n_mat < 0.0):
        raise ValueError("counts must be finite and >= 0")

    trans = np.asarray(list(transient_rows), dtype=int)
    absorb = np.asarray(list(absorbing_rows), dtype=int)
    all_idx = np.concatenate([trans, absorb])
    if len(set(all_idx.tolist())) != len(all_idx) or sorted(all_idx.tolist()) != list(range(n_states)):
        raise ValueError(
            f"transient_rows and absorbing_rows must partition range({n_states}); "
            f"got {trans.tolist()} and {absorb.tolist()}"
        )

    n_trans = len(trans)
    k_arr = np.asarray(k, dtype=float)
    if k_arr.ndim == 0:
        k_arr = np.full(n_trans, float(k_arr))
    if k_arr.shape != (n_trans,):
        raise ValueError(f"k must have shape ({n_trans},), got {k_arr.shape}")
    if np.any(np.isnan(k_arr)) or np.any(k_arr < 0.0):
        raise ValueError("k must be >= 0 (inf allowed) and not NaN")

    col = np.asarray(collective, dtype=float)
    if col.shape != (n_trans, n_states):
        raise ValueError(f"collective must have shape ({n_trans}, {n_states}), got {col.shape}")
    _check_probability_rows("collective", col)

    n_i = n_mat[trans].sum(axis=1)
    use_collective = np.isinf(k_arr) | (n_i == 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = (n_mat[trans] + k_arr[:, None] * col) / (n_i + k_arr)[:, None]
    rows = np.where(use_collective[:, None], col, smoothed)

    p = np.eye(n_states)
    p[trans] = rows
    _check_probability_rows("credibility matrix", p)
    return p
