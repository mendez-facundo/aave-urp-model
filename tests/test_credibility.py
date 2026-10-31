"""Plain-assert checks for src.utils.credibility (run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_credibility.py

Reference example
-----------------
Hachemeister (1975) private passenger bodily injury data: 5 US states x 12
quarters, average claim amount (value) and number of claims (weight). The
Buhlmann-Straub fit ``cm(~state, hachemeister, ratios = ratio.1:ratio.12,
weights = weight.1:weight.12)`` of the R package ``actuar`` (credibility
vignette, section on the Buhlmann-Straub model; same estimators as Buhlmann &
Gisler, 2005, Section 4) prints:

    Collective premium: 1684
    Between state variance: 89639
    Within state variance: 139120026

which are, in this module's notation, m = 1684 (credibility-weighted collective
mean), a = 89639 (VHM) and s2 = 139120026 (EPV). This module gives
s2 = 139120025.93, a = 89638.73 and m = 1683.71, i.e. the published values after
rounding. k = s2 / a = 1552.008 and Z_c are derived from them (not printed in
the vignette); they are checked against an explicit-loop implementation.

A second, small example is computed by hand (see ``HAND_RECORDS``).
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.utils.credibility import (  # noqa: E402
    BuhlmannStraubResult,
    buhlmann_straub,
    collective_rows,
    credibility_factor,
    credibility_matrix,
)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

# Hachemeister data as printed in the actuar vignette: rows = states 1..5, columns = quarters 1..12.
HACHEMEISTER_RATIOS: List[List[int]] = [
    [1738, 1642, 1794, 2051, 2079, 2234, 2032, 2035, 2115, 2262, 2267, 2517],
    [1364, 1408, 1597, 1444, 1342, 1675, 1470, 1448, 1464, 1831, 1612, 1471],
    [1759, 1685, 1479, 1763, 1674, 2103, 1502, 1622, 1828, 2155, 2233, 2059],
    [1223, 1146, 1010, 1257, 1426, 1532, 1953, 1123, 1343, 1243, 1762, 1306],
    [1456, 1499, 1609, 1741, 1482, 1572, 1606, 1735, 1607, 1573, 1613, 1690],
]
HACHEMEISTER_WEIGHTS: List[List[int]] = [
    [7861, 9251, 8706, 8575, 7917, 8263, 9456, 8003, 7365, 7832, 7849, 9077],
    [1622, 1742, 1523, 1515, 1622, 1602, 1964, 1515, 1527, 1748, 1654, 1861],
    [1147, 1357, 1329, 1204, 998, 1077, 1277, 1218, 896, 1003, 1108, 1121],
    [407, 396, 348, 341, 315, 328, 352, 331, 287, 384, 321, 342],
    [2902, 3172, 3046, 3068, 2693, 2910, 3275, 2697, 2663, 3017, 3242, 3425],
]

# Hand-computed example, records (risk, weight, value), deliberately out of order.
# R1: (1, 1), (3, 3)   R2: (2, 4), (2, 6)   R3: (4, 8) single period   R4: (2, 3), (6, 3)
# w_c = 4, 4, 4, 8; m_c = 5/2, 5, 8, 3; w = 20; m_w = 43/10.
# SS_c = 3, 4, 0 (single period), 0  ->  s2 = 7 / sum(D_c - 1) = 7/3.
# between = 83.2, (C - 1) s2 = 7, denominator = 20 - 112/20 = 14.4  ->  a = 76.2/14.4 = 127/24.
# k = s2 / a = 56/127;  Z = 127/141 (R1, R2, R3) and 127/134 (R4).
HAND_RECORDS: List[Tuple[str, int, int]] = [
    ("R4", 6, 3), ("R1", 3, 3), ("R3", 4, 8), ("R2", 2, 6),
    ("R1", 1, 1), ("R4", 2, 3), ("R2", 2, 4),
]


def expect_raises(
    exc_type: Type[BaseException],
    fn: Callable[..., object],
    *args: object,
    contains: Optional[str] = None,
    **kwargs: object,
) -> None:
    """Assert that fn raises exc_type, optionally with a message containing a substring."""
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        if contains is not None:
            assert contains in str(exc), f"expected {contains!r} in message, got: {exc}"
        return
    raise AssertionError(f"{exc_type.__name__} was not raised")


def long_format(
    ratios: Sequence[Sequence[float]], weights: Sequence[Sequence[float]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (risk x period) matrices into aligned long-format arrays."""
    w, x, ids = [], [], []
    for c, (x_row, w_row) in enumerate(zip(ratios, weights)):
        for x_cd, w_cd in zip(x_row, w_row):
            ids.append(c + 1)
            w.append(w_cd)
            x.append(x_cd)
    return np.array(w, dtype=float), np.array(x, dtype=float), np.array(ids)


def reference_loops(
    records: Sequence[Tuple[object, float, float]], exact: bool = False
) -> Dict[str, object]:
    """Independent explicit-loop Buhlmann-Straub estimators (no numpy, optional exact Fractions)."""
    conv = (lambda v: Fraction(v)) if exact else (lambda v: float(v))
    by_risk: Dict[object, List[Tuple[object, object]]] = {}
    for risk, w, x in records:
        by_risk.setdefault(risk, []).append((conv(w), conv(x)))
    risks = sorted(by_risk)
    n_risks = len(risks)

    w_c, m_c, d_c = {}, {}, {}
    for c in risks:
        w_c[c] = sum(w for w, _ in by_risk[c])
        m_c[c] = sum(w * x for w, x in by_risk[c]) / w_c[c]
        d_c[c] = len(by_risk[c])
    w_tot = sum(w_c.values())
    m_w = sum(w_c[c] * m_c[c] for c in risks) / w_tot

    num = 0
    dof = 0
    for c in risks:
        if d_c[c] >= 2:
            for w, x in by_risk[c]:
                num += w * (x - m_c[c]) ** 2
            dof += d_c[c] - 1
    s2 = num / dof
    between = sum(w_c[c] * (m_c[c] - m_w) ** 2 for c in risks)
    a = (between - (n_risks - 1) * s2) / (w_tot - sum(w_c[c] ** 2 for c in risks) / w_tot)
    k = s2 / a
    z = {c: w_c[c] / (w_c[c] + k) for c in risks}
    m = sum(z[c] * m_c[c] for c in risks) / sum(z.values())
    return {"risks": risks, "w_c": w_c, "m_c": m_c, "d_c": d_c, "m_w": m_w,
            "s2": s2, "a": a, "k": k, "z": z, "m": m}


def to_records(
    w: np.ndarray, x: np.ndarray, ids: np.ndarray
) -> List[Tuple[object, float, float]]:
    return [(i.item() if hasattr(i, "item") else i, float(a), float(b)) for i, a, b in zip(ids, w, x)]


# ---------------------------------------------------------------------------
# buhlmann_straub
# ---------------------------------------------------------------------------

def test_hachemeister_published_values() -> None:
    w, x, ids = long_format(HACHEMEISTER_RATIOS, HACHEMEISTER_WEIGHTS)
    res = buhlmann_straub(w, x, ids)
    assert isinstance(res, BuhlmannStraubResult)
    assert res.n_risks == 5 and list(res.risk_ids) == [1, 2, 3, 4, 5]
    # Published actuar / Buhlmann-Gisler values (rounded as printed).
    assert round(res.epv) == 139120026, res.epv
    assert round(res.vhm) == 89639, res.vhm
    assert round(res.collective_mean) == 1684, res.collective_mean
    assert not res.vhm_nonpositive
    assert res.epv_dof == 5 * 11
    # Derived quantities against the explicit-loop implementation.
    ref = reference_loops(to_records(w, x, ids))
    assert abs(res.epv - ref["s2"]) < 1e-6 * ref["s2"]
    assert abs(res.vhm - ref["a"]) < 1e-9 * ref["a"]
    assert abs(res.k - ref["k"]) < 1e-9 * ref["k"]
    assert abs(res.k - 1552.008) < 5e-3, res.k
    assert abs(res.collective_mean - ref["m"]) < 1e-9 * ref["m"]
    assert abs(res.pooled_mean - ref["m_w"]) < 1e-9 * ref["m_w"]
    for j, c in enumerate(ref["risks"]):
        assert abs(res.exposure[j] - ref["w_c"][c]) < 1e-9 * ref["w_c"][c]
        assert abs(res.risk_mean[j] - ref["m_c"][c]) < 1e-9 * ref["m_c"][c]
        assert abs(res.z[j] - ref["z"][c]) < 1e-12
        assert res.n_periods[j] == 12
    expected_z = [0.98474, 0.92764, 0.89848, 0.72791, 0.95879]
    assert np.allclose(res.z, expected_z, atol=5e-6), res.z


def test_hand_computed_example_exact() -> None:
    w = np.array([r[1] for r in HAND_RECORDS], dtype=float)
    x = np.array([r[2] for r in HAND_RECORDS], dtype=float)
    ids = np.array([r[0] for r in HAND_RECORDS])
    res = buhlmann_straub(w, x, ids)
    assert list(res.risk_ids) == ["R1", "R2", "R3", "R4"]
    assert list(res.n_periods) == [2, 2, 1, 2]
    assert np.allclose(res.exposure, [4, 4, 4, 8])
    assert np.allclose(res.risk_mean, [2.5, 5.0, 8.0, 3.0])
    assert abs(res.pooled_mean - 4.3) < 1e-12
    assert res.epv_dof == 3
    assert abs(res.epv - 7 / 3) < 1e-12
    assert abs(res.vhm - 127 / 24) < 1e-12
    assert abs(res.k - 56 / 127) < 1e-12
    assert np.allclose(res.z, [127 / 141, 127 / 141, 127 / 141, 127 / 134], atol=1e-12)
    m_hand = (Fraction(31, 2) / 141 + Fraction(3, 134)) / (Fraction(3, 141) + Fraction(1, 134))
    assert abs(res.collective_mean - float(m_hand)) < 1e-12
    # Exact rational arithmetic with explicit loops agrees with the hand constants and the module.
    ref = reference_loops(HAND_RECORDS, exact=True)
    assert ref["s2"] == Fraction(7, 3) and ref["a"] == Fraction(127, 24) and ref["k"] == Fraction(56, 127)
    assert ref["m"] == m_hand
    assert abs(res.collective_mean - float(ref["m"])) < 1e-12
    # to_frame is aligned with the arrays.
    frame = res.to_frame()
    assert list(frame.index) == ["R1", "R2", "R3", "R4"]
    assert np.allclose(frame["Z_c"].to_numpy(), res.z)


def test_single_period_risk_does_not_enter_epv() -> None:
    w = np.array([r[1] for r in HAND_RECORDS], dtype=float)
    x = np.array([r[2] for r in HAND_RECORDS], dtype=float)
    ids = np.array([r[0] for r in HAND_RECORDS])
    with_r3 = buhlmann_straub(w, x, ids)
    keep = ids != "R3"
    without_r3 = buhlmann_straub(w[keep], x[keep], ids[keep])
    assert with_r3.epv == without_r3.epv  # bitwise: R3 contributes exactly 0 to numerator and denominator
    assert with_r3.epv_dof == without_r3.epv_dof == 3
    # ... but R3 does count in the VHM (it is a risk with its own mean and exposure).
    assert with_r3.vhm != without_r3.vhm


def test_row_order_is_irrelevant() -> None:
    w, x, ids = long_format(HACHEMEISTER_RATIOS, HACHEMEISTER_WEIGHTS)
    perm = np.random.default_rng(7).permutation(len(w))
    a = buhlmann_straub(w, x, ids)
    b = buhlmann_straub(w[perm], x[perm], ids[perm])
    assert np.allclose(a.z, b.z, rtol=1e-12, atol=0.0)
    assert abs(a.epv - b.epv) < 1e-9 * a.epv and abs(a.vhm - b.vhm) < 1e-9 * a.vhm


def test_vhm_nonpositive_gives_full_pooling() -> None:
    # Three risks with identical means (2.0) but within-risk noise: a = -(C-1) s2 / denom < 0.
    ids = np.array(["a", "a", "b", "b", "c", "c"])
    w = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    x = np.array([1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    res = buhlmann_straub(w, x, ids)
    assert res.vhm_nonpositive and res.vhm < 0.0
    assert np.all(res.z == 0.0) and res.k == float("inf")
    assert abs(res.collective_mean - res.pooled_mean) < 1e-15 and abs(res.pooled_mean - 2.0) < 1e-12
    assert abs(res.epv - 4.0) < 1e-12  # SS = 2 + 4 + 6 = 12 over 3 degrees of freedom
    # Z = 0 makes the collective row the pooled row of the counts.
    counts = np.array([[8.0, 2.0], [30.0, 10.0], [5.0, 5.0]])
    emp = counts / counts.sum(axis=1, keepdims=True)
    row = collective_rows(emp, res.z, counts=counts)
    assert np.allclose(row, counts.sum(axis=0) / counts.sum())

    # Every risk observed in a single period: EPV (and hence VHM) undefined -> same fallback.
    single = buhlmann_straub([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], ["u", "v", "w"])
    assert single.vhm_nonpositive and np.isnan(single.epv) and np.isnan(single.vhm)
    assert np.all(single.z == 0.0) and single.k == float("inf") and single.epv_dof == 0
    assert abs(single.collective_mean - (0.1 + 0.4 + 0.9) / 6.0) < 1e-12


def test_zero_epv_gives_full_credibility() -> None:
    # No within-risk noise but different means: s2 = 0, a > 0, k = 0 -> Z = 1 for every risk.
    ids = ["a", "a", "b", "b"]
    res = buhlmann_straub([1.0, 2.0, 1.0, 3.0], [1.0, 1.0, 5.0, 5.0], ids)
    assert res.epv == 0.0 and res.vhm > 0.0 and res.k == 0.0
    assert np.allclose(res.z, 1.0) and not res.vhm_nonpositive


def test_buhlmann_straub_validation() -> None:
    ok_w, ok_x, ok_ids = [1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"]
    buhlmann_straub(ok_w, ok_x, ok_ids)
    expect_raises(ValueError, buhlmann_straub, [1.0, 1.0], [1.0, 2.0], ["a", "a"], contains="at least 2 risks")
    expect_raises(ValueError, buhlmann_straub, [1.0, 0.0, 1.0, 1.0], ok_x, ok_ids, contains="weights must be > 0")
    expect_raises(ValueError, buhlmann_straub, [1.0, -1.0, 1.0, 1.0], ok_x, ok_ids, contains="weights must be > 0")
    expect_raises(ValueError, buhlmann_straub, [1.0, np.nan, 1.0, 1.0], ok_x, ok_ids, contains="finite")
    expect_raises(ValueError, buhlmann_straub, [1.0, np.inf, 1.0, 1.0], ok_x, ok_ids, contains="finite")
    expect_raises(ValueError, buhlmann_straub, ok_w, [1.0, np.nan, 3.0, 4.0], ok_ids, contains="finite")
    expect_raises(ValueError, buhlmann_straub, ok_w, ok_x, ["a", "a", "b"], contains="same length")
    expect_raises(ValueError, buhlmann_straub, [], [], [], contains="no observations")
    expect_raises(ValueError, buhlmann_straub, ok_w, ok_x, ["a", None, "b", "b"], contains="null")
    expect_raises(ValueError, buhlmann_straub, [[1.0, 1.0]], [[1.0, 2.0]], [["a", "b"]], contains="one-dimensional")


# ---------------------------------------------------------------------------
# credibility_factor
# ---------------------------------------------------------------------------

def test_credibility_factor() -> None:
    assert credibility_factor(30.0, 10.0) == 0.75
    assert credibility_factor(0.0, 10.0) == 0.0
    assert credibility_factor(0.0, 0.0) == 0.0  # no exposure -> no credibility, even with k = 0
    assert credibility_factor(5.0, 0.0) == 1.0
    assert credibility_factor(5.0, np.inf) == 0.0
    assert credibility_factor(0.0, np.inf) == 0.0
    z = credibility_factor(np.array([0.0, 10.0, 90.0]), 10.0)
    assert np.allclose(z, [0.0, 0.5, 0.9])
    z = credibility_factor(np.array([10.0, 10.0]), np.array([0.0, np.inf]))
    assert np.allclose(z, [1.0, 0.0])
    assert isinstance(credibility_factor(1.0, 1.0), float)
    expect_raises(ValueError, credibility_factor, -1.0, 1.0)
    expect_raises(ValueError, credibility_factor, 1.0, -1.0)
    expect_raises(ValueError, credibility_factor, 1.0, np.nan)
    expect_raises(ValueError, credibility_factor, np.inf, 1.0)


# ---------------------------------------------------------------------------
# collective_rows
# ---------------------------------------------------------------------------

def test_collective_rows_weights_by_z_not_exposure() -> None:
    counts = np.array([[900.0, 100.0], [6.0, 4.0], [0.0, 0.0]])
    emp = np.array([[0.9, 0.1], [0.6, 0.4], [np.nan, np.nan]])  # undefined row of the zero-exposure class
    z = np.array([0.99, 0.5, 0.0])
    row = collective_rows(emp, z, counts=counts)
    expected = (0.99 * np.array([0.9, 0.1]) + 0.5 * np.array([0.6, 0.4])) / 1.49
    assert np.allclose(row, expected, atol=1e-15) and abs(row.sum() - 1.0) < 1e-12
    # Exposure weighting would give 906/1010 = 0.897 for the first cell; Z weighting gives 1.191/1.49 = 0.7993.
    assert abs(row[0] - 1.191 / 1.49) < 1e-12
    # Same result without counts.
    assert np.allclose(collective_rows(emp, z), expected, atol=1e-15)
    # Equal Z -> plain average of the classes with Z > 0.
    assert np.allclose(collective_rows(emp[:2], [0.3, 0.3]), [0.75, 0.25])
    # A single credible class -> that class's row.
    assert np.allclose(collective_rows(emp, [0.0, 0.2, 0.0], counts=counts), [0.6, 0.4])


def test_collective_rows_all_z_zero_uses_pooled_counts() -> None:
    counts = np.array([[8.0, 2.0, 0.0], [30.0, 10.0, 10.0], [0.0, 0.0, 0.0]])
    with np.errstate(invalid="ignore", divide="ignore"):
        emp = counts / counts.sum(axis=1, keepdims=True)  # last row is NaN
    row = collective_rows(emp, np.zeros(3), counts=counts)
    assert np.allclose(row, [38 / 60, 12 / 60, 10 / 60]) and abs(row.sum() - 1.0) < 1e-12
    expect_raises(ValueError, collective_rows, emp, np.zeros(3), contains="counts are required")
    expect_raises(ValueError, collective_rows, emp, np.zeros(3), counts=np.zeros((3, 3)), contains="undefined")


def test_collective_rows_validation() -> None:
    counts = np.array([[8.0, 2.0], [0.0, 0.0]])
    emp = np.array([[0.8, 0.2], [np.nan, np.nan]])
    # Zero exposure but Z > 0.
    expect_raises(ValueError, collective_rows, emp, [0.5, 0.5], counts=counts, contains="zero exposure")
    # Without counts the invalid row is still rejected when Z > 0.
    expect_raises(ValueError, collective_rows, emp, [0.5, 0.5], contains="non-finite")
    expect_raises(ValueError, collective_rows, np.array([[0.7, 0.2]]), [0.5], contains="sum to 1")
    expect_raises(ValueError, collective_rows, np.array([[1.2, -0.2]]), [0.5], contains="negative")
    expect_raises(ValueError, collective_rows, emp, [0.5, 1.5], contains="within [0, 1]")
    expect_raises(ValueError, collective_rows, emp, [0.5], contains="length")
    expect_raises(ValueError, collective_rows, emp, [0.5, 0.0], counts=np.zeros((3, 2)), contains="shape")
    expect_raises(ValueError, collective_rows, np.array([0.8, 0.2]), [0.5], contains="2-D")


# ---------------------------------------------------------------------------
# credibility_matrix
# ---------------------------------------------------------------------------

K = 7
TRANSIENT = [1, 2, 3, 4, 5]
ABSORBING = [0, 6]


def make_class_counts() -> np.ndarray:
    """7 x 7 counts: transient rows with n = 50, 200, 0, 30, 5; absorbing rows hold stray counts."""
    rng = np.random.default_rng(2024)
    counts = np.zeros((K, K))
    for i, n in zip(TRANSIENT, [50, 200, 0, 30, 5]):
        probs = rng.dirichlet(np.ones(K))
        counts[i] = rng.multinomial(n, probs)
    counts[0, 0], counts[0, 1] = 10, 3  # absorbing rows must be ignored
    counts[6, 6] = 7
    return counts


def make_collective() -> np.ndarray:
    rng = np.random.default_rng(99)
    return rng.dirichlet(np.ones(K), size=len(TRANSIENT))


def test_matrix_is_stochastic_and_absorbing_rows_untouched() -> None:
    counts, col = make_class_counts(), make_collective()
    k = np.array([20.0, 3.0, 50.0, 0.0, np.inf])
    p = credibility_matrix(counts, k, col, TRANSIENT, ABSORBING)
    assert p.shape == (K, K)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    assert np.all(p >= 0.0)
    assert np.array_equal(p[0], np.eye(K)[0]) and np.array_equal(p[6], np.eye(K)[6])
    # Inputs are not modified.
    assert counts[0, 1] == 3 and counts[6, 6] == 7


def test_z_form_equals_dirichlet_form() -> None:
    counts, col = make_class_counts(), make_collective()
    k = np.array([20.0, 3.0, 50.0, 7.5, 400.0])
    p = credibility_matrix(counts, k, col, TRANSIENT, ABSORBING)
    n_i = counts[TRANSIENT].sum(axis=1)
    for j, i in enumerate(TRANSIENT):
        if n_i[j] == 0:
            assert np.allclose(p[i], col[j], atol=1e-15)  # no own experience -> collective
            continue
        z = n_i[j] / (n_i[j] + k[j])
        z_form = z * (counts[i] / n_i[j]) + (1.0 - z) * col[j]
        dirichlet = (counts[i] + k[j] * col[j]) / (n_i[j] + k[j])
        assert np.allclose(z_form, dirichlet, atol=1e-14, rtol=0.0)
        assert np.allclose(p[i], z_form, atol=1e-14, rtol=0.0)
        assert abs(z - credibility_factor(n_i[j], k[j])) < 1e-15


def test_k_zero_returns_empirical_rows() -> None:
    counts, col = make_class_counts(), make_collective()
    p = credibility_matrix(counts, 0.0, col, TRANSIENT, ABSORBING)  # scalar k is broadcast
    n_i = counts[TRANSIENT].sum(axis=1)
    for j, i in enumerate(TRANSIENT):
        if n_i[j] > 0:
            assert np.allclose(p[i], counts[i] / n_i[j], atol=1e-15)
    # Row 3 has n = 0: with k = 0 the rule falls back to the collective row (no 0/0).
    assert np.allclose(p[3], col[2], atol=1e-15)


def test_k_infinite_and_large_return_collective() -> None:
    counts, col = make_class_counts(), make_collective()
    p_inf = credibility_matrix(counts, np.inf, col, TRANSIENT, ABSORBING)
    assert np.array_equal(p_inf[TRANSIENT], col)
    p_big = credibility_matrix(counts, 1e12, col, TRANSIENT, ABSORBING)
    assert np.allclose(p_big[TRANSIENT], col, atol=1e-9, rtol=0.0)
    # Increasing k moves a row monotonically toward the collective (distance shrinks).
    dists = []
    for k_val in [0.0, 5.0, 50.0, 500.0, np.inf]:
        p = credibility_matrix(counts, k_val, col, TRANSIENT, ABSORBING)
        dists.append(float(np.abs(p[2] - col[1]).sum()))
    assert all(a >= b - 1e-15 for a, b in zip(dists, dists[1:])) and dists[-1] == 0.0


def test_zero_exposure_row_is_collective() -> None:
    counts, col = make_class_counts(), make_collective()
    assert counts[3].sum() == 0
    for k_val in [0.0, 0.5, 10.0, np.inf]:
        p = credibility_matrix(counts, k_val, col, TRANSIENT, ABSORBING)
        assert np.allclose(p[3], col[2], atol=1e-15), k_val


def test_credibility_matrix_validation() -> None:
    counts, col = make_class_counts(), make_collective()
    k = np.ones(5)
    credibility_matrix(counts, k, col, TRANSIENT, ABSORBING)
    expect_raises(ValueError, credibility_matrix, counts, k, col, [1, 2, 3, 4], ABSORBING, contains="partition")
    expect_raises(ValueError, credibility_matrix, counts, k, col, [1, 2, 3, 4, 5, 6], ABSORBING, contains="partition")
    expect_raises(ValueError, credibility_matrix, counts, k, col, TRANSIENT, [0, 6, 6], contains="partition")
    expect_raises(ValueError, credibility_matrix, counts, np.ones(4), col, TRANSIENT, ABSORBING, contains="shape")
    expect_raises(ValueError, credibility_matrix, counts, [1, 1, 1, 1, -1], col, TRANSIENT, ABSORBING, contains="k must be")
    expect_raises(ValueError, credibility_matrix, counts, [1, 1, 1, np.nan, 1], col, TRANSIENT, ABSORBING, contains="k must be")
    expect_raises(ValueError, credibility_matrix, counts, k, col[:4], TRANSIENT, ABSORBING, contains="collective must have shape")
    bad_col = col.copy()
    bad_col[0, 0] += 0.01
    expect_raises(ValueError, credibility_matrix, counts, k, bad_col, TRANSIENT, ABSORBING, contains="sum to 1")
    neg = counts.copy()
    neg[1, 1] = -1
    expect_raises(ValueError, credibility_matrix, neg, k, col, TRANSIENT, ABSORBING, contains="counts")
    expect_raises(ValueError, credibility_matrix, counts[:, :6], k, col, TRANSIENT, ABSORBING, contains="square")


def test_pipeline_variance_components_to_matrix() -> None:
    """buhlmann_straub -> credibility_factor -> collective_rows -> credibility_matrix, on simulated data."""
    rng = np.random.default_rng(31)
    n_classes, n_days, n_out = 4, 30, 3
    class_probs = np.array([[0.90, 0.07, 0.03], [0.80, 0.14, 0.06], [0.70, 0.20, 0.10], [0.85, 0.10, 0.05]])
    daily_exposure = np.array([400, 150, 60, 20])
    counts = np.zeros((n_classes, n_out))
    w, x, ids = [], [], []
    for c in range(n_classes):
        for _ in range(n_days):
            draw = rng.multinomial(daily_exposure[c], class_probs[c])
            counts[c] += draw
            w.append(daily_exposure[c])
            x.append(1.0 - draw[0] / daily_exposure[c])  # share that leaves outcome 0
            ids.append(c)
    res = buhlmann_straub(w, x, ids)
    assert not res.vhm_nonpositive and 0.0 < res.k < np.inf and np.all((res.z >= 0) & (res.z <= 1))
    assert res.z[0] > res.z[3]  # larger exposure, larger credibility
    emp = counts / counts.sum(axis=1, keepdims=True)
    row = collective_rows(emp, res.z, counts=counts)
    assert abs(row.sum() - 1.0) < 1e-12
    # One-origin-state "matrix": 3 states, state 0 transient, states 1 and 2 absorbing.
    cls_counts = np.zeros((3, 3))
    cls_counts[0] = counts[3]
    p = credibility_matrix(cls_counts, res.k, row[None, :], [0], [1, 2])
    assert abs(p[0].sum() - 1.0) < 1e-12 and np.array_equal(p[1:], np.eye(3)[1:])
    z_small = credibility_factor(counts[3].sum(), res.k)
    assert np.allclose(p[0], z_small * emp[3] + (1 - z_small) * row, atol=1e-12)


# ---------------------------------------------------------------------------
# Simulation sanity
# ---------------------------------------------------------------------------

def simulate_binomial_risks(
    rng: np.random.Generator, p_c: np.ndarray, n_periods: int, exposure: int
) -> BuhlmannStraubResult:
    ids = np.repeat(np.arange(len(p_c)), n_periods)
    probs = np.repeat(p_c, n_periods)
    x = rng.binomial(exposure, probs) / exposure
    w = np.full(len(ids), float(exposure))
    return buhlmann_straub(w, x, ids)


def test_simulation_different_means_gives_z_near_one() -> None:
    rng = np.random.default_rng(12345)
    n_risks, n_periods, exposure = 200, 12, 500
    p_c = rng.uniform(0.05, 0.50, size=n_risks)
    res = simulate_binomial_risks(rng, p_c, n_periods, exposure)
    assert not res.vhm_nonpositive
    # True VHM = Var(p) = 0.45^2 / 12; true EPV = E[p (1 - p)]. Sampling error is about 10% and 1%.
    true_vhm = float(np.var(p_c, ddof=1))
    true_epv = float(np.mean(p_c * (1 - p_c)))
    assert abs(res.vhm - true_vhm) < 0.3 * true_vhm, (res.vhm, true_vhm)
    assert abs(res.epv - true_epv) < 0.05 * true_epv, (res.epv, true_epv)
    # k = s2 / a ~ 12; each risk has w_c = 6000 -> Z ~ 0.998.
    assert res.k < 50.0, res.k
    assert np.all(res.z > 0.99), res.z.min()
    # Little exposure per risk -> visibly lower credibility, but still ordered by exposure.
    small = simulate_binomial_risks(rng, p_c, 3, 20)
    assert small.z.max() < res.z.min()


def test_simulation_identical_means_gives_vhm_near_zero() -> None:
    rng = np.random.default_rng(2718)
    n_rep = 300
    vhm = np.empty(n_rep)
    flagged = 0
    for r in range(n_rep):
        res = simulate_binomial_risks(rng, np.full(8, 0.2), 10, 100)
        vhm[r] = res.vhm
        flagged += int(res.vhm_nonpositive)
        if res.vhm_nonpositive:
            assert np.all(res.z == 0.0) and res.k == float("inf")
    # Unbiased: the average of the untruncated estimator is 0 within sampling error ...
    se = float(vhm.std(ddof=1) / np.sqrt(n_rep))
    assert abs(vhm.mean()) < 4 * se, (vhm.mean(), se)
    # ... and tiny next to the VHM of a heterogeneous portfolio (Var(p) ~ 0.017).
    assert abs(vhm.mean()) < 1e-3
    # Roughly half of the replicates give a <= 0 and hence full pooling.
    assert 0.25 < flagged / n_rep < 0.75, flagged / n_rep


def main() -> int:
    tests: Dict[str, Callable[[], None]] = {
        name: fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)
    }
    failures = 0
    for name, fn in tests.items():
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failing check
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
