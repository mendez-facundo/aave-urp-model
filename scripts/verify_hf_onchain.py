"""Pilot check: reconstructed Health Factor versus ``Pool.getUserAccountData`` at the valuation block t.

For a seeded, state-stratified sample of valuation-cohort wallets (profiles A and B, both scenarios) the script reads the
reconstructed HF, collateral and debt at t from ``data/02_interim/markov_wallet_cohorts_not_for_prod.csv`` and compares
them with the protocol answer at the valuation block of ``data/01_raw/<scenario>/protocol/daily_blocks.csv``.
Only information dated at or before t is read (``oot_outcome`` and the other post-t columns are never loaded).

Output: ``data/02_interim/hf_onchain_check_not_for_prod.csv`` (wallets identified by a short index, never by address).
Run from the repository root: ``venv/Scripts/python.exe scripts/verify_hf_onchain.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from eth_abi import decode, encode  # noqa: E402
from eth_utils import function_signature_to_4byte_selector  # noqa: E402

from src.utils.rpc import RpcClient  # noqa: E402

POOL_ADDRESS = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"  # Aave v3 Ethereum Pool (proxy)
GET_USER_ACCOUNT_DATA = "getUserAccountData(address)"
SELECTOR = "0x" + function_signature_to_4byte_selector(GET_USER_ACCOUNT_DATA).hex()  # 0xbf92857c
RETURN_TYPES = ["uint256"] * 6
BASE_DECIMALS = 10**8  # USD base currency of the Aave oracle
HF_DECIMALS = 10**18
UINT256_MAX = 2**256 - 1

SCENARIOS = {"baseline_mar2024": "2024-03-15", "stress_aug2024": "2024-08-05"}
PROFILES = ("A", "B")
SAMPLE_PER_CELL = 20
MAX_S7 = 3
STRATA = ("S2", "S3", "S4", "S5")  # S6 (all) and S7 (up to MAX_S7) are taken first
SEED = 20241128
TOLERANCE = 1e-3  # 0.1%
BATCH_SIZE = 20

COHORT_PATH = REPO_ROOT / "data" / "02_interim" / "markov_wallet_cohorts_not_for_prod.csv"
OUTPUT_PATH = REPO_ROOT / "data" / "02_interim" / "hf_onchain_check_not_for_prod.csv"
COHORT_COLUMNS = [  # nothing dated after t: no oot_*, event or final-state columns
    "scenario", "profile", "user_id", "cohort", "date", "state", "health_factor",
    "total_debt_usd", "total_collateral_usd",
]


def repo_relative(path: Path) -> str:
    """Path relative to the repository root, for messages."""
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else Path(path).as_posix()


def build_calldata(user: str) -> str:
    """ABI-encoded calldata of ``getUserAccountData(address)`` for ``user`` (0x-prefixed)."""
    return SELECTOR + encode(["address"], [user]).hex()


def decode_account_data(raw: str) -> dict[str, float]:
    """Decode the 192-byte answer of ``getUserAccountData`` (six uint256).

    Returns collateral and debt in USD, LT and LTV as fractions, and the HF (``inf`` when the debt is zero, as the
    protocol returns 2**256 - 1).
    """
    payload = bytes.fromhex(raw[2:] if raw.startswith("0x") else raw)
    if len(payload) != 192:
        raise ValueError(f"Expected 192 bytes, got {len(payload)}.")
    collateral, debt, available, lt_bps, ltv_bps, hf = decode(RETURN_TYPES, payload)
    return {
        "collateral_usd": collateral / BASE_DECIMALS,
        "debt_usd": debt / BASE_DECIMALS,
        "available_borrows_usd": available / BASE_DECIMALS,
        "lt": lt_bps / 1e4,
        "ltv": ltv_bps / 1e4,
        "health_factor": float("inf") if hf == UINT256_MAX else hf / HF_DECIMALS,
    }


def valuation_blocks() -> dict[str, int]:
    """Valuation block of each scenario (first block at or after 00:00 UTC of t)."""
    blocks = {}
    for scenario, day in SCENARIOS.items():
        frame = pd.read_csv(REPO_ROOT / "data" / "01_raw" / scenario / "protocol" / "daily_blocks.csv")
        blocks[scenario] = int(frame.loc[frame["date"] == day, "block"].iloc[0])
    return blocks


def stratified_sample(cell: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """All S6, up to ``MAX_S7`` S7, and the rest spread evenly over S2-S5 (capped by availability)."""
    parts = [cell[cell["state"] == "S6"]]
    s7 = cell[cell["state"] == "S7"]
    parts.append(s7.sample(n=min(MAX_S7, len(s7)), random_state=int(rng.integers(2**31))))
    remaining = SAMPLE_PER_CELL - sum(len(p) for p in parts)
    pools = {s: cell[cell["state"] == s] for s in STRATA}
    take = {s: 0 for s in STRATA}
    while remaining > 0 and any(take[s] < len(pools[s]) for s in STRATA):
        for s in STRATA:
            if remaining > 0 and take[s] < len(pools[s]):
                take[s] += 1
                remaining -= 1
    for s in STRATA:
        if take[s]:
            parts.append(pools[s].sample(n=take[s], random_state=int(rng.integers(2**31))))
    return pd.concat(parts)


def rel_diff(rebuilt: float, onchain: float) -> float:
    """(rebuilt - onchain) / onchain, NaN when the on-chain value is zero or infinite."""
    if not np.isfinite(onchain) or onchain == 0 or not np.isfinite(rebuilt):
        return float("nan")
    return (rebuilt - onchain) / onchain


def main() -> int:
    cohort = pd.read_csv(COHORT_PATH, usecols=COHORT_COLUMNS)
    blocks = valuation_blocks()
    rng = np.random.default_rng(SEED)
    samples = []
    for scenario, day in SCENARIOS.items():
        for profile in PROFILES:
            cell = cohort[(cohort["scenario"] == scenario) & (cohort["profile"] == profile)
                          & (cohort["date"] == day) & (cohort["cohort"] == "valuation")]
            chosen = stratified_sample(cell, rng).copy()
            chosen["block"] = blocks[scenario]
            samples.append(chosen)
    sample = pd.concat(samples, ignore_index=True)
    sample["wallet_id"] = [f"w{i:03d}" for i in range(len(sample))]

    client = RpcClient()
    rows = []
    n_calls = 0
    try:
        for block, group in sample.groupby("block"):
            group = group.reset_index(drop=True)
            for start in range(0, len(group), BATCH_SIZE):
                chunk = group.iloc[start:start + BATCH_SIZE]
                requests = [("eth_call", [{"to": POOL_ADDRESS, "data": build_calldata(u)}, hex(int(block))])
                            for u in chunk["user_id"]]
                results = client.batch_call(requests)
                n_calls += len(requests)
                for (_, wallet), raw in zip(chunk.iterrows(), results):
                    on = decode_account_data(raw)
                    rows.append({
                        "scenario": wallet["scenario"], "profile": wallet["profile"], "state_t": wallet["state"],
                        "wallet_id": wallet["wallet_id"], "block": int(block),
                        "hf_rebuilt": wallet["health_factor"], "hf_onchain": on["health_factor"],
                        "collateral_rebuilt_usd": wallet["total_collateral_usd"],
                        "collateral_onchain_usd": on["collateral_usd"],
                        "debt_rebuilt_usd": wallet["total_debt_usd"], "debt_onchain_usd": on["debt_usd"],
                        "lt_onchain": on["lt"], "ltv_onchain": on["ltv"],
                        "hf_rel_diff": rel_diff(wallet["health_factor"], on["health_factor"]),
                        "collateral_rel_diff": rel_diff(wallet["total_collateral_usd"], on["collateral_usd"]),
                        "debt_rel_diff": rel_diff(wallet["total_debt_usd"], on["debt_usd"]),
                    })
    finally:
        client.close()

    result = pd.DataFrame(rows)
    result["note"] = ""
    result.loc[result["hf_rel_diff"].abs() >= TOLERANCE, "note"] = "HF deviation >= 0.1%"
    result.to_csv(OUTPUT_PATH, index=False)

    print(f"eth_call requests: {n_calls}")
    print(f"Written: {repo_relative(OUTPUT_PATH)} ({len(result)} rows)")
    summary = result.groupby(["scenario", "profile"]).agg(
        n=("hf_rel_diff", "size"),
        median_abs_hf_diff=("hf_rel_diff", lambda s: s.abs().median()),
        max_abs_hf_diff=("hf_rel_diff", lambda s: s.abs().max()),
        n_below_0_1pct=("hf_rel_diff", lambda s: int((s.abs() < TOLERANCE).sum())),
    )
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
