# Development sample

Small, reproducible subset of `data/01_raw/` for developing and testing the pipeline. All 91 days of each scenario window are kept; only the users are subsampled. Git-ignored (only `.gitkeep` is tracked). Full runs use the raw data.

## How it was built

Script: `scripts/make_dev_sample.py` (shared helpers in `scripts/raw_data_common.py`). Seed: `20240315` (`numpy.random.default_rng`); target: 300 users per scenario from strata 1-4, plus up to 90 `aux_class` users from stratum 5 (WBTC 30, AAVE 30, GOV 30). Re-running with the same raw data and seed gives the same sample.

Strata, in this order (a user is counted once; candidates are sorted before drawing):

1. `liquidated`: users with >= 1 liquidation in the window that appear in the positions, capped at 100. If there are more, users that are approximate A/B at some day are drawn first.
2. `repay_to_zero`: ~80 users, not liquidated, with a repay on day D, debt >= $100 at the D snapshot and < $1 (or absent) at the D+1 snapshot. Same A/B-first rule.
3. `profile_ab`: the rest, random among approximate A/B users (about one third from profile B when available, because B is much smaller than A).
4. `borrower`: random borrowers, only if the A/B pool runs out.
5. `aux_class`: auxiliary credibility classes, drawn last with the same generator, from the users that are never approximate A or B and are approximate holders of WBTC (`wbtc`), AAVE (`aave`) or the GOV tokens (`gov`: MKR, LDO, CRV, SNX, ENS, BAL, 1INCH, FXS, KNC, STG, RPL). A user flagged in several classes is drawn in the first one (WBTC, then AAVE, then GOV). Within a class, users with a liquidation come first, then random. A class with fewer candidates gives fewer users; its share is not reallocated.

Approximate A/B (diagnostic, not the thesis methodology): at least once in the window, >= 85% of the collateral (oracle USD, reserves enabled as collateral) in WETH/wstETH/rETH/cbETH/weETH/osETH/ETHx (A) or UNI+LINK (B), and stablecoin-only debt. HF uses the reserve LT, or the eMode category LT for eMode users and category assets.

Auxiliary flags (same rule, WBTC / AAVE / GOV tokens in place of ETH and UNI+LINK): `ever_wbtc`, `ever_aave`, `ever_gov`. The `aux_class` candidates have no A or B flag at any day.

Positions and events are filtered by user with a byte-exact line copy (same columns, text and CRLF line endings as the raw files). `protocol/` and `prices/` are copied unchanged. `thegraph_*/metadata.json` are the raw ones with the sample counts (`source_*` keep the originals). `<folder>/sample_users.csv` lists the users with their stratum, approximate profile and auxiliary flags, and the auxiliary class drawn (`aux_class`).

## Counts

| scenario | users | liquidated | repay_to_zero | profile_ab | borrower | aux_class | position rows | liquidation events | repay events | users/day (min-max) | ever A | ever B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_mar2024 | 390 | 100 | 80 | 120 | 0 | 90 | 61752 | 276 | 988 | 236-282 | 242 | 62 |
| stress_aug2024 | 390 | 100 | 80 | 120 | 0 | 90 | 66477 | 386 | 987 | 259-297 | 243 | 58 |

Auxiliary classes (`aux_class`). Flagged: never A or B, and flagged in the class at some day of the full window (a user can be in several classes). Available: not already in the sample (strata 1-4 or an earlier class) when the class is drawn. The classes are drawn in the order WBTC, AAVE, GOV.

| scenario | class | flagged in full raw data | available at draw | drawn | of which liquidated |
|---|---|---|---|---|---|
| baseline_mar2024 | wbtc | 1198 | 1198 | 30 | 24 |
| baseline_mar2024 | aave | 133 | 133 | 30 | 11 |
| baseline_mar2024 | gov | 214 | 214 | 30 | 16 |
| stress_aug2024 | wbtc | 1824 | 1824 | 30 | 30 |
| stress_aug2024 | aave | 248 | 248 | 30 | 12 |
| stress_aug2024 | gov | 285 | 284 | 30 | 30 |

Candidate pools in the full raw data:

| scenario | liquidated users in positions | repay-to-zero users | ever A (not B) | ever B | all borrowers |
|---|---|---|---|---|---|
| baseline_mar2024 | 350 | 2322 | 4995 | 498 | 10810 |
| stress_aug2024 | 1460 | 2679 | 7345 | 599 | 15958 |

## Caveats

- The sample is stratified, not representative: liquidated and repaid wallets are over-represented. Do not estimate frequencies (PD, state shares) from it.
- Entries and exits of the sampled users are real; the daily universe of the sample is not the daily universe of the market.
- The `aux_class` users let the WBTC, AAVE and GOV classes be exercised on the sample. Their class is the approximate flag above, not the thesis definition, and each class has few users.
- `scripts/check_raw_data.py --raw-dir data/sample` runs the structural checks on the sample.
