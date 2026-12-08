# User Risk Premium Model

**Stochastic Expected Credit Loss engine to calibrate the Aave v4 User Risk Premium, built on discrete-time Markov chains (PD) and extreme value theory (LGD).**

Actuarial thesis, Universidad de Buenos Aires (UBA).

## Overview

Aave v4 moves to a Hub & Spoke architecture in which a **User Risk Premium (URP)** prices each borrower's risk and funds the Liquidity Hub's reserves against bad debt. Today the risk parameters behind that pricing come from static, high-latency DAO governance votes: they penalise safe collateral in calm markets and undercapitalise the protocol under stress.

This repository implements an Expected Credit Loss (ECL) engine that replaces the static heuristic with a continuous, risk-based actuarial measure:

```text
ECL = EAD x PD x LGD   ->   User Risk Premium
```

| Component | Estimated with | Question it answers |
| --------- | -------------- | ------------------- |
| **EAD** | Debt of each wallet, valued at the Aave oracle price | How much is exposed? |
| **PD** | Discrete-time Markov chain over daily Health Factor states | How likely is a first arrival at a liquidation event within 30 days? |
| **LGD** | Extreme value theory on collateral log-losses (POT/GPD, GARCH-EVT, Expected Shortfall) | How severe is the loss under a conservative tail scenario if the event happens? |

The exercise follows the actuarial logic of frequency (PD) and severity (LGD). It is not an IFRS 9 implementation nor an accounting validation: there are no stages and no SICR, and nothing here is a provision or a statement about bad debt.

The output `ECL/EAD` is a **30-day loss rate**. The URP is a later application of it: the 30-day rate is not annualised into a premium in the current notebooks. The premium is treated here as the output that the methodology would produce on v3 data: Aave v3 on Ethereum is the observable analogue of the v4 Hub.

Results are stated as testable hypotheses, not as conclusions:

- **H1.** Stress raises the PD and the modelled loss.
- **H2.** A riskier collateral does not necessarily imply a larger modelled residual loss under the observed collateral parameters.

## Methodology

### Probability of default: Markov chain on Health Factor states

Each wallet-day is mapped to one of seven states.

| State | Definition | Type |
| ----- | ---------- | ---- |
| **S1** | Repayment observed on-chain: a `repay` event after which the debt is at most USD 1 in the next snapshot | Absorbing |
| **S2** | HF > 2.0 | Transient |
| **S3** | 1.5 < HF <= 2.0 | Transient |
| **S4** | 1.25 < HF <= 1.5 | Transient |
| **S5** | 1.10 <= HF <= 1.25 | Transient |
| **S6** | 1.0 < HF < 1.10 | Transient |
| **S7** | Composite event, "liquidation or eligibility for liquidation": HF <= 1 in the daily snapshot, or an on-chain `liquidationCall` on the wallet in the interval | Absorbing |

- S1 and S7 are absorbing by convention. The PD is the probability of the **first arrival** at S7 within 30 days (the S7 column of **P^30**). It is not the probability of bad debt. **Right-censoring** applies only to wallets whose outcome is not observed: the window ends, or the wallet leaves the profile filter while it still has debt.
- Timing: snapshots are taken at 00:00 UTC and an event dated `d` belongs to the transition `d -> d+1`. The events of the valuation day itself are out of the calibration. Transitions are never counted across unobserved days (no forward-fill).
- Calibration window `[t-30, t]`. Its length is selected out of sample among W in {5, 7, 10, 14, 21, 30} days by the one-day-ahead log score with a one-standard-error rule (W* = 30). The raw window is `[t-60, t+30]`; the interval `(t, t+30]` is reserved as the final out-of-time test and is not used for any selection.
- Sparse profile B: Buhlmann-Straub credibility across five collateral classes (A, B and the auxiliary WBTC, AAVE and GOV classes). Two estimators are reported side by side and neither is selected: a common `k` taken from an out-of-sample grid (`k = 3000`), and wallets as periods (a `k` per row).
- Uncertainty: wallet-level bootstrap intervals, and a date-block bootstrap (blocks of 1, 3 and 5 days) as a sensitivity. In stress the date-block interval is roughly ten times wider.
- Diagnostics: event-specific scores for S7 and S1, a 30-day calibration from the origin `t-30`, the follow-up of the day-1 cohort outside the profile filter, and a description of the partial liquidations before `t`. Sensitivities to the HF cut-offs and to the minimum-debt filter.

### Loss given default: EVT on collateral returns

- Daily log-losses of each collateral asset are modelled with **Peaks-Over-Threshold**: a Generalized Pareto Distribution fitted on a 730-day window that ends at the candle of `t-1`, with threshold diagnostics, Q-Q plots and a bootstrap confidence interval.
- The price shock is the tail-averaged price decline `E[1 - exp(-X) | X > VaR]` at 99% on log-losses `X` (Jensen). Shocks are **comonotonic** across assets (all collateral falls at once, each asset with its own shock). LSTs take the ETH shock and stablecoin parity is kept.
- The LGD uses the real liquidation threshold (LT) and liquidation bonus (LB) of each reserve:

  ```text
  LGD_w = max(0, 1 - (HF_entry / LT_w) * sum_k s_k (1 - shock_k) / (1 + LB_w))
  ```

  where `s_k` is the share of collateral asset `k` in wallet `w`.
- Three alternatives are compared. **LGD1** (reference) plugs the ES 99% price shock into the formula above. **LGD2** is the LGD averaged over the unconditional 99% tail (the ES of the loss). **LGD3**, the main specification, is the same average over the conditional tail of a GARCH(1,1)-EVT model (McNeil and Frey). **LGD3-tau** weights the daily LGD by the time to first arrival.
- The LGD is a **conservative tail severity**, a "recovery shortfall under a stylised liquidation": one liquidation of the whole position, at the shocked prices, from HF = 1, seen from the liquidity providers of the debt reserve. It is not the expected loss conditional on liquidation.
- Checks and sensitivities: a backtest of the one-day VaR, an exceedance-residual test of the ES, sensitivity to the GPD shape, an asymmetric (GJR) variance for UNI, and a counterfactual with common collateral parameters for both profiles.

### Validation

1. In-sample backtest on the day-1 cohort: expected liquidations (sum of `n_i * PD_i`) against observed entries to S7. In stress the model overpredicts liquidations by about a factor of two: the homogeneous chain turns clustered events into a constant daily rate.
2. Out-of-time test: the portfolio at `t` against the events observed in `(t, t+30]`. Pending.
3. Blind application on the full set of indebted wallets at block `t` from an archive RPC (Alchemy), classified by profile with the on-chain data. Pending.

4. Reconstructed Health Factor against the protocol: `scripts/verify_hf_onchain.py` compares the HF rebuilt from the subgraph with `Pool.getUserAccountData` at the valuation block (308 of 311 wallets within 0.1%).

The methodological decisions are recorded in an internal decision log that is not part of the public repository; the notebooks state each decision they rely on, with its date.

## Scenarios and profiles

Each scenario is a valuation date `t`. Daily data use the first block at or after 00:00 UTC of each date.

| Scenario | Folder | Valuation date `t` | Block at `t` | Role |
| -------- | ------ | ------------------ | ------------ | ---- |
| **Baseline** | `baseline_mar2024` | 2024-03-15 | `19,436,645` | Benign collateral and funding regime |
| **Stress** | `stress_aug2024` | 2024-08-05 | `20,458,638` | Stressed collateral regime for the downturn LGD |

Wallets are segmented into two profiles, both with **stablecoin debt only**:

| Profile | Collateral composition |
| ------- | ---------------------- |
| **A** | At least 85% ETH or liquid staking tokens (LSTs) |
| **B** | At least 85% UNI + LINK |

## Data pipeline

All extractors live in `src/extraction/` and write under `data/01_raw/<scenario>/`. Each scenario window runs from `t-60` to `t+30` days, one snapshot per UTC day.

| Source | Extractor | Output |
| ------ | --------- | ------ |
| **The Graph**, Aave v3 Ethereum subgraph, queried with block time-travel (`block: {number: B}`) | `aave_graph_agent.py` | `thegraph_daily/` (positions per day), `thegraph_events/` (`liquidationCall` and `repay` events), `protocol/` (reserve parameters incl. LT, LB, LTV and eMode, plus `daily_blocks.csv`) |
| **Aave oracle** on chain, `AaveOracle.getAssetsPrices` at each daily block through JSON-RPC | `aave_oracle_agent.py` | `prices/aave_oracle_daily.csv` (stablecoins and LSTs at their oracle price) |
| **Binance** daily klines since 2020 (730-day estimation window, longer history for the VaR backtest) | `binance_agent.py` | `prices/binance_daily.csv` (input of the EVT notebook) |

Balances are rebuilt from the scaled balances and the liquidity and borrow indices at each block, because the subgraph's `current*` fields are frozen at each user's last own event. Positions are valued at the Aave oracle price, which is the price the protocol itself uses to liquidate. Binance prices are used only for EVT.

`aave_rpc_agent.py` and `extract_active_wallets.py` are the earlier Alchemy snapshot tools. They are kept for reference and will be rewritten (Multicall3) for the blind application.

## Repository structure

Folders marked `(git-ignored)` are materialised locally and not versioned.

```text
.
├── data/                                  (git-ignored contents)
│   ├── 01_raw/
│   │   ├── baseline_mar2024/
│   │   │   ├── thegraph_daily/            # positions_<date>.csv.gz + metadata.json
│   │   │   ├── thegraph_events/           # liquidation_calls.csv, repays.csv
│   │   │   ├── protocol/                  # reserve_params_daily, emode_categories_daily, daily_blocks
│   │   │   └── prices/                    # aave_oracle_daily.csv, binance_daily.csv
│   │   └── stress_aug2024/                # same layout
│   ├── 02_interim/                        # notebook exports (*_not_for_prod.csv)
│   │   ├── _baseline/                     # copy of the exports used by the regression check
│   │   └── _legacy/                       # superseded outputs and earlier baselines
│   ├── 03_processed/                      # reserved for the production pipeline
│   └── sample/                            # small stratified dev sample (see data/sample/README.md)
├── notebooks/
│   ├── 01_eda_market_data.ipynb           # EDA of prices and liquidations, market regime indicators
│   ├── 02_markov_calibration.ipynb        # Markov calibration (PD)
│   ├── 03_evt_gpd_fitting.ipynb           # EVT, GARCH-EVT and backtests (LGD inputs)
│   ├── 04_ecl_urp_results.ipynb           # integrated ECL tables, in-sample backtest, sensitivities
│   └── py/                                # jupytext py:percent pairs of the notebooks
├── scripts/
│   ├── check_raw_data.py                  # structural checks of the raw data
│   ├── make_dev_sample.py                 # builds data/sample/
│   ├── raw_data_common.py                 # helpers shared by the two scripts above
│   ├── compare_exports.py                 # regression check of the exports against data/02_interim/_baseline/
│   ├── check_notebooks.py                 # pairs in sync, executed in order, no error outputs, no warnings, no absolute paths
│   └── verify_hf_onchain.py               # reconstructed Health Factor against Pool.getUserAccountData
├── src/
│   ├── extraction/                        # data agents (see Data pipeline)
│   ├── processing/                        # empty placeholders, by design (see Status)
│   └── utils/
│       ├── blocks.py                      # UTC date -> Ethereum block
│       ├── rpc.py                         # requests-based JSON-RPC client (web3 not required)
│       ├── protocol_params.py             # single source of reserve parameters (LT, LB, LTV, eMode)
│       ├── credibility.py                 # Buhlmann-Straub estimators
│       └── stats_compat.py                # fallback when scipy.stats cannot be imported
├── tests/                                 # plain-assert tests, run directly with Python (no pytest)
│   └── _nb.py                             # loads definitions from the notebook sources, so their pure functions are tested without running the notebooks
├── .env.example
├── requirements.txt
└── README.md
```

## Reproducing the results

### Prerequisites

- **Python 3.14** (developed and tested with 3.14.2 on Windows; `requirements.txt` pins the full environment, and the Windows-only packages carry a platform marker).
- A **The Graph** API key (`GRAPH_API_KEY`).
- An **archive-capable Ethereum JSON-RPC endpoint**, for example Alchemy (`ALCHEMY_RPC_URL`). Historical `eth_call` fails on a non-archive node.

### 1. Environment

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Secrets

Copy `.env.example` to `.env` (never commit it) and fill in both values. The agents load it through `python-dotenv`.

```env
GRAPH_API_KEY=<your The Graph API key>
ALCHEMY_RPC_URL=https://eth-mainnet.g.alchemy.com/v2/<your API key>
```

### 3. Extract the raw data

Run from the repository root. `--scenario` accepts `baseline`, `stress` or `all` (the default). The Graph and oracle agents are resumable: re-running the same command skips the days already on disk.

```bash
python src/extraction/aave_graph_agent.py  --scenario baseline
python src/extraction/aave_oracle_agent.py --scenario baseline
python src/extraction/binance_agent.py
```

### 4. Check the raw data

```bash
python scripts/check_raw_data.py
```

Verifies that dates and blocks agree across files, that every position has an oracle price and reserve parameters, that the universe changes from day to day, and that events fall inside the window.

### 5. Run the notebooks in order

```bash
jupyter lab
```

1. `01_eda_market_data.ipynb`
2. `02_markov_calibration.ipynb`
3. `03_evt_gpd_fitting.ipynb`
4. `04_ecl_urp_results.ipynb`

The notebooks are paired with `notebooks/py/*.py` (jupytext, `py:percent`). Edit the `.py` file and run `python -m jupytext --sync notebooks/<name>.ipynb` to update the notebook. Exports go to `data/02_interim/*_not_for_prod.csv`.

### 6. Check the exports and the notebooks

```bash
python scripts/compare_exports.py
python scripts/check_notebooks.py
```

`compare_exports.py` compares the exports of the run against `data/02_interim/_baseline/`. `check_notebooks.py` verifies that each notebook is in sync with its `.py` pair, that the notebooks were executed in order, and that they hold no error outputs, no warnings and no absolute paths.

### Development on the sample

`python scripts/make_dev_sample.py` builds a small stratified sample in `data/sample/` from the raw data. To run notebook 02 on it, set `MARKOV_RAW_DATA_DIR=../data/sample`. Its exports are written under `data/sample/02_interim/`, so they cannot be confused with a full run. The other notebooks read the same kind of variables: `ECL_RAW_DATA_DIR` (notebooks 01 and 04, raw data), `ECL_INTERIM_DATA_DIR` (notebooks 01 and 04, exports) and `EVT_INTERIM_DATA_DIR` (notebook 03, exports); set them to `../data/sample` and `../data/sample/02_interim`. No figure from a sample run is an estimate.

### Tests

The tests use plain `assert` statements and run directly, without pytest. Run every test file:

```bash
for f in tests/test_*.py; do python "$f" || break; done
```

## Status and roadmap

**Done**

- Data pipeline re-extracted with block time-travel, Aave oracle prices and on-chain events. It replaces the first panel, which was invalid: queries without block time-travel returned 2026 balances instead of the 2024 state.
- Notebook 01: market regime indicators before each valuation date (liquidations and conditional volatility).
- Notebook 02: the Markov chain, the out-of-sample selection of the calibration window, Buhlmann-Straub credibility for the sparse profile and the diagnostics, an empirical frequency benchmark fixed in advance and the counts per profile.
- Notebook 03: EVT/GPD fits, GARCH-EVT, and the backtests of the VaR and the ES.
- Notebook 04: integrated ECL tables per scenario and profile with both credibility estimators and LGD1 to LGD3, the market risk of each profile, the in-sample backtest and the sensitivities.
- The reconstructed Health Factor checked against the protocol (`scripts/verify_hf_onchain.py`).

**Pending**

- More valuation dates before `t`, to choose between the two credibility estimators.
- Out-of-time test on `(t, t+30]`.
- An alternative to the homogeneous chain in stress, if required.
- Blind application on Alchemy data (rewrite of the RPC snapshot with Multicall3).
- Production pipeline in `src/processing/`, built once the methodology is final (the module files are intentionally empty until then).
- The URP application.

## Documentation

- [`data/sample/README.md`](data/sample/README.md): how the development sample is built.
