# scripts/revision_nov

Stand-alone analyses of the November 2026 review. They were written and run against the notebooks at commit `d59b933`, without editing them: `_nb.py` executes a prefix of a `notebooks/py/*.py` file in memory, with string substitutions, and each `r<N>_*.py` script computes one task and writes to `data/02_interim/revision_nov/`.

**Status: superseded.** Since commit `f7b0429` the same analyses live inside the notebooks, and the full run of 2026-11-14 reproduces these outputs. The scripts depend on section markers and source lines of the old notebooks, so most of them no longer run against the current ones. They are kept as the record of how the review figures were first obtained; to re-run one, check out `d59b933`.

| Script | Task | Now in |
|---|---|---|
| `r1_aux_leakage.py` | No look-ahead in the credibility collective | notebook 02, Section 6.1 |
| `r2_timeline.py` | Valuation timeline and reconciliation of the S7 counts | notebook 02, Sections 2.6 and 9.3 |
| `r3_s7_composition.py` | Composition of the S7 event | notebook 02, Section 9.3 |
| `r5_credibility_parallel.py` | Both credibility estimators through the whole chain | notebook 04, Sections 4.2, 7 and 8 |
| `r6_*.py` | Severity conditional on liquidation (exploratory) | notebook 02, Section 9.4; notebook 03, Section 19.10; notebook 04, Appendix A.10 |
| `r7_small_fixes.py` | LGD3-tau, per-asset bonus, EAD x PD weighted LGD, S7 wallets apart | notebook 04, Sections 7, 8.4 and Appendix A.9 |

Tests: `tests/test_revision_nov*.py` cover the pure functions of these scripts and still pass.
