"""R6 helper: refit the GARCH(1,1)-EVT of notebook 03 (Section 19) in memory and keep what the severity analysis needs.

The notebook is the single source of the model: ``run_prefix`` executes ``notebooks/py/03_evt_gpd_fitting.py`` up to Section
19.6 (the GARCH(1,1) QML fit, the POT/GPD fit of the standardised residuals, the conditional tail nodes), with only the
replicate counts of the two bootstraps that this analysis never reads (Section 12 ES bootstrap and the Anderson-Darling
tests of Sections 10 and 19.4) substituted down in memory. The notebook file is never modified.

The valuation instant is 00:00 UTC of t: the notebook's EVT window is the 730 losses dated t-730 ... t-1, so the fitted
model, the filtered volatilities and the residuals ``z`` use no candle dated t or later. The returned plain dictionaries
(arrays and floats, picklable) are cached in ``<output>/_cache`` so that the notebook prefix runs once.

``extract_garch_models`` returns ``{scenario_label: {asset: {...}}}`` with the scenario labels of the exports
(``baseline_mar2024`` / ``stress_aug2024``).
"""

from __future__ import annotations

import pickle
import sys
import time
import types
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402

from _nb import NOTEBOOKS_DIR, run_prefix  # noqa: E402

EVT_PY = NOTEBOOKS_DIR / "py" / "03_evt_gpd_fitting.py"
STOP_BEFORE = r"^# ### 19\.7 Estimation uncertainty"  # the prefix ends after 19.6 (conditional tail nodes)
BOOTSTRAP_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    ("N_BOOTSTRAP_ES: int = 1000", "N_BOOTSTRAP_ES: int = 40"),  # the ES bootstrap of Section 12 is not used here
    ("N_BOOTSTRAP_AD: int = 999", "N_BOOTSTRAP_AD: int = 19"),  # Anderson-Darling p-values of Sections 10 and 19.4: not used
)
SCENARIO_LABEL = {"baseline": "baseline_mar2024", "stress": "stress_aug2024"}
ASSETS = ("ETH", "BTC", "UNI", "LINK")
CACHE_NAME = "r6_garch_models.pkl"


def _extract(ns: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for scenario_key, label in SCENARIO_LABEL.items():
        out[label] = {}
        for asset in ASSETS:
            fit = ns["garch_fits"][scenario_key][asset]
            tail = ns["garch_tail_models"][scenario_key][asset]
            out[label][asset] = {
                "z_dates": np.asarray(fit.z.index.values, dtype="datetime64[ns]"),
                "z": fit.z.to_numpy(dtype=float),
                "mu_next": float(fit.mu_next),
                "sigma_next": float(fit.sigma_next),
                "params": {k: float(v) for k, v in fit.params.items()},  # estimation scale (percent), as in the export
                "persistence": float(fit.persistence),
                "u_z": float(tail.selection.threshold),
                "xi_z": float(tail.fit.xi),
                "b_z": float(tail.fit.sigma),
                "zeta_z": float(tail.zeta_u),
                "n_exc_z": int(tail.fit.n_exceedances),
                "nodes_notebook": np.asarray(ns["garch_tail_node_lookup"][(scenario_key, asset)], dtype=float),
                "valuation_date": str(ns["VALUATION_DATES"][scenario_key]),
            }
    return out


def extract_garch_models(cache_dir: Path, refresh: bool = False) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """GARCH-EVT objects of every scenario and asset, plus ``{"seconds", "from_cache"}``; cached on disk."""
    cache_file = cache_dir / CACHE_NAME
    if cache_file.exists() and not refresh and cache_file.stat().st_mtime >= EVT_PY.stat().st_mtime:
        with cache_file.open("rb") as handle:
            return pickle.load(handle), {"seconds": 0.0, "from_cache": True}
    started = time.perf_counter()
    # ``dataclasses`` looks the defining module up in ``sys.modules`` (``cls.__module__`` is the loader's ``__nb_prefix__``).
    sys.modules.setdefault("__nb_prefix__", types.ModuleType("__nb_prefix__"))
    try:
        ns = run_prefix(EVT_PY, STOP_BEFORE, BOOTSTRAP_SUBSTITUTIONS, None, cache_dir=None)
        models = _extract(ns)
    finally:
        sys.modules.pop("__nb_prefix__", None)
    seconds = time.perf_counter() - started
    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_file.open("wb") as handle:
        pickle.dump(models, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return models, {"seconds": seconds, "from_cache": False}


if __name__ == "__main__":
    from _nb import output_dir

    models, info = extract_garch_models(output_dir() / "_cache", refresh="--refresh" in sys.argv)
    print(f"GARCH-EVT models ready in {info['seconds']:.1f} s (cache: {info['from_cache']})")
    for label, by_asset in models.items():
        for asset, m in by_asset.items():
            print(label, asset, f"mu_next={m['mu_next']:.5f} sigma_next={m['sigma_next']:.5f} u_z={m['u_z']:.4f} xi_z={m['xi_z']:.4f} z_n={m['z'].size} last_z={m['z_dates'][-1]}")
