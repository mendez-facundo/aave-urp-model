"""Plain-assert checks for the calldata and the decoding of scripts/verify_hf_onchain.py (no network).

Run from the repository root with: venv/Scripts/python.exe tests/test_hf_onchain.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from eth_abi import encode  # noqa: E402

from verify_hf_onchain import SELECTOR, build_calldata, decode_account_data, rel_diff  # noqa: E402

USER = "0x00000000000000000000000000000000000000aB"


def test_selector() -> None:
    assert SELECTOR == "0xbf92857c", SELECTOR


def test_calldata() -> None:
    data = build_calldata(USER)
    assert data.startswith("0xbf92857c")
    assert len(data) == 2 + 8 + 64
    assert data.endswith("00" * 19 + "ab")


def test_decode_known_return() -> None:
    raw = "0x" + encode(
        ["uint256"] * 6,
        [1_000_00000000, 400_00000000, 300_00000000, 8250, 8000, 2_062_500_000_000_000_000],
    ).hex()
    assert len(raw) == 2 + 192 * 2
    out = decode_account_data(raw)
    assert out["collateral_usd"] == 1000.0 and out["debt_usd"] == 400.0
    assert out["available_borrows_usd"] == 300.0
    assert out["lt"] == 0.825 and out["ltv"] == 0.8
    assert abs(out["health_factor"] - 2.0625) < 1e-12


def test_decode_no_debt_and_bad_length() -> None:
    raw = "0x" + encode(["uint256"] * 6, [5, 0, 0, 8000, 7500, 2**256 - 1]).hex()
    assert decode_account_data(raw)["health_factor"] == float("inf")
    try:
        decode_account_data("0x" + "00" * 191)
    except ValueError:
        pass
    else:
        raise AssertionError("a short answer must be rejected")


def test_rel_diff() -> None:
    assert abs(rel_diff(1.001, 1.0) - 0.001) < 1e-12
    assert rel_diff(1.0, 0.0) != rel_diff(1.0, 0.0)  # NaN


def main() -> int:
    tests: Dict[str, Callable[[], None]] = {
        name: fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)
    }
    failures = 0
    for name, fn in tests.items():
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
