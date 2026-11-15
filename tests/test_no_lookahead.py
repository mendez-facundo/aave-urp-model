"""Static look-ahead guard for the notebooks (plain asserts, run directly, no pytest needed).

Run from the repository root with: venv/Scripts/python.exe tests/test_no_lookahead.py

The days (t, t+30] are the protected out-of-time stretch. The sections added in November 2026 must not read it, so the
two tokens that carry it (``oot_outcome`` and ``oot_event_date``) may only appear in an explicit whitelist of sections of
the jupytext sources of notebooks 02, 03 and 04. Each file is split into sections by numbered heading (levels 1 to 3:
``# # Part ...``, ``# ## 18. ...``, ``# ### 17.7 ...``; headings inside code cells are ignored) and the whitelist is keyed
by section number, never by line number. A self-check asserts that the parser still finds the sections that must stay
free of the tokens, so a renamed heading cannot make the test vacuous.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_PY = ROOT / "notebooks" / "py"
TOKENS = ("oot_outcome", "oot_event_date")

# Sections where the tokens may appear (section key -> reason).
WHITELIST: dict[str, dict[str, str]] = {
    "02_markov_calibration.py": {
        "0": "purpose and conventions: describes what the export records for the out-of-time backtest",
        "18": "export of the wallet cohorts: builds the outcome columns (Section 18 only; nothing earlier or later reads them)",
    },
    "03_evt_gpd_fitting.py": {},
    "04_ecl_urp_results.py": {
        "1": "loader: the list of columns read from the notebook 02 export",
    },
}

# Sections that must exist in each file and must stay free of the tokens (a missing key fails the self-check).
MUST_STAY_FREE: dict[str, list[str]] = {
    "02_markov_calibration.py": ["2.6", "6.1", "9.3", "9.4", "9.5", "9.6", "17.5", "17.6", "17.7", "17.8"],
    "03_evt_gpd_fitting.py": ["19.8.1", "19.10", "19.11"],
    "04_ecl_urp_results.py": ["5", "Part 2", "6.2", "7.2", "8.4", "8.5", "A.9", "A.10", "A.11", "A.12"],
}

HEADING = re.compile(r"^# (#{1,3}) (.+)$")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s|$)")
APPENDIX_ITEM = re.compile(r"^(A\.\d+)(?:\s|$)")
PART = re.compile(r"^(Part \w+)\b")


def section_key(title: str) -> str:
    """Key of a heading title: ``17.7``, ``A.9``, ``Part 2``, ``Appendix`` or ``title`` (the notebook title)."""
    for pattern in (NUMBERED, APPENDIX_ITEM, PART):
        match = pattern.match(title)
        if match:
            return match.group(1)
    return "Appendix" if title.startswith("Appendix") else "title"


def split_sections(text: str) -> dict[str, list[tuple[int, str]]]:
    """Map section key -> its (line number, line) pairs. The text before any heading belongs to ``preamble``."""
    sections: dict[str, list[tuple[int, str]]] = {"preamble": []}
    current = "preamble"
    in_markdown = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith("# %%"):
            in_markdown = "[markdown]" in line
        elif in_markdown:
            match = HEADING.match(line)
            if match:
                current = section_key(match.group(2))
                sections.setdefault(current, [])
        sections.setdefault(current, []).append((number, line))
    return sections


def occurrences(text: str) -> dict[str, list[int]]:
    """Section key -> line numbers where a protected token appears (only sections with a hit)."""
    found: dict[str, list[int]] = {}
    for key, lines in split_sections(text).items():
        hits = [number for number, line in lines if any(token in line for token in TOKENS)]
        if hits:
            found[key] = hits
    return found


def test_parser_finds_the_protected_sections() -> None:
    for name, keys in MUST_STAY_FREE.items():
        sections = split_sections((NOTEBOOKS_PY / name).read_text(encoding="utf-8"))
        missing = [key for key in keys if key not in sections]
        assert not missing, f"{name}: sections not found by the parser (renamed heading?): {missing}"
        empty = [key for key in keys if len(sections[key]) < 3]
        assert not empty, f"{name}: sections with almost no content (parser broken?): {empty}"
        whitelisted = set(WHITELIST[name]) & set(keys)
        assert not whitelisted, f"{name}: protected sections are whitelisted: {sorted(whitelisted)}"


def test_whitelisted_sections_exist() -> None:
    for name, allowed in WHITELIST.items():
        sections = split_sections((NOTEBOOKS_PY / name).read_text(encoding="utf-8"))
        missing = [key for key in allowed if key not in sections]
        assert not missing, f"{name}: whitelisted sections not found: {missing}"


def test_tokens_only_in_whitelisted_sections() -> None:
    problems = []
    for name, allowed in WHITELIST.items():
        found = occurrences((NOTEBOOKS_PY / name).read_text(encoding="utf-8"))
        for key, lines in found.items():
            if key not in allowed:
                problems.append(f"{name}: Section {key} uses {'/'.join(TOKENS)} at lines {lines}")
    assert not problems, "look-ahead tokens outside the whitelist:\n  " + "\n  ".join(problems)


def test_parser_on_synthetic_text() -> None:
    text = "\n".join(
        [
            "# %% [markdown]",
            "# # Part A. Inputs",
            "# ## 2. Raw",
            "# ### 2.6 Timeline",
            "# uses oot_outcome",
            "# %%",
            "# ### 9.9 comment inside code",
            "x = 1  # oot_event_date",
            "# %% [markdown]",
            "# ### A.9 Appendix item",
        ]
    )
    assert {key for key in split_sections(text)} == {"preamble", "Part A", "2", "2.6", "A.9"}
    assert occurrences(text) == {"2.6": [5, 8]}


def run_all() -> int:
    for name, func in [
        ("parser on synthetic text", test_parser_on_synthetic_text),
        ("parser finds the protected sections", test_parser_finds_the_protected_sections),
        ("whitelisted sections exist", test_whitelisted_sections_exist),
        ("tokens only in whitelisted sections", test_tokens_only_in_whitelisted_sections),
    ]:
        func()
        print(f"ok  {name}")
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
