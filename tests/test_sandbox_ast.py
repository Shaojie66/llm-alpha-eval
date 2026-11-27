"""Tests for AST static sandbox, contract validation, and alpha-normalized AST fingerprinting."""

from __future__ import annotations

import pytest

from alpha_eval.contract import (
    ContractError,
    canonical_fingerprint,
    exact_fingerprint,
    load_strategy_from_source,
)

BASE_EMA = """
\"\"\"Reference dual EMA strategy.\"\"\"
import numpy as np
import pandas as pd

NAME = "ema_ref"
THESIS = "Captures medium-horizon trend persistence via fast/slow EMA crossover."
FAILS_WHEN = "Whipsaws in prolonged sideways markets under transaction costs."
GRID = {"fast": [5, 10, 15], "slow": [30, 60, 90]}

def valid(fast: int, slow: int) -> bool:
    return fast < slow

def signal(df: pd.DataFrame, fast: int, slow: int) -> np.ndarray:
    close_px = df["close"]
    fast_ema = close_px.ewm(span=fast, adjust=False).mean().to_numpy()
    slow_ema = close_px.ewm(span=slow, adjust=False).mean().to_numpy()
    pos = (fast_ema > slow_ema).astype(float)
    pos[:slow] = 0.0
    return pos
"""

RENAMED_EMA = """
import numpy as np
import pandas as pd

NAME = "totally_new_trend_v9"
THESIS = "Completely rewritten marketing description of a proprietary trend filter."
FAILS_WHEN = "Struggles during range-bound consolidations."
GRID = {"short_w": [5, 10, 15], "long_w": [30, 60, 90]}

def valid(short_w: int, long_w: int) -> bool:
    return short_w < long_w

def signal(df: pd.DataFrame, short_w: int, long_w: int) -> np.ndarray:
    px = df["close"]
    s_ma = px.ewm(span=short_w, adjust=False).mean().to_numpy()
    l_ma = px.ewm(span=long_w, adjust=False).mean().to_numpy()
    out = (s_ma > l_ma).astype(float)
    out[:long_w] = 0.0
    return out
"""


def test_canonical_fingerprint_catches_variable_and_grid_renaming() -> None:
    # Exact fingerprint differs when variable/grid names change, but canonical AST hash matches.
    assert exact_fingerprint(BASE_EMA) != exact_fingerprint(RENAMED_EMA)
    assert canonical_fingerprint(BASE_EMA) == canonical_fingerprint(RENAMED_EMA)

    # Flipping directional logic changes both fingerprints.
    inverted = BASE_EMA.replace("fast_ema > slow_ema", "fast_ema < slow_ema")
    assert canonical_fingerprint(BASE_EMA) != canonical_fingerprint(inverted)


def test_ast_sandbox_blocks_unsafe_imports_and_dunder_escapes() -> None:
    bad_import = "import os\n" + BASE_EMA
    with pytest.raises(ContractError) as exc_info:
        load_strategy_from_source(bad_import)
    assert exc_info.value.category == "ast_unsafe"

    dunder_escape = BASE_EMA.replace("return pos", "x = ().__class__.__bases__\n    return pos")
    with pytest.raises(ContractError) as exc_info2:
        load_strategy_from_source(dunder_escape)
    assert exc_info2.value.category == "ast_unsafe"


def test_ast_sandbox_blocks_hardcoded_calendar_year_cheating() -> None:
    cheater = BASE_EMA.replace("pos[:slow] = 0.0", "pos[df.index.year == 2022] = 0.0")
    with pytest.raises(ContractError) as exc_info:
        load_strategy_from_source(cheater)
    assert exc_info.value.category == "temporal_contamination"


def test_static_leak_tagger_identifies_common_lookahead_idioms() -> None:
    leaky = BASE_EMA.replace(
        "close_px.ewm(span=fast, adjust=False).mean()",
        "close_px.rolling(fast, center=True, min_periods=1).mean()",
    )
    spec = load_strategy_from_source(leaky)
    assert "rolling_center_true" in spec.static_leak_tags
