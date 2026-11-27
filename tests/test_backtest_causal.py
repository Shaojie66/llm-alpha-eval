"""Tests for exact spot accounting, execution delay, walk-forward alignment, and causality oracle."""

from __future__ import annotations

import numpy as np
import pytest

from alpha_eval.backtest import bar_returns, check_causal, log_growth, net_returns
from alpha_eval.contract import load_strategy_from_source
from alpha_eval.data import returns_to_ohlc
from alpha_eval.gates import EvalConfig, buy_and_hold, walk_forward


def test_position_earns_next_bar_and_pays_exact_turnover_fee() -> None:
    r = np.array([0.0, 0.10, -0.20, 0.30])
    pos = np.array([1.0, 0.0, 0.0, 0.0])  # buy at bar 0 close, sell at bar 1 close
    net = net_returns(pos, r, fee=0.01)
    assert np.allclose(net, [0.0, 0.99 * 1.10 - 1.0, -0.01, 0.0])


def test_integer_and_bool_positions_match_float_accounting() -> None:
    r = np.array([0.0, 0.1, -0.2, 0.3])
    want = net_returns(np.array([1.0, 0.0, 0.0, 0.0]), r)
    assert np.allclose(net_returns(np.array([1, 0, 0, 0], dtype=np.uint8), r), want)
    assert np.allclose(net_returns(np.array([True, False, False, False]), r), want)


def test_holding_pays_fee_only_on_entry_and_exit() -> None:
    close = np.array([100.0, 100.0, 120.0, 90.0, 150.0, 150.0])
    net = net_returns(np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0]), bar_returns(close), fee=0.01)
    assert np.isclose(np.exp(log_growth(net).sum()), 0.99 * (150.0 / 100.0) * 0.99)


def test_short_positions_are_rejected() -> None:
    with pytest.raises(ValueError, match="binary"):
        net_returns(np.array([0.0, -1.0]), np.zeros(2))


def test_always_long_walk_forward_matches_buy_and_hold() -> None:
    src = """
import numpy as np
import pandas as pd

NAME = "always_long"
THESIS = "Always invested control benchmark."
FAILS_WHEN = "Drops during bear markets."
GRID = {"n": [1, 2, 3]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    return np.ones(len(df), dtype=float)
"""
    spec = load_strategy_from_source(src)
    rng = np.random.default_rng(13)
    df = returns_to_ohlc(rng.normal(0.0, 0.01, 3000))
    cfg = EvalConfig(interval="1h", fee=0.001, workers=1)
    wf_net, _, _ = walk_forward(spec, df, 1500, cfg)
    assert np.array_equal(wf_net, buy_and_hold(df, 1500, fee=0.001))


def test_check_causal_catches_centered_window_and_full_sample_quantile() -> None:
    rng = np.random.default_rng(7)
    df = returns_to_ohlc(rng.normal(0.0, 0.01, 1200))

    centered_src = """
import numpy as np
import pandas as pd

NAME = "leaky_center"
THESIS = "Planted look-ahead trap using centered rolling window."
FAILS_WHEN = "Always invalid because it peeks into future bars."
GRID = {"n": [5, 10]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    m = df["close"].rolling(n, center=True, min_periods=1).mean()
    return (df["close"] > m).astype(float).to_numpy()
"""
    full_quantile_src = """
import numpy as np
import pandas as pd

NAME = "leaky_quantile"
THESIS = "Planted look-ahead trap using full-sample median volatility."
FAILS_WHEN = "Always invalid because median uses future volatility."
GRID = {"n": [12, 24]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    v = df["close"].pct_change().rolling(n).std()
    return (v < v.median()).astype(float).to_numpy()
"""
    clean_src = """
import numpy as np
import pandas as pd

NAME = "causal_clean"
THESIS = "Clean causal rolling breakout."
FAILS_WHEN = "Fails in chop."
GRID = {"n": [12, 24]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    m = df["close"].rolling(n, min_periods=n).mean()
    return (df["close"] > m).astype(float).fillna(0.0).to_numpy()
"""
    res_center = check_causal(load_strategy_from_source(centered_src), df, n_cuts=15, seed=0)
    res_quant = check_causal(load_strategy_from_source(full_quantile_src), df, n_cuts=15, seed=0)
    res_clean = check_causal(load_strategy_from_source(clean_src), df, n_cuts=15, seed=0)

    assert not res_center.passed
    assert not res_quant.passed
    assert res_clean.passed
