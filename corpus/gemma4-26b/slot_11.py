from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_11'
THESIS = (
    "In liquid spot markets, high realized volatility often signals regime shifts or liquidity crises "
    "where price discovery is erratic. This strategy captures the 'volatility risk premium' by staying "
    "fully invested during low-volatility, trending regimes and exiting to cash when volatility "
    "spikes, avoiding the heavy drawdowns associated with tail events."
)
FAILS_WHEN = (
    "The strategy fails in 'volatility-expansion' regimes where price trends aggressively upward "
    "simultaneously with rising volatility. It also suffers in high-frequency mean-reverting "
    "choppy markets where volatility stays elevated but prices do not crash."
)

GRID = {
    'window': [12, 24, 48],
    'vol_threshold_mult': [1.0, 1.5, 2.0],
    'lookback_period': [168, 336]
}

def valid(**params) -> bool:
    if params['window'] <= 0:
        return False
    if params['vol_threshold_mult'] <= 0:
        return False
    if params['lookback_period'] <= params['window']:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements a volatility regime filter.
    Logic:
    1. Calculate realized volatility (standard deviation of log returns) over a short window.
    2. Calculate a long-term baseline volatility (moving average of the short-term vol).
    3. If short-term vol < (baseline * multiplier), stay long (1.0).
    4. Otherwise, move to cash (0.0).
    """
    window = params.get('window', 24)
    mult = params.get('vol_threshold_mult', 1.5)
    lookback = params.get('lookback_period', 168)

    # Calculate log returns
    # r_t = ln(close_t / close_{t-1})
    log_ret = np.log(df['close'] / df['close'].shift(1))

    # Short-term realized volatility (standard deviation of log returns)
    # We use a rolling window of the log returns
    short_vol = log_ret.rolling(window=window).std()

    # Long-term baseline volatility (moving average of the short-term vol)
    baseline_vol = short_vol.rolling(window=lookback).mean()

    # Signal: 1.0 if short_vol is below the threshold, else 0.0
    # We use a threshold based on the baseline volatility
    threshold = baseline_vol * mult
    
    # Initialize signal array with zeros
    sig = np.zeros(len(df), dtype=float)
    
    # Vectorized comparison
    # We must ensure we don't use NaN values from the warmup period
    # mask ensures we only signal where we have enough data for the lookback
    mask = (short_vol < threshold) & short_vol.notna() & baseline_vol.notna()
    
    sig[mask] = 1.0
    
    # Ensure the output is finite and strictly 0.0 or 1.0
    # (Already handled by initialization and mask)
    return sig.values
