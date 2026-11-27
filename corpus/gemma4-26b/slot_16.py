from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_16'
THESIS = """
Momentum breakouts are more likely to be sustainable when accompanied by a significant surge in volume, 
indicating institutional participation rather than retail noise. The losing side is the liquidity provider 
who gets caught on the wrong side of a high-conviction trend reversal or breakout.
"""
FAILS_WHEN = """
The strategy fails in mean-reverting or sideways markets where 'fakeouts' occur—price breaks 
local highs on transient volume spikes only to immediately revert to the mean.
"""

GRID = {
    'lookback': [10, 24, 50],
    'vol_multiplier': [1.5, 2.0, 2.5],
    'vol_window': [5, 10, 20]
}

def valid(**params) -> bool:
    if params['lookback'] <= 0:
        return False
    if params['vol_multiplier'] <= 1.0:
        return False
    if params['vol_window'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements a volume-confirmed breakout strategy.
    A signal is generated if:
    1. Close[t] > Max(High[t-lookback:t])
    2. Volume[t] > Mean(Volume[t-vol_window:t]) * vol_multiplier
    """
    lookback = int(params.get('lookback', 24))
    vol_mult = float(params.get('vol_multiplier', 2.0))
    vol_window = int(params.get('vol_window', 10))

    # Ensure we don't crash on small dataframes
    if len(df) < max(lookback, vol_window):
        return np.zeros(len(df), dtype=np.float64)

    close = df['close'].values
    high = df['high'].values
    volume = df['volume'].values

    # 1. Calculate Rolling High (excluding current bar to avoid triviality)
    # We use shift(1) to get the max of the previous 'lookback' bars
    # Using pandas rolling for vectorization efficiency
    high_series = pd.Series(high)
    rolling_max = high_series.shift(1).rolling(window=lookback).max().values

    # 2. Calculate Relative Volume
    vol_series = pd.Series(volume)
    avg_vol = vol_series.rolling(window=vol_window).mean().values
    rel_vol_signal = volume > (avg_vol * vol_mult)

    # 3. Breakout Condition
    # Close must be strictly greater than the previous rolling high
    breakout_signal = close > rolling_max

    # Combine conditions
    combined = np.logical_and(breakout_signal, rel_vol_signal)
    
    # Convert to float64 0.0 or 1.0
    sig = combined.astype(np.float64)

    # 4. Handle Warmup
    # Any bar where rolling indicators are NaN must be 0.0
    # The max index for NaN is max(lookback, vol_window)
    warmup_limit = max(lookback, vol_window)
    sig[:warmup_limit] = 0.0

    # Ensure no NaNs in output
    sig = np.nan_to_num(sig, nan=0.0)

    return sig
