from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_01'
THESIS = (
    "Captures medium-term trend persistence by identifying shifts in price momentum via dual EMA crossovers. "
    "The strategy profits from the inertia of price movements, where late-movers (trend followers) "
    "exploit the liquidity provided by mean-reverting traders who attempt to fade the trend too early."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting, sideways, or 'choppy' market regimes where price oscillates "
    "around a central value without clear direction, leading to frequent whipsaws and transaction cost erosion."
)

GRID = {
    'fast_period': [10, 20, 30],
    'slow_period': [50, 100, 200],
    'threshold': [0.0, 0.001, 0.002]
}

def valid(**params) -> bool:
    """Validates that the fast EMA is shorter than the slow EMA."""
    return params['fast_period'] < params['slow_period']

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized Dual-EMA Crossover signal.
    
    Args:
        df: DataFrame with 'close' column.
        params: 
            fast_period (int): Window for fast EMA.
            slow_period (int): Window for slow EMA.
            threshold (float): Minimum percentage spread between EMAs to trigger/hold position.
            
    Returns:
        np.ndarray: 1.0 for long, 0.0 for cash.
    """
    fast_p = int(params['fast_period'])
    slow_p = int(params['slow_period'])
    thresh = float(params['threshold'])
    
    close = df['close'].values
    
    # Calculate EMAs using pandas ewm (vectorized)
    # We use the series to leverage the optimized ewm implementation
    close_series = df['close']
    fast_ema = close_series.ewm(span=fast_p, adjust=False).mean().values
    slow_ema = close_series.ewm(span=slow_p, adjust=False).mean().values
    
    # Calculate the spread ratio: (Fast / Slow) - 1
    # We use a ratio to make the threshold scale-invariant
    with np.errstate(divide='ignore', invalid='ignore'):
        spread = (fast_ema / slow_ema) - 1.0
    
    # Signal is 1.0 if fast EMA is above slow EMA by at least the threshold
    # Otherwise 0.0
    sig = np.where(spread > thresh, 1.0, 0.0)
    
    # Handle warmup: ensure we don't trade before the slow EMA has sufficient data
    # A common heuristic is to wait for at least 'slow_p' bars
    warmup = np.zeros(len(df), dtype=float)
    # We use a slice to avoid index errors; if df is shorter than slow_p, sig is all 0s
    if len(df) > slow_p:
        warmup[slow_p:] = sig[slow_p:]
    
    # Ensure finite values
    sig_final = np.nan_to_num(warmup, nan=0.0, posinf=0.0, neginf=0.0)
    
    return sig_final.astype(np.float64)
