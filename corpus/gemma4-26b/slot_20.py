from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_20'
THESIS = (
    "Extreme volume spikes accompanied by high price volatility often signal exhaustion or 'blow-off tops' ' ' "
    "where late-cycle momentum traders enter at the peak. By detecting these climax events, the strategy "
    "steps to cash to avoid the subsequent mean-reversion or liquidity-driven drawdown, leaving "
    "the momentum-chasing traders on the losing side."
)
FAILS_WHEN = (
    "The strategy fails in 'volatility expansion' regimes where high volume and high range "
    "mark the beginning of a massive, sustained breakout rather than an exhaustion event. "
    "It also suffers in low-volatility trending markets where signal noise triggers frequent whipsaws."
)

GRID = {
    'vol_lookback': [24, 48, 96],
    'range_lookback': [24, 48, 96],
    'vol_threshold': [2.0, 3.0, 4.0],
    'range_threshold': [1.5, 2.0, 2.5]
}

def valid(**params) -> bool:
    return (
        params['vol_lookback'] > 0 and 
        params['range_lookback'] > 0 and 
        params['vol_threshold'] > 0 and 
        params['range_threshold'] > 0
    )

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements a Climax-Volume Exhaustion Guard.
    Logic:
    1. Calculate relative volume (current volume / rolling mean volume).
    2. Calculate relative range (current high-low / rolling mean high-low).
    3. Identify 'Climax' bars where both relative volume and relative range exceed thresholds.
    4. If a climax bar is detected, stay in cash (0.0) for N bars to avoid the reversal.
    5. Otherwise, follow a simple trend filter (close > sma) to stay invested.
    """
    # Extract columns
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    volume = df['volume'].values
    
    # Parameters
    v_lookback = int(params.get('vol_lookback', 24))
    r_lookback = int(params.get('range_lookback', 24))
    v_thresh = float(params.get('vol_threshold', 3.0))
    r_thresh = float(params.get('range_threshold', 2.0))
    # Duration to stay in cash after a climax
    cooldown = int(params.get('cooldown', 12))
    # Trend filter
    trend_lookback = int(params.get('trend_lookback', 50))

    # 1. Relative Volume
    # Using pandas for rolling to ensure vectorization efficiency
    v_mean = df['volume'].rolling(window=v_lookback).mean().values
    rel_vol = volume / v_mean

    # 2. Relative Range
    bar_range = (high - low)
    r_mean = bar_range.rolling(window=r_lookback).mean().values
    rel_range = bar_range / r_mean

    # 3. Identify Climax Events
    # A climax is when both volume and range are extreme
    climax_mask = (rel_vol > v_thresh) & (rel_range > r_thresh)
    
    # 4. Trend Filter (Simple Moving Average)
    sma = df['close'].rolling(window=trend_lookback).mean().values
    trend_long = close > sma

    # 5. Apply Cooldown (Exhaustion Guard)
    # We need to find the indices of climax bars and mark the next 'cooldown' bars as 0
    # To keep this vectorized: we use a rolling max on the mask
    # If any climax occurred in the last 'cooldown' bars, the mask is true.
    # We shift by 1 because the signal at t is decided at close of t, 
    # and we want to avoid the return of t+1.
    
    # Create a 'danger zone' mask
    # If climax_mask[t] is True, then pos[t] = 0.
    # We use a rolling max to propagate the 'climax' state forward.
    danger_zone = pd.Series(climax_mask.astype(float)).rolling(window=cooldown, min_periods=1).max().values > 0
    
    # Final Signal Logic:
    # Must be in a trend AND NOT in a danger zone
    # We shift the danger zone by 1 because the decision at close of t 
    # affects the return of t+1. If t is a climax, we want pos[t]=0.
    # However, the prompt says pos[t] is decided at close of t using df[:t+1].
    # So if climax_mask[t] is True, pos[t] = 0.
    
    # Initialize signal array
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Condition: (Trend is up) AND (Current bar is not a climax) AND (No climax in recent history)
    # Actually, the logic is: if a climax happened at t, we exit at t.
    # If a climax happened at t-1, we are still in the "cooldown" period.
    
    # We use the danger_zone which is True if a climax happened in [t-cooldown+1, t]
    # But we want to avoid the bar AFTER the climax. 
    # If climax[t] is True, pos[t] = 0.
    # If climax[t-1] is True, pos[t] = 0.
    
    # Let's refine: pos[t] = 1 if (trend_long[t] == True) AND (climax_mask[t] == False) AND (climax_mask[t-1] == False ... up to t-cooldown)
    # This is equivalent to: trend_long[t] AND NOT (rolling_max(climax_mask, window=cooldown)[t])
    
    valid_trend = trend_long & (~danger_zone)
    
    # Apply the signal
    sig = np.where(valid_trend, 1.0, 0.0)
    
    # Zero out warmup
    warmup = max(v_lookback, r_lookback, trend_lookback)
    sig[:warmup] = 0.0
    
    return sig
