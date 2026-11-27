from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_19'
THESIS = """
Low-volume consolidation periods often represent a temporary equilibrium where liquidity providers have withdrawn, 
leading to a buildup of latent order flow. A breakout on rising volume suggests the resumption of directional 
momentum, where late-movers or trend-followers are forced to enter, creating a self-reinforcing price move.
"""
FAILS_WHEN = """
The strategy fails in mean-reverting, high-volatility regimes where volume spikes represent 'exhaustion' 
rather than 'breakout' signals. It also suffers in low-volatility sideways markets where breakouts are frequently 
false signals (whipsaws).
"""

GRID = {
    'vol_lookback': [20, 50, 100],
    'vol_threshold': [0.5, 0.75, 1.0],
    'price_lookback': [3, 5, 10]
}

def valid(**params) -> bool:
    if params['vol_lookback'] <= 0:
        return False
    if params['price_lookback'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Identifies periods where volume has been significantly below its moving average (dry-up)
    followed by a price breakout accompanied by a volume surge.
    """
    # Extract columns
    close = df['close'].values
    volume = df['volume'].values
    
    # Parameters
    v_lookback = int(params.get('vol_lookback', 50))
    v_thresh = float(params.get('vol_threshold', 0.8))
    p_lookback = int(params.get('price_lookback', 5))
    
    # Initialize output
    n = len(df)
    sig = np.zeros(n, dtype=np.float64)
    
    if n < max(v_lookback, p_lookback):
        return sig

    # 1. Calculate Volume Moving Average
    # Using pandas for rolling to ensure vectorization efficiency
    vol_ma = df['volume'].rolling(window=v_lookback).mean().values
    
    # 2. Identify "Dry-up" condition: 
    # Volume in the recent past (excluding current bar) was below threshold of its MA
    # We check if the average volume of the previous 'p_lookback' bars was < threshold * vol_ma
    # To keep it simple and vectorized: check if current volume is > vol_ma * (1 + threshold_offset)
    # and the previous N bars were < vol_ma * threshold.
    
    # Condition A: Volume Dry-up (The 'quiet' period)
    # We define dry-up as: the rolling mean of volume over the last 'p_lookback' bars 
    # (ending at t-1) was less than 'v_thresh' * the long-term 'v_lookback' MA.
    prev_vol_ma = df['volume'].shift(1).rolling(window=p_lookback).mean().values
    dry_up = (prev_vol_ma < (vol_ma * v_thresh))
    
    # Condition B: Directional Breakout
    # Price increase over the last 'p_lookback' bars
    price_change = (close / df['close'].shift(p_lookback)) - 1.0
    breakout = price_change > 0
    
    # Condition C: Volume Surge
    # Current volume is significantly higher than the long-term average
    volume_surge = volume > vol_ma
    
    # Combine signals: Dry-up occurred, followed by a breakout with volume surge
    # We use the 'dry_up' state at t-1 to trigger at t
    combined = dry_up & breakout & volume_surge
    
    # Convert to float 0.0 or 1.0
    sig = combined.astype(np.float64)
    
    # Ensure no NaN/Inf and zero out warmup
    sig[np.isnan(sig)] = 0.0
    sig[:v_lookback] = 0.0
    
    return sig
