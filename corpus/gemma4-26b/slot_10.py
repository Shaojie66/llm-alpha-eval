from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_10'
THESIS = (
    "Large lower wicks relative to the body indicate a liquidity sweep where sellers were "
    "exhausted and buyers aggressively stepped in to close the price near the high. "
    "This signal captures mean-reversion following a temporary price dislocation caused by "
    "stop-loss hunting or localized liquidity imbalances."
)
FAILS_WHEN = (
    "The strategy fails in strong, trending downward regimes where lower wicks are "
    "continually formed but price fails to recover, leading to 'falling knife' scenarios."
)
GRID = {
    'wick_threshold': [0.4, 0.5, 0.6],
    'body_max_ratio': [0.2, 0.3, 0.4],
    'lookback_vol_window': [12, 24, 48]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params['wick_threshold'] <= 0 or params['wick_threshold'] >= 1:
        return False
    if params['body_max_ratio'] <= 0 or params['body_max_ratio'] >= 1:
        return False
    if params['lookback_vol_window'] < 1:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized signal generation for Intraday Wick Rejection.
    
    Logic:
    1. Calculate candle components: body, upper_wick, lower_wick, total_range.
    2. Identify 'Rejection' candles:
       - Lower wick must be a significant portion of the total range (wick_threshold).
       - The body must be small relative to the total range (body_max_ratio).
       - The close must be in the upper portion of the candle.
    3. Filter by Volatility:
       - Only trade if current range is greater than the rolling average range 
         (ensuring the wick represents a significant liquidity event).
    """
    # Extract series
    high = df['high'].values
    low = df['low'].values
    open_p = df['open'].values
    close = df['close'].values
    
    # Calculate components
    total_range = high - low
    # Handle division by zero for flat bars
    safe_range = np.where(total_range == 0, 1e-9, total_range)
    
    body_top = np.maximum(open_p, close)
    body_bottom = np.minimum(open_p, close)
    body_size = body_top - body_bottom
    
    lower_wick = body_bottom - low
    upper_wick = high - body_top
    
    # Condition 1: Lower wick is large relative to total candle range
    cond_wick = (lower_wick / safe_range) >= params['wick_threshold']
    
    # Condition 2: Body is small (indecision/reversal candle)
    cond_body = (body_size / safe_range) <= params['body_max_ratio']
    
    # Condition 3: Close is near the top (rejection confirmed)
    # We want close to be in the top percentile of the candle
    cond_close = (close >= (high - (upper_wick * 0.5)))
    
    # Condition 4: Volatility filter (is this a significant move?)
    # We use a rolling window of the total range to ensure the bar is 'active'
    # Using pandas for rolling as it is highly optimized
    rolling_range_avg = df['high'].sub(df['low']).rolling(window=params['lookback_vol_window']).mean().values
    cond_vol = total_range > (rolling_range_avg * 0.8)
    
    # Combine conditions
    # We use bitwise AND for vectorization
    combined_signal = cond_wick & cond_body & cond_close & cond_vol
    
    # Convert boolean to float64 0.0 or 1.0
    sig = combined_signal.astype(np.float64)
    
    # Zero out warmup period
    warmup = params['lookback_vol_window']
    sig[:warmup] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    
    return sig
