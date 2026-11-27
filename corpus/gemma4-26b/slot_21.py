from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_21'
THESIS = (
    "Liquidity surges and volatility spikes during UTC session handoffs (e.g., London/NY overlap) "
    "often catalyze momentum as institutional orders are executed. This strategy captures "
    "the continuation of the prevailing trend during these high-volume windows, "
    "exploiting the lag in retail reaction to institutional flow."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting/range-bound regimes where session handoffs "
    "act as liquidity sweeps to reverse the prior trend rather than accelerate it."
)
GRID = {
    'window_size': [12, 24, 48],
    'start_hour': [0, 8, 13],
    'end_hour': [4, 16, 22],
    'trend_threshold': [0.001, 0.005, 0.01]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params['start_hour'] >= params['end_hour']:
        return False
    if params['window_size'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized signal generation based on UTC hour windows and trailing momentum.
    
    Args:
        df: DataFrame with 'close' and 'volume' columns.
        params: 
            window_size: Lookback for momentum calculation.
            start_hour: Start of the UTC window (inclusive).
            end_hour: End of the UTC window (exclusive).
            trend_threshold: Minimum return required to trigger a long.
            
    Returns:
        np.ndarray: 1.0 for long, 0.0 for cash.
    """
    # Extract components
    close = df['close'].values
    # Use pandas index for hour extraction to ensure vectorized speed
    hours = df.index.hour.values
    
    # 1. Calculate Momentum (Log returns over window)
    # We use simple returns to match the return definition r[t+1] = close[t+1]/close[t] - 1
    # Momentum = (close[t] / close[t-window]) - 1
    # To avoid loops, we use pandas shift or numpy roll logic via pandas
    # Since we must be vectorized and fast, we use pandas series for the shift
    close_series = df['close']
    momentum = (close_series / close_series.shift(params['window_size'])) - 1
    momentum_vals = momentum.values
    
    # 2. Define Time Window Mask
    # Mask is True if current hour is within [start, end)
    # Note: This handles windows that do not cross midnight simply.
    # For a robust implementation of cross-midnight, we use:
    if params['start_hour'] < params['end_hour']:
        time_mask = (hours >= params['start_hour']) & (hours < params['end_hour'])
    else:
        # Handles wrap-around (e.g., 22:00 to 04:00)
        time_mask = (hours >= params['start_hour']) | (hours < params['end_hour'])
        
    # 3. Combine Logic
    # Condition: Within window AND momentum > threshold
    # We must ensure we don't trade on NaN momentum (warmup)
    long_condition = (time_mask) & (momentum_vals > params['trend_threshold'])
    
    # 4. Finalize Signal
    # Initialize with zeros
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Apply condition
    sig[long_condition] = 1.0
    
    # Zero out warmup period where momentum is NaN
    # The first 'window_size' bars cannot have valid momentum
    sig[:params['window_size']] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig
