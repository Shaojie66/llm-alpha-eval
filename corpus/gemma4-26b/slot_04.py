from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_04'
THESIS = (
    "The strategy captures momentum acceleration by requiring price to be trending above a long-term baseline "
    "and the short-term trend slope to be increasing. It bets that momentum-chasing traders enter the market "
    "as the rate of change accelerates, leaving late-stage trend followers as the losing side during mean reversion."
)
FAILS_WHEN = (
    "The hypothesis fails in sideways, low-volatility regimes where moving average slopes oscillate around zero "
    "without direction, or during sudden 'V-shaped' trend reversals where acceleration signals lag the price drop."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'fast_ma': [12, 24, 48],
    'slow_ma': [120, 240, 480],
    'slope_lookback': [3, 5, 10]
}

def valid(**params) -> bool:
    """Validates that the moving average windows are logically ordered."""
    return (
        params['fast_ma'] < params['slow_ma'] and 
        params['slope_lookback'] < params['fast_ma']
    )

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of Moving-Average Slope Acceleration.
    
    Logic:
    1. Price must be above the slow_ma (Trend Filter).
    2. The slope of the fast_ma (calculated as the difference over slope_lookback) 
       must be positive (Momentum Filter).
    3. The current slope must be greater than the previous slope (Acceleration Filter).
    """
    fast_p = params.get('fast_ma', 24)
    slow_p = params.get('slow_ma', 240)
    lookback = params.get('slope_lookback', 5)
    
    # Ensure we don't crash on small dataframes
    if len(df) < slow_p + lookback + 2:
        return np.zeros(len(df), dtype=np.float64)

    close = df['close'].values
    
    # 1. Calculate Moving Averages
    # Using pandas rolling for vectorization efficiency
    fast_ma = df['close'].rolling(window=fast_p).mean().values
    slow_ma = df['close'].rolling(window=slow_p).mean().values
    
    # 2. Calculate Slope (Rate of change of the fast MA)
    # slope[t] = (fast_ma[t] - fast_ma[t - lookback]) / lookback
    # We use shift to avoid lookahead bias
    fast_ma_shifted = pd.Series(fast_ma).shift(lookback).values
    slope = (fast_ma - fast_ma_shifted) / lookback
    
    # 3. Calculate Acceleration (Change in slope)
    # accel[t] = slope[t] - slope[t-1]
    slope_series = pd.Series(slope)
    accel = slope_series.diff().values
    
    # 4. Define Conditions
    # Condition A: Price > Slow MA
    cond_trend = close > slow_ma
    
    # Condition B: Slope is positive
    cond_momentum = slope > 0
    
    # Condition C: Slope is accelerating (accel > 0)
    cond_acceleration = accel > 0
    
    # Combine conditions
    # We must ensure we don't use NaN values from rolling/diff as True
    combined = cond_trend & cond_momentum & cond_acceleration
    
    # Create signal array
    sig = np.where(combined, 1.0, 0.0)
    
    # 5. Handle Warmup
    # Zero out indices where any indicator is NaN
    # The largest lag is slow_p + lookback + 1 (for diff)
    warmup_idx = slow_p + lookback + 1
    sig[:warmup_idx] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
