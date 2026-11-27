from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_29'
THESIS = (
    "The strategy filters market noise by measuring the efficiency of price movement via the Kaufman Efficiency Ratio. "
    "By only entering long positions when the ratio of net displacement to total path length exceeds a threshold, "
    "we avoid 'choppy' sideways regimes where transaction costs and volatility erode capital. "
    "The losing side is the trend-follower caught in mean-reverting, high-volatility noise."
)
FAILS_WHEN = (
    "The strategy fails in 'whipsaw' regimes where price makes large, inefficient moves that trigger the threshold "
    "but lack follow-through, or in extremely low-volatility environments where the signal becomes overly sensitive to micro-noise."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'efficiency_period': [10, 20, 40],
    'threshold': [0.3, 0.5, 0.7],
    'trend_period': [5, 10, 20]
}

def valid(**params) -> bool:
    """Validates that periods are positive and threshold is within (0, 1)."""
    if params.get('efficiency_period', 0) <= 0:
        return False
    if params.get('trend_period', 0) <= 0:
        return False
    if not (0 < params.get('threshold', 0) < 1):
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Computes a Kaufman-style Efficiency Ratio (ER) filter.
    ER = abs(close[t] - close[t-n]) / sum(abs(close[i] - close[i-1]))
    
    A long position is taken if:
    1. ER > threshold
    2. Price is above a simple moving average (trend confirmation)
    """
    # Extract parameters
    n_eff = int(params.get('efficiency_period', 20))
    thresh = float(params.get('threshold', 0.5))
    n_trend = int(params.get('trend_period', 10))
    
    close = df['close'].values
    
    # 1. Calculate Net Displacement: abs(close[t] - close[t-n])
    # We use pandas for rolling to ensure vectorization and handling of windows
    close_series = df['close']
    net_displacement = (close_series - close_series.shift(n_eff)).abs()
    
    # 2. Calculate Path Length: sum(abs(close[i] - close[i-1]))
    path_diff = (close_series - close_series.shift(1)).abs()
    path_length = path_diff.rolling(window=n_eff).sum()
    
    # 3. Efficiency Ratio
    er = net_displacement / path_length
    
    # 4. Trend Filter: Price must be above its SMA to ensure we are in an uptrend
    sma = close_series.rolling(window=n_trend).mean()
    is_uptrend = close_series > sma
    
    # Combine signals
    # Condition: ER is high (clean trend) AND price is above SMA (directional)
    # We also check if net displacement is positive to ensure it's an upward trend
    is_upward = (close_series - close_series.shift(n_eff)) > 0
    
    raw_signal = (er > thresh) & is_uptrend & is_upward
    
    # Convert to float 0.0 or 1.0
    sig = raw_signal.astype(np.float64).values
    
    # Zero out warmup bars
    # Warmup is the max of the two periods
    warmup = max(n_eff, n_trend)
    sig[:warmup] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig
