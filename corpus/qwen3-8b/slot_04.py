import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_04'
THESIS = 'The hypothesis posits that when price is above a slow moving average and the moving average slope is positive, the trend is accelerating and future returns are likely to be positive. The losing side is the market maker who provides liquidity during rapid trend formation.'
FAILS_WHEN = 'This hypothesis fails during ranging markets with no clear trend, or when the moving average slope becomes negative despite price being above the moving average, indicating a potential reversal or false breakout.'

GRID = {
    'slow_window': [50, 100, 200],
    'fast_window': [5, 10, 23],
    'slope_window': [5, 10, 20]
}

def valid(slow_window: int, fast_window: int, slope_window: int) -> bool:
    return slow_window > fast_window and fast_window > slope_window

def signal(df: pd.DataFrame, slow_window: int, fast_window: int, slope_window: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    # Calculate slow moving average
    slow_ma = pd.Series(close).rolling(window=slow_window, min_periods=1).mean().values
    # Calculate fast moving average
    fast_ma = pd.Series(close).rolling(window=fast_window, min_periods=1).mean().values
    # Calculate slope of fast moving average
    slope_ma = pd.Series(fast_ma).rolling(window=slope_window, min_periods=1).apply(
        lambda x: (x[-1] - x[0]) / (slope_window - 1) if slope_window > 1 else 0
    ).values
    
    # Determine signal
    for t in range(n):
        if t < slow_window or t < fast_window or t < slope_window:
            signal[t] = 0.0
        else:
            if close[t] > slow_ma[t] and slope_ma[t] > 0:
                signal[t] = 1.0
            else:
                signal[t] = 0.0
    
    return signal
