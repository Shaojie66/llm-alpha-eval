import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_06'
THESIS = 'This strategy exploits short-term mean reversion by buying sharp dips below a rolling mean and exiting on recovery. The losing side is typically the market makers who provide liquidity during volatile periods.'
FAILS_WHEN = 'This hypothesis fails during trending markets with strong momentum, where the mean reversion signal is consistently negative. It also fails during low volatility regimes with minimal price pullbacks.'

GRID = {
    'window': [24, 48, 72],
    'threshold': [0.01, 0.02, 0.03],
    'exit_window': [6, 12, 18]
}

def valid(window: int, threshold: float, exit_window: int) -> bool:
    return window > 0 and threshold > 0 and exit_window > 0

def signal(df: pd.DataFrame, window: int, threshold: float, exit_window: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    rolling_mean = pd.Series(close).rolling(window=window, min_periods=1).mean()
    rolling_mean = rolling_mean.values
    
    # Initialize position array
    pos = np.zeros(n, dtype=np.float64)
    
    # Warmup period
    warmup = window
    for t in range(warmup, n):
        # Check if current close is below rolling mean by threshold
        if close[t] < rolling_mean[t] * (1 - threshold):
            # Enter long position
            pos[t] = 1.0
        else:
            pos[t] = 0.0
        
        # Check for exit condition: price has recovered from dip
        if pos[t - 1] == 1.0 and close[t] > rolling_mean[t] * (1 - threshold):
            pos[t] = 0.0
    
    # Apply position logic
    signal = np.where(pos == 1.0, 1.0, 0.0)
    
    return signal
