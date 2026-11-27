import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_07'
THESIS = 'The strategy assumes that price deviations from a rolling mean will revert, entering long when the z-score is deeply negative (overextended) and exiting when it normalizes. The losing side is the market during periods of sustained price trends or volatility breakdowns.'
FAILS_WHEN = 'The strategy fails during sustained price trends where the z-score does not revert, or during volatility breakdowns where the standard deviation becomes unreliable. It also fails when the rolling window is too small to capture meaningful mean reversion.'

GRID = {
    'window': [20, 50, 100],
    'threshold': [-3.0, -2.5, -2.0],
    'exit_threshold': [-1.5, -1.0, -0.5]
}

def valid(window: int, threshold: float, exit_threshold: float) -> bool:
    if window <= 0 or threshold >= exit_threshold:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    window = params['window']
    threshold = params['threshold']
    exit_threshold = params['exit_threshold']
    
    close = df['close'].values
    n = len(close)
    pos = np.zeros(n, dtype=np.float64)
    
    for i in range(window, n):
        window_close = close[i - window:i]
        mean = np.mean(window_close)
        std = np.std(window_close)
        z_score = (close[i] - mean) / std
        
        if z_score <= threshold:
            pos[i] = 1.0
        elif z_score >= exit_threshold:
            pos[i] = 0.0
    
    return pos
