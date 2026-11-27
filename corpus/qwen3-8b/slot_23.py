import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_23'
THESIS = 'The hypothesis posits that intraday price continuation patterns from the prior 24-hour period are likely to persist into the next trading day. This is based on the idea that institutional traders often follow predictable intraday strategies, creating momentum in the opening hours. The losing side is the market makers who must absorb the liquidity from these predictable flows.'
FAILS_WHEN = 'This hypothesis fails during periods of extreme volatility or news-driven price movements, where intraday patterns break down and continuation is unlikely. It also fails during low-liquidity hours when institutional flows are not consistent or predictable.'

GRID = {
    'window': [60, 120, 180],
    'threshold': [0.01, 0.02, 0.03],
    'lookback': [10, 20, 30]
}

def valid(window: int, threshold: float, lookback: int) -> bool:
    return window > 0 and threshold > 0 and lookback > 0

def signal(df: pd.DataFrame, window: int, threshold: float, lookback: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    for i in range(n):
        if i < lookback:
            continue
        # Compute rolling mean and standard deviation
        mean = np.mean(close[i - lookback:i])
        std = np.std(close[i - lookback:i])
        # Check if current close is above mean + threshold * std
        if close[i] > mean + threshold * std:
            signal[i] = 1.0
        elif close[i] < mean - threshold * std:
            signal[i] = 0.0
        else:
            signal[i] = 0.0
    
    return signal
