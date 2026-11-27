import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_26'
THESIS = 'This strategy follows a trend by buying when the close is above a rolling mean and sells when a drawdown threshold is breached. The losing side is the market during sharp downturns that trigger the circuit breaker.'
FAILS_WHEN = 'This hypothesis fails during prolonged sideways markets with low volatility, as the drawdown circuit breaker may prematurely exit positions and the trend-following component lacks momentum.'

GRID = {
    'window': [50, 100, 200],
    'drawdown_threshold': [0.1, 0.15, 0.2],
    'lookback': [20, 40, 60]
}

def valid(window: int, drawdown_threshold: float, lookback: int) -> bool:
    return window > 0 and drawdown_threshold > 0 and lookback > 0

def signal(df: pd.DataFrame, window: int, drawdown_threshold: float, lookback: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    pos = np.zeros(n, dtype=np.float64)
    rolling_mean = pd.Series(close).rolling(window=window).mean().values
    rolling_mean = np.where(np.isnan(rolling_mean), close, rolling_mean)
    trend_signal = np.where(close > rolling_mean, 1.0, 0.0)
    
    peak = np.full(n, np.nan)
    for i in range(n):
        if i < lookback:
            peak[i] = close[i]
        else:
            peak[i] = np.nanmax(close[i - lookback:i + 1])
    
    drawdown = np.where(np.isnan(peak), np.nan, (close - peak) / peak)
    drawdown = np.where(drawdown < -drawdown_threshold, -1.0, 0.0)
    
    pos[trend_signal == 1.0] = 1.0
    pos[drawdown == -1.0] = 0.0
    
    # Warmup period
    pos[:window] = 0.0
    
    return pos
