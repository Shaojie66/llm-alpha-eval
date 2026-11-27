import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_08'
THESIS = 'The hypothesis assumes that extreme price moves (up/down) are followed by exhaustion, leading to mean reversion. Buyers are exhausted when prices are oversold, and sellers are exhausted when prices are overbought. The losing side is typically the last participants who entered at the extremes.'
FAILS_WHEN = 'This hypothesis fails in trending markets with strong momentum, where exhaustion does not occur and prices continue to move in one direction without reversal. It also fails in low volatility environments where price moves are not extreme enough to trigger the exhaustion signal.'

GRID = {
    'overbought': [70, 75, 80],
    'oversold': [30, 35, 40],
    'neutral': [50, 55, 60],
    'window': [14, 21, 28]
}

def valid(overbought: int, oversold: int, neutral: int, window: int) -> bool:
    return (oversold < neutral < overbought) and (window >= 10)

def signal(df: pd.DataFrame, overbought: int, oversold: int, neutral: int, window: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    # Calculate RSI using Wilder's method
    delta = close[1:] - close[:-1]
    up = np.zeros(n - 1)
    down = np.zeros(n - 1)
    
    up[delta > 0] = delta[delta > 0]
    down[delta < 0] = -delta[delta < 0]
    
    avg_gain = np.zeros(n - 1)
    avg_loss = np.zeros(n - 1)
    
    avg_gain[0] = np.mean(up[:window])
    avg_loss[0] = np.mean(down[:window])
    
    for i in range(1, n - 1):
        avg_gain[i] = ((avg_gain[i - 1] * (window - 1)) + up[i]) / window
        avg_loss[i] = ((avg_loss[i - 1] * (window - 1)) + down[i]) / window
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    # Generate signal
    rsi = np.pad(rsi, (0, 1), mode='constant', constant_values=np.nan)
    signal = np.zeros(n, dtype=np.float64)
    
    for i in range(1, n):
        if rsi[i] < oversold:
            signal[i] = 1.0
        elif rsi[i] > overbought:
            signal[i] = 0.0
        else:
            signal[i] = 0.0
    
    return signal
