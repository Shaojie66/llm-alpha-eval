import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_24'
THESIS = 'Persistent buying pressure is reflected in the close-to-open return sign. By staying long during positive intrabar drift, we exploit the asymmetry between institutional buying and retail selling. The losing side is retail traders who sell in the face of sustained institutional buying.'
FAILS_WHEN = 'This hypothesis fails during low-liquidity periods with erratic price movements, or when institutional activity is not reflected in the close-to-open return. It also fails in markets with significant news events or sudden supply/demand imbalances.'

GRID = {
    'window': [10, 20, 30],
    'threshold': [0.01, 0.02, 0.03]
}

def valid(window: int, threshold: float) -> bool:
    return window > 0 and threshold > 0

def signal(df: pd.DataFrame, window: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    open = df['open'].values
    returns = (close[1:] / open[1:] - 1)
    rolling_mean = np.zeros_like(returns)
    
    for i in range(len(returns)):
        if i >= window:
            rolling_mean[i] = np.mean(returns[i - window + 1:i + 1])
        else:
            rolling_mean[i] = 0.0
    
    signal = np.zeros(len(df))
    for i in range(len(df) - 1):
        if rolling_mean[i] > threshold:
            signal[i + 1] = 1.0
        else:
            signal[i + 1] = 0.0
    
    return signal
