import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_11'
THESIS = 'The hypothesis exploits the volatility carry by staying long during low realized-volatility regimes and moving to cash during high-volatility periods. The losing side is typically the market makers who provide liquidity during turbulent times.'
FAILS_WHEN = 'This hypothesis fails during periods of extreme volatility or when the realized volatility metric is not representative of the true market conditions, such as during flash crashes or news-driven spikes.'

GRID = {
    'volatility_window': [5, 10, 20],
    'volatility_threshold': [0.01, 0.02, 0.03],
    'position_duration': [5, 10, 20]
}

def valid(**params) -> bool:
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    volatility_window = params['volatility_window']
    volatility_threshold = params['volatility_threshold']
    position_duration = params['position_duration']
    
    close = df['close'].values
    vol = np.sqrt(np.sum((close[1:] / close[:-1] - 1)**2, axis=0) / volatility_window)
    
    # Warmup period
    warmup = min(volatility_window, position_duration)
    signal = np.zeros(len(df), dtype=np.float64)
    signal[warmup:] = 0.0
    
    # Track position
    pos = 0.0
    entry_time = -1
    
    for t in range(warmup, len(df)):
        if vol[t] < volatility_threshold:
            if pos == 0.0:
                entry_time = t
                pos = 1.0
        else:
            if pos == 1.0:
                if t - entry_time >= position_duration:
                    pos = 0.0
        signal[t] = pos
    
    return signal
