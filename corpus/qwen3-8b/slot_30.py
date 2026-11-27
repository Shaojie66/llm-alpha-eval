import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_30'
THESIS = 'This strategy exploits composite drift, volume participation, and bounded volatility. Positive rolling drift suggests mean reversion, while above-baseline volume indicates strong participation. Bounded volatility ensures low risk. The losing side is market makers facing increased liquidity demands during volatile periods.'
FAILS_WHEN = 'This hypothesis fails in trending markets with high volatility and low volume. The bounded volatility condition may exclude valid trends, and the volume participation metric may be misleading during sudden liquidity shocks.'

GRID = {
    'drift_window': [5, 10, 20],
    'vol_window': [5, 10, 20],
    'vol_threshold': [0.01, 0.02, 0.03],
    'vol_target': [0.005, 0.01, 0.015],
    'volume_factor': [1.0, 1.5, 2.0],
    'drift_factor': [1.0, 1.5, 2.0]
}

def valid(drift_window, vol_window, vol_threshold, vol_target, volume_factor, drift_factor):
    return all(isinstance(x, (int, float)) and x > 0 for x in [drift_window, vol_window, vol_threshold, vol_target, volume_factor, drift_factor])

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    drift_window = params['drift_window']
    vol_window = params['vol_window']
    vol_threshold = params['vol_threshold']
    vol_target = params['vol_target']
    volume_factor = params['volume_factor']
    drift_factor = params['drift_factor']
    
    close = df['close'].values
    volume = df['volume'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    # Precompute rolling drift
    drift = np.zeros(n, dtype=np.float64)
    for i in range(drift_window, n):
        drift[i] = (close[i] - np.mean(close[i - drift_window:i])) / np.std(close[i - drift_window:i])
    
    # Precompute rolling volatility
    vol = np.zeros(n, dtype=np.float64)
    for i in range(vol_window, n):
        vol[i] = np.std(close[i - vol_window:i])
    
    # Precompute volume participation
    volume_participation = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        volume_participation[i] = volume[i] / np.mean(volume[i - 10:i])
    
    # Apply conditions
    for i in range(n):
        if i < drift_window or i < vol_window or i < 10:
            signal[i] = 0.0
            continue
        
        # Volatility condition
        if vol[i] > vol_threshold:
            signal[i] = 0.0
            continue
        
        # Volume participation condition
        if volume_participation[i] < volume_factor:
            signal[i] = 0.0
            continue
        
        # Drift condition
        if drift[i] > drift_factor:
            signal[i] = 1.0
        else:
            signal[i] = 0.0
    
    return signal
