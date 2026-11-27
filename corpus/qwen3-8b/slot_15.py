import numpy as np
import pandas as pd
import math
from typing import Dict, Any

NAME = 'slot_15'
THESIS = 'Volatility-of-Volatility Stabilization: When realized volatility spikes above its trailing baseline, the strategy exits to cash, exploiting the tendency for volatility to stabilize after abrupt spikes. The losing side is market makers who are forced to absorb liquidity during volatility shocks.'
FAILS_WHEN = 'This hypothesis fails in markets with persistent volatility clustering or during periods of extreme, sustained volatility where the baseline volatility metric does not adapt quickly enough to new levels.'

GRID: dict[str, list[int | float]] = {
    'window': [50, 100, 200],
    'threshold': [1.5, 2.0, 2.5],
    'decay': [0.95, 0.98, 0.99]
}

def valid(**params) -> bool:
    return all(0 < p <= 1 for p in params.values())

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    window = params['window']
    threshold = params['threshold']
    decay = params['decay']
    
    close = df['close'].values
    vol = np.log(np.abs(close[1:] / close[:-1])) ** 2
    vol = np.concatenate(([np.nan], vol))
    
    vol_ema = np.zeros_like(vol)
    for i in range(1, len(vol)):
        if i <= window:
            vol_ema[i] = np.mean(vol[1:i+1])
        else:
            vol_ema[i] = decay * vol_ema[i-1] + (1 - decay) * vol[i]
    
    vol_diff = vol - vol_ema
    vol_diff = np.where(np.isnan(vol_diff), 0, vol_diff)
    
    signal = np.zeros_like(vol_diff)
    for i in range(len(vol_diff)):
        if i >= window and vol_diff[i] > threshold:
            signal[i] = 0.0
        else:
            signal[i] = 1.0
    
    return signal
