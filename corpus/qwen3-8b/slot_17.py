import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_17'
THESIS = 'The hypothesis posits that when the On-Balance Volume (OBV) trend exceeds its moving average, the market is favoring long positions. The losing side is the short sellers who are forced to cover as volume-driven momentum persists.'
FAILS_WHEN = 'This hypothesis fails during periods of low volume or when volume is manipulated, leading to misleading OBV trends. It also fails in highly volatile markets where OBV fails to capture directional momentum accurately.'

GRID = {
    'window': [50, 100, 200],
    'ma_window': [50, 100, 200],
    'threshold': [0.0, 0.1, 0.2]
}

def valid(window: int, ma_window: int, threshold: float) -> bool:
    return window > 0 and ma_window > 0 and threshold >= 0.0

def signal(df: pd.DataFrame, window: int, ma_window: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    obv = np.zeros_like(close, dtype=np.float64)
    obv[0] = close[0] * volume[0]
    
    for i in range(1, len(close)):
        if close[i] > close[i-1]:
            obv[i] = obv[i-1] + volume[i]
        elif close[i] < close[i-1]:
            obv[i] = obv[i-1] - volume[i]
        else:
            obv[i] = obv[i-1]
    
    obv_ma = np.zeros_like(obv)
    for i in range(ma_window - 1, len(obv)):
        obv_ma[i] = np.mean(obv[i - ma_window + 1:i + 1])
    
    signal = np.zeros_like(obv, dtype=np.float64)
    for i in range(window - 1, len(obv)):
        if obv[i] > obv_ma[i] + threshold:
            signal[i] = 1.0
        elif obv[i] < obv_ma[i] - threshold:
            signal[i] = 0.0
        else:
            signal[i] = 0.0
    
    return signal
