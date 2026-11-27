import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_29'
THESIS = 'The Efficiency-Ratio Adaptive Trend hypothesis posits that directional trends can be identified by the ratio of net displacement to path length. Long positions are held during clean trends where this ratio exceeds a threshold, capturing the directional momentum of the market. The losing side is the market maker, who incurs costs from frequent trading and adverse price movements.'
FAILS_WHEN = 'This hypothesis fails in ranging markets with high volatility and low trend strength, where the efficiency ratio fluctuates around the threshold, leading to frequent false signals and reduced profitability. It also fails during sudden news-driven price spikes that invalidate the trend assumptions.'

GRID = {
    'threshold': [0.3, 0.4, 0.5],
    'lookback': [20, 40, 60]
}

def valid(**params: Any) -> bool:
    return True

def signal(df: pd.DataFrame, **params: Any) -> np.ndarray:
    threshold = params.get('threshold', 0.4)
    lookback = params.get('lookback', 40)
    
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    for i in range(lookback, n):
        # Calculate net displacement
        net_displacement = close[i] - close[i - lookback]
        
        # Calculate path length
        path_length = np.sum(np.abs(close[1:i] - close[0:i-1]))
        
        # Avoid division by zero
        if path_length == 0:
            signal[i] = 0.0
            continue
        
        efficiency_ratio = net_displacement / path_length
        
        if efficiency_ratio > threshold:
            signal[i] = 1.0
        else:
            signal[i] = 0.0
    
    return signal
