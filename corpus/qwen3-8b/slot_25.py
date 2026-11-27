import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_25'
THESIS = 'Weekly Cycle Momentum Reset captures the momentum persistence of price movements aligned with institutional rebalancing cycles. The strategy assumes that institutional traders reset their positions at the end of each week, creating a predictable momentum pattern. The losing side is the market maker who provides liquidity during these reset periods.'
FAILS_WHEN = 'This hypothesis fails during periods of high volatility or market closure on weekends, as the weekly cycle assumption breaks down. It also fails during market holidays or when institutional rebalancing is not synchronized with the weekly cycle.'

GRID = {
    'window': [168, 224, 280],
    'threshold': [0.01, 0.02, 0.03]
}

def valid(window: int, threshold: float) -> bool:
    return window > 0 and threshold > 0

def signal(df: pd.DataFrame, window: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    for i in range(window, n):
        # Calculate the return over the past window bars
        ret = close[i] / close[i - window] - 1
        if abs(ret) > threshold:
            # If the return is above the threshold, take a long position
            signal[i] = 1.0
        else:
            # Otherwise, hold flat
            signal[i] = 0.0
    
    return signal
