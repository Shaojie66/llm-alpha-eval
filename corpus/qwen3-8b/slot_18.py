import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_18'
THESIS = 'The Amihud Illiquidity Regime Filter exploits the inverse relationship between price impact and dollar volume. When the absolute return is disproportionately large relative to dollar volume, it signals a thin-liquidity environment where large trades can cause sharp drawdowns. The losing side is market participants who are forced to execute large orders in such illiquid conditions.'
FAILS_WHEN = 'This hypothesis fails in highly liquid markets with consistent volume and moderate price movements. It also fails during extreme volatility or market crashes where price impact is not reliably proportional to dollar volume.'

GRID = {
    'window': [20, 50, 100],
    'threshold': [0.05, 0.1, 0.2]
}

def valid(window: int, threshold: float) -> bool:
    return window >= 10 and threshold > 0

def signal(df: pd.DataFrame, window: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    ret = close[1:] / close[:-1] - 1
    abs_ret = np.abs(ret)
    dollar_volume = close * volume
    dollar_volume = np.roll(dollar_volume, shift=1)
    dollar_volume[0] = 0

    rolling_abs_ret = np.zeros_like(abs_ret)
    rolling_dollar_volume = np.zeros_like(dollar_volume)

    for i in range(len(df) - window):
        rolling_abs_ret[i + window] = np.mean(abs_ret[i:i + window])
        rolling_dollar_volume[i + window] = np.mean(dollar_volume[i:i + window])

    impact = abs_ret / rolling_dollar_volume
    impact[impact == np.inf] = 0
    signal = np.zeros(len(df), dtype=np.float64)
    signal[window:] = (impact[window:] > threshold).astype(np.float64)
    signal[:window] = 0.0
    return signal
