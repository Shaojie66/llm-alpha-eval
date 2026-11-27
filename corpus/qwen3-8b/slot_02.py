import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_02'
THESIS = 'The hypothesis assumes that price breaks out of a Donchian Channel on upside range expansion, indicating strong bullish momentum. The losing side is the short sellers who are forced to cover at higher prices. The strategy enters long when the close exceeds the upper band and exits when the close falls below the lower band.'
FAILS_WHEN = 'The hypothesis fails during ranging markets with no clear breakout, or during rapid mean reversion where the breakout is quickly reversed. It also fails during news-driven volatility where the channel is not representative of the true price action.'

GRID = {
    'lookback': list(range(20, 60, 10)),
    'channel_width': [1.0, 1.5, 2.0],
    'exit_lookback': list(range(5, 15, 5))
}

def valid(lookback: int, channel_width: float, exit_lookback: int) -> bool:
    return lookback > 0 and channel_width > 0 and exit_lookback > 0

def signal(df: pd.DataFrame, lookback: int, channel_width: float, exit_lookback: int) -> np.ndarray:
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    n = len(close)
    pos = np.zeros(n, dtype=np.float64)
    
    # Calculate upper and lower bands
    upper = np.roll(np.nanpercentile(high, 100 - channel_width * 100 / 2, axis=0, method='nearest'), lookback)
    lower = np.roll(np.nanpercentile(low, channel_width * 100 / 2, axis=0, method='nearest'), lookback)
    
    # Warmup period
    warmup = lookback + 1
    pos[warmup - 1:] = 0.0
    
    # Entry condition: close > upper
    entry = (close[warmup - 1:] > upper[warmup - 1:])
    pos[warmup - 1 + np.where(entry)[0]] = 1.0
    
    # Exit condition: close < lower (lookback periods after entry)
    exit_mask = np.zeros_like(pos, dtype=bool)
    for i in range(warmup, n):
        if pos[i - 1] == 1.0:
            exit_mask[i] = close[i] < lower[i - exit_lookback]
    
    pos[exit_mask] = 0.0
    
    return pos
