import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_16'
THESIS = 'Volume-Confirmed Upside Breakout strategies exploit price gaps above a rolling high, validated by a surge in relative volume. The losing side is typically the short sellers who are forced to cover at higher prices.'
FAILS_WHEN = 'This hypothesis fails in low-volume environments where price gaps are not confirmed by volume. It also fails in highly volatile markets with rapid reversals, where the breakout is quickly invalidated.'

GRID = {
    'window': [20, 50, 100],
    'volume_multiplier': [1.5, 2.0, 2.5],
    'confirmation_period': [3, 5, 7]
}

def valid(window: int, volume_multiplier: float, confirmation_period: int) -> bool:
    return window > 0 and volume_multiplier > 0 and confirmation_period > 0

def signal(df: pd.DataFrame, window: int, volume_multiplier: float, confirmation_period: int) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    high = df['high'].values
    low = df['low'].values
    open_ = df['open'].values
    idx = df.index

    # Calculate rolling high
    rolling_high = pd.Series(high).rolling(window=window, min_periods=1).max().values

    # Calculate relative volume
    avg_volume = pd.Series(volume).rolling(window=window, min_periods=1).mean().values
    rel_volume = volume / avg_volume

    # Initialize signal array
    signal = np.zeros(len(df), dtype=np.float64)

    # Warmup period
    warmup = window + confirmation_period
    signal[:warmup] = 0.0

    for t in range(warmup, len(df)):
        # Check if close is above rolling high
        if close[t] > rolling_high[t]:
            # Check if volume is above multiplier
            if rel_volume[t] > volume_multiplier:
                # Check if the breakout is confirmed over the confirmation period
                breakout_start = max(0, t - confirmation_period)
                breakout_high = np.max(high[breakout_start:t+1])
                breakout_close = close[t]
                if breakout_close > breakout_high:
                    signal[t] = 1.0
                else:
                    signal[t] = 0.0
            else:
                signal[t] = 0.0
        else:
            signal[t] = 0.0

    return signal
