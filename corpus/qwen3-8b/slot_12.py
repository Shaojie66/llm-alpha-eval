import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_12'
THESIS = 'Volatility Squeeze Breakout strategies capitalize on periods of low volatility (compression) by entering long positions when volatility spikes (expansion) coincides with upward close momentum. The losing side is typically the short-term volatility sellers who are caught off-guard by the sudden price move.'
FAILS_WHEN = 'This strategy fails during trending markets with persistent volatility compression, as the breakout signal may not materialize. It also fails during high volatility spikes without accompanying upward momentum, leading to false positives.'

GRID = {
    'volatility_window': [20, 50, 100],
    'momentum_window': [5, 10, 20],
    'threshold': [0.01, 0.02, 0.03]
}

def valid(volatility_window: int, momentum_window: int, threshold: float) -> bool:
    return isinstance(volatility_window, int) and isinstance(momentum_window, int) and isinstance(threshold, float)

def signal(df: pd.DataFrame, volatility_window: int, momentum_window: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    n = len(close)
    pos = np.zeros(n, dtype=np.float64)
    
    # Calculate rolling high-low range
    high_low_range = (df['high'] - df['low']).rolling(window=volatility_window, min_periods=1).mean()
    
    # Calculate momentum
    momentum = (close[-momentum_window:] - close[:-momentum_window]) / close[:-momentum_window]
    
    # Identify volatility expansion and upward momentum
    volatility_expanded = high_low_range > high_low_range.shift(1) * (1 + threshold)
    upward_momentum = momentum > 0
    
    # Generate signal
    signal = np.zeros(n, dtype=np.float64)
    for i in range(volatility_window, n):
        if np.isnan(high_low_range[i]) or np.isnan(momentum[i - momentum_window]):
            continue
        if volatility_expanded[i] and upward_momentum[i - momentum_window]:
            signal[i] = 1.0
        else:
            signal[i] = 0.0
    
    # Apply transaction cost and long-flat logic
    pos[volatility_window:] = signal[volatility_window:]
    return pos
