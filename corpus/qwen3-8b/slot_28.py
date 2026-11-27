import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_28'
THESIS = 'This strategy exploits multi-horizon trend alignment by combining fast and slow trend filters. The fast filter captures short-term momentum, while the slow filter identifies long-term trends. The losing side is typically the market maker, who incurs costs from frequent and misaligned trades.'
FAILS_WHEN = 'This hypothesis fails during choppy or range-bound markets where trend filters are unreliable. It also fails during sudden news-driven volatility where trends reverse rapidly, causing misalignment between fast and slow filters.'

GRID = {
    'fast_length': [5, 10, 20],
    'slow_length': [50, 100, 200],
    'threshold': [0.02, 0.05, 0.10]
}

def valid(fast_length: int, slow_length: int, threshold: float) -> bool:
    return fast_length > 0 and slow_length > fast_length and threshold > 0

def signal(df: pd.DataFrame, fast_length: int, slow_length: int, threshold: float) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    signal = np.zeros(n, dtype=np.float64)
    
    # Fast trend filter (simple moving average crossover)
    fast_ma = np.zeros(n)
    fast_ma[fast_length:] = np.convolve(close, np.ones(fast_length) / fast_length, mode='valid')
    fast_trend = np.sign(close[fast_length:] - fast_ma)
    
    # Slow trend filter (simple moving average crossover)
    slow_ma = np.zeros(n)
    slow_ma[slow_length:] = np.convolve(close, np.ones(slow_length) / slow_length, mode='valid')
    slow_trend = np.sign(close[slow_length:] - slow_ma)
    
    # Align trends
    aligned = np.zeros(n - max(fast_length, slow_length))
    for i in range(len(aligned)):
        fast = fast_trend[i + fast_length - 1]
        slow = slow_trend[i + slow_length - 1]
        aligned[i] = 1.0 if (fast > 0 and slow > 0) or (fast < 0 and slow < 0) else 0.0
    
    # Apply threshold to filter out weak signals
    signal[fast_length:] = np.where(np.abs(aligned) > threshold, aligned, 0.0)
    
    # Zero out warmup bars
    signal[:fast_length] = 0.0
    
    return signal
