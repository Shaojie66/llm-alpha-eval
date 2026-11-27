import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_01'
THESIS = 'The dual EMA crossover strategy exploits medium-horizon trend persistence by buying when the short-term EMA crosses above the long-term EMA and selling when the short-term EMA crosses below the long-term EMA. The losing side is typically the market makers who provide liquidity during trend reversals.'
FAILS_WHEN = 'This strategy fails in ranging (non-trending) markets where EMAs oscillate without clear crossovers. It also fails in highly volatile or news-driven environments where EMAs lag significant price movements.'

GRID = {
    'ema_short': [9, 18, 27],
    'ema_long': [27, 36, 45]
}

def valid(ema_short: int, ema_long: int) -> bool:
    return ema_short < ema_long

def signal(df: pd.DataFrame, ema_short: int, ema_long: int) -> np.ndarray:
    close = df['close'].values
    n = len(close)
    result = np.zeros(n, dtype=np.float64)
    
    # Compute EMA using a vectorized approach
    def ema(values, period):
        alpha = 2 / (period + 1)
        ema = np.zeros_like(values, dtype=np.float64)
        ema[0] = values[0]
        for i in range(1, n):
            ema[i] = ema[i-1] + alpha * (values[i] - ema[i-1])
        return ema
    
    ema_short_values = ema(close, ema_short)
    ema_long_values = ema(close, ema_long)
    
    # Compute crossover signals
    crossover = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        if ema_short_values[i] > ema_long_values[i] and ema_short_values[i-1] <= ema_long_values[i-1]:
            crossover[i] = 1
        elif ema_short_values[i] < ema_long_values[i] and ema_short_values[i-1] >= ema_long_values[i-1]:
            crossover[i] = -1
    
    # Generate position signal
    pos = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if crossover[i] == 1:
            pos[i] = 1.0
        elif crossover[i] == -1:
            pos[i] = 0.0
        else:
            pos[i] = pos[i-1]
    
    # Apply transaction cost
    trade_mask = np.abs(np.diff(pos)) > 0
    trade_mask = np.roll(trade_mask, 1)
    trade_mask[0] = False
    cost = np.zeros(n, dtype=np.float64)
    cost[trade_mask] = -0.0010  # 10 bps transaction cost
    
    # Apply position to returns
    returns = (df['close'].values[1:] / df['close'].values[:-1] - 1)
    result = pos[:-1] * (returns + cost[1:])
    
    # Zero out warmup bars
    result[:ema_short] = 0.0
    
    return result
