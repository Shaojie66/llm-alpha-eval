import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_10'
THESIS = 'The hypothesis posits that candles with long lower wicks (indicating strong buying pressure) are followed by mean reversion bounces. The losing side is the liquidity providers who are forced to sell at the close of such candles.'
FAILS_WHEN = 'This hypothesis fails during trending markets with strong directional momentum, where lower wick candles are not followed by bounces but instead continue trending. It also fails during low-liquidity environments where wick lengths are not reliable indicators.'

GRID = {
    'wicks_threshold': [0.05, 0.10, 0.15],
    'bounce_window': [3, 5, 7]
}

def valid(**params: Any) -> bool:
    return True

def signal(df: pd.DataFrame, **params: Any) -> np.ndarray:
    wicks_threshold = params['wicks_threshold']
    bounce_window = params['bounce_window']
    
    close = df['close'].values
    low = df['low'].values
    high = df['high'].values
    
    wick_length = (high - low) / close  # Normalize wick length relative to close
    lower_wick = (close - low) / close  # Lower wick as a proportion of close
    upper_wick = (high - close) / close  # Upper wick as a proportion of close
    
    # Identify lower wick rejection candles
    lower_wick_rejection = (lower_wick > wicks_threshold) & (upper_wick < 0.05)
    
    # Calculate simple returns for the next bar
    r = (close[1:] / close[:-1] - 1)
    
    # Initialize signal array
    signal = np.zeros(len(df), dtype=np.float64)
    
    # For each bar, check if it's a lower wick rejection and if the next bar's return is positive
    for i in range(len(df) - 1):
        if lower_wick_rejection[i]:
            # Check if the next bar's return is positive
            if r[i] > 0:
                signal[i + 1] = 1.0
    
    # Zero out warmup bars (first few bars where indicators are undefined)
    signal[:5] = 0.0
    
    return signal
