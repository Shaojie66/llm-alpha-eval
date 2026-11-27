import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_05'
THESIS = 'The hypothesis assumes that price trends persist when the close price remains above a rolling volume-weighted average price (VWAP) by a buffer. The long position is held until the close price falls below the VWAP, implying that the market participants who are losing are those who are shorting the trend.'
FAILS_WHEN = 'This hypothesis fails in ranging markets where price oscillates around the VWAP without a clear trend. It also fails during sudden news-driven price spikes that invalidate the VWAP trend signal.'

GRID = {
    'window': [20, 50, 100],
    'buffer': [0.01, 0.02, 0.03],
    'threshold': [0.005, 0.01, 0.015]
}

def valid(**params: Any) -> bool:
    return True

def signal(df: pd.DataFrame, **params: Any) -> np.ndarray:
    window = params['window']
    buffer = params['buffer']
    threshold = params['threshold']
    
    # Calculate rolling VWAP
    df['vwap'] = (df['close'] * df['volume']).rolling(window=window, min_periods=window).mean() / df['volume'].rolling(window=window, min_periods=window).sum()
    
    # Calculate the buffer amount
    df['buffer_amount'] = df['vwap'] * buffer
    
    # Calculate the trend signal
    df['trend'] = (df['close'] - df['vwap']) > df['buffer_amount']
    
    # Determine the position based on the trend and threshold
    df['position'] = np.where(df['trend'] & (df['close'] - df['vwap']) > df['buffer_amount'] * threshold, 1.0, 0.0)
    
    # Zero out warmup bars
    df['position'] = np.where(df.index < window, 0.0, df['position'])
    
    return df['position'].values
