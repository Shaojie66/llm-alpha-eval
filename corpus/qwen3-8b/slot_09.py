import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_09'
THESIS = 'This strategy identifies mean-reversion opportunities in lower Bollinger bands, but only when a slower trend filter indicates no strong downtrend. The losing side is the market during strong trending regimes where the trend filter fails to guard against false reversals.'
FAILS_WHEN = 'The strategy fails during strong trending regimes where the slow trend filter is negative, allowing entries into false reversals. It also fails during low volatility periods where Bollinger bands compress, reducing reversal opportunities.'

GRID = {
    'bb_length': [20, 50, 100],
    'bb_std_dev': [1.0, 1.5, 2.0],
    'trend_length': [50, 100, 200],
    'trend_std_dev': [1.0, 1.5, 2.0],
    'trend_filter': [0.0, 0.5, 1.0]
}

def valid(**params) -> bool:
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    bb_length = params['bb_length']
    bb_std_dev = params['bb_std_dev']
    trend_length = params['trend_length']
    trend_std_dev = params['trend_std_dev']
    trend_filter = params['trend_filter']
    
    close = df['close'].values
    n = len(close)
    signal_array = np.zeros(n, dtype=np.float64)
    
    # Calculate Bollinger Bands
    bb_mean = pd.Series(close).rolling(window=bb_length).mean().values
    bb_std = pd.Series(close).rolling(window=bb_length).std().values
    lower_band = bb_mean - bb_std_dev * bb_std
    
    # Calculate trend filter (simple moving average of the lower band)
    trend_mean = pd.Series(lower_band).rolling(window=trend_length).mean().values
    trend_dev = pd.Series(lower_band).rolling(window=trend_length).std().values
    trend_filter_array = trend_mean + trend_filter * trend_dev
    
    # Generate signal
    for t in range(bb_length, n):
        if pd.isna(lower_band[t]) or pd.isna(trend_filter_array[t]):
            continue
        if close[t] < lower_band[t] and trend_filter_array[t] >= 0:
            signal_array[t] = 1.0
        else:
            signal_array[t] = 0.0
    
    return signal_array
