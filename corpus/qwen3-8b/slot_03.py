import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_03'
THESIS = 'This strategy assumes that multi-bar return autocorrelation exists, meaning past returns predict future returns. It goes long when the cumulative trailing log-return exceeds a volatility-scaled threshold, implying that the market is trending. The losing side is the market maker, who provides liquidity and incurs the cost of adverse price movements.'
FAILS_WHEN = 'This hypothesis fails in mean-reverting markets where past returns do not predict future returns. It also fails during periods of extreme volatility or sudden news events that disrupt the trend.'

GRID = {
    'threshold_multiplier': [0.5, 1.0, 1.5],
    'window': [20, 50, 100]
}

def valid(**params: Any) -> bool:
    return True

def signal(df: pd.DataFrame, **params: Any) -> np.ndarray:
    window = params['window']
    threshold_multiplier = params['threshold_multiplier']
    
    close = df['close'].values
    log_returns = np.log(close[1:] / close[:-1])
    
    rolling_mean = np.nanmean(log_returns, axis=0)
    rolling_std = np.nanstd(log_returns, axis=0)
    
    # Compute cumulative trailing log-return
    cumulative_log_return = np.zeros_like(log_returns)
    cumulative_log_return[0] = log_returns[0]
    for i in range(1, len(log_returns)):
        cumulative_log_return[i] = cumulative_log_return[i-1] + log_returns[i]
    
    # Compute volatility-scaled threshold
    threshold = threshold_multiplier * rolling_std * np.sqrt(window)
    
    # Compute signal
    signal = np.zeros_like(cumulative_log_return, dtype=np.float64)
    for i in range(len(cumulative_log_return)):
        if i >= window - 1:
            if cumulative_log_return[i] > threshold[i - window + 1]:
                signal[i] = 1.0
            else:
                signal[i] = 0.0
        else:
            signal[i] = 0.0
    
    return signal
