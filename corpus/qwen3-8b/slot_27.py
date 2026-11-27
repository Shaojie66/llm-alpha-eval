import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_27'
THESIS = 'Volatility-Adjusted Risk-Reward Momentum suggests that positions should be taken when the rolling mean return exceeds the rolling standard deviation multiplied by a hurdle rate. The losing side is the market during periods of extreme volatility or mean reversion.'
FAILS_WHEN = 'This hypothesis fails during periods of extreme volatility or mean reversion, where the risk-reward ratio becomes inverted. It also fails in trending markets with low volatility, where the hurdle rate may be too high to trigger trades.'

GRID = {
    'hurdle': [0.5, 1.0, 1.5],
    'window': [20, 50, 100],
    'lookback': [5, 10, 20]
}

def valid(hurdle: float, window: int, lookback: int) -> bool:
    return hurdle > 0 and window > 0 and lookback > 0

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hurdle = params['hurdle']
    window = params['window']
    lookback = params['lookback']
    
    close = df['close'].values
    returns = np.log(close[1:] / close[:-1])
    
    # Rolling mean return over window
    rolling_mean_return = pd.Series(returns).rolling(window=window, min_periods=1).mean().values
    
    # Rolling standard deviation over window
    rolling_std = pd.Series(returns).rolling(window=window, min_periods=1).std().values
    
    # Signal: long when rolling_mean_return / rolling_std > hurdle
    signal_array = np.zeros(len(df), dtype=np.float64)
    
    # Warmup period
    warmup = max(window, lookback)
    signal_array[:warmup] = 0.0
    
    for t in range(warmup, len(df)):
        # Compute rolling mean return and std up to t
        mean_return = rolling_mean_return[t]
        std = rolling_std[t]
        
        # Check if std is zero to avoid division by zero
        if std == 0:
            signal_array[t] = 0.0
            continue
        
        # Compute risk-adjusted return
        risk_adjusted_return = mean_return / std
        
        # Long if risk-adjusted return exceeds hurdle
        if risk_adjusted_return > hurdle:
            signal_array[t] = 1.0
        else:
            signal_array[t] = 0.0
    
    return signal_array
