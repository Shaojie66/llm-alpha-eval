import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_13'
THESIS = 'The Parkinson Range Volatility Filter exploits high-low range volatility to identify upside trends. The filter combines the range-based volatility measure with a rolling upper cap to avoid overfitting to extreme volatility regimes. The losing side is the market during low-volatility trending regimes or when the upper cap is breached.'
FAILS_WHEN = 'The hypothesis fails during low-volatility trending regimes where the upper cap suppresses valid trades. It also fails when the market exhibits extreme volatility that exceeds the rolling upper cap, leading to missed opportunities or false signals.'

GRID = {
    'volatility_window': [20, 50, 100],
    'upper_cap_multiplier': [1.5, 2.0, 2.5],
    'trend_window': [5, 10, 20]
}

def valid(volatility_window: int, upper_cap_multiplier: float, trend_window: int) -> bool:
    return isinstance(volatility_window, int) and volatility_window > 0 and \
           isinstance(upper_cap_multiplier, float) and upper_cap_multiplier > 0 and \
           isinstance(trend_window, int) and trend_window > 0

def signal(df: pd.DataFrame, volatility_window: int, upper_cap_multiplier: float, trend_window: int) -> np.ndarray:
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    n = len(df)
    signal = np.zeros(n, dtype=np.float64)
    
    # Calculate Parkinson volatility
    parkinson_vol = np.sqrt(1/4 * (np.log(high / low)**2))
    rolling_parkinson = np.zeros(n)
    for i in range(n):
        if i >= volatility_window - 1:
            rolling_parkinson[i] = np.nanmean(parkinson_vol[i - volatility_window + 1:i + 1])
        else:
            rolling_parkinson[i] = np.nan
    
    # Calculate rolling upper cap
    rolling_upper_cap = np.zeros(n)
    for i in range(n):
        if i >= volatility_window - 1:
            rolling_upper_cap[i] = np.nanmean(parkinson_vol[i - volatility_window + 1:i + 1]) * upper_cap_multiplier
        else:
            rolling_upper_cap[i] = np.nan
    
    # Calculate trend
    trend = np.zeros(n)
    for i in range(n):
        if i >= trend_window - 1:
            trend[i] = np.nanmean(close[i - trend_window + 1:i + 1])
        else:
            trend[i] = np.nan
    
    # Generate signal
    for i in range(n):
        if np.isnan(rolling_parkinson[i]) or np.isnan(rolling_upper_cap[i]) or np.isnan(trend[i]):
            continue
        if rolling_parkinson[i] < rolling_upper_cap[i] and close[i] > trend[i]:
            signal[i] = 1.0
        else:
            signal[i] = 0.0
    
    return signal
