import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_14'
THESIS = 'The hypothesis posits that when upside return variance exceeds downside return variance, the market is more likely to continue trending upwards. Long positions are held when upside volatility dominates downside risk, implying that the market is in a regime where risk is asymmetrically distributed. The losing side is the market maker or short sellers who face higher risk during such volatility asymmetry.'
FAILS_WHEN = 'This hypothesis fails in markets with low volatility or during periods of extreme volatility where upside and downside variances are not distinguishable. It also fails in markets with strong mean reversion or when volatility is not a reliable indicator of directional bias.'

GRID = {
    'window': [20, 50, 100],
    'threshold': [0.5, 0.75, 1.0]
}

def valid(**params) -> bool:
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    window = params['window']
    threshold = params['threshold']
    
    close = df['close'].values
    returns = np.log(close[1:] / close[:-1])
    
    # Calculate rolling upside and downside return variances
    upside_returns = returns[returns > 0]
    downside_returns = returns[returns < 0]
    
    # Compute rolling variances
    upside_var = np.zeros(len(returns))
    downside_var = np.zeros(len(returns))
    
    for i in range(len(returns)):
        start = max(0, i - window + 1)
        end = i + 1
        
        upside_var[i] = np.var(upside_returns[start:end]) if len(upside_returns[start:end]) > 0 else 0
        downside_var[i] = np.var(downside_returns[start:end]) if len(downside_returns[start:end]) > 0 else 0
    
    # Compute the ratio of upside to downside variance
    ratio = np.zeros(len(returns))
    ratio = np.where(downside_var > 0, upside_var / downside_var, 0)
    
    # Generate the signal: long when ratio exceeds threshold
    signal = np.zeros(len(df))
    signal[1:] = np.where(ratio > threshold, 1.0, 0.0)
    
    # Zero out warmup bars
    signal[:window] = 0.0
    
    return signal
