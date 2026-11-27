from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_03'
THESIS = (
    "The strategy exploits positive autocorrelation in returns driven by trend-following behavior and liquidity constraints. "
    "By scaling the momentum signal by realized volatility, we normalize the signal strength across different market regimes, "
    "ensuring we only enter when the trend is statistically significant relative to noise. "
    "The losing side is the mean-reverting trader who provides liquidity during strong breakout moves."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility mean-reverting regimes or 'whipsaw' markets. "
    "In these environments, the threshold-based entry triggers on momentum that immediately reverses, "
    "leading to significant drawdown from transaction costs and adverse price action."
)

GRID = {
    'lookback': [12, 24, 48],
    'vol_lookback': [24, 48, 72],
    'threshold': [0.5, 1.0, 1.5]
}

def valid(**params) -> bool:
    """Validates that lookback periods are positive and logical."""
    if params.get('lookback', 0) <= 0:
        return False
    if params.get('vol_lookback', 0) <= 0:
        return False
    if params.get('threshold', 0) <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of volatility-scaled momentum.
    
    Logic:
    1. Calculate log returns.
    2. Calculate cumulative log returns over 'lookback' window.
    3. Calculate rolling standard deviation of log returns over 'vol_lookback' window.
    4. Signal = 1.0 if (cum_log_ret / vol) > threshold, else 0.0.
    """
    lookback = int(params.get('lookback', 24))
    vol_lookback = int(params.get('vol_lookback', 48))
    threshold = float(params.get('threshold', 1.0))

    # Calculate log returns: ln(close_t / close_{t-1})
    # Using log returns makes cumulative sum equivalent to log of product
    log_ret = np.log(df['close'] / df['close'].shift(1))
    
    # Cumulative log return over the lookback window
    # sum(log_ret[t-lookback+1 : t])
    cum_log_ret = log_ret.rolling(window=lookback).sum()
    
    # Realized volatility (standard deviation of log returns)
    # We use the standard deviation of the returns themselves as the scaling factor
    realized_vol = log_ret.rolling(window=vol_lookback).std()
    
    # Calculate the volatility-scaled momentum signal
    # Avoid division by zero or NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        scaled_momentum = cum_log_ret / realized_vol
    
    # Generate binary signal
    # pos[t] = 1 if scaled_momentum[t] > threshold
    # We use .values to ensure we return a numpy array
    sig = np.where(scaled_momentum > threshold, 1.0, 0.0)
    
    # Ensure finite values and handle warmup period
    # Warmup period is max(lookback, vol_lookback)
    warmup = max(lookback, vol_lookback)
    sig[:warmup] = 0.0
    
    # Final safety check for NaNs/Infs resulting from calculation
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    
    return sig.astype(np.float64)
