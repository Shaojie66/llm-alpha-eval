from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_27'
THESIS = (
    "Captures assets exhibiting high risk-adjusted momentum by filtering for trends "
    "where the return per unit of volatility is expanding. The losing side is "
    "trend-followers caught in mean-reverting 'whipsaw' regimes where volatility "
    "spikes without directional conviction."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility, sideways markets (mean reversion) "
    "where the rolling Sharpe ratio fluctuates rapidly between positive and negative "
    "values, triggering excessive turnover and transaction cost erosion."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'window': [12, 24, 48],
    'hurdle': [0.1, 0.2, 0.3],
    'vol_window': [12, 24, 48]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params['window'] <= 0 or params['vol_window'] <= 0:
        return False
    if params['hurdle'] < 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Computes a volatility-adjusted momentum signal.
    
    Logic:
    1. Calculate log returns.
    2. Calculate rolling mean of returns over 'window'.
    3. Calculate rolling standard deviation of returns over 'vol_window'.
    4. Compute 'Rolling Sharpe' = mean / std.
    5. Signal is 1.0 if Rolling Sharpe > hurdle, else 0.0.
    """
    window = int(params.get('window', 24))
    vol_window = int(params.get('vol_window', 24))
    hurdle = float(params.get('hurdle', 0.2))

    # Calculate simple returns for the target return calculation
    # r[t] = close[t] / close[t-1] - 1
    # We use log returns for more stable rolling statistics
    log_ret = np.log(df['close'] / df['close'].shift(1))
    
    # Rolling mean of log returns
    # Note: Using log returns as a proxy for momentum magnitude
    rolling_mean = log_ret.rolling(window=window).mean()
    
    # Rolling volatility (std of log returns)
    rolling_std = log_ret.rolling(window=vol_window).std()
    
    # Risk-adjusted momentum (Sharpe-like ratio)
    # We avoid division by zero by using a small epsilon or handling NaNs via pandas
    risk_adj_momentum = rolling_mean / rolling_std
    
    # Generate binary signal
    # pos[t] = 1 if risk_adj_momentum[t] > hurdle else 0
    # We must ensure we only use data up to t.
    # The signal is decided at close of t, to be held for t+1.
    sig = np.where(risk_adj_momentum > hurdle, 1.0, 0.0)
    
    # Handle warmup: ensure indices where indicators are NaN are 0.0
    # The first 'max(window, vol_window)' bars will be NaN
    warmup = max(window, vol_window)
    sig[:warmup] = 0.0
    
    # Ensure finite values and correct shape
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
