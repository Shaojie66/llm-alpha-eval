from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_23'
THESIS = (
    "The hypothesis exploits the tendency of liquidity providers and institutional rebalancers "
    "to follow momentum established during the most recent 24-hour cycle. "
    "The losing side is the mean-reverting liquidity provider who underestimates the "
    "directional persistence of intraday trend-following flows."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting, range-bound regimes where price action "
    "oscillates within a tight band without directional bias. "
    "It also fails during sudden, high-volatility regime shifts where previous momentum is instantly invalidated."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'lookback_h': [12, 24, 48],
    'threshold': [0.001, 0.005, 0.01],
    'vol_window': [24, 48, 72]
}

def valid(**params) -> bool:
    if params['lookback_h'] <= 0:
        return False
    if params['vol_window'] <= 0:
        return False
    if params['threshold'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Calculates a momentum signal based on the cumulative return over a rolling 
    lookback window, normalized by the rolling volatility of that period.
    """
    lookback = int(params.get('lookback_h', 24))
    threshold = float(params.get('threshold', 0.005))
    vol_window = int(params.get('vol_window', 48))

    # Calculate log returns for stability in rolling calculations
    # r_t = log(close_t / close_{t-1})
    log_ret = np.log(df['close'] / df['close'].shift(1))

    # 1. Calculate the cumulative return over the lookback period
    # We use the sum of log returns to represent the log of the price ratio
    # log(P_t / P_{t-lookback}) = sum(log_ret from t-lookback+1 to t)
    rolling_log_ret = log_ret.rolling(window=lookback).sum()

    # 2. Calculate volatility (standard deviation of log returns) over vol_window
    rolling_vol = log_ret.rolling(window=vol_window).std()

    # 3. Calculate Risk-Adjusted Momentum (Sharpe-like ratio of the window)
    # This normalizes the trend by the recent realized volatility
    adj_momentum = rolling_log_ret / rolling_vol

    # Initialize signal array
    sig = np.zeros(len(df), dtype=np.float64)

    # 4. Generate binary signal: 1.0 if momentum exceeds threshold, else 0.0
    # We use the absolute value of adj_momentum to capture strong directional moves
    # but the prompt implies continuation, so we look for positive momentum.
    # To allow for both directions in a generic sense, we'd use sign, 
    # but the requirement is Long-flat (0 or 1).
    # Therefore, we only go long if momentum is strongly positive.
    
    # Vectorized mask application
    mask = adj_momentum > threshold
    sig[mask] = 1.0

    # Handle warmup: Ensure bars where indicators are NaN are 0.0
    # (Already handled by np.zeros initialization, but we ensure finite)
    sig[~np.isfinite(sig)] = 0.0
    
    # Ensure we don't use data from the future (already satisfied by rolling)
    # and ensure we respect the warmup period
    warmup = max(lookback, vol_window)
    sig[:warmup] = 0.0

    return sig
