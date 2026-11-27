from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_24'
THESIS = """
Persistent intraday buying pressure (positive close-to-open drift) indicates strong directional conviction from market participants. 
By staying long only when the rolling average of intraday returns is positive, we capture momentum while avoiding periods of 
indecision or mean-reverting 'washout' volatility. The losing side is the trend-follower caught in mean-reverting, 
high-volatility regimes where intraday price action is erratic.
"""
FAILS_WHEN = """
The strategy fails in mean-reverting 'choppy' regimes where intraday candles frequently flip signs (e.g., high-volatility 
sideways markets). It also suffers during sudden trend reversals where the lagging rolling average remains positive 
just as the macro trend turns bearish.
"""

GRID = {
    'window': [5, 12, 24],
    'threshold': [0.0001, 0.0005, 0.001],
    'min_vol_ma': [10, 20, 30]
}

def valid(**params) -> bool:
    if params['window'] <= 0:
        return False
    if params['threshold'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements an Intraday Open-to-Close Drift Filter.
    
    Logic:
    1. Calculate intraday return: (close - open) / open.
    2. Calculate rolling mean of this return over 'window'.
    3. Calculate rolling mean of volume over 'min_vol_ma' to ensure liquidity.
    4. Signal is 1.0 if rolling intraday return > threshold AND current volume > rolling volume mean.
    5. Otherwise 0.0.
    """
    window = int(params.get('window', 12))
    threshold = float(params.get('threshold', 0.0005))
    min_vol_ma = int(params.get('min_vol_ma', 20))
    
    # Calculate intraday return (close-to-open)
    # Avoid division by zero by using a small epsilon if necessary, 
    # but in liquid spot assets open is usually > 0.
    intraday_ret = (df['close'] - df['open']) / df['open']
    
    # Rolling average of intraday returns
    rolling_ret = intraday_ret.rolling(window=window).mean()
    
    # Volume filter: ensure we are in a regime of relative liquidity/activity
    rolling_vol = df['volume'].rolling(window=min_vol_ma).mean()
    
    # Generate binary signal
    # We use .values to ensure we return a numpy array
    # Condition: positive drift above threshold AND volume is above its average
    # (Volume filter acts as a proxy for 'conviction' or 'active participation')
    
    sig = np.where(
        (rolling_ret > threshold) & (df['volume'] > rolling_vol),
        1.0,
        0.0
    )
    
    # Handle warmup: zero out indices where rolling windows are not yet full
    # The first max(window, min_vol_ma) - 1 bars should be 0.0
    warmup = max(window, min_vol_ma) - 1
    sig[:warmup] = 0.0
    
    # Ensure finite values
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
