from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_28'
THESIS = (
    "Trend following momentum is more robust when short-term price action aligns with long-term structural trends. "
    "By requiring both a fast EMA and a slow EMA to be in a positive slope regime, we filter out "
    "mean-reverting noise and 'fake-outs' that occur during minor pullbacks in a larger bull market. "
    "The losing side is the liquidity provider/market maker caught in high-volatility trend reversals."
)
FAILS_WHEN = (
    "The strategy fails in sideways, range-bound markets where price oscillates around the EMAs, "
    "causing frequent whipsaws and high transaction costs. It also fails during sudden, "
    "high-volatility regime shifts where the slow trend lags significantly behind the price drop."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'fast_period': [12, 24, 48],
    'slow_period': [168, 336, 504],
    'slope_threshold': [0.0001, 0.0005, 0.001]
}

def valid(**params) -> bool:
    """Validates that periods are positive and fast < slow."""
    if params.get('fast_period', 0) <= 0:
        return False
    if params.get('slow_period', 0) <= 0:
        return False
    if params.get('fast_period') >= params.get('slow_period'):
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of dual-timeframe trend alignment.
    Requires both fast and slow EMAs to have a positive slope exceeding a threshold.
    """
    fast_p = int(params.get('fast_period', 24))
    slow_p = int(params.get('slow_period', 240))
    threshold = float(params.get('slope_threshold', 0.0001))

    # Calculate EMAs
    # Using ewm with adjust=False to mimic standard recursive EMA formula
    fast_ema = df['close'].ewm(span=fast_p, adjust=False).mean()
    slow_ema = df['close'].ewm(span=slow_p, adjust=False).mean()

    # Calculate slopes (change in EMA over 1 bar)
    # We use the difference to determine if the trend is upward
    fast_slope = fast_ema.diff()
    slow_slope = slow_ema.diff()

    # Normalize slope by price to make it scale-invariant (percentage change in EMA)
    # This ensures the threshold works across different price levels
    fast_slope_pct = fast_slope / df['close'].shift(1)
    slow_slope_pct = slow_slope / df['close'].shift(1)

    # Signal: Both fast and slow trends must be positive and above threshold
    # We use .values for numpy speed
    fast_cond = (fast_slope_pct > threshold).values
    slow_cond = (slow_slope_pct > threshold).values
    
    # Combine conditions
    sig = np.where(fast_cond & slow_cond, 1.0, 0.0)

    # Handle warmup: Ensure we don't signal before the slow EMA has stabilized
    # A common heuristic is 2 * slow_period
    warmup = slow_p * 2
    sig[:warmup] = 0.0

    # Ensure finite values
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
