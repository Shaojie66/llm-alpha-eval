from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_26'
THESIS = (
    "Trend following captures momentum during sustained directional moves. "
    "A rolling peak-to-close drawdown circuit breaker acts as a defensive mechanism "
    "to exit positions when price collapses relative to recent highs, protecting "
    "capital from momentum reversals or flash crashes. The losing side is the "
    "market maker or liquidity provider caught in the sudden exit of trend followers."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting, sideways markets where trend signals "
    "generate whipsaws and the drawdown breaker triggers too late to prevent "
    "multiple small losses."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'ema_fast': [12, 24, 48],
    'ema_slow': [60, 120, 240],
    'drawdown_threshold': [0.02, 0.05, 0.10]
}

def valid(**params) -> bool:
    """Validates parameter logic."""
    if params['ema_fast'] >= params['ema_slow']:
        return False
    if params['drawdown_threshold'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized trend-following signal with a drawdown circuit breaker.
    
    Logic:
    1. Trend: Close > EMA(fast) AND Close > EMA(slow)
    2. Circuit Breaker: Close < (Rolling_Max(Close) * (1 - threshold))
    3. Position: 1.0 if Trend is True AND Circuit Breaker is False, else 0.0
    """
    close = df['close'].values
    n = len(close)
    
    # Initialize output
    sig = np.zeros(n, dtype=np.float64)
    
    # Calculate EMAs using pandas for vectorization efficiency
    # We use pandas series to leverage the optimized ewm method
    close_series = df['close']
    ema_f = close_series.ewm(span=params['ema_fast'], adjust=False).mean().values
    ema_s = close_series.ewm(span=params['ema_slow'], adjust=False).mean().values
    
    # Calculate rolling peak (running maximum)
    # Using pandas rolling max for stability
    rolling_max = close_series.rolling(window=params['ema_slow'], min_periods=1).max().values
    
    # Trend Condition: Price is above both EMAs
    trend_on = (close > ema_f) & (close > ema_s)
    
    # Drawdown Condition: Price is within a certain % of the rolling peak
    # We want to stay invested if (close / rolling_max) > (1 - threshold)
    # The breaker triggers if (close / rolling_max) <= (1 - threshold)
    drawdown_limit = 1.0 - params['drawdown_threshold']
    breaker_active = (close / rolling_max) <= drawdown_limit
    
    # Combined Signal: Trend must be on AND breaker must NOT be active
    # We use bitwise & for numpy boolean arrays
    combined = trend_on & (~breaker_active)
    
    # Convert boolean to float 0.0 or 1.0
    sig = combined.astype(np.float64)
    
    # Warmup: Zero out indices where we don't have enough data for the slow EMA
    # or where the rolling window hasn't stabilized
    warmup_idx = params['ema_slow']
    sig[:warmup_idx] = 0.0
    
    # Ensure finite values
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    
    return sig
