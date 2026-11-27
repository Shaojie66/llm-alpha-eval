from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_22'
THESIS = """
Institutional liquidity and volatility profiles shift significantly between weekday and weekend sessions. 
This strategy exploits the tendency for weekend price action to exhibit lower volume-weighted momentum 
compared to weekday sessions by using a trend-following filter that scales exposure based on the 
day-of-week microstructure. Retail traders often provide liquidity on weekends, leading to mean-reversion 
or noise, while institutions drive trends during the weekday.
"""
FAILS_WHEN = """
The strategy fails during 'regime shifts' where weekend volatility spikes significantly due to 
unforeseen news, or when a strong, persistent trend develops during low-liquidity weekend hours 
that the trend filter fails to capture due to lagging indicators.
"""

GRID = {
    'ema_fast': [5, 10, 20],
    'ema_slow': [30, 50, 100],
    'weekend_threshold': [0.5, 0.75, 1.0]
}

def valid(**params) -> bool:
    if params['ema_fast'] >= params['ema_slow']:
        return False
    if not (0 < params['weekend_threshold'] <= 1.0):
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized signal generation.
    Logic:
    1. Calculate EMA trend (Close > EMA_slow and EMA_fast > EMA_slow).
    2. Identify Day of Week (0=Monday, ..., 5=Saturday, 6=Sunday).
    3. Apply a 'Weekend Filter': Only take trend signals on weekends if the trend 
       strength (relative to volatility) exceeds a threshold, otherwise stay flat.
    """
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    
    # Extract day of week using pandas index (must be DatetimeIndex)
    # Note: df.index.dayofweek is allowed as it is a property of the index
    days = df.index.dayofweek.values
    
    # EMA Calculation (Vectorized approximation using pandas ewm)
    # We use pandas for the calculation but return numpy for the contract
    ema_f = df['close'].ewm(span=params['ema_fast'], adjust=False).mean().values
    ema_s = df['close'].ewm(span=params['ema_slow'], adjust=False).mean().values
    
    # Trend condition: Price above slow EMA and fast EMA above slow EMA
    trend_long = (close > ema_s) & (ema_f > ema_s)
    
    # Microstructure component: Volatility-adjusted trend strength
    # We use a simple ATR-like measure (High-Low) to gauge 'noise'
    volatility = (high - low) / close
    # Rolling volatility (window of 24h)
    roll_vol = df['close'].rolling(window=24).std().values / close
    
    # Weekend mask: Saturday (5) and Sunday (6)
    is_weekend = (days >= 5)
    
    # Signal Logic:
    # During weekdays: Follow the trend.
    # During weekends: Follow the trend ONLY if volatility is not excessively 'noisy' 
    # relative to the threshold (simulating a liquidity-driven filter).
    # Here, we interpret the threshold as: if weekend, we require trend_long AND 
    # a condition that volatility is within a certain regime.
    
    # For this implementation: 
    # Weekday: Trend_long
    # Weekend: Trend_long AND (1 - volatility_ratio) > threshold
    # where volatility_ratio is normalized local vol.
    
    # Simplified robust version for the contract:
    # If weekend, we require a 'stronger' trend signal (higher price/EMA spread)
    # to compensate for lower liquidity.
    spread = (close - ema_s) / ema_s
    
    # Base signal
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Weekday logic
    weekday_mask = ~is_weekend
    sig[weekday_mask & trend_long] = 1.0
    
    # Weekend logic: require spread to be higher than a threshold to filter noise
    # We scale the threshold by the user parameter
    weekend_threshold_val = params['weekend_threshold'] * 0.01 # scale to reasonable spread
    weekend_mask = is_weekend & trend_long & (spread > weekend_threshold_val)
    sig[weekend_mask] = 1.0
    
    # Warmup: Zero out indices where EMA is not yet stable (approx 2 * slow_period)
    warmup = params['ema_slow'] * 2
    sig[:warmup] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
