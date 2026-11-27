from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_09'
THESIS = (
    "Mean reversion occurs when price deviates significantly below its short-term moving average, "
    "suggesting an oversold condition. By requiring a long-term trend filter to be non-negative, "
    "we avoid catching 'falling knives' during sustained downtrends, ensuring we only buy "
    "dips within a broader bullish or neutral regime."
)
FAILS_WHEN = (
    "The strategy fails in strong, persistent bearish regimes where price stays below the "
    "trend filter for extended periods, or in high-volatility sideways markets where "
    "Bollinger Band expansions trigger false signals."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'bb_window': [20, 40, 60],
    'bb_std': [1.5, 2.0, 2.5],
    'trend_window': [50, 100, 200]
}

def valid(**params) -> bool:
    """Validates parameter logic."""
    if params['bb_window'] >= params['trend_window']:
        return False
    if params['bb_std'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of Lower-Band Reversal with Trend Guard.
    
    Logic:
    - Calculate BB Lower Band: SMA(close, bb_window) - bb_std * StdDev(close, bb_window)
    - Calculate Trend Filter: SMA(close, trend_window)
    - Entry: close <= BB_Lower AND close >= Trend_Filter (or Trend_Filter is positive/upward)
    - To strictly follow 'Trend Guard' as per brief: Enter when price hits lower band 
      PROVIDED the long-term trend (SMA) is non-decreasing or price is above a long-term SMA.
    - Implementation: Long if close < Lower_Band AND close > Trend_SMA.
    """
    # Extract series
    close = df['close'].values
    
    # Parameters
    bb_w = int(params['bb_window'])
    bb_s = float(params['bb_std'])
    tr_w = int(params['trend_window'])
    
    # Initialize output
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Calculate indicators using pandas for vectorization efficiency
    # We use pandas series to leverage rolling windows, then convert to numpy
    s_close = df['close']
    
    # Bollinger Bands
    sma_bb = s_close.rolling(window=bb_w).mean()
    std_bb = s_close.rolling(window=bb_w).std()
    lower_band = sma_bb - (bb_s * std_bb)
    
    # Trend Filter (Long term SMA)
    sma_trend = s_close.rolling(window=tr_w).mean()
    
    # Condition 1: Price is below the lower Bollinger Band (Mean Reversion trigger)
    # Condition 2: Price is above the long-term trend SMA (Trend Guard)
    # This ensures we are buying a dip in an uptrend, not a crash in a downtrend.
    
    # Vectorized boolean mask
    # We use .values to ensure we are working with numpy arrays for the final signal
    cond_reversion = s_close < lower_band
    cond_trend = s_close > sma_trend
    
    # Combine conditions
    combined = cond_reversion & cond_trend
    
    # Convert to float 0.0 or 1.0
    sig = combined.astype(np.float64).values
    
    # Handle Warmup: Ensure indices where indicators are NaN are 0.0
    # Indicators are NaN if index < max(bb_w, tr_w) - 1
    warmup_limit = max(bb_w, tr_w)
    sig[:warmup_limit] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig
