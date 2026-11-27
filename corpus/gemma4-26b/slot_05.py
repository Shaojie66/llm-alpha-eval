from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_05'
THESIS = (
    "The hypothesis exploits the tendency of price to trend when volume-weighted average prices act as a dynamic support level. "
    "Institutional accumulation often creates a price-volume equilibrium where prices stay above the VWAP during bullish regimes. "
    "The losing side is momentum-reversal traders who attempt to short the breakout before the trend stabilizes."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting, sideways markets where price oscillates tightly around the VWAP. "
    "It also suffers during high-volatility 'whipsaw' regimes where price breaks the buffer but lacks follow-through."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'vwap_window': [12, 24, 48],
    'buffer_std_mult': [0.5, 1.0, 1.5, 2.0],
    'signal_smooth': [1, 3, 5]
}

def valid(**params) -> bool:
    if params['vwap_window'] <= 0:
        return False
    if params['buffer_std_mult'] <= 0:
        return False
    if params['signal_smooth'] < 1:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Calculates a signal based on the relationship between the close price 
    and a rolling Volume Weighted Average Price (VWAP) with a volatility buffer.
    """
    window = int(params.get('vwap_window', 24))
    mult = float(params.get('buffer_std_mult', 1.0))
    smooth = int(params.get('signal_smooth', 1))

    close = df['close'].values
    volume = df['volume'].values
    
    # Calculate rolling VWAP: sum(price * volume) / sum(volume)
    pv = close * volume
    
    # We use pandas rolling for efficient vectorized window operations
    # Note: We use the series to leverage the rolling engine
    s_pv = pd.Series(pv)
    s_vol = pd.Series(volume)
    
    rolling_pv_sum = s_pv.rolling(window=window).sum().values
    rolling_vol_sum = s_vol.rolling(window=window).sum().values
    
    # Avoid division by zero
    vwap = np.divide(rolling_pv_sum, rolling_vol_sum, out=np.zeros_like(rolling_pv_sum), where=rolling_vol_sum != 0)
    
    # Calculate rolling volatility of the price to create a dynamic buffer
    # Using standard deviation of returns or price; here we use price std for the buffer
    rolling_std = df['close'].rolling(window=window).std().values
    
    # Threshold: Close must be > VWAP + (mult * std)
    threshold = vwap + (mult * rolling_std)
    
    # Raw binary signal: 1 if condition met, 0 otherwise
    # We use a small epsilon for float comparison stability
    raw_signal = (close > threshold).astype(float)
    
    # Apply smoothing via a rolling mean to reduce whipsaws (thresholding at 0.5)
    if smooth > 1:
        smoothed = pd.Series(raw_signal).rolling(window=smooth).mean().values
        final_signal = (smoothed >= 0.5).astype(float)
    else:
        final_signal = raw_signal

    # Zero out warmup bars (where rolling windows are not yet full)
    # The first window-1 bars are NaN in rolling operations
    mask = np.zeros(len(df), dtype=float)
    mask[window-1:] = 1.0
    
    # Ensure final output is strictly 0.0 or 1.0 and finite
    result = np.clip(final_signal * mask, 0.0, 1.0)
    result[~np.isfinite(result)] = 0.0
    
    return result.astype(np.float64)
