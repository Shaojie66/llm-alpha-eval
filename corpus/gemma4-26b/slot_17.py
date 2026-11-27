from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_17'
THESIS = (
    "Cumulative volume flow (OBV) acts as a proxy for institutional accumulation. "
    "When the OBV trend exceeds its moving average, it indicates persistent buying pressure "
    "that is not yet fully reflected in price, forcing late-arriving momentum traders to buy at higher prices."
)
FAILS_WHEN = (
    "In mean-reverting or sideways markets where volume spikes are noise-driven rather than "
    "directional, or during extreme liquidity droughts where OBV becomes highly sensitive to single large trades."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'obv_window': [20, 50, 100],
    'ma_window': [10, 30, 60],
    'threshold': [0.0, 0.01, 0.02]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params['obv_window'] <= 0 or params['ma_window'] <= 0:
        return False
    if params['obv_window'] <= params['ma_window']:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized OBV Trend Alignment signal.
    
    Logic:
    1. Calculate On-Balance Volume (OBV).
    2. Calculate a Moving Average of the OBV.
    3. Calculate the normalized difference (z-score or ratio) between OBV and its MA.
    4. Enter long if OBV > MA + threshold.
    """
    # Extract series
    close = df['close'].values
    volume = df['volume'].values
    
    # 1. Calculate OBV
    # OBV_t = OBV_{t-1} + volume_t if close_t > close_{t-1}
    # OBV_t = OBV_{t-1} - volume_t if close_t < close_{t-1}
    # OBV_t = OBV_{t-1} if close_t == close_{t-1}
    
    # Calculate price direction: 1 if up, -1 if down, 0 if flat
    # We use np.diff to get close[t] - close[t-1]
    price_diff = np.diff(close, prepend=close[0])
    direction = np.sign(price_diff)
    
    # Cumulative sum of (direction * volume)
    obv = np.cumsum(direction * volume)
    
    # 2. Calculate Moving Average of OBV
    obv_window = params.get('obv_window', 50)
    ma_window = params.get('ma_window', 20)
    threshold = params.get('threshold', 0.0)
    
    # Use pandas for efficient rolling window calculation
    obv_series = pd.Series(obv)
    obv_ma = obv_series.rolling(window=ma_window).mean().values
    
    # 3. Generate Signal
    # We want to capture the trend of OBV relative to its mean.
    # To make the threshold scale-invariant, we use the rolling standard deviation 
    # or a simple percentage of the MA. Here we use a relative difference.
    # signal = 1 if (obv - obv_ma) / obv_ma > threshold else 0
    
    # Avoid division by zero
    safe_ma = np.where(obv_ma == 0, np.nan, obv_ma)
    relative_diff = (obv - safe_ma) / np.abs(safe_ma)
    
    # Create binary mask
    # We use a small epsilon for the threshold comparison to handle float precision
    sig = np.where(relative_diff > threshold, 1.0, 0.0)
    
    # 4. Clean up: Zero out warmup periods
    # Warmup is the max of the two windows
    warmup = max(obv_window, ma_window)
    sig[:warmup] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
