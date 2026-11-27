from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_30'
THESIS = (
    "The strategy captures momentum-driven trends that are supported by increasing liquidity and stabilizing volatility. "
    "It filters out 'exhaustion' moves by requiring volume to be above its recent average and prevents entering during "
    "high-volatility regime shifts. The losing side is typically trend-followers caught in mean-reverting, low-volume chop."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility, mean-reverting regimes where price drifts upward on low volume "
    "only to be immediately reversed. It also struggles in 'volatility breakout' regimes where the volatility gate "
    "prevents entry just as a massive, legitimate trend begins."
)

GRID = {
    'drift_window': [12, 24, 48],
    'vol_window': [12, 24, 48],
    'vol_threshold': [1.5, 2.0, 2.5],
    'vol_ma_window': [24, 48, 72]
}

def valid(**params) -> bool:
    """Validates parameter logic."""
    if params['drift_window'] <= 0 or params['vol_window'] <= 0 or params['vol_ma_window'] <= 0:
        return False
    if params['vol_window'] >= params['vol_ma_window']:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of the Composite Drift, Volume & Calm-Vol Gate.
    
    Logic:
    1. Positive Drift: Close[t] > Close[t - drift_window]
    2. Volume Participation: Volume[t] > Mean(Volume[t - vol_window : t])
    3. Calm-Vol Gate: Rolling Volatility[t] < Threshold * Mean(Rolling Volatility[t - vol_ma_window : t])
    """
    # Extract series
    close = df['close'].values
    volume = df['volume'].values
    
    # Parameters
    d_win = int(params.get('drift_window', 24))
    v_win = int(params.get('vol_window', 24))
    v_ma_win = int(params.get('vol_ma_window', 48))
    v_thresh = float(params.get('vol_threshold', 2.0))

    # Initialize signal array
    sig = np.zeros(len(df), dtype=np.float64)
    
    # 1. Drift Component (Price Change)
    # We use a simple percentage return over the window
    # To avoid lookahead, we use the close of the current bar vs the close N bars ago
    drift_series = pd.Series(close).pct_change(d_win).values
    drift_mask = drift_series > 0
    
    # 2. Volume Component
    # Volume must be greater than its rolling mean
    vol_ma = pd.Series(volume).rolling(window=v_win).mean().values
    vol_mask = volume > vol_ma
    
    # 3. Volatility Component (Calm-Vol Gate)
    # Calculate rolling standard deviation of returns
    returns = pd.Series(close).pct_change().values
    # We use a window for the current volatility
    current_vol = pd.Series(returns).rolling(window=v_win).std().values
    # We use a window for the baseline volatility
    baseline_vol = pd.Series(current_vol).rolling(window=v_ma_win).mean().values
    
    # Gate: current_vol < threshold * baseline_vol
    # We use np.where to handle potential NaNs in baseline_vol
    vol_gate_mask = (current_vol < (v_thresh * baseline_vol))
    
    # Combine masks
    # All conditions must be met
    combined_mask = drift_mask & vol_mask & vol_gate_mask
    
    # Apply mask to signal
    sig[combined_mask] = 1.0
    
    # Warmup handling: Ensure we don't signal during the initial windowing period
    # The max window needed is max(d_win, v_win, v_ma_win + v_win)
    warmup = max(d_win, v_win, v_ma_win + v_win)
    sig[:warmup] = 0.0
    
    # Final safety check for finite values
    sig[~np.isfinite(sig)] = 0.0
    
    return sig
