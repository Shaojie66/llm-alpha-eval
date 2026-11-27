from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

NAME = 'slot_18'
THESIS = (
    "High Amihud illiquidity ratios indicate periods where small volumes cause large price swings, "
    "suggesting a lack of depth and high impact costs. By exiting the market when this ratio exceeds "
    "a threshold, we avoid regimes where price volatility is driven by liquidity voids rather than "
    "fundamental information, protecting against sudden drawdown spikes."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility trending markets where liquidity dries up "
    "simultaneously with price movement, causing the filter to prematurely exit "
    "profitable momentum trades."
)
GRID = {
    'window': [12, 24, 48],
    'threshold_quantile': [0.7, 0.8, 0.9]
}

def valid(**params) -> bool:
    if params['window'] <= 0:
        return False
    if not (0 < params['threshold_quantile'] < 1):
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements an Amihud-based liquidity filter.
    The signal is 1.0 (invested) if the rolling average illiquidity is below 
    the specified quantile of its historical distribution, and 0.0 otherwise.
    """
    window = int(params.get('window', 24))
    quantile = float(params.get('threshold_quantile', 0.8))
    
    # Calculate absolute returns
    # r_t = |close_t / close_{t-1} - 1|
    abs_ret = (df['close'] / df['close'].shift(1) - 1).abs()
    
    # Calculate dollar volume (using close * volume as proxy for liquidity)
    dollar_vol = df['close'] * df['volume']
    
    # Amihud Illiquidity Ratio: |r| / dollar_volume
    # We add a tiny epsilon to denominator to avoid division by zero
    illiquidity = abs_ret / (dollar_vol + 1e-12)
    
    # Rolling average of illiquidity to smooth noise
    rolling_illiquidity = illiquidity.rolling(window=window).mean()
    
    # Calculate the threshold based on the rolling window's historical distribution
    # To remain strictly causal and vectorized, we use a rolling quantile.
    # Note: pandas rolling.quantile is efficient.
    threshold = rolling_illiquidity.rolling(window=window * 2).quantile(quantile)
    
    # Initialize signal array
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Condition: Current rolling illiquidity must be less than the threshold
    # This implies we are in a 'relatively liquid' regime.
    # We also need to ensure we have enough data for the window (warmup)
    mask = (rolling_illiquidity < threshold) & (rolling_illiquidity.notna())
    
    sig[mask.values] = 1.0
    
    # Ensure finite values and handle potential NaNs from warmup
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
