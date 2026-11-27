from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_15'
THESIS = (
    "Abrupt spikes in volatility-of-volatility often precede regime shifts or liquidity crises. "
    "By exiting to cash when realized volatility deviates significantly from its historical baseline, "
    "the strategy avoids the 'volatility clustering' effect where high variance leads to large drawdowns. "
    "The losing side is the trend-follower who remains invested during the initial phase of a volatility explosion."
)
FAILS_WHEN = (
    "The strategy fails in 'volatility-expansion' regimes where price trends continue strongly "
    "despite increasing volatility. It also suffers in low-volatility mean-reverting markets "
    "due to frequent whipsaws from minor noise spikes."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'vol_window': [12, 24, 48],
    'vov_window': [6, 12, 24],
    'threshold': [1.5, 2.0, 2.5]
}

def valid(**params) -> bool:
    """Validates parameter logic."""
    if params['vol_window'] <= params['vov_window']:
        return False
    if params['vov_window'] <= 0:
        return False
    if params['threshold'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized implementation of Volatility-of-Volatility Stabilization.
    
    Logic:
    1. Calculate realized volatility (log returns std dev) over vol_window.
    2. Calculate the volatility of that volatility (vov) over vov_window.
    3. Exit (0.0) if current volatility > baseline_vol + (threshold * vov).
    4. Otherwise, stay invested (1.0).
    """
    # Extract series
    close = df['close'].values
    
    # 1. Log returns
    # We use log returns for better statistical properties in volatility calculations
    log_ret = np.log(close[1:] / close[:-1])
    # Pad to match original df length (first element is NaN)
    log_ret = np.concatenate(([np.nan], log_ret))
    
    vol_window = int(params['vol_window'])
    vov_window = int(params['vov_window'])
    threshold = float(params['threshold'])
    
    # 2. Realized Volatility (Rolling Std Dev of log returns)
    # Using pandas for efficient rolling window calculation
    # We convert back to numpy for the signal generation
    s_log_ret = pd.Series(log_ret)
    realized_vol = s_log_ret.rolling(window=vol_window).std().values
    
    # 3. Volatility of Volatility (Rolling Std Dev of realized_vol)
    # We need to handle the NaNs from the first vol_window bars
    vov = pd.Series(realized_vol).rolling(window=vov_window).std().values
    
    # 4. Baseline Volatility (Rolling Mean of realized_vol)
    # This represents the 'normal' volatility level
    baseline_vol = pd.Series(realized_vol).rolling(window=vol_window).mean().values
    
    # 5. Signal Logic
    # Condition: Volatility is 'too high' relative to its recent stability
    # vol > baseline + threshold * vov
    # We use a small epsilon to avoid issues with zero vov
    upper_bound = baseline_vol + (threshold * vov)
    
    # Initialize signal as 1.0 (fully invested)
    sig = np.ones(len(df), dtype=np.float64)
    
    # Identify where volatility spike occurs
    # We must ensure we have enough data for the windows
    warmup = vol_window + vov_window
    
    # Mask for spike
    spike_mask = realized_vol > upper_bound
    
    # Apply spike mask
    sig[spike_mask] = 0.0
    
    # Zero out warmup bars
    sig[:warmup] = 0.0
    
    # Ensure finite values (replace NaNs resulting from rolling windows)
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig
