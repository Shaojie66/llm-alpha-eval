from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_13'
THESIS = (
    "High-low range volatility (Parkinson) often precedes regime shifts. "
    "This strategy enters long positions when price momentum is positive and "
    "realized volatility is below a rolling threshold, capturing 'quiet' "
    "upward trends. The losing side is trend-followers caught in high-volatility "
    "mean-reversion regimes."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility 'choppy' markets where price "
    "ranges expand significantly without directional conviction, or during "
    "sudden volatility spikes that trigger exits before the trend matures."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'parkinson_window': [12, 24, 48],
    'vol_threshold_window': [48, 96, 192],
    'vol_multiplier': [1.0, 1.5, 2.0],
    'momentum_window': [12, 24, 36]
}

def valid(**params) -> bool:
    """Validates parameter logic."""
    if params['parkinson_window'] >= params['vol_threshold_window']:
        return False
    if params['momentum_window'] >= params['vol_threshold_window']:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized signal generation using Parkinson volatility and momentum.
    
    Logic:
    1. Calculate Parkinson Volatility: sqrt( (1 / (4 * ln(2) * N)) * sum(ln(H/L)^2) )
    2. Calculate rolling mean of Parkinson Volatility.
    3. Enter long if:
       a) Price momentum (close/close_n - 1) > 0
       b) Current Parkinson Vol < (rolling_mean_vol * multiplier)
    """
    p_win = int(params.get('parkinson_window', 24))
    v_win = int(params.get('vol_threshold_window', 96))
    m_win = int(params.get('momentum_window', 24))
    mult = float(params.get('vol_multiplier', 1.5))

    # Parkinson Volatility calculation
    # Formula: sqrt( (1 / (4 * ln(2) * N)) * sum(ln(High/Low)^2) )
    log_hl_sq = np.log(df['high'] / df['low'])**2
    
    # Rolling sum of log_hl_sq
    rolling_sum_log_hl_sq = log_hl_sq.rolling(window=p_win).sum()
    
    # Constant factor: 1 / (4 * ln(2) * N)
    factor = 1.0 / (4.0 * np.log(2.0) * p_win)
    parkinson_vol = np.sqrt(rolling_sum_log_hl_sq * factor)
    
    # Rolling threshold for volatility
    vol_ma = parkinson_vol.rolling(window=v_win).mean()
    vol_cap = vol_ma * mult
    
    # Momentum component
    momentum = (df['close'] / df['close'].shift(m_win)) - 1.0
    
    # Signal logic
    # Condition 1: Volatility is relatively low (regime filter)
    # Condition 2: Momentum is positive (trend filter)
    cond_vol = parkinson_vol < vol_cap
    cond_mom = momentum > 0
    
    # Combine conditions
    sig = np.where(cond_vol & cond_mom, 1.0, 0.0)
    
    # Handle Warmup: Ensure we don't trade until all windows are filled
    # The largest window is v_win.
    warmup = v_win
    sig[:warmup] = 0.0
    
    # Ensure finite
    sig = np.nan_to_num(sig, nan=0.0)
    
    return sig.astype(np.float64)
