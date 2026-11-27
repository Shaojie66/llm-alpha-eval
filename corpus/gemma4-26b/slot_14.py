from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_14'
THESIS = (
    "During periods of positive skewness where upside variance exceeds downside semivolatility, "
    "the asset exhibits momentum-driven expansion. The losing side is short-sellers or "
    "mean-reversion traders caught in asymmetric volatility breakouts."
)
FAILS_WHEN = (
    "The strategy fails in high-volatility regimes characterized by 'volatility clusters' "
    "where downside spikes are larger than upside moves (negative skewness), "
    "leading to frequent whipsaws."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'window': [24, 48, 96],
    'threshold': [0.05, 0.1, 0.15],
    'min_vol': [0.001, 0.005, 0.01]
}

def valid(**params) -> bool:
    if params['window'] <= 0:
        return False
    if params['threshold'] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Calculates the ratio of upside variance to downside semivolatility.
    Returns 1.0 if the ratio exceeds a threshold, else 0.0.
    """
    window = int(params.get('window', 48))
    threshold = float(params.get('threshold', 0.1))
    min_vol_limit = float(params.get('min_vol', 0.005))

    # Calculate log returns for statistical stability
    # r_t = ln(close_t / close_{t-1})
    returns = np.log(df['close'] / df['close'].shift(1)).fillna(0.0).values
    
    # Create masks for upside and downside returns
    upside_mask = returns > 0
    downside_mask = returns < 0
    
    # We use a rolling window approach. 
    # To keep it vectorized and avoid loops, we use pandas rolling on the masked series.
    # Note: variance of a series where most values are 0 is mathematically valid.
    
    # Upside variance: Var(r | r > 0)
    # We zero out downside returns to calculate upside variance
    upside_returns = np.where(upside_mask, returns, 0.0)
    # Downside semivolatility: Std(r | r < 0)
    downside_returns = np.where(downside_mask, returns, 0.0)

    # Convert to Series for rolling window operations
    s_upside = pd.Series(upside_returns, index=df.index)
    s_downside = pd.Series(downside_returns, index=df.index)
    
    # Calculate rolling variance and standard deviation
    # We use ddof=0 for consistency in high-frequency sampling
    roll_var_up = s_upside.rolling(window=window).var(ddof=0).values
    roll_std_down = s_downside.rolling(window=window).std(ddof=0).values
    
    # Total volatility (standard deviation of all returns) to ensure we aren't trading in dead markets
    roll_std_total = pd.Series(returns, index=df.index).rolling(window=window).std(ddof=0).values

    # Calculate the asymmetry ratio: Var(Up) / Std(Down)
    # We add a small epsilon to denominator to avoid division by zero
    # However, if downside std is 0, it implies no downside risk, which is an extreme case.
    # We use np.divide to handle potential infs/nans gracefully
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = roll_var_up / (roll_std_down + 1e-9)
    
    # Logic: 
    # 1. Ratio must be greater than threshold
    # 2. Total volatility must be above min_vol_limit to ensure liquidity/movement
    # 3. We must have enough data (warmup)
    
    # Initialize signal array
    sig = np.zeros(len(df), dtype=np.float64)
    
    # Condition mask
    # We check if ratio > threshold AND total volatility > min_vol
    # We also ensure ratio is finite
    mask = (ratio > threshold) & (roll_std_total > min_vol_limit) & np.isfinite(ratio)
    
    sig[mask] = 1.0
    
    # Zero out warmup period
    sig[:window] = 0.0
    
    return sig
