from __future__ import annotations

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = 'slot_12'
THESIS = (
    "Periods of low volatility (compression) often precede explosive price movements. "
    "By identifying a contraction in the rolling range and entering when price breaks "
    "above that range with positive momentum, we capture the expansion phase. "
    "The losing side is the liquidity provider caught in a momentum breakout."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting or 'choppy' regimes where volatility "
    "expands but price lacks directional conviction, leading to frequent whipsaws."
)

GRID: Dict[str, List[Union[int, float]]] = {
    "range_window": [12, 24, 48],
    "vol_threshold": [0.5, 0.75, 1.0],
    "mom_window": [5, 10, 20]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params["range_window"] <= 0:
        return False
    if params["mom_window"] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Vectorized volatility squeeze breakout signal.
    
    Logic:
    1. Calculate rolling range (High - Low) / Close.
    2. Calculate rolling average of that range.
    3. Identify 'squeeze' when current range < threshold * avg_range.
    4. Identify 'breakout' when current close > previous high AND momentum is positive.
    """
    # Extract series
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    
    # Parameters
    r_win = int(params.get("range_window", 24))
    v_thresh = float(params.get("vol_threshold", 0.75))
    m_win = int(params.get("mom_window", 10))
    
    # 1. Calculate relative range
    # Using pandas for rolling operations as it is highly optimized and vectorized
    # We convert to series for rolling, then back to numpy
    s_close = pd.Series(close)
    s_high = pd.Series(high)
    s_low = pd.Series(low)
    
    rel_range = (s_high - s_low) / s_close
    avg_range = rel_range.rolling(window=r_win).mean()
    
    # 2. Squeeze condition: range is significantly lower than its recent average
    # We look for the squeeze to have happened recently (within the last few bars)
    # or simply that the current volatility is compressed.
    is_squeeze = rel_range < (avg_range * v_thresh)
    
    # 3. Momentum condition: price change over m_win
    # momentum = (close_t / close_{t-m_win}) - 1
    momentum = s_close.pct_change(periods=m_win)
    
    # 4. Breakout condition: 
    # Price closes above the highest high of the last N bars (excluding current)
    # and we are coming out of a squeeze or in a high momentum state.
    # To avoid lookahead, we use shift(1) for the high threshold.
    rolling_high = s_high.shift(1).rolling(window=r_win).max()
    
    # Signal: Close > rolling_high AND momentum > 0 AND (squeeze OR recent squeeze)
    # We define the signal as: current close > rolling_high AND momentum > 0
    # and we filter for the regime where volatility is starting to expand.
    
    # To capture the "breakout" from a squeeze, we check if we are currently 
    # breaking the high while momentum is positive.
    breakout = (s_close > rolling_high) & (momentum > 0)
    
    # Combine: We want to enter when a breakout occurs.
    # We use the squeeze as a filter: the breakout is more significant if 
    # volatility was recently low.
    recent_squeeze = is_squeeze.rolling(window=5).max()
    
    final_signal = (breakout & recent_squeeze).astype(float).values
    
    # Ensure no NaNs and strictly 0.0 or 1.0
    final_signal = np.nan_to_num(final_signal, nan=0.0)
    
    # Ensure we only return 0 or 1
    final_signal = np.where(final_signal > 0, 1.0, 0.0)
    
    return final_signal
