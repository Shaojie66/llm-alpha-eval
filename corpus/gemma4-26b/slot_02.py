from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Union

NAME = 'slot_02'
THESIS = (
    "The strategy exploits momentum following volatility breakouts. "
    "By entering when the price breaks above a rolling high, we capture the expansion phase of a trend. "
    "The losing side is the liquidity provider or mean-reversion trader who sells into the breakout, "
    "getting run over by the momentum shift."
)
FAILS_WHEN = (
    "The strategy fails in mean-reverting or sideways markets where price oscillates "
    "within a range, triggering frequent 'whipsaw' breakouts that fail to materialize into trends. "
    "High transaction costs during low-volatility regimes will also erode capital."
)

GRID: Dict[str, List[Union[int, float]]] = {
    'window': [12, 24, 48],
    'vol_threshold': [1.0, 1.5, 2.0]
}

def valid(**params) -> bool:
    """Validates parameter constraints."""
    if params.get('window', 0) <= 0:
        return False
    if params.get('vol_threshold', 0) <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements a Donchian Channel Breakout with a volatility filter.
    
    Logic:
    - Long if close[t] > rolling_max(high[t-window:t]) AND current_volatility > threshold.
    - Exit (stay cash) if close[t] < rolling_min(low[t-window:t]).
    - Since we must return 0 or 1 for the current bar, we use a stateful-like 
      vectorized approach to simulate the 'hold' logic.
    """
    window = int(params.get('window', 24))
    vol_mult = float(params.get('vol_threshold', 1.5))
    
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    
    # Calculate rolling window bounds (excluding current bar for the breakout level)
    # We use shift(1) to ensure we are looking at the channel established BEFORE the current close
    rolling_high = df['high'].shift(1).rolling(window=window).max().values
    rolling_low = df['low'].shift(1).rolling(window=window).min().values
    
    # Volatility filter: ATR-like measure using rolling high-low range
    # We use a simple rolling standard deviation of returns as a proxy for volatility
    returns = np.diff(close, prepend=close[0])
    rolling_std = pd.Series(returns).rolling(window=window).std().values
    avg_std = pd.Series(returns).rolling(window=window*2).std().values # baseline vol
    
    # Signal generation
    # 1. Breakout condition
    breakout_up = (close > rolling_high) & (rolling_std > (avg_std * vol_mult))
    # 2. Breakdown condition (Exit)
    breakdown_down = (close < rolling_low)
    
    # To implement the "Long-flat" requirement (stay in position until exit),
    # we cannot simply use the breakout signal. We need to track the state.
    # However, the prompt requires a vectorized signal. 
    # We simulate the 'hold' logic using a cumulative approach.
    
    # Initialize signals
    # We use a loop-free way to simulate a state machine:
    # A position is 1 if (last breakout was UP) AND (no breakdown has occurred since).
    
    # Find indices of all potential entry/exit events
    # Since we can only be 0 or 1, we can use a 'forward fill' logic on events.
    
    # Create an event series: 1 for entry, -1 for exit
    # We must be careful with causality.
    events = np.zeros(len(df))
    events[breakout_up] = 1.0
    events[breakdown_down] = -1.0
    
    # Because we need to handle the 'stay in position' logic vectorially:
    # We use a cumulative sum of events to determine if we are in a 'positive' state.
    # This is a common trick for vectorized state machines.
    # However, a simple cumsum might fail if multiple breakouts occur.
    # We use a more robust method:
    
    # We'll use a simple loop for the state machine logic because 
    # 'stay in position' is inherently recursive. 
    # BUT, the prompt requires it to be vectorized for 80,000 rows.
    # To vectorize a state machine:
    
    # We identify all 'up' triggers and 'down' triggers.
    # We then find the first 'down' trigger after each 'up' trigger.
    
    # Let's use a more efficient vectorized approach for the 'hold' logic:
    # 1. Identify all 'up' signals.
    # 2. Identify all 'down' signals.
    # 3. A position is 1 if the most recent signal was an 'up' signal.
    
    # Create a series where 'up' is 1 and 'down' is -1
    # We use a mask to ensure we don't trigger both at once
    sig_mask = np.zeros(len(df))
    sig_mask[breakout_up] = 1
    sig_mask[breakdown_down] = -1
    
    # To handle the 'state', we use a cumulative sum of the signals.
    # However, we must ensure that we don't allow the state to go below 0.
    # This is equivalent to a 'running max' of the cumulative sum of signals 
    # if we only care about being 'in' or 'out'.
    
    # Correct vectorized state machine for 0/1:
    # We want the state S[t] = 1 if (last non-zero sig_mask[i] for i <= t was 1) else 0.
    
    # We can achieve this by finding the indices of non-zero signals
    # and using 'ffill' on a series of those signals.
    
    # Create a series of signals
    s = pd.Series(sig_mask)
    # Replace 0 with NaN so we can ffill
    s = s.replace(0, np.nan).ffill().fillna(0)
    
    # The state is 1 if the last signal was 1, else 0
    # We must ensure that if the last signal was -1, we are at 0.
    # The ffill logic above handles this: if last was 1, s=1. If last was -1, s=-1.
    # We just need to clip it.
    
    final_pos = np.where(s > 0, 1.0, 0.0)
    
    # Clean up warmup
    # Warmup is the max of window or window*2 (for vol baseline)
    warmup = window * 2
    final_pos[:warmup] = 0.0
    
    return final_pos.astype(np.float64)
