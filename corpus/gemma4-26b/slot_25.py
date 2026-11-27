from __future__ import annotations
import numpy as np
import pandas as pd
import math
from typing import Dict, List, Union

NAME = "slot_25"
THESIS = "Institutional rebalancing and liquidity provision often follow weekly cycles, creating momentum persistence that resets at the start of new weekly sessions. This strategy captures the trend continuation of the previous week's price action, betting that momentum-driven flows do not mean-revert immediately upon the weekly cycle reset."
FAILS_WHEN = "The strategy fails during high-volatility regime shifts or 'black swan' events occurring at the start of a new week. It also underperforms in mean-reverting, range-bound markets where weekly momentum lacks a directional trend."
GRID = {
    "lookback_weeks": [1, 2, 4],
    "momentum_threshold": [0.01, 0.03, 0.05],
    "signal_lag": [0, 1, 2]
}

def valid(**params) -> bool:
    if params["lookback_weeks"] <= 0:
        return False
    if params["momentum_threshold"] <= 0:
        return False
    return True

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    """
    Implements a weekly momentum persistence strategy.
    Calculates momentum over a multi-week lookback and enters a position
    if the return exceeds a threshold.
    """
    # Constants
    HOURS_PER_WEEK = 168
    lookback_hrs = int(params["lookback_weeks"] * HOURS_PER_WEEK)
    threshold = params["momentum_threshold"]
    lag = params["signal_lag"]

    # Ensure we have enough data
    if len(df) < lookback_hrs + lag:
        return np.zeros(len(df), dtype=np.float64)

    # Calculate returns
    # We use close[t] / close[t - lookback_hrs] - 1
    # To avoid loops, we use shift
    close = df["close"].values
    
    # Vectorized momentum calculation
    # momentum[t] = (close[t] / close[t - lookback_hrs]) - 1
    # We use pandas shift for safety with indices, then convert to numpy
    # But to stay strictly vectorized and fast, we use numpy indexing
    
    momentum = np.full(len(df), np.nan, dtype=np.float64)
    
    # Indices for vectorized shift
    # momentum[i] = (close[i] / close[i - lookback_hrs]) - 1
    # Valid indices start from lookback_hrs
    idx = np.arange(lookback_hrs, len(df))
    momentum[idx] = (close[idx] / close[idx - lookback_hrs]) - 1.0

    # Apply lag: the decision at close of t is based on momentum[t-lag]
    # If lag=0, pos[t] uses momentum[t] to earn r[t+1]
    # If lag=1, pos[t] uses momentum[t-1] to earn r[t+1]
    if lag > 0:
        momentum = np.roll(momentum, lag)
        # The first 'lag' elements are now invalid/garbage from roll
        momentum[:lag] = np.nan

    # Generate binary signal
    # 1.0 if momentum > threshold, else 0.0
    # We must handle NaNs (warmup)
    signal_arr = np.where(momentum > threshold, 1.0, 0.0)
    
    # Ensure warmup bars are 0.0
    # Warmup includes lookback_hrs + lag
    warmup_limit = lookback_hrs + lag
    signal_arr[:warmup_limit] = 0.0
    
    # Final check for finiteness
    signal_arr = np.nan_to_num(signal_arr, nan=0.0)
    
    return signal_arr.astype(np.float64)
