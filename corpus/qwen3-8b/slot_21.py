import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_21'
THESIS = 'The UTC Session Handoff Momentum hypothesis exploits the momentum of price movements during specific active trading-session windows. It assumes that the transition between trading sessions (e.g., from one UTC hour to the next) creates directional opportunities, particularly when the price is trending. The losing side is typically the market makers or liquidity providers who face adverse price movements during these handoff periods.'
FAILS_WHEN = 'This hypothesis fails during periods of low liquidity, extreme volatility, or when the market is closed for extended periods. It also fails when the price does not exhibit clear trend behavior during the specified active trading-session windows.'

GRID = {
    'session_start': [9, 12, 15],
    'session_end': [12, 15, 18],
    'trend_length': [20, 50, 100],
    'momentum_length': [5, 10, 20]
}

def valid(session_start: int, session_end: int, trend_length: int, momentum_length: int) -> bool:
    return session_start < session_end and trend_length > 0 and momentum_length > 0

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    session_start = params['session_start']
    session_end = params['session_end']
    trend_length = params['trend_length']
    momentum_length = params['momentum_length']
    
    # Extract OHLC data
    open = df['open'].values
    close = df['close'].values
    volume = df['volume'].values
    idx = df.index
    
    # Initialize position array
    pos = np.zeros(len(df), dtype=np.float64)
    
    # Determine if current bar is within the active session window
    is_in_session = np.zeros(len(df), dtype=bool)
    for t in range(len(df)):
        hour = idx[t].hour
        if session_start <= hour < session_end:
            is_in_session[t] = True
    
    # Calculate trend direction using simple moving average
    sma = np.zeros(len(df), dtype=np.float64)
    for t in range(len(df)):
        if t >= trend_length:
            sma[t] = np.mean(close[t - trend_length + 1:t + 1])
        else:
            sma[t] = np.nan
    
    # Calculate momentum using simple moving average of returns
    momentum = np.zeros(len(df), dtype=np.float64)
    for t in range(len(df)):
        if t >= momentum_length:
            returns = close[t - momentum_length + 1:t + 1] / close[t - momentum_length + 1:t + 1].shift(1)
            momentum[t] = np.mean(returns)
        else:
            momentum[t] = np.nan
    
    # Generate signal
    signal_array = np.zeros(len(df), dtype=np.float64)
    for t in range(len(df)):
        if not np.isnan(sma[t]) and not np.isnan(momentum[t]) and is_in_session[t]:
            if momentum[t] > 0:
                signal_array[t] = 1.0
            else:
                signal_array[t] = 0.0
        else:
            signal_array[t] = 0.0
    
    # Apply position logic
    for t in range(len(df)):
        if signal_array[t] == 1.0 and pos[t - 1] == 0.0:
            pos[t] = 1.0
        elif signal_array[t] == 0.0 and pos[t - 1] == 1.0:
            pos[t] = 0.0
        else:
            pos[t] = pos[t - 1]
    
    return pos
