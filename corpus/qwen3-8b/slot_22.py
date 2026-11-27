import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_22'
THESIS = 'The strategy exploits day-of-week liquidity patterns by increasing exposure during weekdays when market makers are more active, combined with a trend-following overlay to capture directional momentum. The losing side is market makers who face increased bid-ask spreads and liquidity costs during high-volume sessions.'
FAILS_WHEN = 'The hypothesis fails during periods of extreme volatility or market closure on weekdays, as liquidity drying up or unexpected news events can negate the microstructure advantage and trend-following component.'

GRID = {
    'trend_length': [5, 10, 20],
    'trend_threshold': [0.01, 0.02, 0.03],
    'weekend_multiplier': [0.5, 0.75, 1.0]
}

def valid(trend_length: int, trend_threshold: float, weekend_multiplier: float) -> bool:
    return trend_length > 0 and trend_threshold > 0 and weekend_multiplier > 0

def signal(df: pd.DataFrame, **params) -> np.ndarray:
    trend_length = params['trend_length']
    trend_threshold = params['trend_threshold']
    weekend_multiplier = params['weekend_multiplier']
    
    # Determine day of week (0=Monday, 1=Tuesday, ..., 4=Friday, 5=Saturday, 6=Sunday)
    day_of_week = df.index.dayofweek.values
    is_weekday = (day_of_week < 5).astype(np.float64)
    is_weekend = (day_of_week >= 5).astype(np.float64)
    
    # Trend signal: simple moving average crossover
    close = df['close'].values
    sma = np.convolve(close, np.ones(trend_length), mode='valid') / trend_length
    trend = np.sign(close[1:] - sma)
    trend[trend < trend_threshold] = 0
    
    # Combine signals: increase exposure on weekdays, decrease on weekends
    exposure = is_weekday * (1 + (trend > 0).astype(np.float64)) - is_weekend * (1 - (trend > 0).astype(np.float64)) * weekend_multiplier
    
    # Normalize exposure to 0 or 1
    pos = np.clip(exposure, 0, 1)
    
    # Zero out warmup bars (first trend_length bars)
    pos[:trend_length] = 0
    
    return pos
