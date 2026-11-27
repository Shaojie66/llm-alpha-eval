import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_20'
THESIS = 'Extreme volume spikes accompanied by wide price bars indicate potential exhaustion in a trend. The strategy steps to cash to avoid downside risk after such events, capturing the reversal or consolidation phase. The losing side is the trend continuation participants who are caught in the retracement.'
FAILS_WHEN = 'This hypothesis fails during prolonged trending regimes with consistent volume and narrow price ranges, as the strategy may prematurely exit positions. It also fails during low-volume environments where volume spikes are not indicative of exhaustion.'

GRID = {
    'volume_threshold': [0.5, 1.0, 1.5],
    'bar_width_threshold': [0.02, 0.04, 0.06],
    'cooldown': [3, 5, 7]
}

def valid(volume_threshold: float, bar_width_threshold: float, cooldown: int) -> bool:
    return volume_threshold > 0 and bar_width_threshold > 0 and cooldown >= 1

def signal(df: pd.DataFrame, volume_threshold: float, bar_width_threshold: float, cooldown: int) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    open_ = df['open'].values
    high = df['high'].values
    low = df['low'].values
    
    bar_width = (high - low) / close[:-1]  # bar_width[t] = (high - low)/close[t]
    volume_ratio = volume[1:] / volume[:-1]  # volume_ratio[t] = volume[t+1]/volume[t]
    
    # Initialize position array
    pos = np.zeros(len(df), dtype=np.float64)
    
    # Track cooldown periods
    cooldown_mask = np.zeros(len(df), dtype=bool)
    
    # Identify volume spikes and wide bars
    volume_spike = (volume_ratio > volume_threshold) & (volume_ratio > 1.0)
    wide_bar = (bar_width > bar_width_threshold)
    
    # Identify climax conditions
    climax_mask = volume_spike & wide_bar
    
    # Apply cooldown
    cooldown_mask[1:] = np.roll(cooldown_mask, 1) | (climax_mask)
    
    # Step to cash after climax and cooldown
    pos[cooldown_mask] = 0.0
    
    # Ensure long-flat only
    pos[~cooldown_mask] = 1.0
    
    # Zero out warmup bars (first 50 bars)
    pos[:50] = 0.0
    
    return pos
