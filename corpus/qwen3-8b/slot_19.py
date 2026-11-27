import numpy as np
import pandas as pd
import math
from typing import Any

NAME = 'slot_19'
THESIS = 'Volume Dry-Up Consolidation Entry assumes that after a period of unusually low volume consolidation, a positive directional bar signals a shift in liquidity flow. The hypothesis posits that the market is poised for a directional move, with the quiet consolidation phase indicating a buildup of potential energy. The losing side is the liquidity providers who are caught off-guard by the sudden directional move.'
FAILS_WHEN = 'This hypothesis fails during trending markets with consistent volume, as the consolidation phase is not present. It also fails during highly volatile or illiquid periods where volume signals are noisy and the directional bar does not reliably indicate a sustained move.'

GRID = {
    'volume_threshold': [0.1, 0.2, 0.3],
    'consolidation_period': [5, 10, 15],
    'directional_bar_strength': [0.01, 0.02, 0.03]
}

def valid(volume_threshold: float, consolidation_period: int, directional_bar_strength: float) -> bool:
    return isinstance(volume_threshold, (int, float)) and isinstance(consolidation_period, int) and isinstance(directional_bar_strength, (int, float))

def signal(df: pd.DataFrame, volume_threshold: float, consolidation_period: int, directional_bar_strength: float) -> np.ndarray:
    close = df['close'].values
    volume = df['volume'].values
    length = len(df)
    signal = np.zeros(length, dtype=np.float64)
    
    for t in range(consolidation_period, length):
        # Check for volume dry-up consolidation
        vol_consolidation = volume[t - consolidation_period:t] <= volume_threshold
        if np.all(vol_consolidation):
            # Check for positive directional bar
            if close[t] > close[t - 1] and (close[t] / close[t - 1] - 1) >= directional_bar_strength:
                signal[t] = 1.0
            elif close[t] < close[t - 1] and (close[t] / close[t - 1] - 1) <= -directional_bar_strength:
                signal[t] = 0.0
    
    return signal
