from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_07"
THESIS: str = (
    "Prices that deviate far below their rolling mean in standard-deviation units are "
    "statistically stretched, and temporary order-flow imbalances tend to dissipate. Buying "
    "the oversold extreme and exiting at the mean harvests the reversion. Forced liquidations "
    "and impatient sellers who accept bad prices lose."
)
FAILS_WHEN: str = (
    "Fails when volatility regime shifts make a deep negative z-score the new normal, such as "
    "in sustained selloffs. A widening standard deviation also keeps the z-score from "
    "signalling cleanly."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "entry_z": [1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, window: int, entry_z: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    mean = close.rolling(window).mean()
    std = close.rolling(window).std().replace(0.0, np.nan)
    z = (close - mean) / std
    entry = (z < -float(entry_z)).to_numpy()
    exit_ = (z >= 0.0).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return out
