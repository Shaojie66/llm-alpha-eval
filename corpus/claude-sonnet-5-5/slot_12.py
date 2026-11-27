from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_12"
THESIS: str = (
    "Volatility clusters and compresses before expanding, and a squeeze reflects balanced "
    "positioning with building pressure. When bandwidth starts expanding while price "
    "pushes up, trapped range traders and short-gamma liquidity providers must chase "
    "the move. Those fading the range lose."
)
FAILS_WHEN: str = (
    "Fails when compression resolves downward or into another false expansion, and in "
    "regimes with persistently low bandwidth where squeezes carry no information. Rapid "
    "re-squeeze after a fake break leaves entries stranded."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72],
    "squeeze_q": [0.1, 0.2, 0.3],
}


def signal(df: pd.DataFrame, window: int, squeeze_q: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    mean = close.rolling(window).mean()
    std = close.rolling(window).std()
    bandwidth = std / mean
    thresh = bandwidth.rolling(480).quantile(float(squeeze_q))
    squeezed = (bandwidth <= thresh).astype(float).rolling(6).max() > 0.0
    expanding = bandwidth > bandwidth.shift(1)
    rising = close > close.shift(3)
    entry = (squeezed & expanding & rising & (close > mean)).to_numpy()
    exit_ = (close < mean).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    out[np.arange(len(df)) < 480 + window + 6] = 0.0
    return out
