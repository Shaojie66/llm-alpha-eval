from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_17"

THESIS: str = (
    "Cumulative signed volume tracks net aggressive order-flow absorption across "
    "up-bars versus down-bars even before spot price breaks out visibly. "
    "When smoothed on-balance volume trends above its slower baseline, steady "
    "institutional accumulation underpins upward price continuation. "
    "Noise traders reacting solely to flat headline prices while ignoring quiet "
    "volume accumulation provide liquidity on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when binary hourly return signs misclassify bars where "
    "heavy intrabar selling recovers slightly above the prior close at bar end. "
    "Choppy sideways regimes with alternating high-volume bars whip cumulative "
    "signed volume across its moving average and erode returns through fees."
)

GRID: dict[str, list[int | float]] = {
    "fast_win": [12, 20, 28, 36],
    "slow_win": [96, 144, 192, 240],
}


def valid(**params: int | float) -> bool:
    return int(params["fast_win"]) < int(params["slow_win"])


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    fast_win = int(params["fast_win"])
    slow_win = int(params["slow_win"])
    warmup = max(fast_win, slow_win) + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * volume).cumsum()

    obv_fast = obv.ewm(span=fast_win, adjust=False).mean()
    obv_slow = obv.rolling(slow_win, min_periods=slow_win).mean()

    raw = (obv_fast > obv_slow).to_numpy(dtype=np.float64)
    raw[:warmup] = 0.0
    return np.where(np.isfinite(raw) & (raw > 0.5), 1.0, 0.0).astype(np.float64)
