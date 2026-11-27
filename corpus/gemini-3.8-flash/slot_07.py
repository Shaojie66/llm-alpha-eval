from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_07"
THESIS = (
    "Extreme statistical price excursions measured by negative rolling z-scores reflect temporary supply/demand "
    "imbalances and panic liquidations. As forced selling dissipates, prices statistically revert toward the rolling "
    "mean, rewarding patient contrarian liquidity providers at the expense of panic sellers."
)
FAILS_WHEN = (
    "This strategy fails during persistent trending regimes and regime shifts. When price discovers new, lower "
    "equilibrium levels due to fundamental shocks, the z-score can remain persistently negative while price "
    "plummets, resulting in severe losses."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "entry_z": [-2.5, -2.0, -1.5, -1.0],
}


def signal(df: pd.DataFrame, window: int = 48, entry_z: float = -2.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    rolling_mean = close.rolling(window=window, min_periods=window).mean()
    rolling_std = close.rolling(window=window, min_periods=window).std()

    z = (close - rolling_mean) / (rolling_std + 1e-8)

    entries = z <= entry_z
    exits = z >= 0.0

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[entries] = 1.0
    pos_series.loc[exits] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(window, n)
    pos[:warmup] = 0.0

    return pos
