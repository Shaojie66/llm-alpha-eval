from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_06"
THESIS = (
    "Sudden, sharp intra-day price pullbacks below a rolling average often reflect temporary liquidity vacuums "
    "or forced market sells rather than structural fundamental degradation. Systematic buyers stepping in to "
    "provide counter-party liquidity capture the subsequent mean-reverting snapback as passive depth replenishes."
)
FAILS_WHEN = (
    "The hypothesis experiences catastrophic losses in sustained momentum breakdown regimes or structural bear trends. "
    "In these environments, 'dips' continue falling without mean-reverting, catching falling knives and causing "
    "deep drawdown before any exit trigger is reached."
)
GRID: dict[str, list[int | float]] = {
    "ma_window": [24, 48, 72],
    "dip_pct": [0.01, 0.02, 0.03, 0.04],
}


def signal(df: pd.DataFrame, ma_window: int = 48, dip_pct: float = 0.02) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()
    dip = (close - ma) / (ma + 1e-8)

    entries = dip < -dip_pct
    exits = close >= ma

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[entries] = 1.0
    pos_series.loc[exits] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(ma_window, n)
    pos[:warmup] = 0.0

    return pos
