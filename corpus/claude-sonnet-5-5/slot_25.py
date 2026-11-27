from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_25"
THESIS: str = (
    "Weekly-horizon returns reflect institutional rebalancing and allocation cycles that "
    "unfold over days, so one-to-three-week winners tend to keep winning. A trailing "
    "multi-week return above a hurdle signals sustained allocation inflows. "
    "Slow-moving rebalancers and anchored sellers lose as flows continue."
)
FAILS_WHEN: str = (
    "Fails when multi-week trends reverse sharply at cycle turning points, because the "
    "lookback is long and exits lag. It also fails in sideways regimes where "
    "weekly returns oscillate around the hurdle."
)
GRID: dict[str, list[int | float]] = {
    "lookback": [168, 336, 504],
    "hurdle": [0.0, 0.02, 0.04],
}


def signal(df: pd.DataFrame, lookback: int, hurdle: float) -> np.ndarray:
    lookback = int(lookback)
    close = df["close"]
    past_return = close / close.shift(lookback) - 1.0
    cond = (past_return > float(hurdle)).to_numpy()
    warm = np.arange(len(df)) >= lookback
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
