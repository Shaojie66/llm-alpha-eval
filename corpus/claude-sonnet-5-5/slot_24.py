from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_24"
THESIS: str = (
    "The average sign of intrabar close-minus-open returns measures how consistently buyers "
    "win within each bar, independent of the gap between bars. A persistently positive mean "
    "sign reveals sustained buying pressure inside the bars. Sellers who keep absorbing "
    "marketable buy flow lose as the pressure persists."
)
FAILS_WHEN: str = (
    "Fails when the candle sign average is positive due to many small up-bars that are "
    "offset by a few large down-bars. It also fails in range-bound markets where the "
    "mean sign hovers around zero."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36, 48],
    "min_mean": [0.0, 0.1, 0.2],
}


def signal(df: pd.DataFrame, window: int, min_mean: float) -> np.ndarray:
    window = int(window)
    candle_sign = np.sign(df["close"] - df["open"])
    avg_sign = candle_sign.rolling(window).mean()
    cond = (avg_sign > float(min_mean)).to_numpy()
    warm = np.arange(len(df)) >= window
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
