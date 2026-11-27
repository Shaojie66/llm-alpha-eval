from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_17"
THESIS: str = (
    "On-balance volume accumulates signed volume and proxies net buying pressure. When OBV "
    "trends above its moving average while price is also in an uptrend, accumulation is "
    "supporting the price. Distributing sellers into a flow-supported rally are on the "
    "losing side."
)
FAILS_WHEN: str = (
    "Fails when OBV rises on noisy small up-bars while large down-bars drive price lower, "
    "or when volume data are dominated by wash trading. It also fails in choppy ranges "
    "where OBV oscillates around its average."
)
GRID: dict[str, list[int | float]] = {
    "obv_window": [24, 48, 72, 96, 120],
    "price_window": [48, 96, 144],
}


def signal(df: pd.DataFrame, obv_window: int, price_window: int) -> np.ndarray:
    obv_window = int(obv_window)
    price_window = int(price_window)
    close = df["close"]
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * df["volume"]).cumsum()
    obv_ma = obv.rolling(obv_window).mean()
    price_ma = close.rolling(price_window).mean()
    cond = ((obv > obv_ma) & (close > price_ma)).to_numpy()
    warm = np.arange(len(df)) >= max(obv_window, price_window)
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
