from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_11"
THESIS: str = (
    "Low realized-volatility regimes are associated with orderly, positive-drift markets and "
    "stable risk appetite, while turbulence coincides with deleveraging and drawdowns. "
    "Staying invested only when realized volatility is below its own rolling quantile "
    "harvests the calm-regime premium. Leveraged participants forced out during turbulence "
    "are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when calm periods precede sudden crashes or when upside breakouts occur out of "
    "high-volatility regimes that the filter sits out. It also fails when volatility "
    "oscillates around the threshold and causes frequent switching."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36, 48],
    "quantile": [0.3, 0.5, 0.7],
}


def signal(df: pd.DataFrame, window: int, quantile: float) -> np.ndarray:
    window = int(window)
    ret = df["close"].pct_change()
    vol = ret.rolling(window).std()
    thresh = vol.rolling(720).quantile(float(quantile))
    cond = (vol <= thresh).to_numpy()
    warm = np.arange(len(df)) >= 720 + window + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
