from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_08"
THESIS = (
    "Relative strength indicators quantify the ratio of positive to negative price displacement over a rolling window. "
    "Deeply oversold RSI readings indicate selling exhaustion where sellers have depleted their inventory, "
    "enabling mean-reversion buyers to exploit asymmetric upside relief bounces as order flow equilibrates."
)
FAILS_WHEN = (
    "The hypothesis fails during persistent, high-momentum cascades where indicators remain pinned in oversold "
    "territory for prolonged durations. Buying early into high-volume selloffs incurs large path-dependent drawdown."
)
GRID: dict[str, list[int | float]] = {
    "rsi_period": [14, 21, 28, 35],
    "oversold_threshold": [20.0, 25.0, 30.0, 35.0],
}


def signal(df: pd.DataFrame, rsi_period: int = 21, oversold_threshold: float = 30.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    entries = rsi < oversold_threshold
    exits = rsi >= 50.0

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[entries] = 1.0
    pos_series.loc[exits] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(rsi_period * 2, n)
    pos[:warmup] = 0.0

    return pos
