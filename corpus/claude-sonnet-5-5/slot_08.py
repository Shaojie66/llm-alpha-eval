from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_08"
THESIS: str = (
    "When downward moves dominate upward moves by a wide margin, selling pressure is "
    "exhausted and marginal sellers have already transacted. Wilder-smoothed up/down move "
    "ratios identify oversold states, and buyers providing liquidity there earn a rebound "
    "premium until the ratio normalizes. Capitulating sellers are on the losing side."
)
FAILS_WHEN: str = (
    "Fails during strong trending declines where the oscillator stays oversold for long "
    "periods and the rebound never arrives. Sustained liquidation cascades make oversold "
    "entries premature."
)
GRID: dict[str, list[int | float]] = {
    "period": [6, 10, 14, 18],
    "oversold": [20.0, 25.0, 30.0, 35.0],
}


def signal(df: pd.DataFrame, period: int, oversold: float) -> np.ndarray:
    period = int(period)
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    denom = (avg_gain + avg_loss).replace(0.0, np.nan)
    rsi = 100.0 * avg_gain / denom
    warm = np.arange(len(df)) >= 4 * period
    entry = (rsi < float(oversold)).to_numpy() & warm
    exit_ = (rsi > 50.0).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    out[~warm] = 0.0
    return out
