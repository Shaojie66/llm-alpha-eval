from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_06"

THESIS: str = (
    "Sharp multi-hour price drops below a short-horizon rolling mean frequently "
    "stem from temporary order-book exhaustion and forced retail stop-loss sweeps. "
    "Providing spot liquidity at deep percentage discounts captures the inventory "
    "reversion premium as market makers replenish bids and price snaps back. "
    "Leveraged speculators forced to liquidate into thin order books at local "
    "panic lows are on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during sustained fundamental liquidations and cascading "
    "insolvency events where downward price displacement reflects permanent repricing. "
    "Buying early dips catches a falling knife while the rolling mean drifts "
    "downward to meet depressed prices at a net loss."
)

GRID: dict[str, list[int | float]] = {
    "mean_win": [16, 28, 40, 52],
    "dip_pct": [2.5, 3.5, 4.5, 5.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    mean_win = int(params["mean_win"])
    dip_pct = float(params["dip_pct"])
    warmup = mean_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    roll_mean = close.rolling(mean_win, min_periods=mean_win).mean()
    dev = (close - roll_mean) / roll_mean.clip(lower=1e-12)

    enter = (dev < -(dip_pct / 100.0)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close >= roll_mean).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
