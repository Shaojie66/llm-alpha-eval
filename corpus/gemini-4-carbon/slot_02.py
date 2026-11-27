from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_02"

THESIS: str = (
    "Upside breakouts above multi-day price highs force short-covering cascades "
    "and attract systematic momentum inflows once overhead supply is absorbed. "
    "Holding the position until a shorter trailing low breaks captures right-tail "
    "trend extensions while giving normal pullbacks room to breathe. "
    "Range-bound sellers defending stale resistance levels and late stop-loss "
    "capitulators bear the adverse selection cost."
)

FAILS_WHEN: str = (
    "This strategy fails in choppy bull-trap regimes where brief liquidity sweeps "
    "above prior highs immediately reverse back inside the prior trading range. "
    "Buying local tops and exiting at trailing lows locks in repeated round-trip "
    "drawdowns and transaction fee drag."
)

GRID: dict[str, list[int | float]] = {
    "entry_win": [96, 144, 192, 240],
    "exit_win": [24, 42, 60, 78],
}


def valid(**params: int | float) -> bool:
    return int(params["exit_win"]) < int(params["entry_win"])


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    entry_win = int(params["entry_win"])
    exit_win = int(params["exit_win"])
    warmup = max(entry_win, exit_win) + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)

    upper = high.rolling(entry_win, min_periods=entry_win).max().shift(1)
    lower = low.rolling(exit_win, min_periods=exit_win).min().shift(1)

    enter = (close > upper).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close < lower).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
