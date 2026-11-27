from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_16"

THESIS: str = (
    "Price breakouts accompanied by surges in relative trading volume distinguish "
    "informed institutional participation from thin-book stop runs. "
    "High-volume clearing of prior resistance establishes a fresh support shelf "
    "and attracts trend-following capital inflows over subsequent sessions. "
    "Passive limit-order sellers anchored to historical price ceilings surrender "
    "inventory right as fundamental repricing begins."
)

FAILS_WHEN: str = (
    "This strategy fails when climactic news headlines trigger retail buying "
    "frenzies right at multi-day highs that exhaust marginal demand immediately. "
    "Entering on blow-off breakout volume leads to swift reversals back below "
    "the trailing moving-average stop."
)

GRID: dict[str, list[int | float]] = {
    "brk_win": [48, 96, 144, 192],
    "vol_mult": [1.5, 2.0, 2.5, 3.0],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    brk_win = int(params["brk_win"])
    vol_mult = float(params["vol_mult"])
    exit_win = max(12, brk_win // 2)
    warmup = brk_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    high = df["high"].astype(np.float64)
    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    roll_high = high.rolling(brk_win, min_periods=brk_win).max().shift(1)
    vol_avg = volume.rolling(brk_win, min_periods=brk_win).mean().shift(1)
    rel_vol = volume / vol_avg.where(vol_avg > 1e-12, np.nan)
    exit_ma = close.rolling(exit_win, min_periods=exit_win).mean()

    enter = ((close > roll_high) & (rel_vol >= vol_mult)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close < exit_ma).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
