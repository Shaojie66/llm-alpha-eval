from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_29"

THESIS: str = (
    "Kaufman efficiency ratio compares net directional price displacement against "
    "total cumulative hourly path length to separate clean trends from noisy chop. "
    "High positive efficiency indicates persistent one-way institutional order "
    "flow where market makers continuously mark quotes upward without backtracking. "
    "Mean-reversion market makers quoting narrow two-sided spreads into low-noise "
    "directional order flow suffer inventory losses on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when clean low-noise rallies abruptly climax and snap "
    "back before trailing path length dilutes the efficiency ratio below exit. "
    "Trends characterized by high intrabar volatility and overlapping bars also "
    "stay filtered out despite achieving substantial net upward gains."
)

GRID: dict[str, list[int | float]] = {
    "er_win": [48, 84, 120, 156],
    "er_pct": [20, 25, 30, 35],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    er_win = int(params["er_win"])
    er_pct = float(params["er_pct"])
    warmup = er_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    signed_disp = close - close.shift(er_win)
    path_len = close.diff().abs().rolling(er_win, min_periods=er_win).sum()
    signed_er = signed_disp / path_len.where(path_len > 1e-12, np.nan)

    enter = (signed_er >= (er_pct / 100.0)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (signed_er <= 0.05).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
