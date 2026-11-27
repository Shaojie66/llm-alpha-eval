from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_19"

THESIS: str = (
    "Abnormally low rolling volume indicates seller exhaustion and complete "
    "clearing of weak speculative supply after prior price digestion. "
    "When a positive directional bar breaks above the quiet consolidation highs, "
    "returning institutional demand faces minimal resting ask resistance. "
    "Bored short-horizon traders who exit stagnant positions right before the "
    "markup phase forfeit upside to patient consolidation buyers."
)

FAILS_WHEN: str = (
    "This hypothesis fails in structurally dying illiquid markets where volume "
    "contraction reflects permanent participant exit rather than temporary digestion. "
    "Isolated positive bars in thin order books quickly fade back below the "
    "trailing mean and generate repeated small stop-out losses."
)

GRID: dict[str, list[int | float]] = {
    "cons_win": [12, 24, 36, 48],
    "dry_pct": [65, 75, 85, 95],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    cons_win = int(params["cons_win"])
    dry_pct = float(params["dry_pct"])
    base_win = 192
    exit_win = cons_win * 2
    warmup = base_win + exit_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    open_ = df["open"].astype(np.float64)
    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    vol_short = volume.shift(1).rolling(cons_win, min_periods=cons_win).mean()
    vol_long = volume.shift(1).rolling(base_win, min_periods=base_win).mean()
    quiet_vol = (vol_short < (dry_pct / 100.0) * vol_long) & (vol_long > 1e-12)

    cons_high = close.shift(1).rolling(cons_win, min_periods=cons_win).max()
    pos_bar = (close > open_) & (close > cons_high)
    exit_ma = close.rolling(exit_win, min_periods=exit_win).mean()

    enter = (quiet_vol & pos_bar).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close < exit_ma).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
