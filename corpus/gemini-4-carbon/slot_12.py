from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_12"

THESIS: str = (
    "Extended volatility compression reflects temporary equilibrium between buyers "
    "and sellers while stop orders and gamma hedges accumulate tightly outside "
    "the narrow trading band. When bandwidth expands alongside an upside close "
    "breakout, dealer hedging and momentum entries propel directional continuation. "
    "Short-volatility sellers and range traders fading the initial band expansion "
    "are squeezed on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during head-fake breakouts out of quiet ranges where "
    "illiquid spoofing or minor news pops immediately reverse below the midline. "
    "Entering at expansion highs followed by swift mean reversion realizes "
    "repeated stop-outs plus round-trip execution costs."
)

GRID: dict[str, list[int | float]] = {
    "sq_win": [24, 48, 72, 96],
    "squeeze_pct": [65, 75, 85, 95],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    sq_win = int(params["sq_win"])
    squeeze_pct = float(params["squeeze_pct"])
    base_win = 240
    min_lag = 12
    warmup = sq_win + base_win + min_lag
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    mu = close.rolling(sq_win, min_periods=sq_win).mean()
    sd = close.rolling(sq_win, min_periods=sq_win).std(ddof=1)
    bw = sd / mu.clip(lower=1e-12)

    recent_min_bw = bw.shift(1).rolling(min_lag, min_periods=min_lag).min()
    bw_base = bw.shift(1).rolling(base_win, min_periods=base_win).mean()

    was_squeezed = recent_min_bw < (squeeze_pct / 100.0) * bw_base
    expanding_up = (bw > bw.shift(1)) & (close > mu + 1.5 * sd)

    enter = (was_squeezed & expanding_up).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close < mu).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
