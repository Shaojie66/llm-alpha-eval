from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_22"

THESIS: str = (
    "Traditional banking rails and institutional OTC desks operate primarily on "
    "weekdays, leaving weekend order books structurally thinner and gap-prone. "
    "Requiring a stricter trend-strength buffer on Saturdays and Sundays while "
    "maintaining standard trend participation on weekdays avoids fragile weekend "
    "stop runs without churning strong bull trends. Weekend retail speculators "
    "trading thin liquidity without institutional bid support sit on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails when major upside breakouts repeatedly launch during "
    "illiquid weekend sessions from flat Friday closes before weekday desks reopen. "
    "De-risking marginal trends on Friday evening and buying back higher on "
    "Monday morning surrenders weekend gap gains plus round-trip fees."
)

GRID: dict[str, list[int | float]] = {
    "trend_win": [72, 120, 168, 216],
    "weekend_hurdle_bps": [25, 50, 75, 100],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    trend_win = int(params["trend_win"])
    weekend_hurdle_bps = float(params["weekend_hurdle_bps"])
    warmup = trend_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    dow = np.asarray(df.index.dayofweek, dtype=np.int64)
    is_weekend = dow >= 5

    ema_fast = close.ewm(span=24, adjust=False).mean()
    ema_slow = close.ewm(span=trend_win, adjust=False).mean()
    spread = (
        ((ema_fast - ema_slow) / ema_slow.clip(lower=1e-12))
        .fillna(-1.0)
        .to_numpy(dtype=np.float64)
    )

    hurdle = np.where(is_weekend, weekend_hurdle_bps * 1e-4, 0.0)
    out = np.where(spread > hurdle, 1.0, 0.0).astype(np.float64)
    out[:warmup] = 0.0
    return out
