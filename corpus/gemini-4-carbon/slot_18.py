from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_18"

THESIS: str = (
    "Rising absolute return per unit of dollar volume reveals order-book thinning "
    "and heightened price impact as market makers pull resting liquidity. "
    "Participating in uptrends only when rolling Amihud illiquidity stays bounded "
    "relative to its trailing baseline avoids fragile air-pocket selloffs. "
    "Execution-blind trend followers and leveraged traders holding into thin "
    "order books suffer severe slippage and crash drawdowns on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails during quiet holiday or off-peak bull drifts where low "
    "dollar volume artificially inflates the Amihud ratio despite benign risk. "
    "Stepping aside during thin-volume markups misses steady upward appreciation "
    "and pays unnecessary re-entry transaction costs."
)

GRID: dict[str, list[int | float]] = {
    "amihud_win": [24, 48, 72, 96],
    "illiq_cap": [1.0, 1.25, 1.5, 1.75],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    amihud_win = int(params["amihud_win"])
    illiq_cap = float(params["illiq_cap"])
    base_win = 288
    trend_win = 96
    warmup = base_win + amihud_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    abs_ret = close.pct_change().abs()
    dvol = close * volume
    amihud_bar = abs_ret / dvol.where(dvol > 1e-12, np.nan)

    min_fast = max(1, amihud_win // 2)
    illiq_fast = amihud_bar.rolling(amihud_win, min_periods=min_fast).mean()
    illiq_base = illiq_fast.rolling(base_win, min_periods=base_win // 2).mean()
    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()

    enter_cond = (
        (illiq_fast <= illiq_cap * illiq_base)
        & (close > trend_ma * 1.002)
        & (illiq_base > 0.0)
    )
    exit_raw = (illiq_fast > (illiq_cap + 0.25) * illiq_base) | (
        close < trend_ma * 0.995
    )

    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = exit_raw.fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
