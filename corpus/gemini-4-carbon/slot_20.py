from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_20"

THESIS: str = (
    "Extreme blow-off volume spikes paired with wide intrabar price ranges mark "
    "euphoric retail FOMO or forced short-squeeze climaxes that exhaust buyers. "
    "Stepping temporarily to cash during a post-climax cooldown avoids acute "
    "mean-reverting snapbacks while keeping core medium-horizon trend exposure. "
    "Late-arriving momentum chasers and forced short coverers paying peak spread "
    "costs during climax bars sit on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails when massive volume-and-range expansion bars initiate "
    "multi-day institutional breakaway rallies rather than terminal blow-offs. "
    "Enforcing a mandatory cash cooldown sidelines capital during the strongest "
    "impulsive continuation bars and incurs extra re-entry transaction fees."
)

GRID: dict[str, list[int | float]] = {
    "trend_win": [96, 144, 192, 240],
    "climax_mult": [2.5, 3.0, 3.5, 4.0],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    trend_win = int(params["trend_win"])
    climax_mult = float(params["climax_mult"])
    base_win = 168
    cool_bars = 24
    warmup = max(trend_win, base_win + cool_bars + 1)
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    ema_fast = close.ewm(span=24, adjust=False).mean()
    ema_slow = close.ewm(span=trend_win, adjust=False).mean()

    vol_base = volume.rolling(base_win, min_periods=base_win).mean().shift(1)
    rel_vol = volume / vol_base.where(vol_base > 1e-12, np.nan)

    bar_range = (high - low).clip(lower=0.0) / close.clip(lower=1e-12)
    range_base = bar_range.rolling(base_win, min_periods=base_win).mean().shift(1)

    climax = (rel_vol >= climax_mult) & (bar_range >= 2.0 * range_base)
    climax_arr = climax.fillna(False).to_numpy(dtype=np.float64)
    climax_arr[: base_win + 1] = 0.0

    cooldown = (
        pd.Series(climax_arr, dtype=np.float64)
        .rolling(cool_bars, min_periods=1)
        .max()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
        > 0.5
    )
    trend_up = (ema_fast > ema_slow).fillna(False).to_numpy(dtype=bool)

    out = np.where(trend_up & (~cooldown), 1.0, 0.0).astype(np.float64)
    out[:warmup] = 0.0
    return out
