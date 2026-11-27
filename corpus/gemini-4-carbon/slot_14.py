from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_14"

THESIS: str = (
    "Comparing rolling upside semivariance against downside semivariance measures "
    "directional skewness in aggressive market-order execution. "
    "When upside return variance dominates downside variance, upward liquidity "
    "sweeps reflect institutional accumulation rather than fragile distribution. "
    "Symmetric-volatility sellers who reduce exposure solely because total "
    "variance rose during upside breakouts take the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails after parabolic right-skewed blow-off rallies that snap "
    "into sudden air-pocket crashes before trailing downside variance catches up. "
    "Alternating positive and negative jump bars in news-driven chop also induce "
    "lagging regime switches and fee drag."
)

GRID: dict[str, list[int | float]] = {
    "semi_win": [48, 96, 144, 192, 240],
    "ratio_thresh": [1.125, 1.25, 1.375, 1.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    semi_win = int(params["semi_win"])
    ratio_thresh = float(params["ratio_thresh"])
    warmup = semi_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    log_ret = np.log(close).diff()

    up_sq = log_ret.clip(lower=0.0) ** 2
    dn_sq = (-log_ret).clip(lower=0.0) ** 2

    up_var = up_sq.rolling(semi_win, min_periods=semi_win).mean()
    dn_var = dn_sq.rolling(semi_win, min_periods=semi_win).mean()

    enter_cond = (up_var > ratio_thresh * dn_var) & (up_var > 1e-16)
    exit_raw = up_var < 0.9 * dn_var

    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = exit_raw.fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
