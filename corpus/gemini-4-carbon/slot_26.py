from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_26"

THESIS: str = (
    "Moving-average trend filters lag severely during sudden liquidity cascades "
    "when spot price collapses far faster than the rolling average can adjust. "
    "Pairing trend participation with a rolling peak-to-close drawdown circuit "
    "breaker cuts exposure early during crash onset and waits for stabilization. "
    "Leveraged trend followers relying solely on slow moving-average exits absorb "
    "deep left-tail liquidation losses on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails during volatile bull-market shakeouts that briefly "
    "breach the drawdown threshold right before resuming the primary uptrend. "
    "Getting stopped out near local panic lows and re-entering higher after "
    "stabilization locks in whipsaw drag plus transaction fees."
)

GRID: dict[str, list[int | float]] = {
    "trend_win": [96, 144, 192, 240],
    "max_dd_pct": [6, 8, 10, 12],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    trend_win = int(params["trend_win"])
    max_dd_pct = float(params["max_dd_pct"])
    warmup = trend_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    high = df["high"].astype(np.float64)
    close = df["close"].astype(np.float64)

    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()
    roll_peak = high.rolling(trend_win, min_periods=trend_win).max()
    dd = 1.0 - close / roll_peak.clip(lower=1e-12)

    dd_limit = max_dd_pct / 100.0
    dd_reenter = max(0.01, (max_dd_pct - 2.0) / 100.0)

    enter_cond = (close > trend_ma * 1.0025) & (dd <= dd_reenter)
    exit_raw = (close < trend_ma) | (dd > dd_limit)

    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = exit_raw.fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
