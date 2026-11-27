from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_01"
THESIS = (
    "Medium-horizon price trends in 24/7 liquid spot markets exhibit persistence due to "
    "gradual institutional capital deployment and momentum-chasing feedback loops. "
    "Uninformed liquidity providers and counter-trend participants leaning against sustained order flow "
    "absorb inventory at adverse prices, generating excess risk-adjusted returns for trend-following capital."
)
FAILS_WHEN = (
    "This hypothesis fails during choppy, mean-reverting regimes and low-volatility consolidations. "
    "In these environments, frequent false moving average crossovers trigger whipsaw trades that incur "
    "repeated execution drag and transaction fees."
)
GRID: dict[str, list[int | float]] = {
    "fast_span": [12, 24, 36],
    "slow_span": [48, 72, 96, 120],
}


def valid(fast_span: int, slow_span: int) -> bool:
    return fast_span < slow_span


def signal(df: pd.DataFrame, fast_span: int = 24, slow_span: int = 72) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ema_fast = close.ewm(span=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, adjust=False).mean()

    sig = np.where(ema_fast > ema_slow, 1.0, 0.0)

    warmup = min(slow_span, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
