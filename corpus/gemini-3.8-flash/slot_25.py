from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_25"
THESIS = (
    "A 168-hour (one full week) lookback represents a complete institutional rebalancing horizon. "
    "Persistent weekly momentum captures broad multi-day trend adoption and programmatic capital inflows, "
    "extracting premia from short-horizon noise traders."
)
FAILS_WHEN = (
    "The hypothesis suffers large drawdowns at macro inflection points. Due to the 168-hour lookback lag, "
    "it takes several days to exit after a sharp secular reversal, resulting in substantial giveback of unrealized profits."
)
GRID: dict[str, list[int | float]] = {
    "lookback_hours": [120, 144, 168, 192],
    "mom_threshold": [0.00, 0.01, 0.02, 0.03],
}


def signal(df: pd.DataFrame, lookback_hours: int = 168, mom_threshold: float = 0.01) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    trailing_ret = (close - close.shift(lookback_hours)) / (close.shift(lookback_hours) + 1e-8)

    sig = np.where(trailing_ret > mom_threshold, 1.0, 0.0)

    warmup = min(lookback_hours, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
