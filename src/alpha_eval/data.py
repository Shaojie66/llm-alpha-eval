"""Public OHLCV data acquisition (with SHA-256 verification) and synthetic null generators."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BINANCE_BASE = "https://data.binance.vision/data/spot/monthly/klines"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class IntervalSpec:
    """Explicit bar-frequency calendar metadata (avoids integer-division bugs on 252-day calendars)."""

    bars_per_year: int
    bars_per_day: float


INTERVAL_SPECS: dict[str, IntervalSpec] = {
    "15m": IntervalSpec(bars_per_year=35040, bars_per_day=96.0),
    "1h": IntervalSpec(bars_per_year=8760, bars_per_day=24.0),
    "4h": IntervalSpec(bars_per_year=2190, bars_per_day=6.0),
    "1d": IntervalSpec(bars_per_year=365, bars_per_day=1.0),
    "1d_equity": IntervalSpec(bars_per_year=252, bars_per_day=1.0),
}


def interval_spec(interval: str) -> IntervalSpec:
    if interval not in INTERVAL_SPECS:
        raise ValueError(f"Unsupported interval {interval!r}; expected one of {sorted(INTERVAL_SPECS)}")
    return INTERVAL_SPECS[interval]


def _month_range(start: str, end: str | date) -> list[str]:
    sy, sm = map(int, start.split("-"))
    if isinstance(end, str):
        ey, em = map(int, end.split("-"))
        inclusive = True
    else:
        ey, em = end.year, end.month
        inclusive = False

    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em) if inclusive else (y, m) < (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _download_month(symbol: str, interval: str, month: str, raw_dir: Path) -> Path | None:
    name = f"{symbol}-{interval}-{month}.zip"
    dest = raw_dir / name
    if dest.exists():
        return dest
    url = f"{BINANCE_BASE}/{symbol}/{interval}/{name}"
    resp = requests.get(url, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()

    csum = requests.get(url + ".CHECKSUM", timeout=60)
    csum.raise_for_status()
    expected = csum.text.split()[0].strip().lower()
    actual = hashlib.sha256(resp.content).hexdigest().lower()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")
    dest.write_bytes(resp.content)
    return dest


def _read_kline_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(6), names=KLINE_COLS)
    df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]
    ts_raw = df["open_time"].astype("int64")
    # Binance switched spot kline timestamps from milliseconds to microseconds in 2025.
    ts_us = ts_raw.where(ts_raw >= 10**14, ts_raw * 1000)
    out = df[["open", "high", "low", "close", "volume"]].astype("float64")
    out.index = pd.DatetimeIndex(pd.to_datetime(ts_us.to_numpy(), unit="us", utc=True), name="time")
    return out


def fetch_binance_spot(
    symbol: str,
    interval: str = "1h",
    start: str = "2018-01",
    end: str = "2026-10",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Path:
    """Download, SHA-256 verify, and cache Binance spot OHLCV klines as Parquet."""
    raw_dir = data_dir / "raw" / symbol / interval
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for month in _month_range(start, end):
        p = _download_month(symbol, interval, month, raw_dir)
        if p is not None:
            paths.append(p)
    if not paths:
        raise RuntimeError(f"No Binance klines downloaded for {symbol} {interval} ({start}..{end})")
    df = pd.concat([_read_kline_zip(p) for p in sorted(paths)]).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    out = data_dir / f"{symbol}_{interval}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def load_ohlcv(symbol: str, interval: str = "1h", data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    path = data_dir / f"{symbol}_{interval}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cached market data {path}. Run: uv run python -m alpha_eval.data {symbol} {interval}"
        )
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Expected DatetimeIndex in {path}")
    return df


# ---------- Synthetic null & planted-signal generators ----------


def sim_garch_t5(n: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-drift GARCH(1,1) with Student-t(5) innovations (volatility clustering, no directional edge)."""
    w, alpha, beta = 1e-6, 0.10, 0.88
    log_r = np.zeros(n, dtype=float)
    var = w / (1.0 - alpha - beta)
    scale = np.sqrt(5.0 / 3.0)
    for t in range(1, n):
        var = w + alpha * log_r[t - 1] ** 2 + beta * var
        log_r[t] = np.sqrt(var) * rng.standard_t(5) / scale
    return np.expm1(log_r)


def sim_regime_vol(n: int, rng: np.random.Generator, block_bars: int = 720) -> np.ndarray:
    """Alternating low/high volatility regimes (0.3% vs 4.0% per bar) with zero directional predictability."""
    reps = n // (2 * block_bars) + 1
    sigma = np.repeat(np.tile([0.003, 0.04], reps), block_bars)[:n]
    r = sigma * rng.choice([-1.0, 1.0], size=n)
    r[0] = 0.0
    return r


def sim_ar1_momentum(n: int, rng: np.random.Generator, phi: float = 0.15, sigma: float = 0.01) -> np.ndarray:
    """Planted positive serial correlation (AR(1) log returns) for statistical power verification."""
    eps = rng.normal(0.0, sigma, size=n)
    log_r = np.zeros(n, dtype=float)
    for t in range(1, n):
        log_r[t] = phi * log_r[t - 1] + eps[t]
    return np.expm1(log_r)


def returns_to_ohlc(simple_returns: np.ndarray, freq: str = "h", seed: int = 0) -> pd.DataFrame:
    """Construct valid OHLCV bars from a simple-return series."""
    rng = np.random.default_rng(seed)
    c = 100.0 * np.cumprod(1.0 + simple_returns)
    o = np.r_[100.0, c[:-1]]
    hi = np.maximum(o, c)
    lo = np.minimum(o, c)
    vol = rng.uniform(10.0, 100.0, size=len(c))
    idx = pd.date_range("2018-01-01", periods=len(c), freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": vol}, index=idx)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download verified Binance spot OHLCV data.")
    ap.add_argument("symbol", help="Trading pair symbol, e.g. BTCUSDT")
    ap.add_argument("interval", default="1h", nargs="?", help="Kline interval (default: 1h)")
    ap.add_argument("--start", default="2018-01")
    ap.add_argument("--end", default="2026-10")
    args = ap.parse_args()
    out = fetch_binance_spot(args.symbol, args.interval, args.start, args.end)
    df = pd.read_parquet(out)
    step = df.index.to_series().diff().dropna()
    irregular = int((step != step.mode().iloc[0]).sum()) if len(step) else 0
    print(f"Saved {out}: {len(df)} bars, {df.index[0]} -> {df.index[-1]}, irregular gaps={irregular}")


if __name__ == "__main__":
    main()
