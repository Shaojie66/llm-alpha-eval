"""Monte Carlo Type-I error calibration comparing naive i.i.d. shuffle vs 7d x UTC-hour block permutation.

Runs `R` independent zero-edge synthetic markets across three DGP/strategy combinations:
  1. GARCH(1,1)-t5 + Short-Horizon Momentum
  2. GARCH(1,1)-t5 + Volatility-Gated Momentum
  3. 30-Day Regime-Switching Volatility + Low-Volatility Timing

Usage:
    uv run python scripts/calibrate_null.py --reps 200 --perms 499 --workers 14
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_eval.contract import StrategySpec, load_strategy_from_source
from alpha_eval.data import returns_to_ohlc, sim_garch_t5, sim_regime_vol
from alpha_eval.gates import EvalConfig, insample_permutation, insample_scan
from alpha_eval.plots import plot_null_calibration

ROOT = Path(__file__).resolve().parent.parent

_MOM_SRC = """
import numpy as np
import pandas as pd

NAME = "calib_mom"
THESIS = "Calibration probe: short-horizon positive return momentum."
FAILS_WHEN = "Fails on zero-drift markets without serial correlation."
GRID = {"n": [1, 2, 4, 8, 16]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    r = df["close"].pct_change().fillna(0.0)
    return (r.rolling(n, min_periods=1).sum() > 0.0).astype(float).to_numpy()
"""

_VOLGATE_SRC = """
import numpy as np
import pandas as pd

NAME = "calib_volgate"
THESIS = "Calibration probe: momentum gated by below-median trailing volatility."
FAILS_WHEN = "Fails on zero-drift markets with volatility clustering."
GRID = {"n": [1, 2, 4, 8, 16]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    r = df["close"].pct_change().fillna(0.0)
    v = r.rolling(24, min_periods=2).std()
    return ((r.rolling(n, min_periods=1).sum() > 0.0) & (v < v.expanding().median())).astype(float).to_numpy()
"""

_VOLTIME_SRC = """
import numpy as np
import pandas as pd

NAME = "calib_voltime"
THESIS = "Calibration probe: pure low-volatility regime timing without directional signal."
FAILS_WHEN = "Has zero directional edge; any significance is a permutation null-model artifact."
GRID = {"n": [12, 24, 48]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    r = df["close"].pct_change().fillna(0.0)
    return (r.rolling(n, min_periods=2).std() < 0.01).astype(float).to_numpy()
"""

CASES: tuple[tuple[str, str, str], ...] = (
    ("GARCH + Momentum", "garch", _MOM_SRC),
    ("GARCH + Vol-Gated Mom", "garch", _VOLGATE_SRC),
    ("Regime-Vol + Low-Vol Timing", "regime", _VOLTIME_SRC),
)


def _run_one_trial(args: tuple[str, str, str, int, int, int, float, bool]) -> dict[str, object]:
    label, dgp_name, src, rep_idx, n_bars, n_perms, fee, naive = args
    spec: StrategySpec = load_strategy_from_source(src, fallback_name=label)
    rng = np.random.default_rng(10_000 + rep_idx)
    r = sim_garch_t5(n_bars, rng) if dgp_name == "garch" else sim_regime_vol(n_bars, rng)
    df = returns_to_ohlc(r, freq="h", seed=rep_idx)
    cfg = EvalConfig(
        interval="1h",
        fee=fee,
        n_perms=n_perms,
        seed=rep_idx,
        naive_permutation=naive,
        workers=1,
    )
    best = float(np.nanmax(insample_scan(spec, df, cfg)))
    pval, _ = insample_permutation(spec, df, best, cfg)
    return {
        "case": label,
        "method": "naive_iid" if naive else "block7d_hour",
        "rep": rep_idx,
        "best_sharpe": round(best, 4),
        "p_value": round(pval, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate permutation null Type-I error on synthetic markets.")
    ap.add_argument("--reps", type=int, default=200, help="Independent synthetic markets per case/method")
    ap.add_argument("--perms", type=int, default=499, help="Permutations per market trial")
    ap.add_argument("--bars", type=int, default=4000, help="Hourly bars per synthetic market")
    ap.add_argument("--fee", type=float, default=0.001, help="One-way fee (default: 10 bps)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "calibration_null.csv")
    ap.add_argument(
        "--out-fig", type=Path, default=ROOT / "results" / "figures" / "fig2_null_calibration.png"
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    tasks = [
        (label, dgp, src, rep, args.bars, args.perms, args.fee, naive)
        for label, dgp, src in CASES
        for naive in (True, False)
        for rep in range(args.reps)
    ]
    print(
        f"Running {len(tasks)} calibration trials "
        f"({args.reps} reps x {args.perms} perms) on {args.workers} workers..."
    )

    if args.workers <= 1:
        rows = [_run_one_trial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run_one_trial, tasks, chunksize=4))

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    plot_null_calibration(df, args.out_fig)

    print(f"\nCompleted in {time.monotonic() - t0:.1f}s. Summary:")
    for (case, method), grp in df.groupby(["case", "method"], sort=False):
        p = grp["p_value"].to_numpy(dtype=float)
        print(
            f"  {case:28s} | {method:13s} | P(p<.01)={(p < 0.01).mean():.3f} | "
            f"P(p<.05)={(p < 0.05).mean():.3f} | mean_p={p.mean():.3f}"
        )
    print(f"Saved CSV -> {args.out_csv}")
    print(f"Saved Fig -> {args.out_fig}")


if __name__ == "__main__":
    main()
