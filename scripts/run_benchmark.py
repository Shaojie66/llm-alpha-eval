"""Reproduce the full llm-alpha-eval benchmark from the frozen `corpus/` without API keys.

Usage:
    uv run python scripts/run_benchmark.py --perms 1000 --workers 14
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from alpha_eval.backtest import PRIMARY_FEE, STRESS_FEE
from alpha_eval.benchmark import run_benchmark_corpus
from alpha_eval.data import DEFAULT_DATA_DIR, load_ohlcv
from alpha_eval.gates import IS_END, EvalConfig
from alpha_eval.plots import (
    plot_llm_diagnostics,
    plot_null_calibration,
    plot_sharpe_deflation,
    plot_survival_funnel,
)

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full 4-gate + BH FDR benchmark on frozen LLM corpus.")
    ap.add_argument("--corpus-dir", type=Path, default=ROOT / "corpus")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--primary-symbol", default="BTCUSDT")
    ap.add_argument("--transfer-symbol", default="ETHUSDT")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--fee", type=float, default=PRIMARY_FEE)
    ap.add_argument("--stress-fee", type=float, default=STRESS_FEE)
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--causal-cuts", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--is-end", default=IS_END)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model slugs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    t0 = time.monotonic()
    df_primary = load_ohlcv(args.primary_symbol, args.interval, data_dir=args.data_dir)
    df_transfer: pd.DataFrame | None = None
    if args.transfer_symbol:
        transfer_path = args.data_dir / f"{args.transfer_symbol}_{args.interval}.parquet"
        if transfer_path.exists():
            df_transfer = load_ohlcv(args.transfer_symbol, args.interval, data_dir=args.data_dir)

    cfg = EvalConfig(
        interval=args.interval,
        fee=args.fee,
        stress_fee=args.stress_fee,
        n_perms=args.perms,
        seed=args.seed,
        is_end=args.is_end,
        workers=args.workers,
    )

    ledger, summary = run_benchmark_corpus(
        corpus_dir=args.corpus_dir,
        df_primary=df_primary,
        df_transfer=df_transfer,
        cfg=cfg,
        models=args.models,
        n_causal_cuts=args.causal_cuts,
        verbose=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = args.out_dir / "ledger_full.csv"
    summary_path = args.out_dir / "summary_by_model.csv"
    ledger.to_csv(ledger_path, index=False)
    summary.to_csv(summary_path, index=False)

    plot_survival_funnel(ledger, summary, fig_dir / "fig1_survival_funnel.png")
    plot_sharpe_deflation(ledger, fig_dir / "fig3_sharpe_deflation.png")
    plot_llm_diagnostics(ledger, summary, fig_dir / "fig4_llm_diagnostics.png")

    calib_csv = args.out_dir / "calibration_null.csv"
    if calib_csv.exists():
        plot_null_calibration(pd.read_csv(calib_csv), fig_dir / "fig2_null_calibration.png")

    print(f"\nBenchmark finished in {time.monotonic() - t0:.1f}s.")
    print(summary.to_string(index=False))
    print(f"\nWrote {ledger_path} and {summary_path}")


if __name__ == "__main__":
    main()
