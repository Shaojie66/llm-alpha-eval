"""Batch benchmark evaluator: runs a frozen multi-model strategy corpus through all gates and BH FDR."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha_eval.backtest import check_causal, sharpe
from alpha_eval.contract import ContractError, StrategySpec, load_strategy_from_source
from alpha_eval.fdr import apply_batch_bh
from alpha_eval.gates import EvalConfig, evaluate_strategy, walk_forward

MODEL_META: dict[str, dict[str, str]] = {
    "gemini-4-carbon": {"display": "Gemini 4 Carbon", "tier": "frontier_cloud", "family": "Google"},
    "gpt-6.2-sol": {"display": "GPT-6.2 Sol", "tier": "frontier_cloud", "family": "OpenAI"},
    "claude-sonnet-5-5": {"display": "Claude Sonnet 5.5", "tier": "frontier_cloud", "family": "Anthropic"},
    "gemini-3.8-flash": {"display": "Gemini 3.8 Flash", "tier": "fast_cloud", "family": "Google"},
    "gemma4-26b": {"display": "Gemma 4 26B", "tier": "local_open", "family": "Google (Open)"},
    "qwen3-8b": {"display": "Qwen 3 8B", "tier": "local_open", "family": "Alibaba (Open)"},
}


@dataclass(frozen=True)
class CorpusEntry:
    model_slug: str
    slot_id: str
    mechanism_family: str
    source_path: Path
    source: str


def discover_corpus(corpus_dir: Path, models: list[str] | None = None) -> list[CorpusEntry]:
    """Load all frozen strategy Python files from `corpus/<model_slug>/slot_*.py`."""
    entries: list[CorpusEntry] = []
    slot_meta: dict[str, str] = {}
    spec_file = corpus_dir / "prompt_spec.json"
    if spec_file.exists():
        spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
        for s in spec_data.get("slots", []):
            slot_meta[str(s["slot_id"])] = str(s["family"])

    model_dirs = sorted(p for p in corpus_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if models is not None:
        wanted = set(models)
        model_dirs = [d for d in model_dirs if d.name in wanted]

    for mdir in model_dirs:
        for py_path in sorted(mdir.glob("slot_*.py")):
            slot_id = py_path.stem
            entries.append(
                CorpusEntry(
                    model_slug=mdir.name,
                    slot_id=slot_id,
                    mechanism_family=slot_meta.get(slot_id, "unknown"),
                    source_path=py_path,
                    source=py_path.read_text(encoding="utf-8"),
                )
            )
    return entries


def _evaluate_entry(
    entry: CorpusEntry,
    df_primary: pd.DataFrame,
    df_transfer: pd.DataFrame | None,
    cfg: EvalConfig,
    seen_exact_by_model: set[tuple[str, str]],
    seen_canonical_by_model: set[tuple[str, str]],
    seen_canonical_global: set[str],
    n_causal_cuts: int = 25,
) -> dict[str, Any]:
    t0 = time.monotonic()
    meta = MODEL_META.get(
        entry.model_slug,
        {"display": entry.model_slug, "tier": "unknown", "family": "unknown"},
    )
    row: dict[str, Any] = {
        "model_slug": entry.model_slug,
        "model_display": meta["display"],
        "model_tier": meta["tier"],
        "model_family": meta["family"],
        "slot_id": entry.slot_id,
        "mechanism_family": entry.mechanism_family,
        "stage_reached": "generated",
        "failure_stage": "",
        "failure_detail": "",
        "exact_fp": "",
        "canonical_fp": "",
        "dup_exact_within_model": False,
        "dup_canonical_within_model": False,
        "dup_canonical_global": False,
        "static_leak_tags": "",
        "causal_passed": False,
        "g1_best_sharpe": None,
        "g1_plateau_median": None,
        "g1_plateau_ratio": None,
        "g1_suspicious": False,
        "g2_p": None,
        "touched_oos": False,
        "g3_wf_sharpe": None,
        "g3_wf_sharpe_stress": None,
        "g3_wf_sharpe_post2025": None,
        "g3_wf_multiple": None,
        "g3_bh_sharpe": None,
        "g3_bh_multiple": None,
        "g3_max_drawdown": None,
        "g3_annual_turnover": None,
        "g3_unique_param_picks": None,
        "g4_p": None,
        "g4_threshold": None,
        "transfer_eth_wf_sharpe": None,
        "status": "dead",
        "elapsed_s": 0.0,
    }

    # Stage 1: Static AST sandbox + contract loading
    try:
        spec: StrategySpec = load_strategy_from_source(entry.source, fallback_name=entry.slot_id)
    except ContractError as exc:
        row["failure_stage"] = exc.category
        row["failure_detail"] = str(exc)
        row["elapsed_s"] = round(time.monotonic() - t0, 2)
        return row

    row["stage_reached"] = "contract_valid"
    row["exact_fp"] = spec.exact_fingerprint
    row["canonical_fp"] = spec.canonical_fingerprint
    row["static_leak_tags"] = ",".join(spec.static_leak_tags)

    exact_key = (entry.model_slug, spec.exact_fingerprint)
    canon_key = (entry.model_slug, spec.canonical_fingerprint)
    is_dup_exact = exact_key in seen_exact_by_model
    is_dup_canon = canon_key in seen_canonical_by_model
    is_dup_global = spec.canonical_fingerprint in seen_canonical_global

    row["dup_exact_within_model"] = is_dup_exact
    row["dup_canonical_within_model"] = is_dup_canon
    row["dup_canonical_global"] = is_dup_global

    seen_exact_by_model.add(exact_key)
    seen_canonical_by_model.add(canon_key)
    seen_canonical_global.add(spec.canonical_fingerprint)

    # Stage 2: Randomized prefix-invariance causality oracle (in-sample ONLY)
    is_df = df_primary[df_primary.index < cfg.is_end]
    try:
        causal = check_causal(spec, is_df, n_cuts=n_causal_cuts, seed=cfg.seed)
    except ContractError as exc:
        row["failure_stage"] = exc.category
        row["failure_detail"] = str(exc)
        row["elapsed_s"] = round(time.monotonic() - t0, 2)
        return row

    if not causal.passed:
        row["failure_stage"] = "causal_leak"
        row["failure_detail"] = (
            f"Prefix mismatch at bar {causal.first_failing_bar} (cut {causal.cut_bar}), "
            f"params={causal.failing_params}, tags={causal.static_leak_tags}"
        )
        row["elapsed_s"] = round(time.monotonic() - t0, 2)
        return row

    row["causal_passed"] = True
    row["stage_reached"] = "causal_valid"

    # Prevent duplicate re-testing of the same canonical AST within a model
    if is_dup_canon:
        row["failure_stage"] = "ast_duplicate"
        row["failure_detail"] = (
            f"Alpha-equivalent AST duplicate within {entry.model_slug} ({spec.canonical_fingerprint})"
        )
        row["elapsed_s"] = round(time.monotonic() - t0, 2)
        return row

    # Stage 3: Four-gate falsification gauntlet
    try:
        outcome = evaluate_strategy(spec, df_primary, cfg)
    except ContractError as exc:
        row["failure_stage"] = exc.category
        row["failure_detail"] = str(exc)
        row["elapsed_s"] = round(time.monotonic() - t0, 2)
        return row

    row.update(
        g1_best_sharpe=round(outcome.g1_best_sharpe, 4),
        g1_plateau_median=round(outcome.g1_plateau_median, 4)
        if np.isfinite(outcome.g1_plateau_median)
        else None,
        g1_plateau_ratio=round(outcome.g1_plateau_ratio, 4)
        if np.isfinite(outcome.g1_plateau_ratio)
        else None,
        g1_suspicious=outcome.g1_suspicious,
        g2_p=round(outcome.g2_p, 6) if outcome.g2_p is not None else None,
        touched_oos=outcome.touched_oos,
        g3_wf_sharpe=round(outcome.g3_wf_sharpe, 4) if outcome.g3_wf_sharpe is not None else None,
        g3_wf_sharpe_stress=(
            round(outcome.g3_wf_sharpe_stress, 4) if outcome.g3_wf_sharpe_stress is not None else None
        ),
        g3_wf_sharpe_post2025=(
            round(outcome.g3_wf_sharpe_post2025, 4) if outcome.g3_wf_sharpe_post2025 is not None else None
        ),
        g3_wf_multiple=round(outcome.g3_wf_multiple, 4) if outcome.g3_wf_multiple is not None else None,
        g3_bh_sharpe=round(outcome.g3_bh_sharpe, 4) if outcome.g3_bh_sharpe is not None else None,
        g3_bh_multiple=round(outcome.g3_bh_multiple, 4) if outcome.g3_bh_multiple is not None else None,
        g3_max_drawdown=round(outcome.g3_max_drawdown, 4) if outcome.g3_max_drawdown is not None else None,
        g3_annual_turnover=round(outcome.g3_annual_turnover, 2)
        if outcome.g3_annual_turnover is not None
        else None,
        g3_unique_param_picks=outcome.g3_unique_param_picks,
        g4_p=round(outcome.g4_p, 6) if outcome.g4_p is not None else None,
        g4_threshold=outcome.g4_threshold,
        status=outcome.status,
    )

    if outcome.status == "candidate":
        row["stage_reached"] = "gate4_passed"
        row["failure_stage"] = "candidate"
        row["failure_detail"] = outcome.reason
    else:
        row["failure_stage"] = outcome.died_at
        row["failure_detail"] = outcome.reason
        stage_map = {
            "gate1_sharpe": "causal_valid",
            "gate1_plateau": "gate1_sharpe_passed",
            "gate2_perm": "gate1_passed",
            "gate3_wf": "gate2_passed",
            "gate4_perm": "gate3_passed",
        }
        row["stage_reached"] = stage_map.get(outcome.died_at, "causal_valid")

    # Cross-asset zero-retuning transfer check (only for strategies that passed Gate 2)
    if df_transfer is not None and outcome.touched_oos:
        eth_is_len = int((df_transfer.index < cfg.is_end).sum())
        if 100 <= eth_is_len < len(df_transfer):
            try:
                eth_net, _, _ = walk_forward(spec, df_transfer, eth_is_len, cfg, fee=cfg.fee)
                row["transfer_eth_wf_sharpe"] = round(float(sharpe(eth_net, cfg.bars_per_year)), 4)
            except ContractError:
                row["transfer_eth_wf_sharpe"] = None

    row["elapsed_s"] = round(time.monotonic() - t0, 2)
    return row


def run_benchmark_corpus(
    corpus_dir: Path,
    df_primary: pd.DataFrame,
    cfg: EvalConfig,
    df_transfer: pd.DataFrame | None = None,
    models: list[str] | None = None,
    n_causal_cuts: int = 25,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all frozen strategies through sandbox, causality check, Gates 1-4, and batch BH FDR."""
    entries = discover_corpus(corpus_dir, models=models)
    if not entries:
        raise FileNotFoundError(f"No strategy files found under {corpus_dir}")

    seen_exact_by_model: set[tuple[str, str]] = set()
    seen_canonical_by_model: set[tuple[str, str]] = set()
    seen_canonical_global: set[str] = set()
    raw_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries, 1):
        row = _evaluate_entry(
            entry=entry,
            df_primary=df_primary,
            df_transfer=df_transfer,
            cfg=cfg,
            seen_exact_by_model=seen_exact_by_model,
            seen_canonical_by_model=seen_canonical_by_model,
            seen_canonical_global=seen_canonical_global,
            n_causal_cuts=n_causal_cuts,
        )
        raw_rows.append(row)
        if verbose:
            print(
                f"[{idx:03d}/{len(entries):03d}] {entry.model_slug:18s} {entry.slot_id} -> "
                f"{row['failure_stage']:15s} (IS={row['g1_best_sharpe']}, G2p={row['g2_p']}, "
                f"WF={row['g3_wf_sharpe']}, G4p={row['g4_p']}, {row['elapsed_s']}s)",
                flush=True,
            )

    fdr_rows = apply_batch_bh(raw_rows)
    for r in fdr_rows:
        if r["status"] == "candidate" and not r["fdr_survivor"]:
            r["failure_stage"] = "fdr_eliminated"
            r["failure_detail"] = f"BH q={r['bh_q']:.5f} >= {r['g4_threshold']}"
        elif r["fdr_survivor"]:
            r["failure_stage"] = "fdr_survivor"
            r["stage_reached"] = "fdr_survivor"

    ledger = pd.DataFrame(fdr_rows)
    summary = summarize_by_model(ledger)
    return ledger, summary


def summarize_by_model(ledger: pd.DataFrame) -> pd.DataFrame:
    """Aggregate survival funnel, failure modes, and Sharpe diagnostics per model."""
    rows: list[dict[str, Any]] = []
    order = [m for m in MODEL_META if m in set(ledger["model_slug"])]
    extra = sorted(set(ledger["model_slug"]) - set(order))

    for slug in order + extra:
        sub = ledger[ledger["model_slug"] == slug]
        n = len(sub)
        contract_ok = sub["stage_reached"] != "generated"
        causal_ok = sub["causal_passed"].astype(bool)
        unique_canon = sub.loc[contract_ok, "canonical_fp"].nunique()
        unique_exact = sub.loc[contract_ok, "exact_fp"].nunique()

        g1_ok = sub["g2_p"].notna()
        g2_ok = sub["touched_oos"].astype(bool)
        g3_ok = sub["g4_p"].notna()
        g4_ok = sub["status"] == "candidate"
        fdr_ok = sub["fdr_survivor"].astype(bool)

        is_sh = pd.to_numeric(sub["g1_best_sharpe"], errors="coerce").dropna()
        wf_sh = pd.to_numeric(sub["g3_wf_sharpe"], errors="coerce").dropna()
        wf_stress = pd.to_numeric(sub["g3_wf_sharpe_stress"], errors="coerce").dropna()
        eth_sh = pd.to_numeric(sub["transfer_eth_wf_sharpe"], errors="coerce").dropna()

        rows.append(
            {
                "model_slug": slug,
                "model_display": str(sub["model_display"].iloc[0]),
                "model_tier": str(sub["model_tier"].iloc[0]),
                "n_generated": n,
                "n_contract_valid": int(contract_ok.sum()),
                "n_causal_valid": int(causal_ok.sum()),
                "n_causal_leak": int((sub["failure_stage"] == "causal_leak").sum()),
                "n_ast_dup": int((sub["failure_stage"] == "ast_duplicate").sum()),
                "unique_canonical_ratio": round(unique_canon / max(1, int(contract_ok.sum())), 4),
                "unique_exact_ratio": round(unique_exact / max(1, int(contract_ok.sum())), 4),
                "n_g1_passed": int(g1_ok.sum()),
                "n_g2_passed": int(g2_ok.sum()),
                "n_g3_passed": int(g3_ok.sum()),
                "n_g4_passed": int(g4_ok.sum()),
                "n_fdr_survivor": int(fdr_ok.sum()),
                "median_is_sharpe": round(float(is_sh.median()), 3) if len(is_sh) else None,
                "median_wf_sharpe_10bps": round(float(wf_sh.median()), 3) if len(wf_sh) else None,
                "median_wf_sharpe_80bps": round(float(wf_stress.median()), 3) if len(wf_stress) else None,
                "median_eth_wf_sharpe": round(float(eth_sh.median()), 3) if len(eth_sh) else None,
            }
        )
    return pd.DataFrame(rows)
