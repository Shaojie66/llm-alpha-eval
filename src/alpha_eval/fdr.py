"""Order-independent Benjamini-Hochberg FDR control and experiment ledger accounting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def bh_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * n / np.arange(1, n + 1, dtype=float)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.minimum(q_sorted, 1.0)
    return out


def apply_batch_bh(rows: Sequence[dict[str, Any]], alpha: float = 0.01) -> list[dict[str, Any]]:
    """Apply Benjamini-Hochberg FDR adjustment across all hypotheses that touched OOS.

    Every row with `touched_oos == True` enters the testing family. Rows that failed Gate 3
    (and therefore never ran Gate 4) enter with `p = 1.0`, ensuring sequential OOS snooping
    strictly penalizes surviving hypotheses regardless of run order.
    """
    updated = [dict(r) for r in rows]
    oos_indices = [i for i, r in enumerate(updated) if bool(r.get("touched_oos"))]

    for r in updated:
        r["bh_q"] = None
        r["fdr_survivor"] = False

    if not oos_indices:
        return updated

    p_vec = np.array(
        [float(updated[i]["g4_p"]) if updated[i].get("g4_p") not in (None, "") else 1.0 for i in oos_indices],
        dtype=float,
    )
    q_vec = bh_qvalues(p_vec)

    for idx, qi in zip(oos_indices, q_vec, strict=True):
        r = updated[idx]
        r["bh_q"] = float(qi)
        thr = float(r["g4_threshold"]) if r.get("g4_threshold") not in (None, "") else alpha
        r["fdr_survivor"] = r.get("status") == "candidate" and float(qi) < thr

    return updated
