"""Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado & Zhu, 2015).

Combinatorially symmetric cross-validation (CSCV): the daily returns of N
candidate strategies over T days are cut into S equal blocks. For every way of
choosing S/2 blocks as in-sample (the rest out-of-sample), the strategy with
the best in-sample Sharpe is located in the out-of-sample ranking. PBO is the
share of splits where that strategy ranks below the out-of-sample median: near
0 the selection carries information, near 0.5 or above it is noise.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    """PBO of selecting the best of ``returns.columns`` (daily returns, one column per strategy)."""
    values = returns.fillna(0.0).to_numpy(dtype=float)
    t, n = values.shape
    if n < 2 or t < 2 * n_blocks:
        return {"pbo": None, "reason": f"need at least 2 strategies and {2 * n_blocks} days (got {n} and {t})"}
    n_blocks -= n_blocks % 2
    edges = np.linspace(0, t, n_blocks + 1).astype(int)
    count = np.array([edges[i + 1] - edges[i] for i in range(n_blocks)], dtype=float)
    sums = np.stack([values[edges[i]:edges[i + 1]].sum(axis=0) for i in range(n_blocks)])
    squares = np.stack([(values[edges[i]:edges[i + 1]] ** 2).sum(axis=0) for i in range(n_blocks)])

    def sharpe(mask: np.ndarray) -> np.ndarray:
        k = count[mask].sum()
        mean = sums[mask].sum(axis=0) / k
        var = squares[mask].sum(axis=0) / k - mean**2
        return np.where(var > 0, mean / np.sqrt(np.maximum(var, 1e-18)), 0.0)

    logits, degradation = [], []
    for chosen in combinations(range(n_blocks), n_blocks // 2):
        mask = np.zeros(n_blocks, dtype=bool)
        mask[list(chosen)] = True
        is_sr, oos_sr = sharpe(mask), sharpe(~mask)
        best = int(np.argmax(is_sr))
        rank = (oos_sr < oos_sr[best]).sum() + 1
        w = rank / (n + 1)
        logits.append(np.log(w / (1 - w)))
        degradation.append((is_sr[best], oos_sr[best]))
    logits_arr = np.array(logits)
    deg = np.array(degradation) * np.sqrt(260)
    slope = float(np.polyfit(deg[:, 0], deg[:, 1], 1)[0]) if len(deg) > 2 and np.ptp(deg[:, 0]) > 0 else None
    return {
        "pbo": float((logits_arr <= 0).mean()),
        "n_strategies": int(n),
        "n_days": int(t),
        "n_splits": int(len(logits_arr)),
        "median_logit": float(np.median(logits_arr)),
        "best_is_sharpe_mean": float(deg[:, 0].mean()),
        "best_oos_sharpe_mean": float(deg[:, 1].mean()),
        "prob_oos_loss": float((deg[:, 1] < 0).mean()),
        "degradation_slope": slope,
    }
