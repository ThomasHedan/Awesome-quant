"""Forward / live monitoring: are real trades still compatible with the backtest?

Live trades (demo, prop-firm or MultiCharts results) are compared with the
tree's train + validation trades:

* ``p_expectancy``: probability, if the strategy still behaves as in the
  backtest, of an average R at most as low as the live one over the same number
  of trades (bootstrap);
* ``dd_percentile``: where the live maximum drawdown (in R) sits among the
  drawdowns of bootstrapped sequences of the same length.

Verdict: ``stop`` when p_expectancy < 0.01 or the drawdown is beyond the 95th
percentile, ``watch`` when p_expectancy < 0.10 or beyond the 80th percentile,
``ok`` otherwise. Few trades give wide distributions: the verdict says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fxgen.errors import DataError


def read_live_trades(path: str | Path) -> pd.DataFrame:
    """CSV with ``exit_time`` and either ``r_multiple`` or ``profit`` and ``risk`` (same currency)."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if "exit_time" not in cols:
        raise DataError(f"{path}: needs an exit_time column (found {list(df.columns)})")
    out = pd.DataFrame({"exit_time": pd.to_datetime(df[cols["exit_time"]], utc=True)})
    if "r_multiple" in cols:
        out["r_multiple"] = pd.to_numeric(df[cols["r_multiple"]], errors="coerce")
    elif "profit" in cols and "risk" in cols:
        out["r_multiple"] = pd.to_numeric(df[cols["profit"]], errors="coerce") / pd.to_numeric(df[cols["risk"]], errors="coerce")
    else:
        raise DataError(f"{path}: needs r_multiple, or profit and risk columns, to express trades in R")
    out = out.dropna().sort_values("exit_time", ignore_index=True)
    if out.empty:
        raise DataError(f"{path}: no usable trade")
    return out


def _max_dd(paths: np.ndarray) -> np.ndarray:
    equity = np.cumsum(paths, axis=-1)
    equity = np.concatenate([np.zeros(equity.shape[:-1] + (1,)), equity], axis=-1)
    return np.max(np.maximum.accumulate(equity, axis=-1) - equity, axis=-1)


def compare_forward(live_r: np.ndarray, backtest_r: np.ndarray, n_sims: int = 5000, seed: int = 0) -> dict[str, Any]:
    """Live trades (R) against the backtest distribution."""
    live = np.asarray(live_r, dtype=float)
    ref = np.asarray(backtest_r, dtype=float)
    if ref.size < 20:
        raise DataError("the backtest has fewer than 20 trades: nothing reliable to compare with")
    n = live.size
    rng = np.random.default_rng(seed)
    samples = rng.choice(ref, size=(n_sims, n), replace=True)
    p_expectancy = float((samples.mean(axis=1) <= live.mean()).mean())
    live_dd = float(_max_dd(live))
    sim_dd = _max_dd(samples)
    dd_percentile = float((sim_dd < live_dd).mean())
    if p_expectancy < 0.01 or dd_percentile > 0.95:
        verdict = "stop"
    elif p_expectancy < 0.10 or dd_percentile > 0.80:
        verdict = "watch"
    else:
        verdict = "ok"
    return {
        "verdict": verdict,
        "n_live_trades": int(n),
        "live_expectancy_r": float(live.mean()),
        "backtest_expectancy_r": float(ref.mean()),
        "live_win_rate": float((live > 0).mean()),
        "backtest_win_rate": float((ref > 0).mean()),
        "live_total_r": float(live.sum()),
        "p_expectancy": p_expectancy,
        "live_max_dd_r": live_dd,
        "expected_max_dd_r_median": float(np.median(sim_dd)),
        "expected_max_dd_r_95": float(np.quantile(sim_dd, 0.95)),
        "dd_percentile": dd_percentile,
        "note": "fewer than 30 live trades: wide uncertainty, keep watching" if n < 30 else "",
    }
