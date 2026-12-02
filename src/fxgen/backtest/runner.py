"""Backtest one tree on every pair of a dataset and aggregate the results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fxgen.backtest.engine import TRADE_COLUMNS, ExitRules, simulate_pair
from fxgen.backtest.metrics import compute_metrics, daily_r, per_year
from fxgen.config import CostsConfig
from fxgen.market import Dataset
from fxgen.tree.evaluate import evaluate, leaf_paths
from fxgen.tree.node import Tree


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    metrics: dict[str, Any]
    per_pair: dict[str, dict[str, Any]]
    leaf_paths: list[str] = field(default_factory=list)

    def per_year(self, risk_pct: float) -> pd.DataFrame:
        return per_year(self.trades, risk_pct)

    def daily(self, dataset: Dataset) -> pd.Series:
        return daily_r(self.trades, dataset.period)


REGIME_FEATURES = {"trend": ("REGIME.adx14", 25.0, "trend", "range"),
                   "volatility": ("REGIME.atr_rank", 50.0, "high", "low")}


def _tag_regimes(trades: pd.DataFrame, data: Any) -> None:
    decision = data.index.get_indexer(trades["entry_time"]) - 1
    for name, (column, level, above, below) in REGIME_FEATURES.items():
        col = data.feature_cols.get(column)
        if col is None:
            continue
        values = data.features[np.clip(decision, 0, None), col]
        tag = np.where(np.isnan(values), None, np.where(values > level, above, below))
        trades[f"regime_{name}"] = tag


def run_backtest(
    tree: Tree,
    dataset: Dataset,
    rules: ExitRules,
    costs: CostsConfig,
    risk_pct: float,
    pairs: list[str] | None = None,
    delay_bars: int = 0,
    cost_multiplier: float = 1.0,
) -> BacktestResult:
    """Evaluate ``tree`` on each pair, simulate trades, aggregate metrics.

    ``delay_bars`` postpones every decision (stress test of late execution);
    ``cost_multiplier`` scales spread and commission (swap unchanged). Each
    trade is tagged with the market regime at its decision bar when the D1
    ADX(14) and ATR rank features are available.
    """
    if cost_multiplier != 1.0:
        costs = costs.model_copy(update={
            "commission_pips_round_turn": costs.commission_pips_round_turn * cost_multiplier,
            "default_spread_pips": costs.default_spread_pips * cost_multiplier,
            "spread_pips": {p: v * cost_multiplier for p, v in costs.spread_pips.items()},
        })
    frames: list[pd.DataFrame] = []
    per_pair: dict[str, dict[str, Any]] = {}
    for pair, data in dataset.pairs.items():
        if pairs is not None and pair not in pairs:
            continue
        action, leaf = evaluate(tree, dataset.lookup(data), len(data))
        if delay_bars > 0:
            action = np.concatenate([np.zeros(delay_bars, dtype=action.dtype), action[:-delay_bars]])
            leaf = np.concatenate([np.full(delay_bars, leaf[0], dtype=leaf.dtype), leaf[:-delay_bars]])
        trades = simulate_pair(data, action, leaf, rules, costs)
        if not trades.empty:
            _tag_regimes(trades, data)
        per_pair[pair] = compute_metrics(trades, dataset.period, risk_pct)
        if not trades.empty:
            frames.append(trades)
    all_trades = (
        pd.concat(frames, ignore_index=True).sort_values(["exit_time", "pair"], ignore_index=True, kind="stable")
        if frames else pd.DataFrame(columns=TRADE_COLUMNS)
    )
    paths = leaf_paths(tree)
    if not all_trades.empty:
        all_trades["branch"] = [paths[i] for i in all_trades["leaf"]]
    return BacktestResult(
        trades=all_trades,
        metrics=compute_metrics(all_trades, dataset.period, risk_pct),
        per_pair=per_pair,
        leaf_paths=paths,
    )
