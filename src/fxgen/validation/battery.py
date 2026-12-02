"""Full robustness battery for one tree (never touches the holdout)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from fxgen.backtest.metrics import daily_r
from fxgen.backtest.runner import run_backtest
from fxgen.config import Config
from fxgen.tree.node import Tree
from fxgen.validation.dsr import deflated_sharpe
from fxgen.validation.montecarlo import run_monte_carlo
from fxgen.validation.permutation import PermutationResult
from fxgen.validation.prop_firm import prop_firm_limits
from fxgen.validation.sensitivity import run_sensitivity
from fxgen.validation.walkforward import walkforward_tree
from fxgen.workspace import Workspace


@dataclass
class TrialContext:
    """Selection context needed by the deflated Sharpe and the permutation comparison."""

    n_trials: int
    permutation: PermutationResult | None = None


@dataclass
class RobustnessReport:
    train_fitness: float
    dsr: dict[str, dict[str, Any]] = field(default_factory=dict)
    walkforward: dict[str, Any] = field(default_factory=dict)
    sensitivity: dict[str, Any] = field(default_factory=dict)
    montecarlo: dict[str, Any] = field(default_factory=dict)
    prop_firm: dict[str, Any] = field(default_factory=dict)
    unseen: dict[str, Any] = field(default_factory=dict)
    stress: dict[str, Any] = field(default_factory=dict)
    regimes: dict[str, Any] = field(default_factory=dict)
    permutation: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def survives(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "survives": self.survives}


def regime_table(trades: Any) -> dict[str, Any]:
    """Trades, expectancy and win rate per market regime at entry (train + validation)."""
    out: dict[str, Any] = {}
    for column in ("regime_trend", "regime_volatility"):
        if column not in trades or trades[column].isna().all():
            continue
        groups = trades.dropna(subset=[column]).groupby(column)["r_multiple"]
        out[column.removeprefix("regime_")] = {
            str(k): {"n_trades": int(g.size), "expectancy_r": float(g.mean()), "win_rate": float((g > 0).mean()),
                     "total_r": float(g.sum())}
            for k, g in groups
        }
    return out


def run_robustness(tree: Tree, ws: Workspace, cfg: Config, context: TrialContext, train_fitness: float) -> RobustnessReport:
    """Walk-forward, deflated Sharpe, sensitivity, Monte Carlo and permutation for ``tree``."""
    risk = cfg.backtest.risk_per_trade_pct
    report = RobustnessReport(train_fitness=float(train_fitness))

    for split in ("train", "validation"):
        period = ws.period(split)
        result = run_backtest(tree, ws.tree_dataset(tree, period), ws.rules, cfg.costs, risk)
        report.dsr[split] = deflated_sharpe(daily_r(result.trades, period), context.n_trials).to_dict()

    report.walkforward = walkforward_tree(tree, ws, cfg).to_dict()
    report.sensitivity = run_sensitivity(tree, ws, ws.period("validation"), cfg).to_dict()

    full = ws.period("train+validation")
    trades = run_backtest(tree, ws.tree_dataset(tree, full), ws.rules, cfg.costs, risk).trades
    mc = run_monte_carlo(trades["r_multiple"].to_numpy() if len(trades) else np.array([]), risk,
                         cfg.validation.montecarlo, cfg.prop_firm, seed=cfg.seed)
    report.montecarlo = mc.to_dict()
    prop = prop_firm_limits(trades, full, cfg.prop_firm)
    report.prop_firm = prop.to_dict()

    stress_cfg = cfg.validation.stress
    validation_ds = ws.tree_dataset(tree, ws.period("validation"))
    costly = run_backtest(tree, validation_ds, ws.rules, cfg.costs, risk, cost_multiplier=stress_cfg.cost_multiplier)
    late = run_backtest(tree, validation_ds, ws.rules, cfg.costs, risk, delay_bars=stress_cfg.delay_bars)
    report.stress = {"base_sharpe": report.dsr["validation"]["sharpe_annual"],
                     f"costs_x{stress_cfg.cost_multiplier:g}_sharpe": costly.metrics["sharpe"],
                     f"delay_{stress_cfg.delay_bars}_bar_sharpe": late.metrics["sharpe"]}
    report.checks["stress"] = (costly.metrics["sharpe"] > stress_cfg.min_sharpe
                               and late.metrics["sharpe"] > stress_cfg.min_sharpe)
    report.regimes = regime_table(trades)

    if cfg.validation.unseen_pairs:
        held = run_backtest(tree, ws.tree_dataset(tree, full, "unseen"), ws.rules, cfg.costs, risk)
        report.unseen = {"pairs": list(cfg.validation.unseen_pairs), "sharpe": held.metrics["sharpe"],
                         "n_trades": held.metrics["n_trades"], "total_r": held.metrics["total_r"],
                         "per_pair": {p: m["total_r"] for p, m in held.per_pair.items()}}
        report.checks["unseen_pairs"] = held.metrics["sharpe"] > cfg.validation.unseen_min_sharpe

    if context.permutation is not None:
        perm = context.permutation
        exceed = sum(b >= train_fitness for b in perm.permuted_best)
        p_tree = (1 + exceed) / (1 + len(perm.permuted_best))
        report.permutation = {**perm.to_dict(), "tree_p_value": float(p_tree)}
        report.checks["permutation"] = bool(p_tree <= cfg.validation.permutation.significance)

    report.checks["validation_positive"] = report.dsr["validation"]["sharpe_annual"] > 0
    report.checks["dsr_train"] = report.dsr["train"]["dsr"] >= cfg.validation.dsr_min
    report.checks["walkforward"] = bool(report.walkforward["passed"])
    report.checks["sensitivity"] = bool(report.sensitivity["passed"])
    report.checks["montecarlo"] = mc.max_risk_pct_for_limit >= cfg.prop_firm.min_risk_per_trade_pct
    report.checks["daily_loss"] = prop.max_risk_pct_daily >= cfg.prop_firm.min_risk_per_trade_pct
    return report
