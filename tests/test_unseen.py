from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fxgen.config import Config
from fxgen.data.splits import split_period
from fxgen.ga.evolve import evolve
from fxgen.tree.node import Action, Leaf, Node
from fxgen.validation.battery import TrialContext, run_robustness
from fxgen.validation.holdout import MemoryLedger, run_holdout_stage
from fxgen.workspace import build_workspace

from conftest import make_config


@pytest.fixture(scope="module")
def unseen_cfg(synthetic_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Config:
    return make_config(synthetic_dir, tmp_path_factory.mktemp("u") / "db.sqlite",
                       validation={"unseen_pairs": ["AUDUSD"], "walkforward": {"n_windows": 1, "train_years": 1,
                                   "test_years": 0.5, "generations": 1, "population_size": 10},
                                   "montecarlo": {"n_sims": 50}})


def test_config_validates_unseen_pairs(synthetic_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not in data.pairs"):
        make_config(synthetic_dir, tmp_path / "x.db", validation={"unseen_pairs": ["XXXYYY"]})
    with pytest.raises(ValueError, match="at least 2 pairs"):
        make_config(synthetic_dir, tmp_path / "x.db", validation={"unseen_pairs": ["EURUSD", "GBPUSD", "USDJPY"]})


def test_unseen_pairs_never_reach_the_search(unseen_cfg: Config) -> None:
    ws = build_workspace(unseen_cfg)
    assert set(ws.frames) == set(unseen_cfg.data.pairs)
    assert "AUDUSD" not in ws.split_dataset("train").pairs
    assert set(ws.dataset(ws.train, pairs="unseen").pairs) == {"AUDUSD"}
    evo = evolve(ws.split_dataset("train"), ws.conditions, unseen_cfg, ws.rules, seed=1)
    assert evo.n_trials > 0
    cond = next(c for c in ws.conditions if c.kind == "above" and c.percentile == 50)
    research = np.concatenate([f.features[cond.column][ws.train.mask(f.features.index)].dropna()
                               for p, f in ws.frames.items() if p != "AUDUSD"])
    assert cond.threshold == pytest.approx(np.percentile(research, 50), rel=1e-5), "thresholds ignore unseen pairs"


def test_battery_checks_unseen_pairs_and_holdout_covers_all(unseen_cfg: Config) -> None:
    ws = build_workspace(unseen_cfg)
    tree = Node("D1.dist_ema50>0", Leaf(Action.LONG), Leaf(Action.SHORT))
    ws.tree_conditions(tree)
    report = run_robustness(tree, ws, unseen_cfg, TrialContext(n_trials=10), 0.5)
    assert "unseen_pairs" in report.checks and set(report.unseen["per_pair"]) == {"AUDUSD"}
    assert report.checks["unseen_pairs"] == (report.unseen["sharpe"] > 0)
    out = run_holdout_stage(ws, "r1", [tree], MemoryLedger(), prior_trials=1)
    assert "AUDUSD" in next(iter(out.values()))["per_pair"]
    assert split_period(unseen_cfg.splits, "holdout", allow_holdout=True).start.year == 2019
