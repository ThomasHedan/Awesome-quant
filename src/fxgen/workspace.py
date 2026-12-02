"""Everything derived from the raw data for one configuration.

A ``Workspace`` loads the universe, computes the aligned features, fits the
condition thresholds on the training split only and filters redundant
conditions. It then hands out split datasets; the holdout requires an
explicit ``allow_holdout=True`` that only the final holdout stage passes.
"""

from __future__ import annotations

import logging
from fnmatch import fnmatch
from dataclasses import dataclass, field
from typing import Literal

from fxgen.backtest.engine import ExitRules
from fxgen.conditions.builder import Condition, generate_candidates, parse_condition_id
from fxgen.conditions.redundancy import RedundancyReport, filter_conditions
from fxgen.conditions.thresholds import fit_thresholds
from fxgen.config import Config
from fxgen.data.loader import PairData, load_universe
from fxgen.data.splits import Period, Split, split_period
from fxgen.errors import TreeError
from fxgen.indicators.base import Feature, all_features
from fxgen.market import Dataset, PairFrame, build_pair_frame, is_available, make_dataset
from fxgen.tree.node import Tree, conditions_used

logger = logging.getLogger(__name__)

PairSet = Literal["research", "unseen", "all"]


@dataclass
class Workspace:
    cfg: Config
    frames: dict[str, PairFrame]
    features: list[Feature]
    conditions: list[Condition]
    redundancy: RedundancyReport
    _extra: dict[str, Condition] = field(default_factory=dict)

    @property
    def train(self) -> Period:
        return split_period(self.cfg.splits, "train")

    @property
    def rules(self) -> ExitRules:
        return ExitRules.from_config(self.cfg.backtest)

    def period(self, split: Split, allow_holdout: bool = False) -> Period:
        return split_period(self.cfg.splits, split, allow_holdout=allow_holdout)

    def frames_for(self, pairs: PairSet) -> dict[str, PairFrame]:
        """``research`` (default everywhere), ``unseen`` (held-out pairs) or ``all``."""
        if pairs == "all":
            return self.frames
        keep = set(self.cfg.research_pairs)
        return {p: f for p, f in self.frames.items() if (p in keep) == (pairs == "research")}

    def dataset(self, period: Period, conditions: list[Condition] | None = None, pairs: PairSet = "research") -> Dataset:
        return make_dataset(self.frames_for(pairs), conditions if conditions is not None else self.conditions, period)

    def split_dataset(self, split: Split, allow_holdout: bool = False) -> Dataset:
        return self.dataset(self.period(split, allow_holdout))

    def condition(self, cid: str) -> Condition:
        """Fitted condition by id, parsing and fitting it on train if not in the library."""
        for cond in self.conditions:
            if cond.id == cid:
                return cond
        if cid not in self._extra:
            parsed = parse_condition_id(cid, self.features)
            if not all(is_available(f, parsed) for f in self.frames.values()):
                raise TreeError(f"condition {cid!r} cannot be evaluated on this data (missing feature or volume)")
            self._extra[cid] = fit_thresholds(self.frames_for("research"), [parsed], self.train)[0]
        return self._extra[cid]

    def tree_conditions(self, tree: Tree) -> list[Condition]:
        return [self.condition(cid) for cid in dict.fromkeys(conditions_used(tree))]

    def tree_dataset(self, tree: Tree, period: Period, pairs: PairSet = "research") -> Dataset:
        """Small dataset holding only the conditions a tree uses."""
        return self.dataset(period, self.tree_conditions(tree), pairs)

    def describe(self, cid: str) -> str:
        try:
            return self.condition(cid).describe()
        except TreeError:
            return cid


def build_frames(cfg: Config, universe: dict[str, PairData], features: list[Feature]) -> dict[str, PairFrame]:
    return {
        pair: build_pair_frame(
            data,
            features,
            cfg.data.execution_timeframe,
            cfg.data.context_timeframes,
            cfg.backtest.atr_period,
            atr_timeframe=cfg.backtest.atr_timeframe,
            intrabar_timeframe=cfg.backtest.intrabar_timeframe,
        )
        for pair, data in universe.items()
    }


def select_features(cfg: Config) -> list[Feature]:
    """Library features after the ``conditions.families`` / ``exclude_features`` filters."""
    cc = cfg.conditions
    return [
        f for f in all_features()
        if (cc.families is None or f.family in cc.families)
        and not any(fnmatch(f.name, pattern) for pattern in cc.exclude_features)
    ]


def filter_candidates(cfg: Config, candidates: list[Condition]) -> list[Condition]:
    cc = cfg.conditions
    out = [c for c in candidates if cc.families is None or c.family in cc.families]
    if cc.include_conditions:
        out = [c for c in out if any(fnmatch(c.id, p) for p in cc.include_conditions)]
    return [c for c in out if not any(fnmatch(c.id, p) for p in cc.exclude_conditions)]


def build_library(cfg: Config, frames: dict[str, PairFrame], features: list[Feature]) -> RedundancyReport:
    """Generate candidates, fit thresholds on train, drop inactive and redundant conditions."""
    train = split_period(cfg.splits, "train")
    timeframes = [cfg.data.execution_timeframe, *cfg.data.context_timeframes]
    candidates = filter_candidates(cfg, generate_candidates(features, timeframes, cfg.conditions.percentiles))
    fitted = fit_thresholds(frames, candidates, train)
    return filter_conditions(
        frames,
        fitted,
        train,
        threshold=cfg.conditions.redundancy_threshold,
        min_rate=cfg.conditions.min_activation_rate,
        max_rate=cfg.conditions.max_activation_rate,
        seed=cfg.seed,
    )


def build_workspace(cfg: Config, universe: dict[str, PairData] | None = None) -> Workspace:
    """Load data (unless given), compute features and the filtered condition library."""
    features = select_features(cfg)
    universe = universe if universe is not None else load_universe(cfg)
    frames = build_frames(cfg, universe, features)
    research = {p: f for p, f in frames.items() if p in cfg.research_pairs}
    report = build_library(cfg, research, features)
    return Workspace(cfg=cfg, frames=frames, features=features, conditions=report.kept, redundancy=report)
