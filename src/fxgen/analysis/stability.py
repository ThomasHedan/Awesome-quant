"""Multi-seed stability of the search.

The GA is re-run with several seeds on the same training data. A real edge
pulls independent searches towards the same logic: the same indicators come
back in the best trees and the best trees trade alike. Noise sends each seed
somewhere else. Every tree evaluated here counts as a trial for the deflated
Sharpe ratio.

Many indicators express the same idea, so seeds often reach the same logic
through different features: judge stability on the agreement of the best
trees' signals, the style mix and the families first, exact features second.
Features never used are only exclusion candidates after many seeds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from fxgen.analysis.classify import classify
from fxgen.ga.diversity import similarity_matrix
from fxgen.ga.evolve import EvolutionResult, evolve
from fxgen.tree.node import conditions_used
from fxgen.workspace import Workspace


def run_stability(ws: Workspace, n_seeds: int, top_n: int = 10, seed: int | None = None,
                  on_seed: Callable[[int, EvolutionResult], None] | None = None) -> dict[str, Any]:
    """Re-run the GA ``n_seeds`` times on train and measure what keeps coming back."""
    cfg = ws.cfg
    base_seed = cfg.seed if seed is None else seed
    train = ws.split_dataset("train")
    library = {c.id: c for c in ws.conditions}
    condition_seeds: Counter[str] = Counter()
    feature_seeds: Counter[str] = Counter()
    family_seeds: Counter[str] = Counter()
    styles: Counter[str] = Counter()
    best_phenotypes = []
    per_seed = []
    n_trials = 0
    for k in range(n_seeds):
        evo = evolve(train, ws.conditions, cfg, ws.rules, seed=base_seed + 101 * (k + 1))
        n_trials += evo.n_trials
        if on_seed:
            on_seed(k, evo)
        top = evo.best(top_n)
        if not top:
            per_seed.append({"seed": k, "best_fitness": None, "n_valid": 0})
            continue
        used = {cid for e in top for cid in conditions_used(e.tree)}
        condition_seeds.update(used)
        feature_seeds.update({f"{library[c].timeframe}.{library[c].feature}" for c in used if c in library})
        family_seeds.update({f"{library[c].timeframe}.{library[c].family}" for c in used if c in library})
        styles.update(classify(e.tree, library).label for e in top)
        best_phenotypes.append(top[0].phenotype)
        per_seed.append({"seed": k, "best_fitness": top[0].fitness.value, "best_sharpe": top[0].fitness.sharpe,
                         "n_valid": sum(e.fitness.valid for e in evo.evaluations.values())})

    agreement = None
    if len(best_phenotypes) > 1:
        sim = similarity_matrix(np.stack(best_phenotypes))
        agreement = float(sim[~np.eye(len(best_phenotypes), dtype=bool)].mean())
    all_features = {f"{tf}.{f.name}" for tf in [cfg.data.execution_timeframe, *cfg.data.context_timeframes]
                    for f in ws.features}
    used_features = set(feature_seeds)
    never_names = sorted({name.split(".", 1)[1] for name in all_features}
                         - {name.split(".", 1)[1] for name in used_features})
    return {
        "n_seeds": n_seeds,
        "top_n": top_n,
        "n_trials": n_trials,
        "per_seed": per_seed,
        "best_tree_agreement": agreement,
        "recurring_conditions": [{"condition": c, "seeds": n, "description": library[c].describe()}
                                 for c, n in condition_seeds.most_common(30) if n > 1],
        "recurring_features": [{"feature": f, "seeds": n} for f, n in feature_seeds.most_common(30) if n > 1],
        "recurring_families": [{"family": f, "seeds": n} for f, n in family_seeds.most_common()],
        "styles": dict(styles),
        "features_never_used": never_names,
    }
