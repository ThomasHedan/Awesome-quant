from __future__ import annotations

from fxgen.analysis.stability import run_stability
from fxgen.config import Config
from fxgen.workspace import Workspace


def test_stability_study(ws: Workspace, session_cfg: Config) -> None:
    res = run_stability(ws, n_seeds=3, top_n=5)
    assert len(res["per_seed"]) == 3 and res["n_trials"] > 0
    assert res["best_tree_agreement"] is None or 0 <= res["best_tree_agreement"] <= 1
    assert all(item["seeds"] >= 2 for item in res["recurring_conditions"])
    assert res["features_never_used"] and sum(res["styles"].values()) > 0


def test_stability_logs_trials(session_cfg: Config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from fxgen.pipeline import run_stability_study
    from fxgen.storage.db import Store

    store = Store(tmp_path / "s.db")
    cfg = session_cfg.model_copy(update={"storage": session_cfg.storage.model_copy(
        update={"database": str(tmp_path / "s.db"), "output_dir": str(tmp_path / "out")})})
    res = run_stability_study(cfg, store, n_seeds=2, top_n=3)
    assert store.selection_trials() == res["n_trials"]
    assert (tmp_path / "out" / "stability").exists()
