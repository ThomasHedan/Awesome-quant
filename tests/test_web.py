from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from starlette.testclient import TestClient

from fxgen.pipeline import run_pipeline
from fxgen.storage.db import Store
from fxgen.web.app import create_app

from conftest import make_config


@pytest.fixture(scope="module")
def client(synthetic_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    root = tmp_path_factory.mktemp("web")
    cfg = make_config(synthetic_dir, root / "fx.db")
    config_file = root / "config.yaml"
    config_file.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    store = Store(root / "fx.db")
    run_id = run_pipeline(cfg, store)
    mp = pytest.MonkeyPatch()
    mp.setenv("FXGEN_CONFIG", str(config_file))
    with TestClient(create_app()) as c:
        c.tree_id = store.ranking_rows(run_id)[0]["tree_id"]  # type: ignore[attr-defined]
        yield c
    mp.undo()


def test_pages_and_read_api(client: Any) -> None:
    assert client.get("/").status_code == 200 and "fxgen" in client.get("/").text
    assert client.get("/static/vendor/lightweight-charts.standalone.production.js").status_code == 200
    info = client.get("/api/info").json()
    assert "reversal" in info["styles"]
    tid = client.tree_id
    rows = client.get("/api/rankings?stage=validation&top_n=5").json()["rows"]
    assert rows and rows[0]["tree_id"]
    assert client.get(f"/api/tree/{tid}").json()["rules"]
    equity = client.get(f"/api/equity/{tid}").json()
    assert set(equity["splits"]) == {"train", "validation"}
    trades = client.get(f"/api/trades/{tid}?pair=EURUSD").json()["trades"]
    assert trades and all(t["pair"] == "EURUSD" for t in trades)
    bars = client.get("/api/candles?pair=EURUSD&tf=H4&limit=50").json()["bars"]
    assert len(bars) == 50 and bars[0]["time"] < bars[-1]["time"]
    conds = client.get("/api/conditions?q=rsi&limit=5").json()
    assert conds["conditions"] and all("rsi" in c["cond_id"] for c in conds["conditions"])


def test_actions_and_errors(client: Any) -> None:
    tid = client.tree_id
    report = client.get(f"/api/report/{tid}").json()
    assert client.get(report["url"]).status_code == 200
    assert client.get("/files/../../etc/passwd").status_code == 404
    bt = client.post("/api/backtest", json={"tree_json": {"if": "D1.dist_ema50>0", "then": {"leaf": "LONG"},
                                                         "else": {"leaf": "SHORT"}}, "split": "validation"}).json()
    assert bt["portfolio"]["n_trades"] > 0
    pf = client.post("/api/portfolio", json={"max_strategies": 2, "survivors_only": False, "max_correlation": 0.9}).json()
    assert pf["url"].startswith("/files/") and client.get(pf["url"]).status_code == 200
    ch = client.post("/api/challenge", json={"tree_id": tid, "risk_grid": [0.5]}).json()
    assert len(ch["by_risk"]) == 1
    assert client.post("/api/backtest", json={"tree_json": {"leaf": "BUY"}}).status_code == 400
    assert client.get("/api/candles?pair=EUR&tf=M7").status_code == 400
    assert client.post("/api/evolve", json={"config_overrides": {"splits": {"end": "2030-01-01"}}}).status_code == 400
