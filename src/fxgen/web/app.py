"""Local web app (Starlette): strategies, charts, editor, portfolios, challenges and runs.

The JSON API reuses the MCP tools, so the app follows exactly the same rules:
the holdout stays locked, manual backtests are logged as trials, long runs go
to background jobs. Bind to localhost only: there is no authentication.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from fxgen import pipeline
from fxgen.backtest.metrics import daily_r
from fxgen.data.loader import file_path, load_csv
from fxgen.data.resample import resample
from fxgen.data.splits import split_period
from fxgen.errors import FxgenError
from fxgen.mcp_server import server as tools

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json(data: Any, status: int = 200) -> Response:
    return Response(json.dumps(_clean(data), default=str), status_code=status, media_type="application/json")


def _call(fn: Any, **kwargs: Any) -> Response:
    """Call an MCP tool function with clean errors (400 for bad input or domain errors)."""
    try:
        return _json(fn(**{k: v for k, v in kwargs.items() if v is not None}))
    except (ValueError, FxgenError, ValidationError, TypeError) as exc:
        return _json({"error": str(exc)}, 400)


def _q(request: Request, name: str, cast: Any = str) -> Any:
    value = request.query_params.get(name)
    if value in (None, ""):
        return None
    return cast(value)


async def _body(request: Request) -> dict[str, Any]:
    try:
        return await request.json()
    except json.JSONDecodeError:
        return {}


@functools.lru_cache(maxsize=24)
def _bars(config_path: str, pair: str, timeframe: str) -> pd.DataFrame:
    cfg = tools.load_config(config_path)
    source = "H1" if timeframe in ("H1", "H4", "D1") else timeframe
    df, _ = load_csv(file_path(cfg, pair, source), pair, source, cfg.data)
    return df if timeframe == source else resample(df, timeframe)


async def candles(request: Request) -> Response:
    pair = (_q(request, "pair") or "").upper()
    tf = _q(request, "tf") or "D1"
    if tf not in ("H1", "H4", "D1") or len(pair) != 6:
        return _json({"error": "pair (e.g. EURUSD) and tf in H1, H4, D1 are required"}, 400)
    try:
        df = _bars(str(tools.config_path()), pair, tf)
    except FxgenError as exc:
        return _json({"error": str(exc)}, 400)
    start, end = _q(request, "start"), _q(request, "end")
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index < pd.Timestamp(end, tz="UTC")]
    df = df.tail(int(_q(request, "limit", int) or 5000))
    times = (df.index.asi8 // _per_second(df.index)).tolist()
    return _json({"pair": pair, "tf": tf, "bars": [
        {"time": t, "open": o, "high": h, "low": lo, "close": c}
        for t, o, h, lo, c in zip(times, df["open"], df["high"], df["low"], df["close"])
    ]})


def _per_second(index: pd.DatetimeIndex) -> int:
    return {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[index.unit]


async def equity(request: Request) -> Response:
    tree_id = request.path_params["tree_id"]
    st = tools.store()
    run_id = _q(request, "run_id") or st.run_of_tree(tree_id)
    if run_id is None:
        return _json({"error": f"tree {tree_id} is not attached to any run"}, 400)
    cfg = pipeline.run_config(st, run_id)
    trades = st.get_trades(run_id, tree_id)
    out: dict[str, Any] = {"run_id": run_id, "risk_pct": cfg.backtest.risk_per_trade_pct, "splits": {}}
    offset = 0.0
    for split in ("train", "validation", "holdout"):
        part = trades[trades["split"] == split]
        if part.empty:
            continue
        period = split_period(cfg.splits, split, allow_holdout=True)  # type: ignore[arg-type]
        series = daily_r(part, period).cumsum() + offset
        offset = float(series.iloc[-1])
        out["splits"][split] = [{"time": int(t.timestamp()), "value": float(v)} for t, v in series.items()]
    return _json(out)


async def trades_markers(request: Request) -> Response:
    tree_id = request.path_params["tree_id"]
    pair = (_q(request, "pair") or "").upper()
    st = tools.store()
    run_id = _q(request, "run_id") or st.run_of_tree(tree_id)
    if run_id is None:
        return _json({"error": f"tree {tree_id} is not attached to any run"}, 400)
    df = st.get_trades(run_id, tree_id, pair=pair or None)
    df = df[df["split"].isin(["train", "validation", "holdout"])]
    rows = [{"entry": int(r.entry_time.timestamp()), "exit": int(r.exit_time.timestamp()), "direction": int(r.direction),
             "r": float(r.r_multiple), "reason": r.exit_reason, "branch": r.branch, "split": r.split,
             "entry_price": float(r.entry_price), "exit_price": float(r.exit_price), "pair": r.pair}
            for r in df.itertuples()]
    return _json({"run_id": run_id, "trades": rows})


def _route(fn: Any, *params: tuple[str, Any]) -> Any:
    async def endpoint(request: Request) -> Response:
        kwargs = {name: _q(request, name, cast) for name, cast in params}
        kwargs.update(request.path_params)
        return _call(fn, **kwargs)
    return endpoint


def _post(fn: Any) -> Any:
    accepted = set(inspect.signature(fn).parameters)

    async def endpoint(request: Request) -> Response:
        body = {**await _body(request), **request.path_params}
        return _call(fn, **{k: v for k, v in body.items() if k in accepted})
    return endpoint


async def file(request: Request) -> Response:
    """Serve a generated report from the output folder only."""
    cfg = tools.base_config()
    root = cfg.resolve(cfg.storage.output_dir).resolve()
    target = (root / request.path_params["path"]).resolve()
    if root not in target.parents or not target.is_file():
        return _json({"error": "not found"}, 404)
    return FileResponse(target)


async def report_link(request: Request) -> Response:
    out = _call(tools.generate_report, tree_id=request.path_params["tree_id"])
    data = json.loads(out.body)
    if "path" in data:
        root = tools.base_config().resolve(tools.base_config().storage.output_dir).resolve()
        data["url"] = "/files/" + str(Path(data["path"]).resolve().relative_to(root))
    return _json(data, out.status_code)


async def portfolio(request: Request) -> Response:
    out = await _post(tools.build_portfolio)(request)
    data = json.loads(out.body)
    if "report" in data:
        cfg = tools.base_config()
        root = cfg.resolve(cfg.storage.output_dir).resolve()
        data["url"] = "/files/" + str(Path(data["report"]).resolve().relative_to(root))
    return _json(data, out.status_code)


async def info(request: Request) -> Response:
    cfg = tools.base_config()
    return _json({"config": str(tools.config_path()), "pairs": cfg.data.pairs, "splits": cfg.splits.model_dump(),
                  "styles": ["trend following", "momentum", "breakout", "mean reversion", "reversal"]})


async def index(request: Request) -> Response:
    return FileResponse(STATIC / "index.html")


def create_app() -> Starlette:
    s = str
    routes = [
        Route("/", index),
        Route("/api/info", info),
        Route("/api/runs", _route(tools.list_runs, ("limit", int))),
        Route("/api/datasets", _route(tools.list_datasets)),
        Route("/api/conditions", _route(tools.list_conditions, ("family", s), ("run_id", s), ("limit", int), ("offset", int), ("q", s))),
        Route("/api/rankings", _route(tools.get_rankings, ("stage", s), ("top_n", int), ("sort_by", s), ("run_id", s))),
        Route("/api/tree/{tree_id}", _route(tools.get_tree)),
        Route("/api/metrics/{tree_id}", _route(tools.get_metrics, ("split", s), ("pair", s), ("run_id", s))),
        Route("/api/robustness/{tree_id}", _route(tools.get_robustness, ("run_id", s))),
        Route("/api/classify/{tree_id}", _route(tools.classify_strategy, ("run_id", s))),
        Route("/api/pine/{tree_id}", _route(tools.export_pine, ("run_id", s))),
        Route("/api/multicharts/{tree_id}", _route(tools.export_multicharts, ("run_id", s))),
        Route("/api/report/{tree_id}", report_link),
        Route("/api/equity/{tree_id}", equity),
        Route("/api/trades/{tree_id}", trades_markers),
        Route("/api/candles", candles),
        Route("/api/portfolio/{portfolio_id}", _route(tools.get_portfolio)),
        Route("/api/jobs/{job_id}", _route(tools.get_job_status)),
        Route("/api/jobs/{job_id}/cancel", _post(tools.cancel_job), methods=["POST"]),
        Route("/api/backtest", _post(tools.backtest_tree), methods=["POST"]),
        Route("/api/portfolio", portfolio, methods=["POST"]),
        Route("/api/challenge", _post(tools.simulate_challenge), methods=["POST"]),
        Route("/api/compare", _post(tools.compare_trees), methods=["POST"]),
        Route("/api/evolve", _post(tools.run_evolution), methods=["POST"]),
        Route("/api/campaign", _post(tools.run_campaign), methods=["POST"]),
        Route("/files/{path:path}", file),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    return Starlette(routes=routes)


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
