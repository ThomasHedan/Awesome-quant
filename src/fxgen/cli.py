"""Command line of fxgen: data, evolution, holdout, reports, classification and portfolios."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from fxgen.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from fxgen.data.loader import discover_datasets
from fxgen.data.synthetic import write_universe
from fxgen.errors import FxgenError
from fxgen.indicators.base import all_features
from fxgen.indicators.time import CALENDAR_RULES
from fxgen.logging_setup import setup_logging
from fxgen.pipeline import (
    build_and_report_portfolio,
    challenge_for_portfolio,
    challenge_for_tree,
    classify_stored,
    forward_check,
    generate_report,
    multicharts_export,
    run_campaign,
    run_holdout,
    run_pipeline,
    run_stability_study,
    write_pine,
)
from fxgen.storage.db import Store

logger = logging.getLogger("fxgen")


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """``a.b=3`` items -> nested dict (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise FxgenError(f"override {item!r} must look like section.key=value")
        key, raw = item.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def indicators_markdown() -> str:
    """Markdown table of every feature and calendar rule, with the conditions each one generates."""
    families = {"trend": "Tendance", "momentum": "Momentum", "volatility": "Volatilité",
                "structure": "Structure de prix et patterns", "volume": "Volume (ignorés sans volume)"}
    features = all_features()
    lines = [
        "# Bibliothèque d'indicateurs",
        "",
        f"{len(features)} indicateurs, calculés sur chaque timeframe (H1, H4, D1), plus {len(CALENDAR_RULES)} "
        "règles calendaires. Généré par `uv run fxgen indicators`.",
        "",
        "Conditions générées par indicateur : `>pXX` (percentiles du train), `>0` (signé), `:rising`, "
        "`:cross_up` / `:cross_down` (croisement de 0), `>N` et `:cross_up@N` / `:cross_down@N` (niveaux). "
        "Les patterns binaires donnent `>0.5` (présent) et `:cross_up@0.5` (apparu dans les 5 dernières bougies).",
        "",
    ]
    for family, title in families.items():
        rows = [f for f in features if f.family == family]
        lines += [f"## {title} ({len(rows)})", "", "| Nom | Définition | Conditions en plus des percentiles |", "|---|---|---|"]
        for f in rows:
            extra = []
            if f.binary:
                extra = ["pattern 0/1 (pas de percentiles)"]
            else:
                if f.signed:
                    extra.append("`>0`")
                if f.crosses:
                    extra.append("croisement de 0")
                if f.levels:
                    extra.append("niveaux " + ", ".join(f"{lv:g}" for lv in f.levels))
            lines.append(f"| `{f.name}` | {f.label} | {', '.join(extra) or '-'} |")
        lines.append("")
    lines += [f"## Calendrier ({len(CALENDAR_RULES)})", "", "| Nom | Définition |", "|---|---|"]
    lines += [f"| `{r.name}` | {r.label} |" for r in CALENDAR_RULES]
    return "\n".join(lines) + "\n"


def lse_download(args: argparse.Namespace, default_pairs: list[str]) -> dict[str, Any]:
    from fxgen.data.lse import LseClient, download_universe, estimate_rows

    client = LseClient(os.environ.get("LSE_API_KEY", ""))
    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    start = args.start or str((today - pd.DateOffset(years=10) + pd.Timedelta(days=2)).date())
    end = args.end or str((today - pd.Timedelta(days=1)).date())
    pairs = args.pairs or default_pairs
    if args.estimate:
        return {p: estimate_rows(client, p, start, end) for p in pairs}
    return download_universe(client, pairs, start, end, args.out, args.years_per_chunk, args.timeframe)


def challenge_table(res: dict[str, Any]) -> str:
    """Compact text table of a challenge simulation."""
    phases = [p["name"] for p in res["rules"]["phases"]]
    head = ["risk %", *[f"pass {p}" for p in phases], "pass all", "fail day", "fail DD", "timeout", "days", "keep funded",
            "payouts if funded", "net value"]
    lines = [" | ".join(head), " | ".join("---" for _ in head)]
    for r in res["by_risk"]:
        pct = lambda v: "-" if v is None else f"{100 * v:.0f}%"  # noqa: E731
        lines.append(" | ".join([f"{r['risk_per_trade_pct']:g}", *[pct(r[f"p_pass_{p}"]) for p in phases],
                                 pct(r["p_pass_challenge"]), pct(r["p_fail_daily_loss"]), pct(r["p_fail_drawdown"]),
                                 pct(r["p_timeout"]), "-" if r["median_days_to_pass"] is None else f"{r['median_days_to_pass']:.0f}",
                                 pct(r.get("p_keep_funded")),
                                 "-" if r.get("mean_payouts_if_funded") is None else f"{r['mean_payouts_if_funded']:,.0f}",
                                 "-" if r.get("expected_net_value") is None else f"{r['expected_net_value']:,.0f}"]))
    lines.append(f"\nbest risk per trade by {res['best_by']}: {res['best_risk_per_trade_pct']:g}% "
                 f"(pass {100 * res['best_p_pass']:.0f}%), {res['n_sims']} simulations on {res['history_days']} days, "
                 f"edge haircut {100 * res['edge_haircut']:.0f}%")
    return "\n".join(lines) + "\n"


def _print(data: Any) -> None:
    sys.stdout.write(json.dumps(data, indent=2, default=str) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fxgen", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="override, e.g. ga.generations=10")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    synth = sub.add_parser("synth", help="write the synthetic demo dataset")
    synth.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    synth.add_argument("--edge", type=float, default=0.02, help="planted momentum strength (0 = pure noise)")
    synth.add_argument("--seed", type=int, default=42)
    synth.add_argument("--start", default="2015-01-04")
    synth.add_argument("--end", default="2025-01-01")
    synth.add_argument("--no-intrabar", action="store_true", help="skip the M15 files used to resolve stop/target")
    synth.add_argument("--mr-edge", type=float, default=0.04,
                       help="planted 1-day mean reversion strength (0 = none), on top of the 5-day momentum")

    lse = sub.add_parser("lse-download", help="download forex H1 candles from London Strategic Edge (key in LSE_API_KEY)")
    lse.add_argument("--pairs", nargs="*", help="pairs (default: data.pairs of the config)")
    lse.add_argument("--start", default=None, help="first day (default: 10 years ago, the free plan window)")
    lse.add_argument("--end", default=None, help="last day (default: yesterday)")
    lse.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "lse")
    lse.add_argument("--years-per-chunk", type=float, default=5.0)
    lse.add_argument("--timeframe", choices=["1m", "1h"], default="1m",
                     help="1m (default, same quota) also enables intrabar stop/target resolution")
    lse.add_argument("--estimate", action="store_true", help="only print the rows each pair would read")

    sub.add_parser("datasets", help="list data files and their quality")
    sub.add_parser("evolve", help="evolve, validate and select finalists (no holdout)")
    camp = sub.add_parser("campaign", help="one style-targeted run per strategy type, then a diversified portfolio")
    camp.add_argument("--styles", nargs="*", help='e.g. "trend following" "mean reversion" reversal (default: all)')
    hold = sub.add_parser("holdout", help="evaluate a run's finalists on the holdout (once)")
    hold.add_argument("run_id", nargs="?")
    rep = sub.add_parser("report", help="HTML report of a tree")
    rep.add_argument("tree_id")
    pine = sub.add_parser("pine", help="Pine Script v6 export of a tree")
    pine.add_argument("tree_id")
    chal = sub.add_parser("challenge", help="prop-firm challenge simulator for a tree or a portfolio")
    who = chal.add_mutually_exclusive_group(required=True)
    who.add_argument("--tree")
    who.add_argument("--portfolio")
    mc = sub.add_parser("multicharts", help="MultiCharts files: prices, tree signals, PowerLanguage strategy, trades")
    mc.add_argument("tree_id")
    web = sub.add_parser("app", help="local web app (http://127.0.0.1:8765)")
    web.add_argument("--port", type=int, default=8765)
    stab = sub.add_parser("stability", help="multi-seed GA study: recurring conditions, styles, unused features")
    stab.add_argument("--seeds", type=int, default=5)
    stab.add_argument("--top", type=int, default=10)
    fwd = sub.add_parser("forward", help="compare live/demo trades of a tree with its backtest")
    fwd.add_argument("tree_id")
    fwd.add_argument("trades_csv", type=Path, help="CSV with exit_time and r_multiple (or profit and risk)")
    sub.add_parser("runs", help="list runs")
    sub.add_parser("indicators", help="print the indicator library as Markdown")
    cls = sub.add_parser("classify", help="strategy type of a tree (trend following, mean reversion...)")
    cls.add_argument("tree_id")
    pf = sub.add_parser("portfolio", help="aggregate the best decorrelated strategies")
    pf.add_argument("--runs", nargs="*", help="run ids (default: every finished run)")

    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    try:
        cfg = load_config(args.config, parse_overrides(args.overrides))
        store = Store(cfg.resolve(cfg.storage.database))
        if args.command == "synth":
            write_universe(args.out, start=args.start, end=args.end, edge=args.edge, seed=args.seed,
                           intrabar=not args.no_intrabar, mr_edge=args.mr_edge)
        elif args.command == "lse-download":
            _print(lse_download(args, cfg.data.pairs))
        elif args.command == "datasets":
            _print(discover_datasets(cfg))
        elif args.command == "evolve":
            run_id = run_pipeline(cfg, store)
            _print({"run_id": run_id, "ranking": str(cfg.resolve(cfg.storage.output_dir) / run_id / "ranking.csv")})
        elif args.command == "campaign":
            _print(run_campaign(cfg, store, args.styles or None))
        elif args.command == "holdout":
            run_id = args.run_id or store.latest_run()
            if run_id is None:
                raise FxgenError("no finished run; run `fxgen evolve` first")
            _print({"run_id": run_id, "holdout": run_holdout(store, run_id)})
        elif args.command == "report":
            _print({"report": str(generate_report(store, args.tree_id))})
        elif args.command == "pine":
            _print({"pine": str(write_pine(store, args.tree_id))})
        elif args.command == "app":
            from fxgen.web.app import main as serve

            os.environ["FXGEN_CONFIG"] = str(args.config.resolve())
            logger.info("fxgen app on http://127.0.0.1:%d (config %s)", args.port, args.config)
            serve(port=args.port)
        elif args.command == "stability":
            res = run_stability_study(cfg, store, args.seeds, args.top)
            _print({k: res[k] for k in ("path", "best_tree_agreement", "styles", "per_seed")}
                   | {"recurring_families": res["recurring_families"], "recurring_features": res["recurring_features"][:15],
                      "features_never_used": len(res["features_never_used"])})
        elif args.command == "forward":
            _print(forward_check(store, args.tree_id, args.trades_csv))
        elif args.command == "runs":
            _print(store.list_runs())
        elif args.command == "classify":
            _print(classify_stored(store, args.tree_id))
        elif args.command == "portfolio":
            out = build_and_report_portfolio(store, args.runs or None, cfg.portfolio)
            _print({k: out[k] for k in ("portfolio_id", "members", "report")} | {"result": out["result"]["splits"]})
        elif args.command == "multicharts":
            _print(multicharts_export(store, args.tree_id))
        elif args.command == "challenge":
            res = (challenge_for_tree(store, args.tree) if args.tree
                   else challenge_for_portfolio(store, args.portfolio))
            sys.stdout.write(challenge_table(res))
        elif args.command == "indicators":
            sys.stdout.write(indicators_markdown())
    except FxgenError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
