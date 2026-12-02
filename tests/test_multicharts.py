from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fxgen.reporting.multicharts import export_multicharts
from fxgen.tree.node import Action, Leaf, Node
from fxgen.workspace import Workspace


def test_multicharts_export(ws: Workspace, tmp_path: Path) -> None:
    tree = Node("D1.dist_ema50>0", Node("H1.rsi14>p50", Leaf(Action.LONG), Leaf(Action.NO_TRADE)), Leaf(Action.SHORT))
    out = export_multicharts(ws, tree, "abc", ws.period("train+validation"), tmp_path)
    price = pd.read_csv(tmp_path / "fxgen_EURUSD_H1.txt")
    signal = pd.read_csv(tmp_path / "fxgen_EURUSD_signal.txt")
    assert list(price.columns) == ["Date", "Time", "Open", "High", "Low", "Close", "Vol"]
    assert len(price) == len(signal) and (price["Date"] == signal["Date"]).all()
    first_open = ws.tree_dataset(tree, ws.period("train+validation")).pairs["EURUSD"].index[0]
    assert price["Time"].iloc[0] == (first_open + pd.Timedelta(hours=1)).strftime("%H:%M"), "stamped at bar close"
    assert ((signal[["Open", "High", "Low", "Close"]] > 0).all().all()
            and (signal["High"] >= signal[["Open", "Close"]].max(axis=1)).all()
            and (signal["Low"] <= signal[["Open", "Close"]].min(axis=1)).all()), "valid positive OHLC bars"
    assert set(np.round(signal["Open"] - 10)) <= {-1.0, 0.0, 1.0}
    assert set(np.round((signal["Close"] - 10) * 100)) <= {0.0, 1.0, 2.0}
    holdout = ws.period("holdout", allow_holdout=True).start
    last = pd.to_datetime(price["Date"] + " " + price["Time"], format="%m/%d/%Y %H:%M").max()
    assert last <= holdout.tz_localize(None), "the holdout is never exported"
    code = (tmp_path / "fxgen_abc.pls").read_text()
    assert "SellShort" in code and "SetStopLoss" in code and "TargetRatio(2)" in code
    assert "Round(Open of data2 - 10, 0)" in code and "// IF " in code
    trades = pd.read_csv(tmp_path / "fxgen_trades.csv")
    assert len(trades) == out["n_trades"] and "entry_time_mc" in trades
