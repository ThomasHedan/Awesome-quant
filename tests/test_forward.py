from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxgen.analysis.forward import compare_forward, read_live_trades
from fxgen.errors import DataError


def test_verdicts() -> None:
    rng = np.random.default_rng(0)
    backtest = rng.normal(0.2, 1.0, 1000)
    assert compare_forward(rng.normal(0.2, 1.0, 60), backtest)["verdict"] == "ok"
    broken = compare_forward(rng.normal(-0.6, 1.0, 60), backtest)
    assert broken["verdict"] == "stop" and broken["p_expectancy"] < 0.01
    few = compare_forward(np.array([0.5, -1.0, 1.2]), backtest)
    assert "fewer than 30" in few["note"]
    with pytest.raises(DataError):
        compare_forward(np.ones(5), np.ones(5))


def test_read_live_trades(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    pd.DataFrame({"Exit_Time": ["2026-01-02 10:00", "2026-01-01 10:00"], "Profit": [200, -100], "Risk": [100, 100]}).to_csv(a, index=False)
    live = read_live_trades(a)
    assert live["r_multiple"].tolist() == [-1.0, 2.0]
    b = tmp_path / "b.csv"
    pd.DataFrame({"time": ["2026-01-01"], "pnl": [1]}).to_csv(b, index=False)
    with pytest.raises(DataError, match="exit_time"):
        read_live_trades(b)
