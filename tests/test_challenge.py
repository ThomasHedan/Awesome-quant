from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fxgen.analysis.challenge import FAIL_DAILY, FAIL_DD, PASS, TIMEOUT, run_phase, simulate_challenge, trading_days
from fxgen.config import ChallengeConfig, PropFirmConfig
from fxgen.data.splits import Period
from fxgen.errors import FxgenError


def _phase(pct: list[float], target: float | None = 8.0, trailing: bool = False, min_days: int = 0,
           traded: list[bool] | None = None):  # type: ignore[no-untyped-def]
    p = np.array([pct], dtype=float)
    t = np.array([traded if traded is not None else [True] * len(pct)])
    out, days, final = run_phase(p, t, target, daily_limit=5.0, dd_limit=10.0, trailing=trailing, min_trading_days=min_days)
    return int(out[0]), int(days[0]), float(final[0])


def test_phase_outcomes() -> None:
    assert _phase([3, 3, 3]) == (PASS, 3, 9.0)
    assert _phase([1, -5, 9])[0] == FAIL_DAILY
    assert _phase([-4, -4, -3])[0] == FAIL_DD
    assert _phase([1, 1, 1])[0] == TIMEOUT
    assert _phase([4, 4, 0, 0], min_days=3, traded=[True, True, False, True]) == (PASS, 4, 8.0)
    path = [4, 4, -4, -4, -3]
    assert _phase(path, target=20, trailing=False)[0] == TIMEOUT
    assert _phase(path, target=20, trailing=True)[0] == FAIL_DD
    assert _phase([1, -2, 1], target=None)[0] == TIMEOUT


def _series(mean: float, n: int = 500, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    r = pd.Series(np.random.default_rng(seed).normal(mean, 1.0, n), index=idx)
    return r, pd.Series(True, index=idx)


def test_simulation_behaves_sensibly() -> None:
    prop = PropFirmConfig()
    ch = ChallengeConfig(n_sims=400, edge_haircut=0.0, risk_grid=[0.25, 0.5, 1.0, 3.0])
    good = simulate_challenge(*_series(0.3), prop, seed=1, challenge=ch)
    bad = simulate_challenge(*_series(-0.3), prop, seed=1, challenge=ch)
    assert good["best_p_pass"] > 0.6 and bad["best_p_pass"] < 0.05
    rows = {r["risk_per_trade_pct"]: r for r in good["by_risk"]}
    assert rows[3.0]["p_fail_daily_loss"] > rows[0.25]["p_fail_daily_loss"]
    assert rows[0.25]["median_days_to_pass"] > rows[1.0]["median_days_to_pass"]
    assert all(r["p_pass_phase 2"] <= r["p_pass_phase 1"] for r in good["by_risk"])
    assert simulate_challenge(*_series(0.3), prop, seed=1, challenge=ch) == good
    cut = simulate_challenge(*_series(0.3), prop, seed=1, challenge=ch.model_copy(update={"edge_haircut": 0.8}))
    assert cut["best_p_pass"] < good["best_p_pass"]
    with pytest.raises(FxgenError):
        simulate_challenge(*_series(0.3, n=10), prop, seed=1, challenge=ch)


def test_trading_days_roll_weekends() -> None:
    period = Period(pd.Timestamp("2020-01-06", tz="UTC"), pd.Timestamp("2020-01-20", tz="UTC"))
    trades = pd.DataFrame({"entry_time": pd.to_datetime(["2020-01-07 10:00", "2020-01-12 22:00"], utc=True)})
    flags = trading_days(trades, period)
    assert flags[flags].index.strftime("%Y-%m-%d").tolist() == ["2020-01-07", "2020-01-13"]


def test_funded_payouts() -> None:
    from fxgen.analysis.challenge import run_funded

    steady = np.full((1, 20), 1.0)
    out = run_funded(steady, daily_limit=5.0, dd_limit=10.0, trailing=False, split=0.8, payout_every=5)
    assert out["payouts_pct"][0] == pytest.approx(16.0) and out["survived"][0]
    crash = np.array([[2.0, 2.0, -6.0, 3.0, 3.0]])
    out = run_funded(crash, 5.0, 10.0, False, 0.8, 5)
    assert out["payouts_pct"][0] == 0 and not out["survived"][0]
    after_payout = np.array([[3.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
    out = run_funded(after_payout, 5.0, 4.5, False, 1.0, 1)
    assert out["payouts_pct"][0] == pytest.approx(3.0) and not out["survived"][0], "limits restart from the new balance"


def test_expected_net_value_picks_the_best_risk() -> None:
    prop = PropFirmConfig()
    ch = ChallengeConfig(n_sims=300, edge_haircut=0.0, risk_grid=[0.25, 1.0, 3.0], fee=500.0, account_size=100_000)
    res = simulate_challenge(*_series(0.3), prop, seed=1, challenge=ch)
    assert res["best_by"] == "expected net value"
    rows = {r["risk_per_trade_pct"]: r for r in res["by_risk"]}
    assert all("expected_net_value" in r and "mean_payouts_if_funded" in r for r in rows.values())
    assert res["best_expected_net_value"] == max(r["expected_net_value"] for r in rows.values())
    losing = simulate_challenge(*_series(-0.3), prop, seed=1, challenge=ch)
    assert losing["best_expected_net_value"] == pytest.approx(-500, abs=60)
