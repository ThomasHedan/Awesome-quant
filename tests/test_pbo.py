from __future__ import annotations

import numpy as np
import pandas as pd

from fxgen.analysis.pbo import pbo_cscv


def test_pbo_separates_skill_from_noise() -> None:
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 1, (800, 20)))
    skill = noise.copy()
    skill[0] = skill[0] + 0.25
    assert pbo_cscv(noise, n_blocks=10)["pbo"] > 0.3
    good = pbo_cscv(skill, n_blocks=10)
    assert good["pbo"] < 0.05 and good["n_splits"] == 252
    assert good["best_oos_sharpe_mean"] > 0


def test_pbo_needs_enough_data() -> None:
    assert pbo_cscv(pd.DataFrame(np.zeros((10, 3))))["pbo"] is None
    assert pbo_cscv(pd.DataFrame(np.zeros((100, 1))))["pbo"] is None
