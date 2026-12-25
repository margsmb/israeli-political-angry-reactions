"""Unit tests for statistical testing, modeling guards, and end-to-end verification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling import apply_frozen_thresholds
from src.stats_tests import holm_bonferroni


def test_holm_bonferroni_exact():
    p_raw = [0.005, 0.02, 0.04, 0.30]
    adj = holm_bonferroni(p_raw)
    assert np.allclose(adj, [0.02, 0.06, 0.08, 0.30])


def test_holm_bonferroni_monotonic_cap():
    p_raw = [0.40, 0.01, 0.03]
    adj = holm_bonferroni(p_raw)
    assert adj[1] == 0.03
    assert adj[2] == 0.06
    assert adj[0] == 0.40
    assert all(0.0 <= x <= 1.0 for x in adj)


def test_frozen_thresholds_block_temporal_leakage():
    tr = pd.DataFrame(
        {
            "PageName": ["A"] * 10,
            "parsed_date": pd.date_range("2019-01-01", periods=10, freq="D", tz="UTC"),
            "angry_ratio": np.linspace(0.01, 0.10, 10),
        }
    )
    ev_bad = pd.DataFrame(
        {
            "PageName": ["A"] * 2,
            "parsed_date": pd.to_datetime(["2019-01-05", "2019-01-12"], utc=True),
            "angry_ratio": [0.05, 0.08],
        }
    )
    try:
        apply_frozen_thresholds(tr, ev_bad)
        raise AssertionError("Expected temporal leakage assertion error!")
    except AssertionError:
        pass
