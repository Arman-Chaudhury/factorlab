"""Test area 2: forward-return alignment and factor causality (no lookahead)."""

import numpy as np
import pandas as pd

from factorlab.data import PanelData
from factorlab.factors import compute_factors

from conftest import H


def test_forward_return_alignment_exact(panel):
    fwd = panel.forward_returns(H)
    c = panel.close
    for i in (0, 100, 700):
        for j in (0, 7, 40):
            expected = c.iloc[i + H, j] / c.iloc[i, j] - 1.0
            assert np.isclose(fwd.iloc[i, j], expected, rtol=0, atol=1e-12)
    # last h rows are NaN by construction
    assert fwd.iloc[-H:].isna().all().all()
    assert fwd.iloc[: len(fwd) - H].notna().all().all()


def test_factors_unchanged_when_future_perturbed(panel):
    """Factor values at t depend only on data <= t."""
    cutoff = 900
    base = compute_factors(panel)

    close2 = panel.close.copy()
    volume2 = panel.volume.copy()
    # scramble everything strictly after the cutoff date
    rng = np.random.default_rng(0)
    close2.iloc[cutoff + 1 :] *= 1.0 + 0.5 * rng.random(close2.iloc[cutoff + 1 :].shape)
    volume2.iloc[cutoff + 1 :] *= 10.0
    perturbed = compute_factors(PanelData(close=close2, volume=volume2))

    for name in base:
        a = base[name].iloc[: cutoff + 1]
        b = perturbed[name].iloc[: cutoff + 1]
        pd.testing.assert_frame_equal(a, b)


def test_factors_computable_from_truncated_history(panel):
    """Computing on history truncated at t reproduces the value at t."""
    cutoff = 900
    full = compute_factors(panel)
    trunc_panel = PanelData(
        close=panel.close.iloc[: cutoff + 1], volume=panel.volume.iloc[: cutoff + 1]
    )
    trunc = compute_factors(trunc_panel)
    for name in full:
        pd.testing.assert_series_equal(
            full[name].iloc[cutoff], trunc[name].iloc[cutoff]
        )
