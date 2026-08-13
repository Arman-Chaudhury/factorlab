"""Test area 5: backtest accounting identities."""

import numpy as np
import pytest

from factorlab.backtest import walk_forward_backtest

from conftest import H

MIN_TRAIN = 504
TEST_LEN = 126
COST = 5e-4


@pytest.fixture(scope="module")
def bt_free(panel, factors):
    return walk_forward_backtest(
        panel, factors, h=H, min_train=MIN_TRAIN, test_len=TEST_LEN, cost_per_side=0.0
    )


@pytest.fixture(scope="module")
def bt_cost(panel, factors):
    return walk_forward_backtest(
        panel, factors, h=H, min_train=MIN_TRAIN, test_len=TEST_LEN, cost_per_side=COST
    )


def test_zero_cost_net_equals_gross(bt_free):
    assert np.allclose(bt_free.net_returns, bt_free.gross_returns)


def test_stitched_pnl_matches_independent_decile_spread(panel, factors, bt_free):
    """Recompute the decile-spread returns independently (pandas code path,
    using the recorded per-fold selections) and compare to the engine."""
    r1 = panel.close.pct_change(fill_method=None)
    dates = panel.dates
    expected = {}
    for fold in bt_free.folds:
        p0 = dates.get_loc(fold.test_start)
        p1 = dates.get_loc(fold.test_end)
        for p in range(p0, p1 + 1):
            t, sig_date = dates[p], dates[p - 1]
            if not fold.selected:
                expected[t] = 0.0
                continue
            sig = sum(
                sign * factors[name].loc[sig_date]
                for name, sign in fold.selected.items()
            ).dropna()
            if len(sig) < 10:
                expected[t] = 0.0
                continue
            n_side = max(1, int(len(sig) * 0.1))
            ordered = sig.sort_values()
            top = ordered.index[-n_side:]
            bottom = ordered.index[:n_side]
            expected[t] = r1.loc[t, top].mean() - r1.loc[t, bottom].mean()

    got = bt_free.gross_returns
    assert len(expected) == len(got)
    for t, v in expected.items():
        assert np.isclose(got.loc[t], v, atol=1e-12), t


def test_turnover_bounds(bt_cost):
    to = bt_cost.turnover.to_numpy()
    assert (to >= -1e-12).all()
    assert (to <= 2.0 + 1e-12).all()
    # first day builds the book from cash: one full side turned over
    assert np.isclose(to[0], 1.0)


def test_costs_reduce_pnl_by_exactly_cost_times_turnover(bt_free, bt_cost):
    # same weights and gross returns regardless of cost setting
    assert np.allclose(bt_free.gross_returns, bt_cost.gross_returns)
    assert np.allclose(bt_free.weights.to_numpy(), bt_cost.weights.to_numpy())
    drag = bt_cost.gross_returns - bt_cost.net_returns
    assert np.allclose(drag, 2.0 * COST * bt_cost.turnover, atol=1e-15)


def test_weights_are_dollar_neutral_deciles(bt_cost):
    w = bt_cost.weights.to_numpy()
    active = np.abs(w).sum(axis=1) > 0
    assert active.any()
    # dollar neutral, gross 2 (each side sums to 1)
    assert np.allclose(w[active].sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.abs(w[active]).sum(axis=1), 2.0, atol=1e-12)


def test_selection_recovers_momentum_out_of_sample(bt_cost):
    # every fold's training selection should include the planted factor
    assert all("momentum" in f.selected for f in bt_cost.folds)
    assert all(f.selected.get("momentum", 0) == 1 for f in bt_cost.folds)
    # stats present and finite
    for key in ("ann_return", "ann_vol", "sharpe", "max_drawdown", "avg_turnover"):
        assert np.isfinite(bt_cost.stats[key])
    assert bt_cost.dsr is not None
