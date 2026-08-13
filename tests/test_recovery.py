"""Test area 1: the pipeline recovers the planted premium and rejects noise."""

import numpy as np

from factorlab.factors import cross_sectional_score
from factorlab.famamacbeth import fama_macbeth
from factorlab.ic import ic_series, ic_summary
from factorlab.multiplicity import benjamini_hochberg

from conftest import H


def test_momentum_ic_positive_and_significant(factors, fwd):
    ic = ic_series(factors["momentum"], fwd)
    summ = ic_summary(ic, h=H)
    assert summ["mean_ic"] > 0.02
    assert summ["nw_tstat"] > 2.0


def test_placebo_ic_not_significant(factors, fwd):
    for name in ("placebo_1", "placebo_2"):
        summ = ic_summary(ic_series(factors[name], fwd), h=H)
        assert abs(summ["nw_tstat"]) < 2.0
        assert abs(summ["mean_ic"]) < 0.02


def test_fama_macbeth_recovers_planted_factor(factors, fwd):
    fm = fama_macbeth(factors, fwd, lag=H)
    assert fm.summary.loc["momentum", "premium"] > 0
    assert fm.summary.loc["momentum", "tstat"] > 2.0
    for name in ("placebo_1", "placebo_2"):
        assert abs(fm.summary.loc[name, "tstat"]) < 2.0


def test_true_factor_clean_recovery(market, fwd):
    """Regressing on the exact planted exposure gives a strong premium."""
    true_z = cross_sectional_score(market.true_factor)
    fm = fama_macbeth({"true": true_z}, fwd, lag=H)
    assert fm.summary.loc["true", "premium"] > 0
    assert fm.summary.loc["true", "tstat"] > 4.0


def test_bh_keeps_true_kills_placebos(factors, fwd):
    fm = fama_macbeth(factors, fwd, lag=H)
    pvals = fm.summary.drop(index="intercept")["pvalue"]
    reject, adj = benjamini_hochberg(pvals, q=0.05)
    assert bool(reject.loc["momentum"])
    assert not bool(reject.loc["placebo_1"])
    assert not bool(reject.loc["placebo_2"])
    # adjusted p never below raw p
    assert np.all(adj.to_numpy() >= pvals.to_numpy() - 1e-15)
