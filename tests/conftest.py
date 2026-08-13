import pytest

from factorlab.factors import compute_factors
from factorlab.synthetic import make_market

# One seeded market shared by the whole test session. 80 names x 1600 days
# is enough for high-powered recovery tests and a multi-fold backtest while
# keeping the suite fast.
N_TICKERS = 80
N_DAYS = 1600
SEED = 7
H = 21


@pytest.fixture(scope="session")
def market():
    return make_market(n_tickers=N_TICKERS, n_days=N_DAYS, seed=SEED)


@pytest.fixture(scope="session")
def panel(market):
    return market.panel


@pytest.fixture(scope="session")
def factors(market):
    return compute_factors(market.panel, extra_raw=market.placebos)


@pytest.fixture(scope="session")
def fwd(panel):
    return panel.forward_returns(H)
