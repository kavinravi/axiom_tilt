import numpy as np
from paper.scripts.revision_stats import holm, paired, sharpe


def test_holm_preserves_original_order_and_is_monotone():
    np.testing.assert_allclose(holm([.04, .01, .03]), [.06, .03, .06])


def test_matched_bootstrap_identity_and_mean_individual_metrics():
    rng = np.random.default_rng(3)
    a = rng.normal(.002, .02, (3, 100))
    b = rng.normal(.001, .01, (3, 100))
    same = paired(a, a, draws=40)
    assert same['delta_sharpe'] == same['ci_lo'] == same['ci_hi'] == 0
    assert same['p_value'] == 1
    result = paired(a, b, draws=40)
    assert np.isclose(result['delta_sharpe'], np.mean(sharpe(a) - sharpe(b)))
