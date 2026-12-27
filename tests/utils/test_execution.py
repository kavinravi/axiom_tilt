import numpy as np
import pandas as pd
import pytest

from src.utils.execution import simulate_daily, weekly_returns, bridge_quote_gaps


def test_quote_bridge_preserves_weekly_return_and_rejects_unreconciled_gaps():
    dates = pd.to_datetime(["2015-05-11", "2015-05-12", "2015-05-13"])
    frame = pd.DataFrame(dict(date=dates, permno=[1]*3, prc=[100., np.nan, 110.],
                              ret=[0., np.nan, .1], dlret=[np.nan]*3, dlstcd=[np.nan]*3))
    fixed, audit = bridge_quote_gaps(frame, [])
    assert len(audit) == 1 and np.prod(1 + fixed.ret) == pytest.approx(1.1)
    assert len(bridge_quote_gaps(frame, [dates[1]])[1]) == 0
    frame.loc[2, "ret"] = -.2
    assert len(bridge_quote_gaps(frame, [])[1]) == 0
    frame.loc[2, "ret"] = .1
    frame.loc[2, "date"] = pd.Timestamp("2015-05-18")
    assert len(bridge_quote_gaps(frame, [])[1]) == 0


def test_delayed_order_does_not_earn_preexecution_return():
    dates = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-10"])
    market = pd.DataFrame({1: [0., .1, .2, .3]}, index=dates)
    signals = pd.DataFrame(dict(date=[dates[0]], permno=[1], score=[1.]))
    daily, orders = simulate_daily(market, signals, lambda *args: [1.], delay=1, cost_bps=5)
    assert orders.execution_date.tolist() == [dates[1]]
    np.testing.assert_allclose(daily.return_gross, [0., 0., .2, .3])
    assert np.prod(1 + daily.return_net) == pytest.approx(.9995 * 1.2 * 1.3)
    assert np.prod(1 + weekly_returns(daily).return_net) == pytest.approx(.9995 * 1.2 * 1.3)


def test_holdings_earn_gap_returns_and_exit_costs_use_drift():
    dates = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-10", "2020-01-17"])
    market = pd.DataFrame({1: [0., .2, .1, 0.], 2: [0., 0., 0., 0.]}, index=dates)
    signals = pd.DataFrame(dict(date=[dates[0], dates[0], dates[3]],
                                permno=[1, 2, 2], score=[2., 1., 1.]))
    daily, orders = simulate_daily(market, signals, lambda d, c, w, r: np.ones(len(c))/len(c),
                                   delay=0, cost_bps=0)
    assert np.prod(1 + daily.return_gross) == pytest.approx(1.16)
    assert orders.turnover.iloc[-1] == pytest.approx(2 * .66/1.16)


def test_decision_uses_signal_holdings_not_future_execution_state():
    dates = pd.bdate_range("2020-01-03", periods=8)
    market = pd.DataFrame({1: [0, 0, .1, 0, 0, 0, .9, 0],
                           2: np.zeros(8)}, index=dates)
    signals = pd.DataFrame(dict(date=[dates[0], dates[0], dates[5], dates[5]],
                                permno=[1, 2, 1, 2], score=[2, 1, 2, 1]))
    seen = []
    def choose(date, cur, weights, last):
        seen.append((weights.copy(), last))
        return [.5, .5]
    simulate_daily(market, signals, choose, delay=1)
    np.testing.assert_allclose(seen[1][0], [.55/1.05, .5/1.05])
    assert seen[1][1] == pytest.approx(.05)


def test_delisting_proceeds_become_cash_and_unknown_missing_returns_fail():
    dates = pd.bdate_range("2020-01-03", periods=4)
    market = pd.DataFrame({1: [0., -.5, np.nan, np.nan]}, index=dates)
    signals = pd.DataFrame(dict(date=[dates[0]], permno=[1], score=[1.]))
    terminal = pd.DataFrame({1: [False, True, False, False]}, index=dates)
    daily, _ = simulate_daily(market, signals, lambda *args: [1.], delay=0,
                              cost_bps=0, delisted=terminal)
    assert np.prod(1 + daily.return_net) == pytest.approx(.5)
    with pytest.raises(ValueError, match="Invalid held returns"):
        simulate_daily(market, signals, lambda *args: [1.], delay=0)
