"""Daily portfolio accounting with signal-time decisions and delayed close execution."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bridge_quote_gaps(frame, trading_dates):
    """Carry a one-session stale mark only when the next return reconciles it.

    Both endpoints must be in the same reporting week, with no possible trade
    during the gap. Weekly portfolio returns then remain exactly identified.
    """
    frame = frame.sort_values(["permno", "date"]).copy()
    group = frame.groupby("permno", sort=False)
    previous, following = group.shift(1), group.shift(-1)
    before = previous.prc.abs().astype(float)
    after = following.prc.abs().astype(float)
    expected = after / before - 1
    calendar = pd.DatetimeIndex(sorted(frame.date.unique()))
    pos = calendar.get_indexer(frame.date)
    adjacent = ((calendar.get_indexer(previous.date) == pos - 1)
                & (calendar.get_indexer(following.date) == pos + 1))
    same_week = previous.date.dt.to_period("W-FRI").eq(following.date.dt.to_period("W-FRI"))
    bridge = (frame.ret.isna() & frame.prc.isna() & frame.dlret.isna()
              & frame.dlstcd.isna() & before.gt(0) & after.gt(0) & same_week & adjacent
              & ~frame.date.isin(trading_dates)
              & (following.ret.astype(float) - expected).abs().lt(2e-6))
    frame.loc[bridge, "ret"] = 0.0
    return frame, frame.loc[bridge, ["date", "permno"]]


def simulate_daily(returns, signals, weights_fn, *, delay=1, cost_bps=5.0, delisted=None):
    """Keep holdings through every session; decide before execution-day returns.

    Returns is a date-by-asset matrix of total returns. Signals contain date,
    permno and score. weights_fn has the interface of backtest.run_strategy.
    Delisting converts post-return proceeds to cash. Missing held returns raise.
    """
    if delay < 0 or int(delay) != delay or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid execution delay or trading cost")
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("Market dates must be unique and increasing")
    if not returns.columns.is_unique:
        raise ValueError("Duplicate market identifiers")
    by_date = {pd.Timestamp(d): g.sort_values(["score", "permno"], ascending=[False, True])
               for d, g in signals.groupby("date")}
    if not set(by_date).issubset(returns.index):
        raise ValueError("Signal date missing from market calendar")
    ids = returns.columns
    market = returns.to_numpy(dtype=float, na_value=np.nan)
    terminal = (np.zeros_like(market, dtype=bool) if delisted is None else
                delisted.reindex(index=returns.index, columns=ids, fill_value=False)
                .fillna(False).to_numpy(dtype=bool))
    held = np.zeros(len(ids))
    dead = np.zeros(len(ids), dtype=bool)
    cash, since_signal = 1.0, 1.0
    pending, rows, orders = {}, [], []
    for i, date in enumerate(returns.index):
        active = held > 0
        r = market[i]
        if not np.isfinite(r[active]).all() or (r[active] < -1).any():
            bad = ids[active & (~np.isfinite(r) | (r < -1))]
            raise ValueError(f"Invalid held returns at {date}: {list(bad)}")
        values = held * (1.0 + np.where(active, r, 0.0))
        total = float(values.sum() + cash)
        if total <= 0:
            raise ValueError("Portfolio lost all capital")
        gross = total - 1.0
        held, cash = values / total, cash / total
        since_signal *= 1.0 + gross
        cash += float(held[terminal[i]].sum())
        held[terminal[i]] = 0.0
        dead |= terminal[i]
        if date in by_date:
            cur = by_date[date]
            if cur.permno.duplicated().any():
                raise ValueError("Duplicate signal identifiers")
            loc = ids.get_indexer(cur.permno)
            if (loc < 0).any():
                raise ValueError("Signal identifier missing from market")
            target = np.asarray(weights_fn(date, cur, held[loc].copy(),
                                           since_signal - 1.0), dtype=float)
            if (target.shape != (len(cur),) or not np.isfinite(target).all()
                    or (target < 0).any() or not np.isclose(target.sum(), 1.0)):
                raise ValueError("Invalid target weights")
            target = target / target.sum()
            if i + delay >= len(market):
                raise ValueError("Execution would fall outside market coverage")
            if i + delay in pending:
                raise ValueError("Colliding execution dates")
            vector = np.zeros(len(ids))
            vector[loc] = target
            pending[i + delay] = (date, vector)
            since_signal = 1.0
        turnover = 0.0
        if i in pending:
            signal_date, target = pending.pop(i)
            if (target[dead] > 0).any():
                raise ValueError(f"Order for a delisted security at {date}")
            turnover = float(np.abs(target - held).sum())
            held, cash = target, 0.0
            orders.append(dict(signal_date=signal_date, execution_date=date,
                               turnover=turnover))
        net = (1.0 + gross) * (1.0 - cost_bps / 10000 * turnover) - 1.0
        rows.append(dict(date=date, return_gross=gross, turnover=turnover, return_net=net))
    return pd.DataFrame(rows), pd.DataFrame(orders)


def weekly_returns(daily, cost_bps=5.0):
    """Compound daily returns into calendar weeks, including holiday weeks."""
    frame = daily.set_index("date").sort_index()
    net = (1.0 + frame.return_gross) * (1.0 - cost_bps / 10000 * frame.turnover) - 1.0
    return pd.DataFrame({
        "return_net": (1.0 + net).resample("W-FRI").prod() - 1.0,
        "return_gross": (1.0 + frame.return_gross).resample("W-FRI").prod() - 1.0,
        "turnover": frame.turnover.resample("W-FRI").sum(),
    })
