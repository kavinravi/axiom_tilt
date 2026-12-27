"""Recompute deterministic portfolios with identity-aware accounting; preserve old artifacts."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.utils.backtest import run_strategy, compute_strategy_metrics, score_proportional_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/revision'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    etf = pd.read_parquet(ROOT / 'paper/data/etf_daily_adjclose.parquet').sort_index()
    etf.index = pd.to_datetime(etf.index)
    # The stock label is five trading sessions, including weeks with market holidays.
    forward = etf.shift(-5) / etf - 1
    for variant, subdir in [('text', 'rl'), ('notext', 'no-text')]:
        states = {name: {} for name in ['EW', 'Score-Prop', '60/40-IEF']}
        for walk in range(1, 17):
            sb = pd.read_parquet(ROOT / 'artifacts' / subdir / f'walk-{walk:03d}/scoreboard.parquet')
            sb['date'] = pd.to_datetime(sb.date)
            sb = sb[sb.date.dt.year.eq(2008 + walk)]
            by = dict(tuple(sb.groupby('date'))); dates = sorted(by)
            for name in states:
                if name == '60/40-IEF' and variant == 'notext':
                    continue
                frames = by
                if name == '60/40-IEF':
                    frames = {d: pd.concat([g, pd.DataFrame([dict(permno=-1, score=-np.inf,
                              fwd_ret_5d=forward.loc[d, 'IEF'])])], ignore_index=True) for d, g in by.items()}
                def weights(date, cur, prev, last):
                    if name == 'Score-Prop':
                        return score_proportional_weights(cur.score.to_numpy(), max_weight=1.)
                    if name == '60/40-IEF':
                        return np.where(cur.permno.eq(-1), .4, .6 / 30)
                    return np.full(len(cur), 1 / len(cur))
                r, t = run_strategy(dates, frames, weights, states[name])
                rows.extend(dict(date=d, strategy=f'{name}-{variant}', return_gross=gr, turnover=tu)
                            for d, gr, tu in zip(dates, r, t))
    data = pd.DataFrame(rows)
    dates = pd.DatetimeIndex(sorted(data.date.unique()))
    # Universe turnover needs individual holdings, not the saved mean-return series.
    universe = []
    for year in range(2009, 2025):
        p = ROOT / f'data/processed/training_panel/year={year}/part-0.parquet'
        frame = pd.read_parquet(p, columns=['date', 'permno', 'fwd_ret_5d'])
        frame['date'] = pd.to_datetime(frame.date)
        universe.append(frame[frame.date.isin(dates)].dropna(subset=['fwd_ret_5d']))
    universe = pd.concat(universe).assign(score=0.)
    by = dict(tuple(universe.groupby('date')))
    r, t = run_strategy(dates, by, lambda d, c, p, l: np.full(len(c), 1 / len(c)))
    extra = [dict(date=d, strategy='EW-Universe', return_gross=gr, turnover=tu)
             for d, gr, tu in zip(dates, r, t)]
    spy = pd.read_parquet(ROOT / 'paper/data/spy_daily.parquet')
    spy.index = pd.to_datetime(spy.index)
    spy_forward = spy['close'].sort_index().shift(-5) / spy['close'].sort_index() - 1
    for name, returns in [('SPY', spy_forward), ('RSP', forward['RSP'])]:
        values = returns.reindex(dates)
        if values.isna().any():
            raise ValueError(f'Missing five-session benchmark returns for {name}')
        extra.extend(dict(date=d, strategy=name, return_gross=r, turnover=float(i == 0))
                     for i, (d, r) in enumerate(values.items()))
    data = pd.concat([data, pd.DataFrame(extra)], ignore_index=True)
    data.to_parquet(OUT / 'baseline_weekly.parquet', index=False)
    summary = []
    for name, g in data.groupby('strategy'):
        for start in [2009, 2010]:
            sub = g[g.date.dt.year >= start]
            for cost in [5., 10., 20.]:
                summary.append(dict(strategy=name, start=start, cost_bps=cost,
                    **compute_strategy_metrics(sub.return_gross, sub.turnover, cost_bps=cost)))
    pd.DataFrame(summary).to_csv(OUT / 'baseline_metrics.csv', index=False)
    print(pd.DataFrame(summary).query('start == 2010 and cost_bps == 5')[
        ['strategy', 'sharpe', 'annualized_return', 'avg_turnover']].to_string(index=False))


if __name__ == '__main__':
    main()
