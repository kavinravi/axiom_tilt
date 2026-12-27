"""Supplementary statistics + regenerated figures for the paper revision.

Everything is computed on the same 806 Friday dates as the headline backtest
(artifacts/backtest/full_period/weekly_returns.parquet). Produces:

  paper/tables/main_table_extended.csv      all strategies + benchmarks, 2009-24 and 2010-24
  paper/tables/cost_sensitivity.csv         net Sharpe / ann. return at 5, 10, 20 bps
  paper/tables/paired_bootstrap.csv         PPO-SP and with-text vs no-text paired tests
  paper/tables/capm_vs_spy.csv              weekly CAPM on SPY
  paper/tables/per_year_returns.csv         per-year annualized returns
  paper/figures/equity_curves.png / drawdown.png / sharpe_bars.png   (200 dpi, with benchmarks)

Benchmarks:
  SPY            buy-and-hold S&P 500 ETF (paper/data/spy_daily.parquet, close-to-close)
  RSP            buy-and-hold equal-weight S&P 500 ETF (adjusted close, includes dividends)
  EW-Universe    equal weight over every eligible name each Friday (paper/data/ew_universe_weekly.parquet,
                 produced by no_text_ranker_ic.py; gross, zero turnover)
  60/40 (IEF)    60% EW-Top30 (net) + 40% IEF 7-10y Treasury ETF, monthly-drift ignored (weekly rebalance, no cost on bond leg)
  60/40 (proxy)  the original carry-only bond leg, kept for comparison

usage: python paper/scripts/benchmark_stats.py
"""
from __future__ import annotations

raise RuntimeError("Historical evaluation entry point: use experiments/run_revision.py and paper/scripts/revision_stats.py; legacy artifacts use invalid positional turnover.")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
WEEKLY = ROOT / 'artifacts/backtest/full_period/weekly_returns.parquet'
SPY_DAILY = ROOT / 'paper/data/spy_daily.parquet'
ETF_DAILY = ROOT / 'paper/data/etf_daily_adjclose.parquet'
EW_UNIV = ROOT / 'paper/data/ew_universe_weekly.parquet'
MACRO = ROOT / 'data/processed/macro.parquet'
TAB = ROOT / 'paper/tables'; TAB.mkdir(exist_ok=True)
FIG = ROOT / 'paper/figures'
RNG_SEED, N_BOOT, BLOCK = 7, 5000, 8


def metrics(r):
    r = np.asarray(r, float); n = len(r)
    tot = np.prod(1 + r) - 1; ann = (1 + tot) ** (52 / n) - 1
    vol = r.std(ddof=1) * np.sqrt(52); eq = np.cumprod(1 + r)
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    neg = r[r < 0]; dvol = neg.std(ddof=1) * np.sqrt(52) if len(neg) > 1 else np.nan
    return dict(n_weeks=n, ann_ret=ann, ann_vol=vol, sharpe=ann / vol, sortino=ann / dvol,
                max_dd=mdd, calmar=ann / abs(mdd), total=tot)


def weekly_from_daily_close(close: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    close = close.sort_index()
    c = close.reindex(close.index.union(dates)).ffill().reindex(dates)
    r = (c.shift(-1) / c - 1).values
    r[-1] = 0.0
    return r


def stationary_bootstrap_idx(n, p, rng):
    idx = np.empty(n, int); i = rng.integers(0, n)
    for t in range(n):
        idx[t] = i
        i = rng.integers(0, n) if rng.random() < p else (i + 1) % n
    return idx


def paired_sharpe_boot(a, b, label):
    rng = np.random.default_rng(RNG_SEED); n = len(a); diffs = []
    for _ in range(N_BOOT):
        idx = stationary_bootstrap_idx(n, 1 / BLOCK, rng)
        diffs.append(metrics(a[idx])['sharpe'] - metrics(b[idx])['sharpe'])
    diffs = np.array(diffs); d = a - b
    return dict(comparison=label, n_weeks=n,
                d_ann_ret_pp=(metrics(a)['ann_ret'] - metrics(b)['ann_ret']) * 100,
                paired_t=d.mean() / (d.std(ddof=1) / np.sqrt(n)),
                d_sharpe=metrics(a)['sharpe'] - metrics(b)['sharpe'],
                ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5),
                p_diff_le_0=float(np.mean(diffs <= 0)))


# ---------------------------------------------------------------- load
w = pd.read_parquet(WEEKLY); w['date'] = pd.to_datetime(w['date'])
gross = w.pivot(index='date', columns='strategy', values='return_gross').sort_index()
turn = w.pivot(index='date', columns='strategy', values='turnover').sort_index()
dates = gross.index
STRATS = ['PPO', 'Score-Prop', 'EW-Top30', 'PPO-NoText', 'Score-Prop-NoText', 'EW-Top30-NoText', 'MinVar']


def net(cost_bps):
    return gross[STRATS] - cost_bps / 1e4 * turn[STRATS]


bench = pd.DataFrame(index=dates)
spy = pd.read_parquet(SPY_DAILY).reset_index()
spy['Date'] = pd.to_datetime(spy['Date'])
bench['SPY'] = weekly_from_daily_close(spy.set_index('Date')['close'], dates)
etf = pd.read_parquet(ETF_DAILY); etf.index = pd.to_datetime(etf.index)
for t in ['IEF', 'AGG', 'TLT', 'RSP']:
    bench[t] = weekly_from_daily_close(etf[t], dates)
if EW_UNIV.exists():
    ewu = pd.read_parquet(EW_UNIV); ewu['date'] = pd.to_datetime(ewu['date'])
    bench['EW-Universe'] = ewu.set_index('date')['ew_universe_return'].reindex(dates).fillna(0.0).values
mac = pd.read_parquet(MACRO); mac['date'] = pd.to_datetime(mac['date'])
y10 = mac[mac.series == 'DGS10'].set_index('date')['value'].sort_index() / 100.0
y_f = y10.reindex(y10.index.union(dates)).ffill().reindex(dates)
carry = (y_f / 52.0).values

n5 = net(5.0)
bench['60/40 (proxy)'] = 0.6 * n5['EW-Top30'].values + 0.4 * carry
bench['60/40 (IEF)'] = 0.6 * n5['EW-Top30'].values + 0.4 * bench['IEF'].values
bench['60/40 (AGG)'] = 0.6 * n5['EW-Top30'].values + 0.4 * bench['AGG'].values
bench['60/40 (SPY+IEF)'] = 0.6 * bench['SPY'].values + 0.4 * bench['IEF'].values

# ---------------------------------------------------------------- main table (5 bps) + 2010-24
all5 = pd.concat([n5, bench], axis=1)
order = STRATS + ['SPY', 'RSP', 'EW-Universe', '60/40 (proxy)', '60/40 (IEF)', '60/40 (AGG)', '60/40 (SPY+IEF)', 'IEF', 'AGG', 'TLT']
order = [c for c in order if c in all5.columns]
rows = []
for c in order:
    m = metrics(all5[c]); m10 = metrics(all5.loc[all5.index.year >= 2010, c])
    rows.append(dict(strategy=c, **m, turnover=(turn[c].mean() if c in turn else 0.0),
                     sharpe_2010_24=m10['sharpe'], ann_ret_2010_24=m10['ann_ret']))
main = pd.DataFrame(rows); main.to_csv(TAB / 'main_table_extended.csv', index=False)
print('=== 2009-2024 (806 wk), 5 bps ===')
print(main[['strategy', 'ann_ret', 'ann_vol', 'sharpe', 'sortino', 'max_dd', 'turnover', 'sharpe_2010_24']]
      .to_string(index=False, float_format=lambda x: f'{x:8.4f}'))

# ---------------------------------------------------------------- cost sensitivity
cs = []
for cb in (5.0, 10.0, 20.0):
    nb = net(cb)
    for c in STRATS:
        m = metrics(nb[c]); cs.append(dict(cost_bps=cb, strategy=c, sharpe=m['sharpe'], ann_ret=m['ann_ret']))
    cs.append(dict(cost_bps=cb, strategy='PPO minus Score-Prop',
                   sharpe=metrics(nb['PPO'])['sharpe'] - metrics(nb['Score-Prop'])['sharpe'],
                   ann_ret=metrics(nb['PPO'])['ann_ret'] - metrics(nb['Score-Prop'])['ann_ret']))
cs = pd.DataFrame(cs); cs.to_csv(TAB / 'cost_sensitivity.csv', index=False)
print('\n=== cost sensitivity (Sharpe) ===')
print(cs.pivot(index='strategy', columns='cost_bps', values='sharpe').to_string(float_format=lambda x: f'{x:7.3f}'))

# ---------------------------------------------------------------- paired bootstrap tests
pb = []
for lo_year, tag in ((2009, '2009-24'), (2010, '2010-24')):
    sub = n5[n5.index.year >= lo_year]
    pb.append(paired_sharpe_boot(sub['PPO'].values, sub['Score-Prop'].values, f'PPO - Score-Prop [{tag}]'))
    for a, b in (('PPO', 'PPO-NoText'), ('Score-Prop', 'Score-Prop-NoText'), ('EW-Top30', 'EW-Top30-NoText')):
        pb.append(paired_sharpe_boot(sub[a].values, sub[b].values, f'{a} - {b} [{tag}]'))
    if 'EW-Universe' in bench:
        subb = bench[bench.index.year >= lo_year]
        pb.append(paired_sharpe_boot(sub['EW-Top30'].values, subb['EW-Universe'].values, f'EW-Top30 - EW-Universe [{tag}]'))
    subb = bench[bench.index.year >= lo_year]
    pb.append(paired_sharpe_boot(sub['PPO'].values, subb['SPY'].values, f'PPO - SPY [{tag}]'))
pb = pd.DataFrame(pb); pb.to_csv(TAB / 'paired_bootstrap.csv', index=False)
print('\n=== paired stationary-block-bootstrap tests on Sharpe difference ===')
print(pb.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))

# ---------------------------------------------------------------- CAPM vs SPY
x = bench['SPY'].values; capm = []
for c in STRATS[:-1] + [k for k in ('RSP', 'EW-Universe') if k in bench]:
    y = all5[c].values
    beta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    alpha = (y.mean() - beta * x.mean()) * 52
    resid = y - (alpha / 52 + beta * x)
    se = resid.std(ddof=2) / np.sqrt(len(y)) * 52
    capm.append(dict(strategy=c, beta=beta, alpha_ann=alpha, se_ann=se, t=alpha / se))
capm = pd.DataFrame(capm); capm.to_csv(TAB / 'capm_vs_spy.csv', index=False)
print('\n=== weekly CAPM on SPY (rf=0), 2009-2024 ===')
print(capm.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))

# ---------------------------------------------------------------- per-year
py = []
for yr, g in all5.groupby(all5.index.year):
    py.append(dict(year=yr, **{c: metrics(g[c])['ann_ret'] for c in ['PPO', 'Score-Prop', 'EW-Top30', 'SPY', 'RSP'] + (['EW-Universe'] if 'EW-Universe' in g else [])}))
py = pd.DataFrame(py); py.to_csv(TAB / 'per_year_returns.csv', index=False)
print('\n=== per-year annualized return ===')
print(py.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))

# ---------------------------------------------------------------- figures
plot_cols = [('PPO', 'navy', '-', 1.8), ('Score-Prop', 'green', '-', 1.4), ('EW-Top30', 'gray', '-', 1.2),
             ('PPO-NoText', 'tomato', '--', 1.2), ('Score-Prop-NoText', 'orange', '--', 1.2),
             ('EW-Top30-NoText', 'goldenrod', '--', 1.0),
             ('SPY', 'black', '-', 1.8), ('RSP', 'black', ':', 1.4),
             ('60/40 (IEF)', 'brown', '-', 1.2), ('60/40 (proxy)', 'brown', ':', 1.0), ('MinVar', 'purple', '-', 1.0)]
if 'EW-Universe' in all5:
    plot_cols.insert(8, ('EW-Universe', 'teal', '-.', 1.2))

fig, ax = plt.subplots(figsize=(12, 6))
for c, col, ls, lw in plot_cols:
    ax.plot(dates, np.cumprod(1 + all5[c].values), label=c, color=col, ls=ls, lw=lw)
ax.set_yscale('log'); ax.set_ylabel('cumulative net return (log scale, 1.0 = start)')
ax.set_title('Out-of-sample equity curves, 2009-2024, 5 bps execution cost')
ax.grid(alpha=0.3, which='both'); ax.legend(ncol=3, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(FIG / 'equity_curves.png', dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 4.5))
for c, col, ls, lw in plot_cols:
    eq = np.cumprod(1 + all5[c].values); dd = eq / np.maximum.accumulate(eq) - 1
    ax.plot(dates, dd, label=c, color=col, ls=ls, lw=lw)
ax.set_ylabel('drawdown'); ax.set_title('Drawdown from running peak, 2009-2024')
ax.grid(alpha=0.3); ax.legend(ncol=4, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(FIG / 'drawdown.png', dpi=200); plt.close(fig)

bars = main[main.strategy.isin([c for c, *_ in plot_cols])].sort_values('sharpe', ascending=False)
fig, ax = plt.subplots(figsize=(11, 4.5))
cols = ['navy' if s == 'PPO' else 'black' if s in ('SPY', 'RSP') else 'tomato' if 'NoText' in s else 'steelblue' for s in bars.strategy]
ax.bar(bars.strategy, bars.sharpe, color=cols)
ax.bar(bars.strategy, bars.sharpe_2010_24, color='none', edgecolor='k', hatch='//', label='2010-2024 only')
ax.axhline(metrics(bench['SPY'])['sharpe'], color='k', ls=':', lw=1, label='SPY 2009-2024')
ax.set_ylabel('Sharpe (rf = 0)'); ax.set_title('After-cost Sharpe ratio, 2009-2024 (solid) and 2010-2024 (hatched)')
ax.tick_params(axis='x', rotation=35); ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / 'sharpe_bars.png', dpi=200); plt.close(fig)
print('\nfigures written to', FIG)
