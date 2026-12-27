"""Seed-variance and 2025-holdout statistics for the paper.

Reads the full-period backtests (walks 1-17, 855 weeks, 2009-2025) of config 038 trained
with seeds 42, 43, 44:
    artifacts/backtest_round2_seed{42,43,44}/weekly_038_ppo_tilt_ep104_seed{S}.parquet

Produces
    paper/tables/seed_variance.csv      per-seed and mean+-sd metrics on 2009-24, 2010-24, 2025
    paper/tables/seed_per_year.csv      per-year PPO minus Score-Prop by seed
    paper/tables/seed_paired.csv        paired block-bootstrap on the seed-averaged PPO series vs Score-Prop
    paper/figures/seed_equity.png       equity curves of the three seeds vs Score-Prop

usage: python paper/scripts/seed_stats.py
"""
from __future__ import annotations

raise RuntimeError("Historical evaluation entry point: use experiments/run_revision.py and paper/scripts/revision_stats.py; legacy artifacts use invalid positional turnover.")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 43, 44]
COST = 5.0 / 1e4
TAB = ROOT / 'paper/tables'; FIG = ROOT / 'paper/figures'
N_BOOT, BLOCK, RNG = 5000, 8, 7


def metrics(r):
    r = np.asarray(r, float); n = len(r)
    tot = np.prod(1 + r) - 1; ann = (1 + tot) ** (52 / n) - 1
    vol = r.std(ddof=1) * np.sqrt(52); eq = np.cumprod(1 + r)
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    return dict(n_weeks=n, ann_ret=ann, ann_vol=vol, sharpe=ann / vol, max_dd=mdd)


def sb_idx(n, p, rng):
    idx = np.empty(n, int); i = rng.integers(0, n)
    for t in range(n):
        idx[t] = i; i = rng.integers(0, n) if rng.random() < p else (i + 1) % n
    return idx


def paired(a, b, label):
    rng = np.random.default_rng(RNG); n = len(a); d = []
    for _ in range(N_BOOT):
        i = sb_idx(n, 1 / BLOCK, rng); d.append(metrics(a[i])['sharpe'] - metrics(b[i])['sharpe'])
    d = np.array(d); diff = a - b
    return dict(comparison=label, n_weeks=n, d_sharpe=metrics(a)['sharpe'] - metrics(b)['sharpe'],
                ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p_le_0=float((d <= 0).mean()),
                paired_t=diff.mean() / (diff.std(ddof=1) / np.sqrt(n)))


frames = {}
for s in SEEDS:
    p = ROOT / f'artifacts/backtest_round2_seed{s}/weekly_038_ppo_tilt_ep104_seed{s}.parquet'
    if not p.exists():
        print('missing', p); continue
    w = pd.read_parquet(p); w['date'] = pd.to_datetime(w['date']); w = w.set_index('date').sort_index()
    w['ppo_net'] = w['ppo_return_gross'] - COST * w['ppo_turnover']
    w['sp_net'] = w['sp_return_gross'] - COST * w['sp_turnover']
    frames[s] = w
dates = frames[SEEDS[0]].index
for s in frames:
    assert frames[s].index.equals(dates), f'seed {s} dates differ'
sp = frames[SEEDS[0]]['sp_net'].values  # Score-Prop is deterministic: identical across seeds

windows = {'2009-24': (2009, 2024), '2010-24': (2010, 2024), '2025 holdout': (2025, 2025), '2009-25': (2009, 2025)}
rows = []
for s, w in frames.items():
    for wl, (y0, y1) in windows.items():
        m = (w.index.year >= y0) & (w.index.year <= y1)
        mp, ms = metrics(w['ppo_net'].values[m]), metrics(sp[m])
        rows.append(dict(seed=s, window=wl, n_weeks=mp['n_weeks'], ppo_sharpe=mp['sharpe'], sp_sharpe=ms['sharpe'],
                         d_sharpe=mp['sharpe'] - ms['sharpe'], ppo_ann_ret=mp['ann_ret'], sp_ann_ret=ms['ann_ret'],
                         ppo_max_dd=mp['max_dd'], ppo_turnover=w['ppo_turnover'].values[m].mean()))
df = pd.DataFrame(rows)
agg = df.groupby('window').agg(ppo_sharpe_mean=('ppo_sharpe', 'mean'), ppo_sharpe_sd=('ppo_sharpe', 'std'),
                               d_sharpe_mean=('d_sharpe', 'mean'), d_sharpe_sd=('d_sharpe', 'std'),
                               d_sharpe_min=('d_sharpe', 'min'), d_sharpe_max=('d_sharpe', 'max'),
                               ppo_ann_ret_mean=('ppo_ann_ret', 'mean'), sp_sharpe=('sp_sharpe', 'first'),
                               n_weeks=('n_weeks', 'first')).reset_index()
df.to_csv(TAB / 'seed_variance.csv', index=False); agg.to_csv(TAB / 'seed_variance_summary.csv', index=False)
print('=== per seed ==='); print(df.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
print('\n=== across seeds ==='); print(agg.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))

# seed-averaged PPO (an equal-weight ensemble of the three policies' returns) vs Score-Prop
avg = np.mean([frames[s]['ppo_net'].values for s in frames], axis=0)
pr = []
for wl, (y0, y1) in windows.items():
    m = (dates.year >= y0) & (dates.year <= y1)
    pr.append(paired(avg[m], sp[m], f'seed-avg PPO - Score-Prop [{wl}]'))
    for s in frames:
        pr.append(paired(frames[s]['ppo_net'].values[m], sp[m], f'seed {s} PPO - Score-Prop [{wl}]'))
pr = pd.DataFrame(pr); pr.to_csv(TAB / 'seed_paired.csv', index=False)
print('\n=== paired block bootstrap ==='); print(pr.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))

py = []
for yr in sorted(set(dates.year)):
    m = dates.year == yr
    r = dict(year=yr, sp=metrics(sp[m])['ann_ret'])
    for s in frames:
        r[f'seed{s}'] = metrics(frames[s]['ppo_net'].values[m])['ann_ret']
        r[f'd{s}'] = r[f'seed{s}'] - r['sp']
    py.append(r)
py = pd.DataFrame(py); py.to_csv(TAB / 'seed_per_year.csv', index=False)
print('\n=== per year, PPO minus Score-Prop ==='); print(py.to_string(index=False, float_format=lambda x: f'{x:+7.3f}'))

fig, ax = plt.subplots(figsize=(12, 5))
for s, c in zip(frames, ['navy', 'royalblue', 'steelblue']):
    ax.plot(dates, np.cumprod(1 + frames[s]['ppo_net'].values), label=f'PPO seed {s}', color=c, lw=1.4)
ax.plot(dates, np.cumprod(1 + sp), label='Score-Prop', color='green', lw=1.6)
ax.axvline(pd.Timestamp('2025-01-01'), color='gray', ls=':', lw=1); ax.text(pd.Timestamp('2025-01-15'), 1.2, '2025 holdout', fontsize=8, color='gray')
ax.set_yscale('log'); ax.set_ylabel('cumulative net return (log scale)'); ax.grid(alpha=0.3, which='both')
ax.set_title('Config 038 trained with three seeds vs its deterministic anchor, 2009-2025, 5 bps'); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIG / 'seed_equity.png', dpi=200); plt.close(fig)
print('\nwrote tables and figure')
