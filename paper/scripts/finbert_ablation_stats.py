"""Walk-1 (2009) portfolio comparison for the FinBERT continued-pretraining ablation.

Rows: ranker built on (a) continued-pretrained FinBERT embeddings (the paper's pipeline),
(b) base FinBERT embeddings (no continued pretraining), (c) no text. Columns: EW-Top30,
Score-Prop and PPO (config 038, seed 42) on the 2009 test year, 5 bps.

Inputs: artifacts/backtest/full_period/weekly_returns.parquet (a, c), artifacts/finbert_base/backtest/
weekly_038_finbert_base_walk1.parquet + artifacts/finbert_base/rl/walk-001/scoreboard.parquet (b).
Output: paper/tables/finbert_ablation_portfolio.csv
"""
from pathlib raise RuntimeError("Historical ablation: use corrected accounting and retrained policies before producing portfolio tables.")

import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; C = 5e-4

def metrics(r):
    r = np.asarray(r, float); n = len(r); tot = np.prod(1 + r) - 1; ann = (1 + tot) ** (52 / n) - 1
    vol = r.std(ddof=1) * np.sqrt(52); eq = np.cumprod(1 + r)
    return dict(n=n, ann_ret=ann, vol=vol, sharpe=ann / vol, max_dd=(eq / np.maximum.accumulate(eq) - 1).min())

w = pd.read_parquet(ROOT / 'artifacts/backtest/full_period/weekly_returns.parquet'); w['date'] = pd.to_datetime(w['date'])
w = w[w.date.dt.year == 2009]
rows = []
for variant, names in [('continued-pretrained FinBERT', ['EW-Top30', 'Score-Prop', 'PPO']),
                       ('no text', ['EW-Top30-NoText', 'Score-Prop-NoText', 'PPO-NoText'])]:
    for alloc, nm in zip(['EW-Top30', 'Score-Prop', 'PPO'], names):
        g = w[w.strategy == nm].sort_values('date')
        rows.append(dict(variant=variant, allocator=alloc, **metrics(g.return_net.values), turnover=g.turnover.mean()))
b = pd.read_parquet(ROOT / 'artifacts/finbert_base/backtest/weekly_038_finbert_base_walk1.parquet'); b['date'] = pd.to_datetime(b['date'])
sb = pd.read_parquet(ROOT / 'artifacts/finbert_base/rl/walk-001/scoreboard.parquet'); sb['date'] = pd.to_datetime(sb['date'])
ew = sb[sb.date.dt.year == 2009].groupby('date')['fwd_ret_5d'].apply(lambda s: np.nan_to_num(s.values[:30]).mean())
rows.append(dict(variant='base FinBERT', allocator='EW-Top30', **metrics(ew.values), turnover=0.0))
rows.append(dict(variant='base FinBERT', allocator='Score-Prop', **metrics(b.sp_return_gross - C * b.sp_turnover), turnover=b.sp_turnover.mean()))
rows.append(dict(variant='base FinBERT', allocator='PPO', **metrics(b.ppo_return_gross - C * b.ppo_turnover), turnover=b.ppo_turnover.mean()))
df = pd.DataFrame(rows); df.to_csv(ROOT / 'paper/tables/finbert_ablation_portfolio.csv', index=False)
print(df.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
# overlap of the 2009 top-30 sets: base vs continued-pretrained
sa = pd.read_parquet(ROOT / 'artifacts/rl/walk-001/scoreboard.parquet'); sa['date'] = pd.to_datetime(sa['date'])
sa = sa[sa.date.dt.year == 2009]; sbb = sb[sb.date.dt.year == 2009]
jac = []
for d, g in sa.groupby('date'):
    A = set(g.permno.values[:30]); B = set(sbb[sbb.date == d].permno.values[:30])
    if B: jac.append(len(A & B) / len(A | B))
print(f'mean Jaccard of weekly top-30 sets, base vs continued-pretrained (2009): {np.mean(jac):.3f} over {len(jac)} Fridays')
