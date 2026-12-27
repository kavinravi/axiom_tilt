"""Score the already-trained NO-TEXT rankers (artifacts/no-text/walk-N/ranker.joblib)
on each walk's held-out test year and compute the same OOS ranking metrics that
notebook 06 recorded for the with-text rankers (rank IC mean / IR, decile spread,
hit rate, top-K Jaccard). Also emits an equal-weight *universe* benchmark
(mean fwd_ret_5d over every eligible name each Friday, gross, zero turnover).

Outputs:
  paper/tables/ranker_ic_with_vs_without_text.csv
  paper/data/ew_universe_weekly.parquet

usage: python paper/scripts/no_text_ranker_ic.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.ranker import friday_only, evaluate_ranker  # noqa: E402

PANEL = ROOT / 'data/processed/training_panel'
NOTEXT = ROOT / 'artifacts/no-text'
WITHTEXT = json.loads((ROOT / 'artifacts/ranker/all_walks_summary.json').read_text())
OUT_T = ROOT / 'paper/tables'; OUT_T.mkdir(exist_ok=True)
OUT_D = ROOT / 'paper/data'; OUT_D.mkdir(exist_ok=True)
TOP_K = 30

rows, ew_parts = [], []
for w in range(1, 17):
    year = 2008 + w
    panel = pd.read_parquet(PANEL / f'year={year}' / 'part-0.parquet')
    panel['date'] = pd.to_datetime(panel['date'])
    fri = friday_only(panel).dropna(subset=['fwd_ret_5d']).sort_values(['date', 'permno']).reset_index(drop=True)

    # equal-weight universe benchmark (gross, Friday-to-Friday)
    ew = fri.groupby('date')['fwd_ret_5d'].mean().rename('ew_universe_return').reset_index()
    ew['n_names'] = fri.groupby('date')['permno'].size().values
    ew_parts.append(ew)

    bundle = joblib.load(NOTEXT / f'walk-{w:03d}' / 'ranker.joblib')
    model, feats = bundle['model'], bundle['feature_names']
    X = pd.DataFrame({c: (fri[c] if c in fri.columns else np.nan) for c in feats})
    y_excess = fri['fwd_ret_5d'] - fri.groupby('date')['fwd_ret_5d'].transform('mean')
    m = evaluate_ranker(model, X, y_excess.values, fri['date'], top_k=TOP_K, entity_ids=fri['permno'])
    wt = next(x for x in WITHTEXT['walks'] if x['walk_id'] == w)
    rows.append({
        'walk': w, 'test_year': year, 'n_test_rows': len(fri),
        'ic_with_text': wt['test_rank_ic_mean'], 'ic_no_text': m['rank_ic_mean'],
        'ic_ir_with_text': wt['test_rank_ic_ir'], 'ic_ir_no_text': m['rank_ic_ir'],
        'decile_bps_with_text': wt['test_decile_spread_bps'], 'decile_bps_no_text': m['decile_spread_bps'],
        'hit_with_text': wt['test_hit_rate'], 'hit_no_text': m['hit_rate'],
        'jaccard_with_text': wt['test_top_k_jaccard'], 'jaccard_no_text': m['top_k_jaccard'],
    })
    print(f"walk {w:2d} ({year}): IC text={wt['test_rank_ic_mean']:+.4f}  no-text={m['rank_ic_mean']:+.4f}  "
          f"decile text={wt['test_decile_spread_bps']:+7.1f} no-text={m['decile_spread_bps']:+7.1f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT_T / 'ranker_ic_with_vs_without_text.csv', index=False)
print('\nmean IC  with text = %.4f   no text = %.4f' % (df.ic_with_text.mean(), df.ic_no_text.mean()))
print('walks IC>0  with text = %d/16   no text = %d/16' % ((df.ic_with_text > 0).sum(), (df.ic_no_text > 0).sum()))
print('mean decile spread bps  with = %.1f  without = %.1f' % (df.decile_bps_with_text.mean(), df.decile_bps_no_text.mean()))
d = df.ic_with_text - df.ic_no_text
print('paired diff IC: mean=%.4f  t=%.2f  (n=16)' % (d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))))
ew_all = pd.concat(ew_parts, ignore_index=True)
ew_all.to_parquet(OUT_D / 'ew_universe_weekly.parquet', index=False)
print('EW universe weeks:', len(ew_all), ew_all.date.min().date(), ew_all.date.max().date())
