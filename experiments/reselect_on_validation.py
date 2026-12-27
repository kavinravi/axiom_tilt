"""Re-score every saved autoresearch configuration on the walk-1 VALIDATION year (2008)
instead of the test year (2009) that the original search used.

For each experiments/runs/<exp_id>/ with best_model.zip + vec_normalize.pkl and a matching
experiments/configs/<exp_id>.json: deterministic playthrough of 2008 on the walk-1
scoreboard, Sharpe vs Score-Prop on the same dates. Joins the 2009 test excess Sharpe from
experiments/results.tsv so we can see whether selecting on validation would have picked the
same configuration, and how well validation rank predicts test rank.

Writes paper/tables/reselect_on_validation.csv.

usage: python experiments/reselect_on_validation.py
"""
from __future__ import annotations

raise RuntimeError("Historical evaluation entry point: use experiments/run_revision.py and paper/scripts/revision_stats.py; legacy artifacts use invalid positional turnover.")

# torch 2.13 + tensorboard: importing torch.utils.tensorboard (which SB3 does) before
# torch._dynamo segfaults at optimizer construction. Import dynamo first.
import torch._dynamo  # noqa: F401,E402
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.io import repo_root
from src.utils.rl_env import PortfolioEnv, project_to_simplex
from src.utils.backtest import compute_strategy_metrics, equal_weight_weights, score_proportional_weights

ROOT = repo_root(); RUNS = ROOT / 'experiments/runs'; CFGS = ROOT / 'experiments/configs'
TOP_K = 30
sb = pd.read_parquet(ROOT / 'artifacts/rl/walk-001/scoreboard.parquet'); sb['date'] = pd.to_datetime(sb['date'])
results = pd.read_csv(ROOT / 'experiments/results.tsv', sep='\t').drop_duplicates('exp_id', keep='last').set_index('exp_id')


def env_kwargs(cfg, scoreboard):
    return dict(scoreboard=scoreboard, top_k=TOP_K, episode_length=cfg['episode_length'], cost_bps=cfg['cost_bps'],
                max_weight=cfg['max_weight'], reward_type=cfg['reward_type'], sharpe_window=cfg.get('sharpe_window', 8),
                downside_lambda=cfg.get('downside_lambda', 5.0), action_high=cfg['action_high'],
                score_bias=cfg.get('score_bias', 0.0), baseline_anchor=cfg.get('baseline_anchor', False),
                baseline_type=cfg.get('baseline_type', 'score'), tilt_scale=cfg.get('tilt_scale', 1.0),
                include_portfolio_state=cfg.get('include_portfolio_state', False), history_len=cfg.get('history_len', 4))


def playthrough(cfg, run_dir, year):
    sub = sb[(sb.date >= f'{year}-01-01') & (sb.date <= f'{year}-12-31')].reset_index(drop=True)
    by = {d: g.reset_index(drop=True) for d, g in sub.groupby('date')}; dates = sorted(by)
    kw = env_kwargs(cfg, sub)
    model = {'PPO': PPO, 'SAC': SAC}[cfg['algo'].upper()].load(run_dir / 'best_model.zip', device='cpu')
    vec = VecNormalize.load(str(run_dir / 'vec_normalize.pkl'), DummyVecEnv([lambda: Monitor(PortfolioEnv(**kw))]))
    vec.training = False; vec.norm_reward = False
    out = {}
    for name in ('ppo', 'sp'):
        prev = equal_weight_weights(TOP_K); last = 0.0; rets, turn = [], []
        for d in dates:
            cur = by[d]; scores = cur['score'].to_numpy(np.float32)[:TOP_K]
            if name == 'sp':
                w = score_proportional_weights(scores, max_weight=cfg['max_weight'])
            else:
                tmp = PortfolioEnv(**kw); tmp.reset(seed=0)
                tmp._idx = tmp._dates.tolist().index(d); tmp._weights = np.asarray(prev, np.float32); tmp._last_return = last
                a, _ = model.predict(vec.normalize_obs(tmp._build_obs()), deterministic=True)
                if cfg.get('score_bias', 0.0) > 0: a = np.asarray(a, np.float32) + cfg['score_bias'] * scores
                if cfg.get('baseline_anchor', False):
                    sig = np.log(np.maximum(cur['mcap'].to_numpy(np.float32)[:TOP_K], 1e-8)) if cfg.get('baseline_type', 'score') == 'mcap' else scores
                    bw = project_to_simplex(sig, max_weight=cfg['max_weight'])
                    w = project_to_simplex(np.log(bw + 1e-8) + cfg.get('tilt_scale', 1.0) * np.asarray(a, np.float32), max_weight=cfg['max_weight'])
                else:
                    w = project_to_simplex(np.asarray(a, np.float64), max_weight=cfg['max_weight'])
            rs = np.nan_to_num(cur['fwd_ret_5d'].to_numpy(np.float32)[:TOP_K], nan=0.0)
            r = float(w @ rs); t = float(np.abs(w - prev).sum()); rets.append(r); turn.append(t); prev = w; last = r
        out[name] = compute_strategy_metrics(np.array(rets), np.array(turn), cost_bps=cfg['cost_bps'])
    return out


rows = []
for run_dir in sorted(RUNS.iterdir()):
    cfg_path = CFGS / f'{run_dir.name}.json'
    if not (run_dir / 'best_model.zip').exists() or not cfg_path.exists():
        continue
    cfg = json.loads(cfg_path.read_text())
    try:
        val = playthrough(cfg, run_dir, 2008)
    except Exception as e:  # noqa: BLE001
        print(f'{run_dir.name}: FAILED ({e})'); continue
    row = dict(exp_id=run_dir.name, val_ppo_sharpe=val['ppo']['sharpe'], val_sp_sharpe=val['sp']['sharpe'],
               val_excess_sharpe=val['ppo']['sharpe'] - val['sp']['sharpe'], val_ppo_annret=val['ppo']['annualized_return'],
               val_turnover=val['ppo']['avg_turnover'])
    if run_dir.name in results.index:
        row['test_excess_sharpe'] = float(results.loc[run_dir.name, 'excess_sharpe'])
        row['test_ppo_sharpe'] = float(results.loc[run_dir.name, 'ppo_sharpe'])
    rows.append(row)
    print(f"{run_dir.name:<36} val excess={row['val_excess_sharpe']:+.3f}  test excess={row.get('test_excess_sharpe', float('nan')):+.3f}", flush=True)

df = pd.DataFrame(rows).sort_values('val_excess_sharpe', ascending=False)
out = ROOT / 'paper/tables/reselect_on_validation.csv'; df.to_csv(out, index=False)
print('\n', df.to_string(index=False, float_format=lambda x: f'{x:+.3f}'))
both = df.dropna(subset=['test_excess_sharpe'])
rho, p = spearmanr(both.val_excess_sharpe, both.test_excess_sharpe)
print(f'\nSpearman(val excess, test excess) over {len(both)} configs: rho={rho:.3f} p={p:.3f}')
print('validation-best config:', df.iloc[0].exp_id, ' | test-best config:', both.sort_values('test_excess_sharpe').iloc[-1].exp_id)
print('wrote', out)
