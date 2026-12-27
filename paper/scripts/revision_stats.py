"""Matched-seed metrics and paired seed/time block bootstrap for the corrected runs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from src.utils.backtest import compute_strategy_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/revision'
SEEDS = range(42, 47)


def sharpe(x):
    return np.mean(x, axis=-1) / np.std(x, axis=-1, ddof=1) * np.sqrt(52)


def block_indices(n, rng, mean_length=8):
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < 1 / mean_length else (idx[t-1] + 1) % n
    return idx


def paired(a, b, draws=5000):
    """Mean of per-run Sharpe differences, never Sharpe of blended returns."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    a, b = np.broadcast_arrays(a, b)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    rng = np.random.default_rng(7)
    estimate = float(np.mean(sharpe(a) - sharpe(b)))
    differences = np.empty(draws)
    for i in range(draws):
        dates = block_indices(a.shape[1], rng)
        seeds = rng.integers(a.shape[0], size=a.shape[0])
        differences[i] = np.mean(sharpe(a[seeds][:, dates]) - sharpe(b[seeds][:, dates]))
    # Center the bootstrap distribution at the null for a two-sided approximate test.
    p = (1 + np.sum(np.abs(differences - estimate) >= abs(estimate))) / (draws + 1)
    lo, hi = np.quantile(differences, [.025, .975])
    return dict(delta_sharpe=estimate, ci_lo=lo, ci_hi=hi, p_value=float(p))


def holm(p):
    p = np.asarray(p); order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty(len(p)); result[order] = adjusted
    return result


def main():
    baseline = pd.read_parquet(OUT / 'baseline_weekly.parquet')
    rows, arrays = [], {}
    dates = None
    for variant in ['text', 'notext']:
        returns = []
        for seed in SEEDS:
            name = f'{variant}_seed{seed}'
            frame = pd.read_parquet(OUT / f'backtests/weekly_{name}.parquet').set_index('date').sort_index()
            frame = frame[frame.index.year >= 2010]
            if dates is None:
                dates = frame.index
            assert frame.index.equals(dates), 'Mismatched dates'
            assert set(frame.index.year) == set(range(2010, 2025)), 'Incomplete backtest'
            net = frame.ppo_return_gross - .0005 * frame.ppo_turnover
            returns.append(net.to_numpy())
            rows.append(dict(strategy=f'PPO-{variant}', seed=seed,
                **compute_strategy_metrics(frame.ppo_return_gross, frame.ppo_turnover)))
        arrays[f'PPO-{variant}'] = np.asarray(returns)
    for name, group in baseline.groupby('strategy'):
        group = group.set_index('date').reindex(dates)
        assert not group[['return_gross', 'turnover']].isna().any().any()
        arrays[name] = (group.return_gross - .0005 * group.turnover).to_numpy()[None, :]
        rows.append(dict(strategy=name, seed=np.nan,
            **compute_strategy_metrics(group.return_gross, group.turnover)))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / 'per_seed_metrics.csv', index=False)
    summary = per_seed.groupby('strategy').agg(sharpe_mean=('sharpe', 'mean'),
        sharpe_sd=('sharpe', 'std'), annualized_return=('annualized_return', 'mean'),
        avg_turnover=('avg_turnover', 'mean'))
    summary.to_csv(OUT / 'summary.csv')
    pairs = [('PPO-text', 'Score-Prop-text'), ('PPO-notext', 'Score-Prop-notext'),
             ('PPO-text', 'PPO-notext'), ('Score-Prop-text', 'Score-Prop-notext'),
             ('EW-text', 'EW-notext')]
    comparisons = pd.DataFrame([dict(comparison=f'{a} minus {b}', **paired(arrays[a], arrays[b]))
                                for a, b in pairs])
    comparisons['p_holm'] = holm(comparisons.p_value)
    comparisons.to_csv(OUT / 'paired.csv', index=False)
    labels = {
        'PPO-text': 'PPO, text',
        'Score-Prop-text': 'Score-Prop, text',
        'EW-text': 'EW-Top30, text',
        'PPO-notext': 'PPO, no text',
        'Score-Prop-notext': 'Score-Prop, no text',
        'EW-notext': 'EW-Top30, no text',
        'EW-Universe': 'EW-Universe',
        '60/40-IEF-text': '60/40, text EW-Top30 + IEF',
        'SPY': 'SPY',
        'RSP': 'RSP',
    }
    tex = [r'\begin{table}[ht]\centering\small',
           r'\caption{Portfolio performance, 2010--2024, at 5 bps per dollar traded. PPO Sharpe values are means $\pm$ sample standard deviations across five seeds; CAGR and turnover are means. Turnover is purchases plus sales divided by pretrade equity, averaged over evaluation dates. ETF comparisons are descriptive because dividend-adjustment provenance is unverified.}',
           r'\label{tab:portfolio}',
           r'\begin{tabular}{lrrr}\toprule Strategy & Sharpe & CAGR & Turnover \\ \midrule']
    for name, label in labels.items():
        row = summary.loc[name]
        sr = f'{row.sharpe_mean:.3f}'
        if np.isfinite(row.sharpe_sd): sr += f' $\\pm$ {row.sharpe_sd:.3f}'
        tex.append(f'{label} & {sr} & {100*row.annualized_return:.1f}\\% & {row.avg_turnover:.3f} \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table}',
            r'\begin{table}[ht]\centering\small',
            r'\caption{Paired Sharpe differences with pointwise 95\% percentile intervals from 5,000 stationary bootstrap draws, using a mean block length of eight weeks. Matched seeds are resampled together. Holm adjustment covers the five comparisons.}',
            r'\label{tab:paired}',
            r'\begin{tabular}{lrrr}\toprule Comparison & $\Delta$ Sharpe & 95\% CI & Adjusted $p$ \\ \midrule']
    pair_labels = [
        r'PPO $-$ Score-Prop, text',
        r'PPO $-$ Score-Prop, no text',
        r'PPO, text $-$ no text',
        r'Score-Prop, text $-$ no text',
        r'EW-Top30, text $-$ no text',
    ]
    for label, row in zip(pair_labels, comparisons.itertuples(), strict=True):
        tex.append(f'{label} & {row.delta_sharpe:+.3f} & [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}] & {row.p_holm:.3f} \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    (OUT / 'legacy_tables.tex').write_text('\n'.join(tex)+'\n')
    print(summary.to_string());print(comparisons.to_string(index=False))


if __name__ == '__main__':
    main()
