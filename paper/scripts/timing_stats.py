"""Regenerate daily-execution summaries and manuscript tables from aggregate returns."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import numpy as np
import pandas as pd
from src.utils.backtest import compute_strategy_metrics
from paper.scripts.revision_stats import paired, holm

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "artifacts/revision/timing/available_candidates"


def summarize(week, out, write_tables=False):
    rows = []
    for (delay, cost, name, seed), group in week.groupby(["delay", "cost_bps", "strategy", "seed"], dropna=False):
        assert group.date.is_unique and group.return_net.notna().all()
        result = compute_strategy_metrics(group.return_net, np.zeros(len(group)), cost_bps=0)
        result["avg_turnover"] = float(group.turnover.mean())
        result["total_return_gross"] = float(np.prod(1 + group.return_gross) - 1)
        rows.append(dict(strategy=name, seed=seed, delay=delay, cost_bps=cost, n_weeks=len(group), **result))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "per_seed_metrics.csv", index=False)
    summary = metrics.groupby(["delay", "cost_bps", "strategy"]).agg(
        sharpe_mean=("sharpe", "mean"), sharpe_sd=("sharpe", "std"),
        annualized_return=("annualized_return", "mean"), avg_turnover=("avg_turnover", "mean"))
    summary.to_csv(out/"summary.csv")
    comparisons = []
    for delay in [0, 1]:
        part = week[week.delay.eq(delay) & week.cost_bps.eq(5)]
        arrays = {}
        dates = None
        for name, group in part.groupby("strategy"):
            matrix = group.assign(seed=group.seed.fillna(-1)).pivot(index="date",columns="seed",values="return_net")
            if dates is None: dates=matrix.index
            assert matrix.index.equals(dates) and matrix.notna().all().all()
            arrays[name] = matrix.to_numpy().T
        pairs = [("PPO-text", "Score-Prop-text"), ("PPO-notext", "Score-Prop-notext"),
                 ("PPO-text", "PPO-notext"), ("Score-Prop-text", "Score-Prop-notext"),
                 ("EW-text", "EW-notext")]
        group = [dict(delay=delay, comparison=f"{a} minus {b}", **paired(arrays[a], arrays[b]))
                 for a,b in pairs]
        for row, adjusted in zip(group, holm([r["p_value"] for r in group]), strict=True):
            row["p_holm"] = adjusted
        comparisons += group
    pd.DataFrame(comparisons).to_csv(out/"paired.csv", index=False)
    if not write_tables:
        return summary
    primary = summary.loc[(1, 5.)]
    primary_pairs = pd.DataFrame(comparisons).query("delay == 1")
    labels = {
        'PPO-text': 'PPO, text',
        'Score-Prop-text': 'Score-Prop, text',
        'EW-text': 'EW-Top30, text',
        'PPO-notext': 'PPO, no text',
        'Score-Prop-notext': 'Score-Prop, no text',
        'EW-notext': 'EW-Top30, no text',
        '60/40-IEF-text': '60/40, text EW-Top30 + IEF',
        'SPY': 'SPY',
        'RSP': 'RSP',
    }
    tex = [r'\begin{table}[ht]\centering\small',
           r'\caption{Portfolio results for 2010--2024 at 5 bps per dollar traded, with orders executed at the close of the next session. PPO Sharpe entries give the mean $\pm$ sample standard deviation over five seeds; CAGR and turnover are seed means. Weekly turnover counts purchases and sales relative to pretrade equity. ETF returns use adjusted closes.}',
           r'\label{tab:portfolio}',
           r'\begin{tabular}{lrrr}\toprule Strategy & Sharpe & CAGR & Turnover \\ \midrule']
    for name, label in labels.items():
        row = primary.loc[name]
        sr = f'{row.sharpe_mean:.3f}'
        if np.isfinite(row.sharpe_sd): sr += f' $\\pm$ {row.sharpe_sd:.3f}'
        tex.append(f'{label} & {sr} & {100*row.annualized_return:.1f}\\% & {row.avg_turnover:.3f} \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table}',
            r'\begin{table}[ht]\centering\small',
            r'\caption{Paired Sharpe differences and pointwise 95\% percentile intervals. The stationary bootstrap uses 5,000 draws, eight-week mean blocks, and matched seed resampling. Reported $p$-values apply Holm adjustment to these five comparisons.}',
            r'\label{tab:paired}',
            r'\begin{tabular}{lrrr}\toprule Comparison & $\Delta$ Sharpe & 95\% CI & Adjusted $p$ \\ \midrule']
    pair_labels = [
        r'PPO $-$ Score-Prop, text',
        r'PPO $-$ Score-Prop, no text',
        r'PPO, text $-$ no text',
        r'Score-Prop, text $-$ no text',
        r'EW-Top30, text $-$ no text',
    ]
    for label, row in zip(pair_labels, primary_pairs.itertuples(), strict=True):
        tex.append(f'{label} & {row.delta_sharpe:+.3f} & [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}] & {row.p_holm:.3f} \\\\')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    (ROOT / 'paper/sections/revision_tables.tex').write_text('\n'.join(tex)+'\n')

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    out = args.output or args.input
    out.mkdir(parents=True, exist_ok=True)
    summarize(pd.read_parquet(args.input / "weekly.parquet"), out, args.tables)


if __name__ == "__main__":
    main()
