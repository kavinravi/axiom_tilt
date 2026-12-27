"""Evaluate frozen policies under daily accounting and delayed close execution.

No model, hyperparameter or checkpoint is selected using these follow-up results.
Historical five-session training and candidate sets are retained explicitly.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch._dynamo  # noqa: F401
import torch
import hashlib
import argparse
import json
import numpy as np
import pandas as pd
from experiments import backtest_full_period as backtest
from src.utils.backtest import compute_strategy_metrics, score_proportional_weights
from src.utils.execution import simulate_daily, weekly_returns, bridge_quote_gaps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/revision/timing"
SEEDS = range(42, 47)


def prepare_inputs(signals_path=None):
    OUT.mkdir(parents=True, exist_ok=True)
    daily = pd.concat([
        pd.read_parquet(ROOT / f"data/processed/crsp_daily/year={y}/part-0.parquet",
                        columns=["permno", "date", "prc", "ret", "dlret", "dlstcd"])
        for y in range(2008, 2025)], ignore_index=True)
    daily["date"] = pd.to_datetime(daily.date)
    if daily.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate daily market record")
    calendar = pd.DatetimeIndex(sorted(daily.date.unique()))
    fridays = np.flatnonzero(calendar.dayofweek == 4)
    trading_dates = calendar[np.unique(np.r_[fridays, np.minimum(fridays + 1, len(calendar)-1)])]
    daily, bridges = bridge_quote_gaps(daily, trading_dates)
    bridges.to_csv(OUT / "quote_bridges.csv", index=False)
    # These partitions were pulled from legacy crsp.dsf and crsp.msedelist.
    # CIZ DlyRet already includes delisting returns and must not be combined again.
    r = daily.ret.to_numpy(dtype=float, na_value=np.nan)
    dl = daily.dlret.to_numpy(dtype=float, na_value=np.nan)
    r = np.where(np.isnan(r) & np.isfinite(dl), 0., r)
    daily["total_return"] = (1 + r) * (1 + np.nan_to_num(dl)) - 1
    daily["terminal"] = daily.dlstcd.notna()
    market = daily.pivot(index="date", columns="permno", values="total_return").sort_index()
    terminal = daily.pivot(index="date", columns="permno", values="terminal").fillna(False)
    signals = []
    for variant, directory in [("text", "rl"), ("notext", "no-text")]:
        for walk in range(1, 17):
            frame = pd.read_parquet(ROOT / f"artifacts/{directory}/walk-{walk:03d}/scoreboard.parquet")
            frame["date"] = pd.to_datetime(frame.date)
            frame = frame[frame.date.dt.year.eq(2008 + walk)].copy()
            signals.append(frame.assign(variant=variant, walk=walk))
    signals = pd.concat(signals, ignore_index=True)
    if signals_path is not None:
        signals = pd.read_parquet(signals_path)
    dates = pd.DatetimeIndex(sorted(signals.date.unique()))
    spans = np.diff(market.index.get_indexer(dates))
    pd.DataFrame(dict(signal_date=dates[:-1], next_signal_date=dates[1:],
                      holding_sessions=spans)).to_csv(OUT / "signal_intervals.csv", index=False)
    signals.to_parquet(OUT / "signals.parquet", index=False)
    market = market.loc[dates[0]:"2024-12-27"]
    benchmark = pd.read_parquet(ROOT / "artifacts/revision/timing/benchmark_daily.parquet")
    for name, identifier in [("IEF", -1), ("SPY", -2), ("RSP", -3)]:
        market[identifier] = benchmark[name].reindex(market.index)
        if market[identifier].isna().any():
            raise ValueError(f"Missing benchmark returns for {name}")
    terminal = terminal.reindex(index=market.index, columns=market.columns, fill_value=False)
    return signals, market, terminal


def policy(cfg, signals):
    backtest.TRAINING_ROOT = ROOT / "artifacts" / cfg["output_subdir"]
    current_walk, choose = None, None
    by_walk = dict(tuple(signals.groupby("walk")))
    def weights(date, cur, prev, last):
        nonlocal current_walk, choose
        walk = int(cur.walk.iloc[0])
        if walk != current_walk:
            choose = backtest.make_ppo_weights_fn(cfg, walk, by_walk[walk])
            current_walk = walk
        return choose(date, cur, prev, last)
    return weights


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output
    torch.set_num_threads(2)
    signals, market, terminal = prepare_inputs(args.signals)
    protocol = dict(
        start=str(market.index[0].date()), end=str(market.index[-1].date()),
        primary_start="2010-01-01", execution_delays=[0, 1], primary_delay=1,
        cost_bps=[5, 10, 20], seeds=list(SEEDS),
        decision="Friday inputs after close; weights fixed at signal time",
        execution="Target weights at delayed close; old holdings earn returns until execution",
        delisting="Legacy RET combined with DLRET once, then proceeds held as cash",
        missing_returns="Fail except one-session stale marks with reconciled next returns, within-week and no possible trades",
        annualization="Calendar-week compounded daily returns; 52 weeks/year",
        scope="Frozen-policy sensitivity, not retraining or clean prospective evaluation",
        training="Historical five-session rewards retained; no retraining",
        candidates="Historical eligibility" if args.signals is None else "Frozen rankers without future-label eligibility",
        code_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                     for p in ["src/utils/execution.py", "experiments/execution_timing.py"]})
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    rows, weekly = [], []
    for delay in [0, 1]:
        jobs = []
        for variant in ["text", "notext"]:
            sb = signals[signals.variant.eq(variant)]
            jobs += [(f"Score-Prop-{variant}", None, sb,
                      lambda d,c,p,r: score_proportional_weights(c.score.to_numpy(), 1.)),
                     (f"EW-{variant}", None, sb, lambda d,c,p,r: np.full(len(c), 1/len(c)))]
        sb = signals[signals.variant.eq("text")]
        bond = sb.drop_duplicates("date").assign(permno=-1, score=-np.inf)
        mix = pd.concat([sb, bond], ignore_index=True)
        jobs.append(("60/40-IEF-text", None, mix,
                     lambda d,c,p,r: np.where(c.permno.eq(-1), .4, .6/30)))
        for name, identifier in [("SPY", -2), ("RSP", -3)]:
            one = pd.DataFrame(dict(date=[market.index[0]], permno=[identifier], score=[0.]))
            jobs.append((name, None, one, lambda *args: [1.]))
        for variant in ["text", "notext"]:
            for seed in SEEDS:
                cfg = json.loads((ROOT/f"experiments/configs/revision/{variant}_seed{seed}.json").read_text())
                sb = signals[signals.variant.eq(variant)]
                jobs.append((f"PPO-{variant}", seed, sb, cfg))
        for name, seed, sb, choose in jobs:
            if isinstance(choose, dict):
                choose = policy(choose, sb)
            daily, orders = simulate_daily(market, sb, choose, delay=delay, delisted=terminal)
            tag = f"{name}_seed{seed}" if seed is not None else name
            tag = tag.replace("/", "-")
            daily.to_parquet(OUT/f"daily_lag{delay}_{tag}.parquet", index=False)
            orders.to_csv(OUT/f"orders_lag{delay}_{tag}.csv", index=False)
            for cost in [5., 10., 20.]:
                week = weekly_returns(daily[daily.date.ge("2010-01-01")], cost)
                result = compute_strategy_metrics(week.return_net, np.zeros(len(week)), cost_bps=0)
                result["avg_turnover"] = float(week.turnover.mean())
                result["total_return_gross"] = float(np.prod(1+week.return_gross)-1)
                rows.append(dict(strategy=name, seed=seed, delay=delay, cost_bps=cost,
                                 n_weeks=len(week), **result))
                weekly.append(week.reset_index().assign(strategy=name, seed=seed,
                                                        delay=delay, cost_bps=cost))
            print(f"Completed lag={delay} {tag}", flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"per_seed_metrics.csv", index=False)
    week = pd.concat(weekly, ignore_index=True)
    week.to_parquet(OUT/"weekly.parquet", index=False)
    from paper.scripts.timing_stats import summarize
    summary = summarize(week, OUT)
    (OUT/"status.json").write_text(json.dumps(dict(status="complete"))+"\n")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
