"""Retrieve explicit adjusted closes and verify the historical ETF cache."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/revision/timing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public source files")
    args = parser.parse_args()
    source = OUT / "benchmark_source"
    source.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(ROOT / "paper/data/etf_daily_adjclose.parquet")
    old["SPY"] = pd.read_parquet(ROOT / "paper/data/spy_daily.parquet")["close"]
    rows, returns, receipts = [], {}, []
    for ticker in ["SPY", "RSP", "IEF"]:
        path = source / f"{ticker}.json"
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
               "?period1=1199145600&period2=1738368000&interval=1d&events=div,splits")
        if not path.exists():
            if not args.download:
                raise FileNotFoundError(f"Missing {path.name}; use --download")
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        chart = json.loads(path.read_text())["chart"]
        assert chart["error"] is None and len(chart["result"]) == 1
        data = chart["result"][0]
        assert data["meta"]["symbol"] == ticker
        dates = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
        prices = pd.Series(data["indicators"]["adjclose"][0]["adjclose"], index=dates)
        assert prices.index.is_unique and prices.notna().all() and prices.gt(0).all()
        daily = prices.pct_change(fill_method=None)
        comparison = pd.concat([old[ticker].pct_change(fill_method=None), daily], axis=1).dropna()
        difference = abs(comparison.iloc[:, 0] - comparison.iloc[:, 1])
        assert len(comparison) > 3500 and difference.max() < 1e-5, ticker
        rows.append(dict(ticker=ticker, n_comparison_days=len(comparison),
                         max_return_difference=difference.max(), mean_return_difference=difference.mean(),
                         split_count=len(data.get("events", {}).get("splits", {})),
                         dividend_count=len(data.get("events", {}).get("dividends", {}))))
        receipts.append(dict(ticker=ticker, url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             cached_file_time_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()))
        returns[ticker] = daily
    pd.DataFrame(returns).rename_axis("date").to_parquet(OUT / "benchmark_daily.parquet")
    pd.DataFrame(rows).to_csv(OUT / "benchmark_audit.csv", index=False)
    (OUT / "benchmark_sources.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
