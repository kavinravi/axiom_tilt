"""Remove future-label eligibility from frozen-ranker test-time candidate selection."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from src.utils.ranker import project_text_to_pca, load_walk_pca
from src.utils.rl_env import build_scoreboard_from_scored_panel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"artifacts/revision/timing"


def main():
    original = pd.read_parquet(OUT/"signals.parquet")
    repaired, records = [], []
    # The current walk-1 text ranker does not reproduce its cached 2009 scores.
    # Retain that excluded warm-up year; audit only the 2010--2024 reporting sample.
    repaired.append(original[original.walk.eq(1)])
    for year in range(2010, 2025):
        walk = year-2008
        frame = pd.read_parquet(ROOT/f"data/processed/training_panel/year={year}/part-0.parquet")
        frame = frame[frame.date.isin(original.date.unique())].copy()
        quotes = pd.read_parquet(ROOT/f"data/processed/crsp_daily/year={year}/part-0.parquet",
                                 columns=["date", "permno", "prc", "dlstcd"])
        tradable = quotes[quotes.prc.notna() & quotes.prc.ne(0) & quotes.dlstcd.isna()]
        # Only dates with excluded labels can differ; other cached scores are retained.
        dates = frame.loc[frame.fwd_ret_5d.isna(), "date"].unique()
        for variant, filename in [("text", f"ranker/walk-{walk:03d}/model.joblib"),
                                  ("notext", f"no-text/walk-{walk:03d}/ranker.joblib")]:
            prior = original[original.variant.eq(variant) & original.walk.eq(walk)]
            if len(dates) == 0:
                repaired.append(prior)
                continue
            pool = frame[frame.date.isin(dates)].copy()
            pool = pool.merge(tradable[["date", "permno"]], on=["date", "permno"], how="inner")
            if variant=="text":
                chunks = [pd.read_parquet(p, columns=["permno","date","vec"],
                                         filters=[("date","in",list(pd.to_datetime(dates)))])
                          for p in sorted((ROOT/f"data/processed/finbert_stockday_embed/year={year}").glob("*.parquet"))]
                embed = pd.concat(chunks,ignore_index=True)
                pca, _ = load_walk_pca(walk)
                pool = pool.merge(project_text_to_pca(embed,pca),on=["permno","date"],how="inner")
            bundle = joblib.load(ROOT/"artifacts"/filename)
            features = bundle["feature_names"]
            x = pd.DataFrame({c: pool[c] if c in pool else np.nan for c in features})
            pool["score"] = bundle["model"].predict(x, num_threads=2)
            # Preserve historical tie order; change only the future-label filter.
            new = build_scoreboard_from_scored_panel(pool,top_k=30)
            new["variant"], new["walk"] = variant, walk
            for date, group in new.groupby("date"):
                old = prior[prior.date.eq(date)]
                common = old.merge(group,on="permno",suffixes=("_old","_new"))
                if len(common) and not np.allclose(common.score_old, common.score_new,atol=1e-7):
                    raise ValueError(f"Frozen ranker scores differ at {date} {variant}")
                records.append(dict(date=date,variant=variant,walk=walk,
                    candidates_added=len(set(group.permno)-set(old.permno)),
                    missing_future_labels=int(group.fwd_ret_5d.isna().sum())))
            repaired.append(pd.concat([prior[~prior.date.isin(dates)],new],ignore_index=True))
        print(f"Audited {year}",flush=True)
    result=pd.concat(repaired,ignore_index=True)
    result.to_parquet(OUT/"signals_available.parquet",index=False)
    audit=pd.DataFrame(records)
    audit.to_csv(OUT/"candidate_changes.csv",index=False)
    print(audit.groupby("variant")[["candidates_added","missing_future_labels"]].sum())


if __name__=="__main__":
    main()
