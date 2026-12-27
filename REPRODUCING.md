# Reproducing the evaluation

The source package includes the aggregate portfolio returns needed to reproduce
the reported statistics. Raw CRSP and Sharadar records require licenses and are
excluded. Historical model checkpoints are identified by hashes, but are not
included in this package. No hosted checkpoint download is currently provided.

## Recompute the manuscript tables

Use Python 3.12.3 from the package root:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-analysis.txt
.venv/bin/python paper/scripts/timing_stats.py --tables
```

This reads `artifacts/revision/timing/available_candidates/weekly.parquet` and
regenerates `per_seed_metrics.csv`, `summary.csv`, `paired.csv`, and
`paper/sections/revision_tables.tex`. It needs no credentials, GPU, trained model,
or individual-security data. Bootstrap draws use a fixed seed. The inputs contain
individual PPO seeds, not ensemble returns. Expect a few minutes on a CPU.

`source_hashes.json` lists every package file and its SHA-256, excluding itself.
`artifacts/revision/environment.json` records the evaluation environment.
The original fixed-label statistics are preserved under `artifacts/revision/`;
`paper/scripts/revision_stats.py` now writes `legacy_tables.tex` there and cannot
overwrite the current manuscript tables.

## Replay the saved policies

Install `requirements-reproduction.txt`. `checkpoint_manifest.json` identifies
the original encoder, PCA, rankers, PPO policies, matching normalization files,
and scoreboards. Restore those artifacts at their recorded relative paths.
Hashes establish identity; they do not supply the missing files.

Required inputs are year-partitioned Parquet datasets:

| Path | Required contents |
| --- | --- |
| `data/processed/crsp_daily/year=YYYY/part-0.parquet` | 2008–2024, `date, permno, prc, ret, dlret, dlstcd` from legacy CRSP DSF and MSEDELIST |
| `data/processed/training_panel/year=YYYY/part-0.parquet` | 2009–2024 structured features, filing metadata, historical forward labels |
| `data/processed/finbert_stockday_embed/year=YYYY/*.parquet` | `date, permno, vec`, with 768-dimensional vectors |
| `artifacts/rl/walk-NNN/scoreboard.parquet` | Historical text top-30 scores and allocator features |
| `artifacts/no-text/walk-NNN/scoreboard.parquet` | Corresponding no-text scoreboards |

The legacy daily return and delisting return are combined once. Do not substitute
CIZ `DlyRet` into this schema because CIZ already includes delisting returns.

```sh
python experiments/audit_benchmarks.py --download
python experiments/execution_timing.py
python experiments/audit_candidate_availability.py
python experiments/execution_timing.py \
  --signals artifacts/revision/timing/signals_available.parquet \
  --output artifacts/revision/timing/available_candidates
python paper/scripts/timing_stats.py --tables
```

The first replay retains historical candidates for comparison. The second removes
the future-label eligibility requirement in 2010–2024 and requires a valid quote
at the signal date. It verifies reproduced scores before changing candidates.
The current walk-1 text ranker does not reproduce cached 2009 scores, so that
excluded warm-up year retains its original candidates. This is a known limitation
of exact upstream reproduction. All later affected dates pass the score check.

Daily holdings persist between signals and across years. The primary rule fixes
weights after Friday inputs arrive and executes at the next trading session's
close. Existing holdings earn execution-day returns. Costs apply to purchases and
sales at execution. Delisting proceeds become cash. Five isolated missing quotes
can be valued at the previous close because the following recorded return
reconciles the price change, both endpoints are within one reporting week, and no
order can execute in the gap. The audit records these cases. Other unknown held
returns stop evaluation. Daily interim marks in these gaps are not observed prices.

The primary sample includes actual trading dates from 2010-01-01 through
2024-12-27, compounded into calendar weeks. Same-close execution is a timing
diagnostic. Costs of 10 and 20 bps reuse the same policies and positions.

## Rebuild upstream data and models

This procedure regenerates the pipeline. It cannot recreate the original encoder
training membership or guarantee identical results from revised vendor histories.
Keep the supplied aggregate outputs in a separate copy before retraining.

Create `.env` with your own `SEC_USER_AGENT`, `WRDS_USERNAME`, and
`NASDAQ_DATA_LINK_API_KEY`. Configure WRDS authentication through its client.
Never place credentials in a shared archive.

Run these ingestion modules in order:

```sh
python -m src.data.build_universe
python -m src.data.ingest_wrds --all
python -m src.data.ingest_sharadar
python -m src.data.ingest_filings
python -m src.data.clean_filings
python -m src.data.ingest_macro
python -m src.data.build_panel
```

Then execute notebooks 02, 03, 04, 05, 06, `07_build_text_scoreboards`, and
`09_no_text_ranker` in order. Install the project with `pip install -e .` so the
notebooks can import `src`. Notebook 02 expects the original encoder at
`artifacts/finbert-mlm`. Notebook 04 defaults to observed embeddings, not synthetic
data. The two preprocessing-only notebooks build scoreboards without launching
obsolete PPO training code.

Notebook 01 is an optional new encoder training run. It uses a filing-disjoint
split and writes `artifacts/finbert-mlm-by-filing`, preserving the old checkpoint.
To evaluate that new model, change notebook 02's `MODEL_DIR`, regenerate all
downstream artifacts in a separate workspace, and treat the output as a new
experiment. The original encoder's training membership and cutoff are unknown;
the base encoder also contains later financial documents. This package does not
establish a prospectively available text model.

`python experiments/run_revision.py` trains five seeds in both text conditions
over sixteen walks, with one million steps per walk. It reuses the historical
five-observation training reward and runs two jobs concurrently on CPU. The
completed run took about six hours on the original workstation. A GPU is useful
for encoder training and embeddings, but is not needed for the PPO replay.
Run the timing commands above afterward. No configuration is selected using the
timing results. Current validation commands are `pytest -q` and the table command
above. The historical training notebooks 07–10 are excluded from the review ZIP.

## Build the paper and package

From `paper/`, run `tectonic -X compile main.tex` for the TMLR review PDF and
`tectonic -X compile preprint.tex` for the circulation PDF. Both use the same prose.
In the maintainer workspace, `python paper/scripts/build_reproduction.py` creates
`artifacts/revision/anonymous_code.zip` and an extracted `anonymous_repo/` copy.
It strips notebook outputs and metadata, checks for known identifying strings,
and includes no Git history, credentials, raw licensed data, or model binaries.
It does not upload or publish anything. The packaging script itself is excluded
because its identity-check patterns contain author names.
