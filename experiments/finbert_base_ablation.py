"""FinBERT continued-pretraining ablation, walk 1 only.

Rebuilds the text branch of the pipeline with the BASE checkpoint
(yiyanghkust/finbert-pretrain) instead of artifacts/finbert-mlm, for the filings and
panel years walk 1 needs (2000-2009), then trains the walk-1 ranker on it. The RL stage is
run afterwards with experiments/run_all_walks.py + backtest_full_period.py using
experiments/configs/038_finbert_base_walk1.json (scoreboard_root = finbert_base/rl).

Stages (each resumable, skipped when its output exists):
  extract    data/interim/edgar_text_v2.tar.zst -> data/interim/edgar_text_v2/
  embed      base-FinBERT document embeddings for filings dated <= 2009-12-31
             -> data/processed/finbert_base_doc_embed/year=YYYY/part-0.parquet
  aggregate  stock-day vectors (30-day window, 14-day half-life, ffill), 2000-2009
             -> data/processed/finbert_base_stockday_embed/year=YYYY/part-permno-*.parquet
  pca        PCA(79) fit on 2002-2007 -> artifacts/finbert_base/pca-text/walk-001/pca.joblib
  ranker     walk-1 ranker, 15-trial Optuna on 2008 val NDCG@30, test on 2009
             -> artifacts/finbert_base/ranker/walk-001/{model.joblib,summary.json}
  scoreboard top-30 per Friday 2002-2009 -> artifacts/finbert_base/rl/walk-001/scoreboard.parquet
  compare    ranker metrics side by side with the continued-pretrained and no-text walk-1
             rankers -> paper/tables/finbert_ablation_ranker.csv

usage: python experiments/finbert_base_ablation.py [stage ...]   (default: all stages)
"""
from __future__ import annotations
import torch._dynamo  # noqa: F401  (see run_all_walks.py: must precede SB3/tensorboard imports)
import json, subprocess, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
import torch
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.ranker import (assemble_walk_features, build_ranker, compute_excess_return_buckets,  # noqa: E402
                              drop_zero_info_columns, evaluate_ranker, friday_only, load_walk_pca, project_text_to_pca)
from src.utils.pca import assemble_training_matrix  # noqa: E402
from src.utils.rl_env import build_scoreboard_from_scored_panel  # noqa: E402

BASE_MODEL = 'yiyanghkust/finbert-pretrain'
TAR = ROOT / 'data/interim/edgar_text_v2.tar.zst'
TEXT_DIR = ROOT / 'data/interim/edgar_text_v2'
INDEX = ROOT / 'data/processed/edgar_index.parquet'
PANEL_DIR = ROOT / 'data/processed/panel'
TRAIN_PANEL_DIR = ROOT / 'data/processed/training_panel'
UNIVERSE_IDS = ROOT / 'data/processed/universe_ids.parquet'
DOC_OUT = ROOT / 'data/processed/finbert_base_doc_embed'
SD_OUT = ROOT / 'data/processed/finbert_base_stockday_embed'
ART = ROOT / 'artifacts/finbert_base'
LAST_YEAR = 2009
N_PCA = 79                 # locked value from the continued-pretrained pipeline, for comparability
WINDOW_DAYS, HALFLIFE = 30, 14.0
CHUNK_LEN, STRIDE, CHUNK_BATCH = 512, 64, 64
TOP_K, N_BUCKETS, N_TRIALS, SEED = 30, 32, 15, 42


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}')


# ------------------------------------------------------------------ extract
def stage_extract():
    if TEXT_DIR.exists() and any(TEXT_DIR.iterdir()):
        log(f'extract: {TEXT_DIR} exists, skipping'); return
    assert TAR.exists(), f'missing {TAR}'
    log('extract: listing archive head')
    head = subprocess.run(['tar', '-I', 'unzstd', '-tf', str(TAR)], capture_output=True, text=True, timeout=600)
    first = head.stdout.splitlines()[:3]; log(f'  first entries: {first}')
    log('extract: unpacking (53 GB uncompressed)')
    subprocess.run(['tar', '-I', 'unzstd', '-xf', str(TAR), '-C', str(TAR.parent)], check=True)
    if not TEXT_DIR.exists():  # archive may have a different top-level name
        cands = [p for p in TAR.parent.iterdir() if p.is_dir() and 'edgar_text' in p.name]
        log(f'  extracted dirs: {cands}')
        assert cands, 'could not find extracted text dir'
        cands[0].rename(TEXT_DIR)
    log('extract: done')


# ------------------------------------------------------------------ embed
def stage_embed():
    from transformers import AutoTokenizer
    idx = pd.read_parquet(INDEX)
    idx['filing_date'] = pd.to_datetime(idx['filing_date'])
    idx = idx[idx['filing_date'].dt.year <= LAST_YEAR].copy()
    idx['clean_path'] = [TEXT_DIR / cik / f'{acc}.txt' for cik, acc in zip(idx['cik'], idx['accession'])]
    idx['exists'] = [p.exists() for p in idx['clean_path']]
    work = idx[idx['exists']].copy(); work['year'] = work['filing_date'].dt.year
    log(f'embed: {len(work):,} filings with text through {LAST_YEAR} (of {len(idx):,} indexed)')
    dev = torch.device('cuda'); dtype = torch.bfloat16
    # The hub checkpoint ships only a slow WordPiece vocab that transformers 5 refuses to convert;
    # the continued-pretrained tokenizer is byte-identical in vocab (verified), so use it.
    tok = AutoTokenizer.from_pretrained(ROOT / 'artifacts/finbert-mlm')
    # config.json on the hub predates the `model_type` key, so AutoModel cannot dispatch; it is BERT-base.
    from transformers import BertModel
    mdl = BertModel.from_pretrained(BASE_MODEL, dtype=dtype).to(dev).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    log(f'  base encoder: {mdl.config.hidden_size}-d, {mdl.num_parameters()/1e6:.1f}M params')

    @torch.no_grad()
    def embed_text(text):
        enc = tok(text, max_length=CHUNK_LEN, truncation=True, stride=STRIDE, return_overflowing_tokens=True,
                  return_tensors='pt', padding='max_length')
        ids, mask = enc['input_ids'].to(dev), enc['attention_mask'].to(dev)
        n = int(ids.size(0)); cls = []
        for i in range(0, n, CHUNK_BATCH):
            out = mdl(input_ids=ids[i:i + CHUNK_BATCH], attention_mask=mask[i:i + CHUNK_BATCH])
            cls.append(out.last_hidden_state[:, 0, :].float())
        return torch.cat(cls).mean(0).cpu().numpy().astype(np.float32), n

    schema = pa.schema([('cik', pa.string()), ('accession', pa.string()), ('filing_date', pa.timestamp('ns')),
                        ('form_type', pa.string()), ('n_chunks', pa.int32()), ('vec', pa.list_(pa.float32()))])
    for year in sorted(work['year'].unique()):
        out = DOC_OUT / f'year={year}' / 'part-0.parquet'
        if out.exists():
            log(f'  year={year}: exists, skipping'); continue
        out.parent.mkdir(parents=True, exist_ok=True)
        grp = work[work['year'] == year]; rows = []; skipped = 0; t0 = time.time()
        for r in tqdm(grp.itertuples(index=False), total=len(grp), desc=f'year={year}', mininterval=30):
            try:
                text = Path(r.clean_path).read_text(encoding='utf-8', errors='ignore')
                if len(text.strip()) < 100:
                    skipped += 1; continue
                vec, nc = embed_text(text)
            except Exception as e:  # noqa: BLE001
                skipped += 1; print(f'skip {r.cik}/{r.accession}: {type(e).__name__}: {e}'); continue
            rows.append({'cik': r.cik, 'accession': r.accession, 'filing_date': pd.Timestamp(r.filing_date),
                         'form_type': r.form_type, 'n_chunks': nc, 'vec': vec.tolist()})
        tmp = out.with_suffix('.parquet.tmp')
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression='zstd'); tmp.rename(out)
        log(f'  year={year}: {len(rows)} rows, {skipped} skipped, {(time.time()-t0)/60:.1f} min')


# ------------------------------------------------------------------ aggregate
def stage_aggregate():
    if SD_OUT.exists() and any(SD_OUT.glob('year=*/*.parquet')):
        log(f'aggregate: {SD_OUT} exists, skipping'); return
    import duckdb
    docs = duckdb.sql(f"SELECT cik, filing_date, vec FROM '{DOC_OUT}/year=*/*.parquet'").df()
    docs['filing_date'] = pd.to_datetime(docs['filing_date']).dt.normalize()
    docs['vec'] = [np.asarray(v, dtype=np.float32) for v in docs['vec'].values]
    panel = duckdb.sql(f"SELECT permno, date, cik FROM '{PANEL_DIR}/year=*/*.parquet' "
                       f"WHERE cik IS NOT NULL AND year(date) <= {LAST_YEAR}").df()
    panel['cik'] = panel['cik'].astype('int64').map(lambda x: f'{x:010d}')
    panel['date'] = pd.to_datetime(panel['date']).dt.normalize()
    panel = panel.sort_values(['permno', 'date']).reset_index(drop=True)
    log(f'aggregate: {len(docs):,} docs, {len(panel):,} panel rows, {panel.permno.nunique()} permnos')
    schema = pa.schema([('permno', pa.int64()), ('date', pa.timestamp('ns')), ('vec', pa.list_(pa.float32()))])
    SD_OUT.mkdir(parents=True, exist_ok=True); written = 0
    for pn, pg in tqdm(panel.groupby('permno'), desc='permnos', mininterval=30):
        f = docs[docs['cik'].isin(pg['cik'].unique())].sort_values('filing_date')
        if f.empty:
            continue
        fvecs = np.stack(f['vec'].values); fdates = f['filing_date'].values.astype('datetime64[D]')
        pdates = pg['date'].values.astype('datetime64[D]')
        lag = (pdates[:, None] - fdates[None, :]).astype('int64')
        w = np.where((lag >= 0) & (lag <= WINDOW_DAYS), 0.5 ** (lag / HALFLIFE), 0.0).astype(np.float32)
        ws = w.sum(1); has = ws > 0
        agg = np.where(has[:, None], (w @ fvecs) / np.maximum(ws[:, None], 1e-12), np.nan).astype(np.float32)
        last = None
        for i in range(len(agg)):
            if has[i]:
                last = agg[i]
            elif last is not None:
                agg[i] = last
        valid = ~np.isnan(agg[:, 0])
        if not valid.any():
            continue
        out = pd.DataFrame({'permno': pg['permno'].values[valid], 'date': pdates[valid], 'vec': list(agg[valid])})
        out['year'] = pd.to_datetime(out['date']).dt.year
        for year, g in out.groupby('year'):
            p = SD_OUT / f'year={year}' / f'part-permno-{int(pn):08d}.parquet'; p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist([{'permno': int(r.permno), 'date': pd.Timestamp(r.date), 'vec': r.vec.tolist()}
                                                 for r in g.drop(columns='year').itertuples(index=False)], schema=schema), p, compression='zstd')
            written += len(g)
    log(f'aggregate: wrote {written:,} stock-day rows')


# ------------------------------------------------------------------ pca
def stage_pca():
    out = ART / 'pca-text/walk-001/pca.joblib'
    if out.exists():
        log('pca: exists, skipping'); return
    from sklearn.decomposition import PCA
    uni = pd.read_parquet(UNIVERSE_IDS)
    X, meta = assemble_training_matrix(SD_OUT, uni, '2002-01-01', '2007-12-31')
    log(f'pca: training matrix {X.shape}')
    pca = PCA(n_components=N_PCA, svd_solver='full').fit(X)
    out.parent.mkdir(parents=True, exist_ok=True); joblib.dump(pca, out)
    cv = float(pca.explained_variance_ratio_.sum())
    (out.parent / 'summary.json').write_text(json.dumps({'walk_id': 1, 'n_train_samples': int(len(X)), 'locked_n_pca': N_PCA,
                                                          'variance_captured': cv, 'base_model': BASE_MODEL}, indent=2))
    log(f'pca: n={N_PCA}, variance captured {cv:.4f}')


# ------------------------------------------------------------------ ranker
def _load_years(d, start, end, cols=None):
    s, e = pd.Timestamp(start), pd.Timestamp(end); fr = []
    for y in range(s.year, e.year + 1):
        for p in sorted((d / f'year={y}').glob('*.parquet')):
            df = pd.read_parquet(p, columns=cols); df['date'] = pd.to_datetime(df['date'])
            fr.append(df[(df['date'] >= s) & (df['date'] <= e)])
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def stage_ranker():
    out_dir = ART / 'ranker/walk-001'; out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'summary.json').exists():
        log('ranker: exists, skipping'); return
    import optuna
    from lightgbm import early_stopping
    pca, n_pca = load_walk_pca(1, artifacts_root=ART)

    def assemble(s, e, label):
        panel = _load_years(TRAIN_PANEL_DIR, s, e); emb = _load_years(SD_OUT, s, e, ['permno', 'date', 'vec'])
        X, y, g, m = assemble_walk_features(panel, project_text_to_pca(emb, pca))
        log(f'  {label}: panel={len(panel)} embed={len(emb)} X={X.shape} fridays={len(g)}'); return X, y, g, m
    Xtr, ytr, gtr, mtr = assemble('2002-01-01', '2007-12-31', 'train')
    Xvl, yvl, gvl, mvl = assemble('2008-01-01', '2008-12-31', 'val')
    Xte, yte, gte, mte = assemble('2009-01-01', '2009-12-31', 'test')
    Xtr, Xvl, Xte = drop_zero_info_columns(Xtr, Xvl, Xte)
    btr = compute_excess_return_buckets(mtr, n_buckets=N_BUCKETS).astype(int).values
    bvl = compute_excess_return_buckets(mvl, n_buckets=N_BUCKETS).astype(int).values

    def objective(trial):
        params = {'num_leaves': trial.suggest_int('num_leaves', 15, 127), 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                  'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 200), 'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                  'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0), 'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0),
                  'n_estimators': 500}
        m = build_ranker(params)
        m.fit(Xtr, btr, group=gtr, eval_set=[(Xvl, bvl)], eval_group=[gvl], eval_at=[TOP_K], callbacks=[early_stopping(30, verbose=False)])
        return float(m.best_score_['valid_0'][f'ndcg@{TOP_K}'])
    study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner(), sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    log(f'ranker: optuna best val NDCG@30 = {study.best_value:.4f}')
    model = build_ranker({**study.best_params, 'n_estimators': 2000})
    model.fit(Xtr, btr, group=gtr, eval_set=[(Xvl, bvl)], eval_group=[gvl], eval_at=[TOP_K], callbacks=[early_stopping(50, verbose=False)])
    val_ndcg = float(model.best_score_['valid_0'][f'ndcg@{TOP_K}'])
    tm = evaluate_ranker(model, Xte, yte, mte['date'], top_k=TOP_K, entity_ids=mte['permno'])
    joblib.dump({'model': model, 'feature_names': Xtr.columns.tolist()}, out_dir / 'model.joblib')
    summary = {'walk_id': 1, 'base_model': BASE_MODEL, 'n_features': int(Xtr.shape[1]), 'n_pca': n_pca, 'best_hps': study.best_params,
               'best_iteration': int(model.best_iteration_), 'val_ndcg_at_30': val_ndcg, **{f'test_{k}': float(v) for k, v in tm.items()}}
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    log(f'ranker: val NDCG@30={val_ndcg:.4f}  test IC={tm["rank_ic_mean"]:+.4f}  decile={tm["decile_spread_bps"]:+.1f}bps')


# ------------------------------------------------------------------ scoreboard
def stage_scoreboard():
    out = ART / 'rl/walk-001/scoreboard.parquet'
    if out.exists():
        log('scoreboard: exists, skipping'); return
    bundle = joblib.load(ART / 'ranker/walk-001/model.joblib'); model, feats = bundle['model'], bundle['feature_names']
    pca, _ = load_walk_pca(1, artifacts_root=ART)
    panel = _load_years(TRAIN_PANEL_DIR, '2002-01-01', f'{LAST_YEAR}-12-31')
    emb = _load_years(SD_OUT, '2002-01-01', f'{LAST_YEAR}-12-31', ['permno', 'date', 'vec'])
    fri = friday_only(panel).merge(project_text_to_pca(emb, pca), on=['permno', 'date'], how='inner').dropna(subset=['fwd_ret_5d']).copy()
    fri['score'] = model.predict(pd.DataFrame({c: fri[c] if c in fri.columns else np.nan for c in feats}))
    sb = build_scoreboard_from_scored_panel(fri, top_k=TOP_K)
    # keep mcap alongside (as the main scoreboards do) when the panel has it
    if 'mcap' in fri.columns and 'mcap' not in sb.columns:
        sb = sb.merge(fri[['permno', 'date', 'mcap']], on=['permno', 'date'], how='left')
    out.parent.mkdir(parents=True, exist_ok=True); sb.to_parquet(out, compression='zstd', index=False)
    log(f'scoreboard: {len(sb)} rows over {sb.date.nunique()} Fridays -> {out}')


# ------------------------------------------------------------------ compare
def stage_compare():
    base = json.loads((ART / 'ranker/walk-001/summary.json').read_text())
    ft = next(w for w in json.loads((ROOT / 'artifacts/ranker/all_walks_summary.json').read_text())['walks'] if w['walk_id'] == 1)
    nt = pd.read_csv(ROOT / 'paper/tables/ranker_ic_with_vs_without_text.csv').iloc[0]
    rows = [dict(variant='continued-pretrained FinBERT (paper)', n_features=ft['n_features'], val_ndcg_at_30=ft['val_ndcg_at_30'],
                 test_rank_ic=ft['test_rank_ic_mean'], test_rank_ic_ir=ft['test_rank_ic_ir'], test_decile_bps=ft['test_decile_spread_bps'], test_hit=ft['test_hit_rate']),
            dict(variant='base FinBERT (no continued pretraining)', n_features=base['n_features'], val_ndcg_at_30=base['val_ndcg_at_30'],
                 test_rank_ic=base['test_rank_ic_mean'], test_rank_ic_ir=base['test_rank_ic_ir'], test_decile_bps=base['test_decile_spread_bps'], test_hit=base['test_hit_rate']),
            dict(variant='no text', n_features=108, val_ndcg_at_30=0.2327, test_rank_ic=nt['ic_no_text'], test_rank_ic_ir=nt['ic_ir_no_text'],
                 test_decile_bps=nt['decile_bps_no_text'], test_hit=nt['hit_no_text'])]
    df = pd.DataFrame(rows); (ROOT / 'paper/tables').mkdir(exist_ok=True)
    df.to_csv(ROOT / 'paper/tables/finbert_ablation_ranker.csv', index=False)
    print(df.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))


STAGES = {'extract': stage_extract, 'embed': stage_embed, 'aggregate': stage_aggregate, 'pca': stage_pca,
          'ranker': stage_ranker, 'scoreboard': stage_scoreboard, 'compare': stage_compare}
if __name__ == '__main__':
    for name in (sys.argv[1:] or list(STAGES)):
        log(f'=== stage {name} ==='); STAGES[name]()
