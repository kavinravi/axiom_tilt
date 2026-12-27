"""Paired MLM diagnostic on frozen filing chunks and masks.

Training membership of the historical checkpoint is unavailable. These scores
are descriptive corpus diagnostics, NOT held-out generalization estimates.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, BertForMaskedLM, DataCollatorForLanguageModeling

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/revision/encoder_eval'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(ROOT / 'artifacts/finbert-mlm', local_files_only=True)
    idx = pd.read_parquet(ROOT / 'data/processed/edgar_index.parquet')
    idx = idx[pd.to_datetime(idx.filing_date).dt.year.eq(2009)].copy()
    idx = idx[[ (ROOT / 'data/interim/edgar_text_v2' / r.cik / f'{r.accession}.txt').exists() for r in idx.itertuples() ]]
    records, chunks, owners = [], [], []
    rng = np.random.default_rng(42)
    for form in ['10-K', '10-Q', '8-K']:
        sample = idx[idx.form_type.eq(form)].sort_values('accession').sample(n=100, random_state=42)
        for row in sample.itertuples():
            path = ROOT / 'data/interim/edgar_text_v2' / row.cik / f'{row.accession}.txt'
            with path.open(errors='replace') as f:
                text = f.read(200_000)
            enc = tok(text, max_length=512, truncation=True, stride=64,
                      return_overflowing_tokens=True, padding='max_length')
            valid = [i for i, m in enumerate(enc['attention_mask']) if sum(m) >= 128]
            if not valid:
                continue
            owner = len(records)
            records.append(dict(accession=row.accession, form_type=form,
                                filing_date=str(row.filing_date), sha256=hashlib.sha256(text.encode()).hexdigest()))
            for i in sorted(rng.choice(valid, size=min(4, len(valid)), replace=False)):
                chunks.append({k: enc[k][i] for k in ['input_ids', 'attention_mask']})
                owners.append(owner)
    collator = DataCollatorForLanguageModeling(tok, mlm_probability=.15)
    batch = collator(chunks)
    assert batch['labels'].ne(-100).any()
    torch.save(dict(batch=batch, owners=owners), OUT / 'frozen_sample.pt')
    pd.DataFrame(records).to_csv(OUT / 'manifest.csv', index=False)
    summary = []
    for name, source in [('base', 'yiyanghkust/finbert-pretrain'),
                         ('continued', str(ROOT / 'artifacts/finbert-mlm'))]:
        model, info = BertForMaskedLM.from_pretrained(source, local_files_only=True,
                         dtype=torch.bfloat16, output_loading_info=True)
        assert not info['missing_keys'], info['missing_keys']
        model = model.to('cuda').eval()
        losses, counts = np.zeros(len(records)), np.zeros(len(records))
        with torch.inference_mode():
            for start in range(0, len(chunks), 16):
                x = {k: v[start:start+16].to('cuda') for k, v in batch.items()}
                labels = x.pop('labels')
                logits = model(**x).logits.float()
                token_loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels,
                                                               reduction='none', ignore_index=-100)
                per_chunk = token_loss.sum(1).cpu().numpy()
                per_count = labels.ne(-100).sum(1).cpu().numpy()
                np.add.at(losses, owners[start:start+16], per_chunk)
                np.add.at(counts, owners[start:start+16], per_count)
        scores = pd.DataFrame(records).assign(loss_sum=losses, masked_tokens=counts,
                                               mlm_cross_entropy=losses/counts)
        scores.to_csv(OUT / f'{name}_filings.csv', index=False)
        for form, group in [('all', scores), *list(scores.groupby('form_type'))]:
            summary.append(dict(model=name, form_type=form, n_filings=len(group),
                masked_tokens=int(group.masked_tokens.sum()),
                mlm_cross_entropy=float(group.loss_sum.sum()/group.masked_tokens.sum())))
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(summary).to_csv(OUT / 'summary.csv', index=False)
    (OUT / 'protocol.json').write_text(json.dumps(dict(seed=42, year=2009,
        max_chunks_per_filing=4, max_characters=200000, mlm_probability=.15,
        interpretation='Diagnostic only; historical training membership is unverified.'), indent=2))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
