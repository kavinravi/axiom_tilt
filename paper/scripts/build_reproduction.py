"""Build the review archive from an explicit source and aggregate-result allowlist."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/revision"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    patterns = [
        "src/**/*.py", "tests/**/*.py", "tests/fixtures/*", "configs/*.yaml", "pyproject.toml",
        "requirements-analysis.txt", "requirements-reproduction.txt", "REPRODUCING.md",
        "experiments/configs/revision/*.json", "paper/scripts/revision_stats.py", "paper/scripts/timing_stats.py",
        "paper/main.tex", "paper/preprint.tex", "paper/tmlr.*", "paper/refs.bib",
        "paper/sections/*.tex", "paper/data/*.parquet",
        "artifacts/revision/environment.json", "artifacts/revision/encoder_eval/summary.csv",
        "artifacts/revision/timing/benchmark_source/*.json",
        "artifacts/revision/timing/benchmark_daily.parquet",
        "artifacts/revision/timing/benchmark_audit.csv",
        "artifacts/revision/timing/benchmark_sources.json",
        "artifacts/revision/timing/signal_intervals.csv",
        "artifacts/revision/timing/candidate_changes.csv",
        "artifacts/revision/timing/quote_bridges.csv",
        "artifacts/revision/timing/available_candidates/quote_bridges.csv",
    ]
    for directory in ["artifacts/revision", "artifacts/revision/timing", "artifacts/revision/timing/available_candidates"]:
        patterns += [directory + "/" + name for name in ["summary.csv", "paired.csv", "per_seed_metrics.csv", "weekly.parquet", "protocol.json"]]
    patterns += ["artifacts/revision/baseline_weekly.parquet", "artifacts/revision/backtests/*.parquet"]
    experiments = ["run_revision", "run_all_walks", "backtest_full_period", "revision_baselines",
                   "eval_encoder_revision", "execution_timing", "audit_benchmarks", "audit_candidate_availability"]
    patterns += [f"experiments/{name}.py" for name in experiments]
    notebooks = ["01_finbert_finetune", "02_finbert_embed_docs", "03_finbert_embed_stockday",
                 "04_pca_text_features", "05_assemble_training_panel", "06_supervised_ranker",
                 "07_build_text_scoreboards", "09_no_text_ranker"]
    patterns += [f"notebooks/{name}.ipynb" for name in notebooks]
    patterns += [f"paper/figures/{name}.png" for name in ["finbert_loss", "pca_cumvar", "rank_ic_per_walk"]]
    paths = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    files = {}
    identifying = re.compile(rb"kavin|\bkravi\b|chapman|massaro|/(?:home|Users)/[A-Za-z][A-Za-z0-9_.-]*/|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|gh[pousr]_[A-Za-z0-9]{20,}", re.I)
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        data = path.read_bytes()
        if path.suffix == ".ipynb":
            notebook = json.loads(data)
            notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
            for cell in notebook["cells"]:
                cell["metadata"] = {}
                if cell["cell_type"] == "code":
                    cell["outputs"], cell["execution_count"] = [], None
            data = (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode()
        if identifying.search(data):
            raise ValueError(f"Identifying content in {relative}")
        files[relative] = data
    files["README.md"] = files["REPRODUCING.md"]
    models = []
    for pattern in ["artifacts/finbert-mlm/model.safetensors", "artifacts/pca-text/walk-*/pca.joblib",
                    "artifacts/ranker/walk-*/model.joblib", "artifacts/no-text/walk-*/ranker.joblib",
                    "artifacts/rl/walk-*/scoreboard.parquet", "artifacts/no-text/walk-*/scoreboard.parquet",
                    "artifacts/revision/*_seed*/walk-*/cost-005bps/best_model.zip",
                    "artifacts/revision/*_seed*/walk-*/cost-005bps/vec_normalize.pkl"]:
        models += [p for p in ROOT.glob(pattern) if "_pruned" not in str(p)]
    manifest = {p.relative_to(ROOT).as_posix(): {"sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
                for p in sorted(models)}
    files["checkpoint_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    hashes = {name: digest(data) for name, data in sorted(files.items())}
    files["source_hashes.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    archive = OUT / "anonymous_code.zip"
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, data)
    with zipfile.ZipFile(temporary) as bundle:
        assert bundle.testzip() is None
        assert all(digest(bundle.read(name)) == value for name, value in hashes.items())
    temporary.replace(archive)
    extracted = OUT / "anonymous_repo"
    if extracted.exists():
        shutil.rmtree(extracted)  # Generated review copy only.
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(extracted)
    (OUT / "source_hashes.json").write_bytes(files["source_hashes.json"])
    print(f"{len(files)} files, {archive.stat().st_size / 1e6:.2f} MB; hashes and archive verified")


if __name__ == "__main__":
    main()
