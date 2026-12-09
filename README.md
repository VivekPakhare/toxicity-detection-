# Robustness of Hinglish Toxicity Detectors

B.Tech NLP project studying the robustness of Hinglish (Romanized Hindi-English code-mixed) toxicity detectors to real-world and synthetic noise (spelling variation, character masking, emojis, script mixing) across model families (mBERT, XLM-R, MuRIL, Hing-mBERT, Hing-RoBERTa, ByT5, prompted LLM), comparing normalization vs. noisy training.

## Windows Setup

1. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install base dependencies:
   ```powershell
   pip install -r requirements-base.txt
   ```
   (Optional for `.xlsx` reading via `pandas.read_excel`: `pip install openpyxl`.)
3. For model training and explainability later:
   ```powershell
   pip install -r requirements-train.txt
   ```
4. Run the read-only dataset inventory and lexicon resource prep:
   ```powershell
   python -m src.data.inventory
   python -m src.data.lexicon
   ```
5. Build processed datasets, splits, and flags (add `--force` to overwrite existing outputs):
   ```powershell
   python -m src.data.build --all
   ```
6. Run the data audit and export analysis tables to `results/data_analysis/`:
   ```powershell
   python -m src.data.audit --all
   ```
7. Run noise detector unit tests and the RQ1 noise prevalence/discovery pipeline:
   ```powershell
   python -m unittest -v tests/test_noise_detect.py
   python -m src.noise.run --all
   ```
8. Run noise generator unit tests, generate synthetic noisy test/train splits, and export human annotation samples:
   ```powershell
   python -m unittest -v tests/test_noise_generate.py
   python -m src.noise.generate --all
   ```
9. Build the evaluation manifest, run metrics tests, run classical pilot baselines, and evaluate predictions:
   ```powershell
   python -m src.eval.manifest
   python -m unittest -v tests/test_eval_metrics.py
   python -m src.train.classical
   python -m src.eval.run --preds results/preds --out results/eval
   ```
10. Task 1B — build, audit, and analyze noise for `thar` and `srivastava` only (without regenerating frozen datasets):
   ```powershell
   python -m src.data.build --datasets thar srivastava
   python -m src.data.audit --new-only
   python -m src.noise.run --new-only
   ```

## Folder Map

- `configs/` — Experiment (`config.yaml`) and dataset path (`paths.yaml`) configs
- `datasets/` — Read-only raw datasets (ignored by git)
- `data/` — Generated `processed/`, `splits/`, and `noisy/` artifacts (ignored by git)
- `src/` — Python packages:
  - `data/` — Dataset loading, inventory (`inventory.py`), lexicon (`lexicon.py`), build (`build.py`), and audit (`audit.py`)
  - `noise/` — Noise taxonomy and synthetic noise generators
  - `normalize/` — Text normalization methods
  - `train/` — Training pipelines
  - `eval/` — Evaluation and robustness metrics
  - `explain/` — Attribution / explainability (`shap`, `lime`)
  - `utils/` — Shared utilities (`seed.py`)
- `app/` — API / demo application
- `notebooks/` — Exploratory notebooks
- `results/` — Experiment outputs, audit tables (`data_analysis/`), and figures (ignored by git)
- `docs/` — Documentation, dataset inventory (`dataset_inventory.md`), data cards (`DATASETS.md`), and audit report (`data_report.md`)
- `notes/` — Project decision log (`decision_log.md`)

