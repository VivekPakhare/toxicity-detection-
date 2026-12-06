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
4. Run the read-only dataset inventory:
   ```powershell
   python -m src.data.inventory
   ```

## Folder Map

- `configs/` — Experiment (`config.yaml`) and dataset path (`paths.yaml`) configs
- `datasets/` — Read-only raw datasets (ignored by git)
- `data/` — Generated `processed/`, `splits/`, and `noisy/` artifacts (ignored by git)
- `src/` — Python packages:
  - `data/` — Dataset loading and inventory (`inventory.py`)
  - `noise/` — Noise taxonomy and synthetic noise generators
  - `normalize/` — Text normalization methods
  - `train/` — Training pipelines
  - `eval/` — Evaluation and robustness metrics
  - `explain/` — Attribution / explainability (`shap`, `lime`)
  - `utils/` — Shared utilities (`seed.py`)
- `app/` — API / demo application
- `notebooks/` — Exploratory notebooks
- `results/` — Experiment outputs and figures (ignored by git)
- `docs/` — Documentation and dataset inventory (`dataset_inventory.md`)
- `notes/` — Project decision log (`decision_log.md`)

