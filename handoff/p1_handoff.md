# P1 Handoff: Neural Model Training Pipeline

## 1. Initial Repository State

- Active workspace: `c:\Users\VIVEK\Desktop\final_year_project\project` (branch `main`, pushed at `846db4f`).
- Pre-existing training module: `src/train/classical.py` (TF-IDF word/char + balanced `LogisticRegression`, `seed=13`, 780 predictions in `results/preds/`). No neural training or prediction scripts existed yet.
- Pre-existing data & evaluation contract: `data/processed/hifox_{train,val,test}.csv`, `data/noisy/hifox_train_{augA,augAll}.csv`, `data/eval/testset_manifest.csv` (`130` testsets), `docs/eval_contract.md`, `src/eval/metrics.py`, `src/eval/run.py`, `src/utils/seed.py`.
- Python environment at start: Python `3.12.6` with `torch 2.12.0+cpu`, `scikit-learn 1.8.0`, `pandas 2.3.3`, `numpy 2.3.5`, `scipy 1.16.3`, `PyYAML 6.0.3`. `transformers` and `sentencepiece` were missing; `.venv/` had no installed `torch`. No NVIDIA/CUDA GPU (`cuda: False`).

## 2. Files Inspected

- `configs/config.yaml`, `configs/paths.yaml`
- `requirements-train.txt`, `.gitignore`
- `src/train/classical.py`, `src/utils/seed.py`, `src/eval/manifest.py`, `src/eval/metrics.py`, `src/eval/run.py`
- `docs/eval_contract.md`, `data/eval/testset_manifest.csv`, `data/processed/hifox_*.csv`, `data/noisy/hifox_train_*.csv`

## 3. Files Created

- `src/train/models.py` — 6-model registry (`MODEL_REGISTRY`), `ByT5ForSequenceClassification` (encoder + masked mean pooling + linear head), `build_model_and_tokenizer()`, `count_parameters()`, `save_checkpoint()`, `load_checkpoint()`.
- `src/train/verify_models.py` — verifies model availability, tokenizer compatibility, classification head, parameter counts, and forward pass (`--models`, `--config-only`).
- `src/train/finetune.py` — reproducible fine-tuning loop (`clean`, `augA`, `augAll`, seeds `13`/`42`/`2026`, balanced `CrossEntropyLoss`, AdamW + linear warmup/decay, gradient clipping, best `val_macro_f1` checkpointing).
- `src/train/predict.py` — manifest prediction runner enforcing `results/preds/{model}__{training}__{normalizer}__{seed}__{testset}.csv`, schema/ID/label validation, and thresholded predictions.
- `src/train/run_stages.py` — Stage 1 (`6` runs), Stage 2 (`12` runs), Stage 3 (`36` runs) runner with checkpoint/prediction resumability, failure logging, and resource snapshots.
- `tests/test_train_pipeline.py` — 7 unit tests covering registry resolution, ByT5 pooling, ByT5 checkpoint save/load roundtrip, stage grid counts, HiFoX split leak check, prediction contract validation, and dry-run path resolution.
- `results/train/model_verification_config.json` — `--config-only` verification results across all 6 models.
- `results/train/model_verification.json` — full pretrained weight verification results for `mbert` and `xlmr`.
- `results/train_smoke/` — isolated smoke-test artifacts (`models/mbert__clean__13`, `preds/`, `eval/`, `stage_status.json`, `failed_experiments.json`).
- `handoff/p1_handoff.md` — this handoff document.

## 4. Files Modified

- `README.md` — added Stage 10 neural verification & staged runner commands.
- `notes/decision_log.md` — logged P1 dependency, ByT5 pooling, balanced loss, verification, and path-resolution decisions.

## 5. Dependencies Installed or Changed

Installed into system Python `3.12.6` (`python -m pip install transformers sentencepiece`):
- `transformers==5.27.0`, `sentencepiece==0.2.3`, `huggingface-hub==2.6.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `kernels==0.19.1`, `hf-xet==1.8.0`, `httpx2==2.18.1`, `httpcore2==2.18.1`, `tomlkit==0.15.3`, `truststore==0.10.5`, plus upgrades `click 8.3.2 -> 8.5.1` and `idna 3.11 -> 3.21`.

## 6. Model-Loading Verification Table (All 6 Models)

> Honest scope note: `mbert` and `xlmr` were verified with **full pretrained weights** from HF Hub (`results/train/model_verification.json`). Due to slow local bandwidth (~450–800 KB/s) and server restart limits, `muril` (~667 MB cached partial blob), `hingmbert`, `hingroberta`, and `byt5` were verified with **live HF config + tokenizer + `from_config` forward pass** (`results/train/model_verification_config.json`), NOT full pretrained weight downloads.

| Short Name | HF Model ID | Architecture | Verification Status | Tokenizer Class | Total Params | Load (s) | Fwd (s) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `mbert` | `bert-base-multilingual-cased` | `BertForSequenceClassification` | **Full weights verified** | `BertTokenizer` (`vocab=119,547`) | 177,854,978 | 7.94 | 0.6470 |
| `xlmr` | `xlm-roberta-base` | `XLMRobertaForSequenceClassification` | **Full weights verified** | `XLMRobertaTokenizer` (`vocab=250,002`) | 278,045,186 | 13.93 | 0.1699 |
| `muril` | `google/muril-base-cased` | `BertForSequenceClassification` | Config + tokenizer + `from_config` fwd | `BertTokenizer` (`vocab=197,258`) | 237,557,762 | 48.93* | 0.1865 |
| `hingmbert` | `l3cube-pune/hing-mbert` | `BertForSequenceClassification` | Config + tokenizer + `from_config` fwd | `BertTokenizer` (`vocab=119,547`) | 177,854,978 | 25.35* | 0.1204 |
| `hingroberta` | `l3cube-pune/hing-roberta` | `XLMRobertaForSequenceClassification` | Config + tokenizer + `from_config` fwd | `XLMRobertaTokenizer` (`vocab=250,002`) | 278,045,186 | 99.53* | 0.3422 |
| `byt5` | `google/byt5-small` | `T5EncoderModel` + mean pool + linear | Config + tokenizer + `from_config` fwd | `ByT5Tokenizer` (`vocab=256`) | 217,660,418 | 21.78* | 0.8383 |

`*` Config+tokenizer fetch + `from_config` timing (not pretrained weight download).

## 7. Training Pipeline Implementation (`src/train/finetune.py`)

- **Data splits (leak-free)**: `clean` loads `data/processed/hifox_train.csv` (`8,564` rows); `augA`/`augAll` concatenate `hifox_train.csv` (`text`) + `data/noisy/hifox_train_{augA,augAll}.csv` (`text_noisy`, `17,128` rows total); validation uses clean `data/processed/hifox_val.csv` (`1,836` rows). Zero ID overlap across train/val/test verified by test.
- **Class imbalance**: Uses `sklearn.utils.class_weight.compute_class_weight("balanced")` passed into `nn.CrossEntropyLoss(weight=...)`.
- **Tokenization & hyperparameters**: Dynamic batch padding (`padding=True, truncation=True`), `max_length=128` (`256` for `byt5`), AdamW (`weight_decay=0.01`, `lr=2e-5` or `3e-4` for `byt5`), 10% linear warmup + linear decay, gradient norm clip `1.0`, CUDA `torch.amp` when GPU is present, CPU fallback otherwise.
- **Checkpointing**: Saves best epoch by `val_macro_f1` to `models/{model}__{training}__{seed}/` (`model.safetensors` + tokenizer + `model_meta.json` + `train_meta.json` + `metrics.json`, plus `classifier_head.pt` for `byt5`).

## 8. Prediction Contract Verification (`src/train/predict.py`)

- Outputs `results/preds/{model}__{training}__{normalizer}__{seed}__{testset}.csv` with exact columns `id, prob_hate, pred, label`.
- Enforces `validate_pred_df()`: exact column order, exact row count and ID order vs manifest source CSV, exact ground-truth `label` match, `prob_hate` in `[0.0, 1.0]` without NaN, and `pred` in `{0, 1}` via threshold (`0.5` default).
- Supports `--all` (`130` manifest testsets) or `--testsets ...`, plus `skip_existing=True` validation skip.

## 9. Stage Runner Usage (`src/train/run_stages.py`)

- **Stage 1**: `6` runs (`6` models × `clean` × `seed=13`)
- **Stage 2**: `12` runs (`6` models × `{augA, augAll}` × `seed=13`)
- **Stage 3**: `36` runs (`6` models × `{clean, augA, augAll}` × `seeds={42, 2026}`)
- Resumability: skips runs where `is_valid_checkpoint()` is True and all `130` prediction CSVs exist; if checkpoint exists but predictions are incomplete, skips training (`[RESUME]`) and generates only missing prediction files. Records per-run status in `results/train/stage_status.json` and errors/tracebacks in `results/train/failed_experiments.json`.

## 10. Tests Executed & Exact Results

- Syntax check (`python -m py_compile src\train\models.py src\train\verify_models.py src\train\finetune.py src\train\predict.py src\train\run_stages.py`): **Exit code 0**.
- Full unit suite (`python -m unittest -v tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py tests/test_train_pipeline.py`): **`Ran 33 tests in 1.327s — OK`** (`14` detector + `6` generator + `5` eval metrics + `8` training pipeline tests).

## 11. Smoke-Test Results (`mbert`, `results/train_smoke/`)

1. **Train + Predict**: `python -u -m src.train.run_stages --stage 1 --models mbert --epochs 1 --batch-size 8 --pred-batch-size 16 --max-train-rows 32 --max-val-rows 16 --testsets hifox-val-clean hifox-val-leet-medium --max-pred-rows 64 --ckpt-root results/train_smoke/models --preds-dir results/train_smoke/preds --state-file results/train_smoke/stage_status.json --failed-file results/train_smoke/failed_experiments.json`
   - `mbert` (`177.85M` params) trained 1 epoch on CPU (`32` train / `16` val rows): `train_loss=0.7082`, `val_loss=0.6700`, `val_macro_f1=0.5636`, `epoch_seconds=58.68s`, `total_elapsed_seconds=71.48s`.
   - Predicted `hifox-val-clean` and `hifox-val-leet-medium` (`64` rows each) with exact `id,prob_hate,pred,label` schema (`completed=1, skipped=0, failed=0`).
2. **Full-skip resume**: Re-running the same command printed `[SKIP] mbert__clean__13: valid checkpoint + 2/2 predictions exist` (`skipped=1, completed=0`).
3. **Partial resume**: Deleted `mbert__clean__none__13__hifox-val-leet-medium.csv` and re-ran -> `[RESUME] mbert__clean__13` reused existing checkpoint (`files_written=1, files_skipped=1, rows_predicted=64, elapsed_seconds=11.35s, rows_per_second=5.64`).
4. **Evaluation harness**: `python -u -m src.eval.run --preds results/train_smoke/preds --out results/train_smoke/eval` -> `Evaluated 6 (file, subset) rows -> 6 aggregated rows. Skipped files (0): []`.

## 12. Hardware & Throughput Measurements

- **Local hardware**: Windows 11, 4 physical / 8 logical CPU cores, `7.88 GB` total RAM (`1.97–2.96 GB` available during runs), `~17.2 GB` free disk on `C:`, **0 CUDA GPUs** (`torch 2.12.0+cpu`, `nvidia-smi` absent).
- **Measured timings (local CPU)**:
  - Model load from cache: `mbert` `7.94s`, `xlmr` `13.93s`.
  - Training (`mbert`, `bs=8`, `max_len=128`): `58.68s` for `32` train + `16` val rows (`~1.5–1.8s` per train row including val).
  - Inference (`mbert`, `bs=16`, `max_len=128`): `64` rows in `11.35s` = **`5.64 rows/sec`**.
- **Estimated durations (extrapolated, NOT measured)**:
  - **Local CPU** (`8,564` clean / `17,128` aug train rows, `252,929` total manifest prediction rows per model):
    - Single `clean` `mbert` run (3 epochs + full manifest predict): `~13h` train + `~12.5h` predict ≈ **`25.5 hours`** (more for `xlmr`/`byt5`).
    - Stage 1 (`6` runs): **`~150–200 CPU hours`**; Stage 2 (`12` runs): **`~400–550 CPU hours`**; Stage 3 (`36` runs): **`~1,000+ CPU hours`** -> **infeasible locally**.
  - **Colab / Kaggle GPU (T4 16 GB VRAM, `fp16`, `bs=32` estimate)**:
    - Stage 1 (`6` runs): **`~45–75 min`**
    - Stage 2 (`12` runs): **`~1.5–2.5 hours`**
    - Stage 3 (`36` runs): **`~4.5–7.5 hours`**
- **Recommendation**: Run only unit tests and `<=64`-row smoke tests locally; execute Stage 1, Stage 2, and Stage 3 on **Colab or Kaggle GPU**.

## 13. Known Errors & Warnings

1. **Relative path `ValueError` in `run_stages.py` (FIXED)**:
   - Command: `python -u -m src.train.run_stages ... --ckpt-root results/train_smoke/models` (Step 3 partial resume).
   - Error: `ValueError: 'results\\train_smoke\\models\\mbert__clean__13' is not in the subpath of 'C:\\Users\\VIVEK\\Desktop\\final_year_project\\project'` at `ckpt_dir.relative_to(ROOT)`.
   - Root cause: `ckpt_root` was relative while `ROOT` was absolute.
   - Resolution: Added `.resolve()` on `ckpt_root`, `preds_dir`, `state_file`, `failed_file` in `src/train/run_stages.py`, added `test_run_stages_dry_run_relative_paths`, and verified Step 3 + Step 4 pass.
2. **Expected HF Hub & Transformers warnings (benign)**:
   - `UserWarning`: Windows symlinks unsupported in `C:\Users\VIVEK\.cache\huggingface\hub` (degraded copy mode works fine).
   - Unauthenticated HF Hub request warning (`HF_TOKEN` unset -> slower downloads).
   - `LOAD REPORT` showing `UNEXPECTED` MLM/NSP head weights and `MISSING` freshly initialized `classifier.*` weights when adapting pretrained masked-LM checkpoints to sequence classification.

## 14. Unresolved Blockers

1. **No local GPU & tight RAM (`7.88 GB` total, `1.97–2.96 GB` free)**: Prevents full Stage 1–3 training locally and risks OOM if larger batches or multiple models are held in memory.
2. **Incomplete full-weight verification for 4 of 6 models**: Slow network (`~450–800 KB/s`) + prior server restart meant only `mbert` (`684 MB`) and `xlmr` (`1,077 MB`) completed full weight download & verification; `muril`, `hingmbert`, `hingroberta`, and `byt5` (`~3.8 GB` remaining) are verified at config/tokenizer/`from_config` level only (`results/train/model_verification_config.json`).
3. **Local disk (`~17.2 GB` free)**: Sufficient for HF cache (`~6 GB`) + active predictions, but keeping all 54 full checkpoints simultaneously on `C:` (`~0.7–1.1 GB` each) would exceed free disk space.

## 15. Exact Commands for Stage 1, Stage 2, and Stage 3 (Run on GPU Environment)

```powershell
# 0. Verify remaining 4 models with full pretrained weights (once on fast GPU machine)
python -m src.train.verify_models

# 1. Stage 1: 6 models x clean x seed 13
python -m src.train.run_stages --stage 1 --epochs 3 --batch-size 32 --pred-batch-size 64

# 2. Stage 2: 6 models x {augA, augAll} x seed 13
python -m src.train.run_stages --stage 2 --epochs 3 --batch-size 32 --pred-batch-size 64

# 3. Stage 3: 6 models x {clean, augA, augAll} x seeds {42, 2026}
python -m src.train.run_stages --stage 3 --epochs 3 --batch-size 32 --pred-batch-size 64

# 4. Evaluate all generated predictions
python -m src.eval.run --preds results/preds --out results/eval
```

## 16. Recommended Next Actions

1. On Colab/Kaggle GPU, run `python -m src.train.verify_models` to download and verify full pretrained weights for `muril`, `hingmbert`, `hingroberta`, and `byt5`, then run `--stage 1`.
2. After Stage 1 predictions are synced into `results/preds/`, run `python -m src.eval.run --preds results/preds --out results/eval` to populate the 6-model neural baseline comparison against `tfidfword` / `tfidfchar`.
3. Optionally clean up `results/train_smoke/` before committing/pushing Stage 1 GPU results.
