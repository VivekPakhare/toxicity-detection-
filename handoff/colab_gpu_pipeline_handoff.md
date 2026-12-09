# Colab GPU Training Pipeline & Phase 0 Readiness Report

- **Date:** 2026-12-09
- **Branch:** `b1` (uncommitted working tree; no changes pushed)
- **Notebook Location:** `notebooks/colab_gpu_training.ipynb`

---

## 1. Phase 0 — Data Readiness & Limitations

1. **Human Annotation Status (`annotation/tracker.csv` & Reports):**
   - Tasks A1, A2, A3 (`360` primary rows), B (`180`), C (`248`), and D (`150`) — **`938 / 2,715` primary rows** — have status **`AI_AUDITED_NEEDS_HUMAN`** (`ai_review_2026-12-09` / `ai_audit_2026-12-09`). They are **NOT** independently verified human gold annotations.
   - Task A double-annotation (`60` rows in `annotation/double_annotation/*_annotator2.csv`): **`0 / 60` completed** (`both_annotated = 0`).
   - Tasks E1–E4 spelling-variant curation (`1,777` rows): **`0 / 1,777` started (`NOT_STARTED`)**.
   - **PRISM Exclusion (`handoff/task_d_prism_audit_report.md`)**: `41 / 150` (`27.3%`) direct label errors + `38 / 150` (`25.3%`) uncertain/ambiguous rows. Uncertain PRISM labels are **excluded**; PRISM and HASOC remain separate from primary HiFoX training.
2. **Permitted HiFoX Task A Data Verification (`data/processed/hifox_{train,val,test}.csv`):**
   - `hifox_train.csv`: `8,564` rows (`hate=0: 4,799 [56.04%]`, `hate=1: 3,765 [43.96%]`), `0` missing/empty, `0` duplicate IDs, `0` exact text duplicates.
   - `hifox_val.csv`: `1,836` rows (`hate=0: 1,029 [56.05%]`, `hate=1: 807 [43.95%]`), `0` missing/empty, `0` duplicate IDs.
   - `hifox_test.csv`: `1,835` rows (`hate=0: 1,029 [56.08%]`, `hate=1: 806 [43.92%]`), `0` missing/empty, `0` duplicate IDs.
   - `data/noisy/hifox_train_augA.csv` & `hifox_train_augAll.csv`: `8,564` rows each, `id` and `hate` columns match `hifox_train.csv` 100%.
   - Cross-split exact normalized text & ID overlap (`train`/`val`/`test`): `0` (audit `split_summary.csv` previously noted `15/6/3` lower-level normalized overlaps with `0` label conflicts).
   - Manifest (`data/eval/testset_manifest.csv`): `130` total rows; `62` HiFoX testsets (`31` val, `31` test; `0` missing files).
   - **Usage/Licence Check (`datasets/HiFox_Dataset/README.md`)**: Academic Fair Use for research; **explicit prior written permission from the HiFoX authors is required before publishing** research using HiFoX.
   - **HiFoX Limitation (`results/data_analysis/hifox_checks.csv`)**: `100%` lowercased (`0` non-lowercase rows), `<user>` (`40.43%`) and `<...>` emoji/other tags (`11.63%`) already pre-normalized.

---

## 2. Environment, GPU & Model Compatibility (`results/models_check.csv`)

- **Local Execution Hardware Verified:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.44 GB` VRAM), `Python 3.14.0`, `torch 2.14.1+cu130` (`cuda_available=True`), `transformers 5.27.0`, `datasets 5.2.0`, `sentencepiece 0.2.3`, `accelerate 1.16.0`.
- **Existing Code Note:** Neither `src/check_models.py` nor `src/train/check_models.py` existed on branch `b1`, so canonical identifiers were verified directly against `configs/config.yaml` and `docs/eval_contract.md` and implemented cleanly in `configs/models.yaml` + `src/train/check_models.py`.
- **Naming Note (`docs/eval_contract.md` vs prompt):** `src/eval/run.py` parses filenames with **double underscores (`__`)**: `{model}__{training}__{normalizer}__{seed}__{testset}.csv`. Preserved `__` across `src/train/predict.py` so the existing evaluation harness parses predictions without edits.
- **All 6 Fine-Tuning Models Loaded & Verified (`--load-weights`):**

| Key | Hugging Face ID | Arch | Vocab Size | Parameters | Clean / Noisy Tokens | Status |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `muril` (Priority 1) | `google/muril-base-cased` | `encoder` | 197,258 | 237,557,762 | 9 / 16 | OK |
| `hingmbert` (Priority 2) | `l3cube-pune/hing-mbert` | `encoder` | 119,547 | 177,854,978 | 10 / 16 | OK |
| `mbert` (Priority 3) | `bert-base-multilingual-cased` | `encoder` | 119,547 | 177,854,978 | 10 / 16 | OK |
| `xlmr` | `xlm-roberta-base` | `encoder` | 250,002 | 278,045,186 | 9 / 15 | OK |
| `hingroberta` | `l3cube-pune/hing-roberta` | `encoder` | 250,002 | 278,045,186 | 9 / 15 | OK |
| `byt5` | `google/byt5-small` | `t5_encoder_cls` | 384 | 217,660,418 | 23 / 22 | OK |

- **Prompted LLM Baseline:** Listed as a separate track (`prompt_baselines` in `configs/models.yaml`); **not** trained/run here.

---

## 3. Executed Run: MuRIL Smoke Test Only

> Full multi-seed training (`13, 42, 2026`) was **intentionally not launched** per task instructions (*"Do not automatically launch the full model matrix until the smoke test and data-readiness checks pass"*).

- **Completed Smoke Run:** `muril` | `clean` | `seed=13` | `epochs=1` | `max_train_rows=400` (`batch_size=16`, `lr=2e-5`, `max_len=128`, `bfloat16`) | GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`13.68s`).
- **Checkpoint Saved:** `models_smoke/muril__clean__13__smoke/` (`run_meta.json`, `train_history.csv`, tokenizer, `model.safetensors`).
- **Smoke Validation Metrics (`n=200` clean HiFoX val):**
  - `train_loss=0.6928`, `val_loss=0.6923`, `accuracy=0.5850`, `macro_f1=0.3691`, `f1_non_hate=0.7382`, `f1_hate=0.0000`, `cm=[[117, 0], [83, 0]]`.
- **Smoke Test Metrics (`n=200` on `hifox-test-clean`, `hifox-test-leet-medium`, `hifox-test-missing_space-medium`):**
  - `results/preds_smoke/muril__clean__none__13__hifox-test-*.csv` (exact schema `id,prob_hate,pred,label`).
  - All 3 testsets: `accuracy=0.5800`, `macro_f1=0.3671`, `f1_non_hate=0.7342`, `f1_hate=0.0000`, `cm=[[116, 0], [84, 0]]`, `drop_abs=0.0`, `skipped=0` via `scripts/eval_hifox.py` (`src.eval.run` harness). Because `1` epoch on `400` rows is only `25` optimizer steps at `lr=2e-5`, predictions stayed at the majority non-hate class prior; full 3-epoch `8,564`-row training is needed for real baseline performance.
- **Not Yet Trained (Ready for Colab / GPU):** Full P2 runs (`muril`, `hingmbert`, `mbert`, `xlmr`, `hingroberta`, `byt5`) across seeds `13, 42, 2026`.

---

## 4. Files Created & Modified

- **Created:**
  - `configs/models.yaml`
  - `configs/run_matrix.yaml`
  - `src/train/modeling.py`
  - `src/train/check_models.py`
  - `src/train/finetune.py`
  - `src/train/predict.py`
  - `scripts/eval_hifox.py`
  - `scripts/run_stage.py`
  - `notebooks/colab_gpu_training.ipynb`
  - `docs/train_pipeline.md`
  - `tests/test_train_pipeline.py`
  - `handoff/colab_gpu_pipeline_handoff.md`
- **Modified:**
  - `.gitignore` (added `models/`, `models_smoke/`, `checkpoints/`, `results/preds_smoke/`, `results/eval_smoke/`)
  - `notes/decision_log.md` (logged training & Colab pipeline entry)
  - `results/models_check.csv` (updated from `--load-weights`)
  - `results/preds_smoke/*` & `results/eval_smoke/*` (smoke test outputs)

---

## 5. Tests & Exact Verification Results

- `python -m src.train.check_models --load-weights`: **6 / 6 models OK** (`0` errors).
- `python -m unittest -v tests/test_train_pipeline.py tests/test_eval_metrics.py tests/test_annotation_workflow.py`: **`Ran 16 tests in 6.054s` -> `OK`** (`0` failures, `0` skipped).
- `python scripts/run_stage.py --stage stage1 --models muril hingmbert mbert --dry_run`: **`3 / 3` priority runs verified**.
