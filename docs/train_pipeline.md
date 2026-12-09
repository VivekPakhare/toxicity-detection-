# Neural Training Pipeline (`src/train/` & `notebooks/colab_gpu_training.ipynb`)

## 1. Architecture & File Contract

- **Model Registry (`configs/models.yaml`)**:
  - `mbert` -> `bert-base-multilingual-cased` (`max_len=128`, `default_lr=2e-5`)
  - `xlmr` -> `xlm-roberta-base` (`max_len=128`, `default_lr=2e-5`)
  - `muril` -> `google/muril-base-cased` (`max_len=128`, `default_lr=2e-5`, priority 1)
  - `hingmbert` -> `l3cube-pune/hing-mbert` (`max_len=128`, `default_lr=2e-5`, priority 2)
  - `hingroberta` -> `l3cube-pune/hing-roberta` (`max_len=128`, `default_lr=2e-5`)
  - `byt5` -> `google/byt5-small` (`T5EncoderModel + masked mean pooling + linear head`, `max_len=384`, `default_lr=1e-4`)
  - One prompted LLM baseline is handled in a separate prompting track (`prompt_baselines` in `configs/models.yaml`).
- **Training Regimes (`configs/run_matrix.yaml`)**: `clean` (`8,564` rows), `augA` (`17,128` rows), `augAll` (`17,128` rows).
- **Seeds (`configs/config.yaml`)**: `13, 42, 2026`.
- **Predictions (`docs/eval_contract.md` & `src/eval/run.py`)**:
  - Path: `results/preds/{model}__{training}__none__{seed}__{testset}.csv`
  - Exact columns: `id,prob_hate,pred,label` (`pred = int(prob_hate >= 0.5)`).

## 2. Commands (Windows PowerShell / Colab)

```powershell
# 1. Check tokenizer/config/weights compatibility across all 6 models
python -m src.train.check_models --load-weights

# 2. Smoke test (MuRIL clean, 1 epoch, 400 train / 200 val rows -> isolated models_smoke/)
python -m src.train.finetune --model muril --training clean --seed 13 --smoke --force
python -m src.train.predict --model muril --training clean --seed 13 --run_tag smoke --models_dir models_smoke --out_dir results/preds_smoke --testsets hifox-test-clean,hifox-test-leet-medium,hifox-test-missing_space-medium --max_eval_rows 200 --force
python scripts/eval_hifox.py --preds results/preds_smoke --out results/eval_smoke

# 3. Priority P2 runs (dry-run first, then execute)
python scripts/run_stage.py --stage stage1 --models muril hingmbert mbert --dry_run
python scripts/run_stage.py --stage stage1 --models muril hingmbert mbert
```

## 3. Google Colab Usage & Disconnect Resume

1. Open [notebooks/colab_gpu_training.ipynb](../notebooks/colab_gpu_training.ipynb) in Google Colab and enable **GPU Runtime** (T4/L4/A100).
2. Run **Sections 1–8** to install packages, verify CUDA, mount Google Drive (`/content/drive/MyDrive/toxicity_detection`), load existing `data/` splits without regenerating them, and verify models.
3. Run **Section 9A** (MuRIL smoke test) before setting `RUN_FULL_TRAINING = True`.
4. If Colab disconnects mid-run: re-run Sections 1–7, then re-run Section 9 with `force=False`. Atomic staging dirs guarantee interrupted checkpoints are never mistaken for completed runs.
5. Keep `models/`, `models_smoke/`, and private `HiFox_Dataset` data out of public GitHub repositories (`datasets/HiFox_Dataset/README.md` requires prior author permission before publishing).
