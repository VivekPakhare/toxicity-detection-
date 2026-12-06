# Project Setup & Dataset Inventory Summary

## 1. Setup Checklist

### Created
- **Directories**: `configs/`, `src/{data,noise,eval,train,normalize,explain,utils}/` (with `__init__.py` in `src/` and all 7 subpackages), `app/`, `notebooks/`, `results/`, `data/{processed,splits,noisy}/`, `docs/`, `notes/`
- **Virtual environment**: `.venv/` (`python -m venv .venv`)
- **Environment & git config**: `.gitignore`, `requirements-base.txt`, `requirements-train.txt`
- **Project configs & utilities**: `configs/config.yaml`, `configs/paths.yaml`, `src/utils/seed.py` (tested `set_seed(42)`), `src/data/inventory.py`
- **Documentation & outputs**: `README.md`, `notes/decision_log.md`, `docs/dataset_inventory.md`

### Not Installed / Not Run
- `requirements-base.txt` was **not** installed into `.venv` because `pip install` requires network downloads (no local wheelhouse in `pip cache dir`) and `emoji` is not installed globally. (Global Python 3.12.6 already has `pandas`, `numpy`, `scipy`, `scikit-learn`, `PyYAML`, `tqdm`, `matplotlib`, `pyarrow`, `regex`, `jupyter`, and `torch`, so `python -m src.data.inventory` ran offline via global Python; `Indo-HateSpeech_Dataset.xlsx` was parsed using Python stdlib `zipfile` + `xml.etree.ElementTree` since `openpyxl` is absent.)
- `requirements-train.txt` was **not** installed.
- No git repository existed at the project root (`git status` returned `fatal: not a git repository`), and `git init` was **not** run.

---

## 2. Dataset Inventory Summary Table

Full details (per-file listings, schemas, HASOC topic/tree counts, PRISM language counts, and <=100-char example rows) are in `docs/dataset_inventory.md`. None of the 5 datasets contain Git LFS pointers, empty files, or unreadable files.

| Dataset | Files | Rows per split | Text present | Labels | Licence notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HASOC 2021 Subtask 2 | 115 (57 conv pairs + `instructions.pdf`) | train 2,819 (37 convs: 37 parent, 1,892 comment, 890 reply) / test 2,092 (20 convs: 20 parent, 1,311 comment, 761 reply) | Yes | `NONE=2,565`, `HOF=2,346` | `instructions.pdf`: `Copyright © HASOC 2019` (no `LICENSE` file) |
| Bohra et al. 2018 | 11 (`id_annotated.tsv` + scripts/lexicon) | `id_annotated.tsv`: 4,114 (no splits) | **No (IDs only)** | `Normal Speech=2,585`, `Hate Speech=1,529` | `LICENSE` (GPLv3); `README.md`: tweet text on request |
| HiFoX | 9 (Task A & B CSVs + `README.md`/`hf.py`) | Task A & B each: train 8,564 / val 1,836 / test 1,835 (total 12,235) | Yes | Hate `0/1` (6,857/5,378); Fake `0/1` (7,772/4,463); Target `I/O/R`; Severity `L/M/H` | `README.md`: `license: other` (Fair Use; prior permission required to publish) |
| PRISM | 9 (4 CSVs + 3 PNGs + `README.md`) | train 17,704 / val 2,950 / test 8,852 (total 29,506); `prism_cleaned.csv` 29,550 | Yes | Splits: `0=15,799`, `1=13,707` | `README.md`: `license: mit` (no `LICENSE` file) |
| Indo-HateSpeech (optional) | 2 (`Indo-HateSpeech_Dataset.xlsx` + `Readme.pdf`) | 77,926 rows (no splits; 1,360 blank comments) | Yes | `'HS0'=64,194`, `'HS1'=11,034`, `'HSN'=2,698` | none found |

---

## 3. Mismatches & Blockers

### Blockers
1. **Bohra et al. 2018 (`datasets/HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text/id_annotated.tsv`) — IDs only (no text, no word-level language tags):** Contains only `<tweet_id>\t<label>` (helper script `create_mapping.py` expects an unprovided `dataset.tsv`). Per `README.md`, tweet text must be requested from `deepanshuvijay01995@gmail.com`.
2. **Offline setup constraint vs. `.venv` install:** `.venv` has no installed packages yet because installing `requirements-base.txt` (`emoji`, etc.) requires network access; `openpyxl` is also missing globally.
3. **No `.git` in project root:** Cannot track project files in git until a repo is initialized or connected.

### Expectation Mismatches
- **Bohra et al. 2018:** 4,114 rows (`1,529` Hate Speech, `2,585` Normal Speech) vs. expected ~4,575 (`1,661` hate, `2,914` normal) — **461 fewer rows**.
- **HiFoX:** Actual CSV data rows are `8,564` train / `1,836` val / `1,835` test = **12,235** per task vs. expected `8,565 / 1,837 / 1,836 = 12,238` (each file is 1 lower than `README.md`, likely header-row off-by-one).
- **PRISM:** Cleaned splits total **29,506** (exact match), with **4,774** Hinglish rows (`lang` counts: `english=14,994`, `hindi=9,738`, `hinglish=4,774`) vs. expected ~4,783 (**9 fewer** after deduplication; pre-dedup `prism_cleaned.csv` has 4,783 Hinglish rows).
- **HASOC 2021:** Exact match — **4,911** tweets across **57** conversations (all labeled; note topic spelling differences `casteism` in train vs. `castesism` in test).
- **Indo-HateSpeech:** **77,926** rows; raw `Label` cells contain literal single quotes (`'HS0'`, `'HS1'`, `'HSN'`).

---

## 4. Exact Commands to Reproduce

Run from `c:\Users\VIVEK\Desktop\final_year_project\project`:

```powershell
# Verify dataset inventory (uses current Python with pandas & pyyaml installed)
python -m src.data.inventory

# Verify seed utility
python -c "from src.utils.seed import set_seed; set_seed(42); print('seed ok')"

# When network access is allowed, install base dependencies into .venv:
.\.venv\Scripts\Activate.ps1
pip install -r requirements-base.txt
```

