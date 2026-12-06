# Decision Log

| date | decision | reason | alternatives |
| :--- | :--- | :--- | :--- |
| 2026-12-06 | Create `src/` modular layout with `configs/`, `docs/`, `notes/`, `data/`, `results/`, `app/`, `notebooks/` | Keep two-person B.Tech project tidy, reproducible, and importable via `python -m src.<pkg>.<mod>` | Flat scripts or notebooks only |
| 2026-12-06 | Split dependencies into `requirements-base.txt` and `requirements-train.txt`; create `.venv` offline without `pip install` | Respect strict no-network/no-download rule during setup while keeping install specs ready | Single `requirements.txt` or online install |
| 2026-12-06 | Do not run `git init`; keep `datasets/` in `.gitignore` | Instructions specified using existing git repo without re-initializing and never tracking `datasets/` or nested `.git` folders | Initializing a new `.git` repo in project root |
| 2026-12-06 | Parse `Indo-HateSpeech_Dataset.xlsx` in `src/data/inventory.py` using stdlib `zipfile` + `xml.etree.ElementTree` when `openpyxl` is absent | Avoid network downloads and keep inventory script runnable offline in read-only mode | Requiring `openpyxl` install |
| 2026-12-06 | Register `Hinglish-Offensive-Text-Classification-main` (Mathur et al. 2018 / ALW2) under `resources` in `configs/paths.yaml` and export `data/processed/lexicon_mathur2018.csv` with empty `canonical` column | It is a profanity lexicon (not a tweet classification dataset, as tweet data is only available on request); no licence file was found and the ALW2 2018 paper (`W18-5118`) must be cited; duplicates are kept and canonical forms left for team review | Treating it as a dataset under `datasets:` or auto-picking canonical forms |

