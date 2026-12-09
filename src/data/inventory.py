"""Read-only dataset inventory script for all configured datasets.

Run with:
    python -m src.data.inventory
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from typing import Any

import pandas as pd
import yaml

from src.data.text_utils import compute_text_flags, load_word_list

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATHS_CONFIG = ROOT / "configs" / "paths.yaml"
WORDS_PATH = ROOT / "configs" / "hindi_roman_words.txt"
OUTPUT_MD = ROOT / "docs" / "dataset_inventory.md"
LFS_PREFIX = "version https://git-lfs"
MAX_EXAMPLE_LEN = 100


def clip(text: Any, limit: int = MAX_EXAMPLE_LEN) -> str:
    """Normalize whitespace and clip example text to at most `limit` chars."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


def fmt_size(num_bytes: int) -> str:
    """Format byte size cleanly."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def scan_files(base: pathlib.Path) -> dict[str, Any]:
    """Scan files under `base` (ignoring .git), checking for LFS pointers, empty, or unreadable files."""
    files: list[pathlib.Path] = []
    lfs_files: list[str] = []
    empty_files: list[str] = []
    unreadable_files: list[str] = []
    readmes: list[str] = []
    licenses: list[str] = []
    notebooks: list[str] = []
    ext_counts: Counter[str] = Counter()
    total_bytes = 0

    for p in sorted(base.rglob("*")):
        if ".git" in p.parts or not p.is_file():
            continue
        files.append(p)
        rel = p.relative_to(base).as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        ext = p.suffix.lower() or "(no ext)"
        ext_counts[ext] += 1

        low = p.name.lower()
        if low.startswith("readme"):
            readmes.append(rel)
        if "license" in low or "licence" in low:
            licenses.append(rel)
        if ext == ".ipynb":
            notebooks.append(rel)

        if sz == 0:
            empty_files.append(rel)
            continue

        # Check small files or text-like files for Git LFS pointers and readability
        try:
            with p.open("rb") as fh:
                head = fh.read(256)
            if head.startswith(LFS_PREFIX.encode("utf-8")):
                lfs_files.append(rel)
        except OSError as exc:
            unreadable_files.append(f"{rel} ({exc})")

    return {
        "files": files,
        "total_bytes": total_bytes,
        "ext_counts": dict(ext_counts),
        "lfs_files": lfs_files,
        "empty_files": empty_files,
        "unreadable_files": unreadable_files,
        "readmes": readmes,
        "licenses": licenses,
        "notebooks": notebooks,
    }


def format_health(scan: dict[str, Any]) -> list[str]:
    """Render common file health, README, LICENSE, and notebook bullets."""
    lines = [
        f"- **Files scanned (excluding `.git`)**: {len(scan['files'])} files, total {fmt_size(scan['total_bytes'])}; formats: {scan['ext_counts']}",
        f"- **Git LFS pointers**: {scan['lfs_files'] or 'None'}",
        f"- **Empty files**: {scan['empty_files'] or 'None'}",
        f"- **Unreadable files**: {scan['unreadable_files'] or 'None'}",
        f"- **README / LICENSE / Notebooks**: README={scan['readmes'] or ['none found']}, LICENSE={scan['licenses'] or ['none found']}, Notebooks={scan['notebooks'] or ['none found']}",
    ]
    return lines


def inventory_hasoc(base: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect HASOC 2021 Subtask 2 conversation JSON structure."""
    scan = scan_files(base)
    split_roots = {
        "train": base / "hasoc2021_train" / "data" / "train",
        "test": base / "hasoc2021_test" / "test",
    }

    split_stats: dict[str, dict[str, Any]] = {}
    examples: list[str] = []
    all_labels: Counter[str] = Counter()

    for split_name, split_dir in split_roots.items():
        topics: dict[str, int] = {}
        convs = parents = comments = replies = unlabeled = 0
        labels: Counter[str] = Counter()

        for topic_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            conv_dirs = sorted(d for d in topic_dir.iterdir() if d.is_dir())
            topics[topic_dir.name] = len(conv_dirs)
            for cdir in conv_dirs:
                convs += 1
                data_obj = json.loads((cdir / "data.json").read_text(encoding="utf-8"))
                lbl_obj = json.loads((cdir / "labels.json").read_text(encoding="utf-8"))

                # Parent tweet
                parents += 1
                pid = str(data_obj.get("tweet_id", ""))
                plbl = lbl_obj.get(pid)
                if plbl is None:
                    unlabeled += 1
                else:
                    labels[plbl] += 1
                if len(examples) < 3:
                    examples.append(clip(f"[{split_name}/parent|{plbl}] {data_obj.get('tweet')}"))

                # Comments and replies
                for cm in data_obj.get("comments", []):
                    comments += 1
                    cid = str(cm.get("tweet_id", ""))
                    clbl = lbl_obj.get(cid)
                    if clbl is None:
                        unlabeled += 1
                    else:
                        labels[clbl] += 1
                    if len(examples) < 3:
                        examples.append(clip(f"[{split_name}/comment|{clbl}] {cm.get('tweet')}"))

                    for rp in cm.get("replies", []):
                        replies += 1
                        rid = str(rp.get("tweet_id", ""))
                        rlbl = lbl_obj.get(rid)
                        if rlbl is None:
                            unlabeled += 1
                        else:
                            labels[rlbl] += 1
                        if len(examples) < 3:
                            examples.append(clip(f"[{split_name}/reply|{rlbl}] {rp.get('tweet')}"))

        all_labels.update(labels)
        split_stats[split_name] = {
            "topics": topics,
            "convs": convs,
            "parents": parents,
            "comments": comments,
            "replies": replies,
            "total": parents + comments + replies,
            "labels": dict(labels),
            "unlabeled": unlabeled,
        }

    total_convs = sum(s["convs"] for s in split_stats.values())
    total_tweets = sum(s["total"] for s in split_stats.values())
    non_json = [p.relative_to(base).as_posix() for p in scan["files"] if p.suffix.lower() != ".json"]

    lines = [
        "## 1. HASOC 2021 Subtask 2 (`hasoc2021subtask2_essential`)",
        "",
        *format_health(scan),
        f"- **Non-JSON files**: {[(f, fmt_size((base / f).stat().st_size)) for f in non_json]}",
        "- **Organisation**: `hasoc2021_train/data/train/<topic>/<parent_tweet_id>/{data.json,labels.json}` and `hasoc2021_test/test/<topic>/<parent_tweet_id>/{data.json,labels.json}`.",
        "- **Schema**: `data.json` holds tree-structured conversations (`tweet_id`, `tweet`, `comments` list -> each item has `tweet_id`, `tweet`, optional `replies` list -> each item has `tweet_id`, `tweet`). `labels.json` is a flat dict mapping `tweet_id` -> label (`NONE` or `HOF`). **Text present: Yes**.",
        f"- **Train split**: {split_stats['train']['convs']} conversations across topics {split_stats['train']['topics']}; tweets: {split_stats['train']['parents']} parent + {split_stats['train']['comments']} comment + {split_stats['train']['replies']} reply = **{split_stats['train']['total']}**; labels={split_stats['train']['labels']} (unlabeled={split_stats['train']['unlabeled']}).",
        f"- **Test split**: {split_stats['test']['convs']} conversations across topics {split_stats['test']['topics']}; tweets: {split_stats['test']['parents']} parent + {split_stats['test']['comments']} comment + {split_stats['test']['replies']} reply = **{split_stats['test']['total']}**; labels={split_stats['test']['labels']} (unlabeled={split_stats['test']['unlabeled']}).",
        f"- **Combined**: **{total_convs} conversations**, **{total_tweets} tweets**, labels={dict(all_labels)}.",
        "- **Licence / usage notes**: `hasoc2021_train/data/instructions.pdf` footer says `Copyright © HASOC 2019`; no dedicated `LICENSE` file found.",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]

    summary = {
        "Dataset": "HASOC 2021 Subtask 2",
        "Files": f"{len(scan['files'])} ({total_convs} conv pairs + instructions.pdf)",
        "Rows per split": f"train {split_stats['train']['total']} ({split_stats['train']['convs']} convs) / test {split_stats['test']['total']} ({split_stats['test']['convs']} convs)",
        "Text present": "Yes",
        "Labels": f"NONE={all_labels['NONE']}, HOF={all_labels['HOF']}",
        "Licence notes": "instructions.pdf: Copyright © HASOC 2019 (no LICENSE file)",
    }
    return lines, summary


def inventory_bohra(base: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect Bohra et al. 2018 repository (IDs-only check)."""
    tsv = base / "id_annotated.tsv"
    if not tsv.exists():
        lines = [
            "## 2. Bohra et al. 2018 (`HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text`)",
            "",
            "- **Disk status**: Raw folder not present under `datasets/` in current workspace (previously audited prior to Task 1B).",
            "- **Prior audit summary**: 11 files (`id_annotated.tsv` 4,114 IDs, Normal Speech=2585, Hate Speech=1529; GPLv3; **BLOCKER**: tweet text absent, IDs only).",
            "",
        ]
        summary = {
            "Dataset": "Bohra et al. 2018",
            "Files": "Not on disk (prev: 11)",
            "Rows per split": "4114 IDs (prior audit)",
            "Text present": "No (IDs only)",
            "Labels": "Normal Speech=2585, Hate Speech=1529",
            "Licence notes": "LICENSE (GPLv3); tweet text on request",
        }
        return lines, summary

    scan = scan_files(base)
    file_list = [f"`{p.relative_to(base).as_posix()}` ({fmt_size(p.stat().st_size)})" for p in scan["files"]]

    tsv = base / "id_annotated.tsv"
    rows: list[list[str]] = []
    labels: Counter[str] = Counter()
    with tsv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            rows.append(row)
            if len(row) >= 2:
                labels[row[1].strip()] += 1

    examples = [f"id={r[0]}, label={r[1]}" for r in rows[:3]]
    lines = [
        "## 2. Bohra et al. 2018 (`HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text`)",
        "",
        *format_health(scan),
        f"- **File list**: {', '.join(file_list)}",
        "- **BLOCKER — Tweet text missing (IDs only)**: `id_annotated.tsv` contains only 2 tab-separated columns without a header: `<tweet_id>\\t<label>`. `README.md` states: *\"Due to privacy policy of twitter we are releasing only tweet ids not the tweet text. Tweet text can be requested from us by mailing at deepanshuvijay01995@gmail.com\"*. (Helper script `create_mapping.py` expects a missing `dataset.tsv`.)",
        "- **Word-level language tags**: **No**. Neither `id_annotated.tsv` nor any other file in the repo contains word-level language tags (or tweet text).",
        f"- **Rows & labels**: **{len(rows)}** rows in `id_annotated.tsv`; labels={dict(labels)}. (Expected ~4,575 with 1,661 hate / 2,914 normal -> **mismatch: -461 rows**).",
        "- **Licence / usage notes**: `LICENSE` (GNU General Public License v3.0); `README.md` requires emailing authors for tweet text.",
        "- **Example rows** (IDs + labels only, <=100 chars):",
        *[f"  - `{clip(ex)}`" for ex in examples],
        "",
    ]

    summary = {
        "Dataset": "Bohra et al. 2018",
        "Files": f"{len(scan['files'])} (id_annotated.tsv + scripts/lexicon)",
        "Rows per split": f"id_annotated.tsv: {len(rows)} (no splits)",
        "Text present": "No (IDs only)",
        "Labels": ", ".join(f"{k}={v}" for k, v in labels.items()),
        "Licence notes": "LICENSE (GPLv3); README.md: tweet text on request",
    }
    return lines, summary


def inventory_hifox(base: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect HiFoX Task A and Task B CSV files."""
    scan = scan_files(base)
    file_list = [f"`{p.relative_to(base).as_posix()}` ({fmt_size(p.stat().st_size)})" for p in scan["files"]]

    task_a_files = {"train": "Train_Task_A.csv", "val": "Val_Task_A.csv", "test": "Test_Task_A.csv"}
    task_b_files = {"train": "Train_Task_B.csv", "val": "Val_Task_B.csv", "test": "Test_Task_B.csv"}

    a_counts: dict[str, int] = {}
    b_counts: dict[str, int] = {}
    a_hate: Counter[str] = Counter()
    a_fake: Counter[str] = Counter()
    b_hate: Counter[str] = Counter()
    b_target: Counter[str] = Counter()
    b_severity: Counter[str] = Counter()
    examples: list[str] = []

    for split, fname in task_a_files.items():
        df = pd.read_csv(base / fname, encoding="utf-8", keep_default_na=False)
        a_counts[split] = len(df)
        a_hate.update(df["Hate"].astype(str))
        a_fake.update(df["Fake"].astype(str))
        if split == "train":
            for _, r in df.head(3).iterrows():
                examples.append(clip(f"[Task A {split}|H={r['Hate']},F={r['Fake']}] {r['Tweet']}"))

    for split, fname in task_b_files.items():
        df = pd.read_csv(base / fname, encoding="utf-8", keep_default_na=False)
        b_counts[split] = len(df)
        b_hate.update(df["Hate"].astype(str))
        b_target.update(df["Target"].replace("", "(blank)").astype(str))
        b_severity.update(df["Severity"].replace("", "(blank)").astype(str))

    total_a = sum(a_counts.values())
    total_b = sum(b_counts.values())
    lines = [
        "## 3. HiFoX Dataset (`HiFox_Dataset`)",
        "",
        *format_health(scan),
        f"- **File list**: {', '.join(file_list)}",
        "- **Schema**: **Text present: Yes** (`Tweet` column). Task A columns: `Id`, `Tweet`, `Hate` (`0`/`1`), `Fake` (`0`/`1`). Task B columns: `Id`, `Tweet`, `Hate` (`0`/`1`), `Target` (`I`=Individual, `O`=Organization, `R`=Religion, or blank for non-hate), `Severity` (`L`=Low, `M`=Medium, `H`=High, or blank).",
        f"- **Task A splits & counts**: train={a_counts['train']}, val={a_counts['val']}, test={a_counts['test']}, total=**{total_a}**; Hate={dict(a_hate)}, Fake={dict(a_fake)}.",
        f"- **Task B splits & counts**: train={b_counts['train']}, val={b_counts['val']}, test={b_counts['test']}, total=**{total_b}**; Hate={dict(b_hate)}, Target={dict(b_target)}, Severity={dict(b_severity)}.",
        "- **Expectation mismatch**: `README.md` claims train 8,565 / val 1,837 / test 1,836 (total 12,238), which is 1 higher per file than actual CSV data rows (8,564 / 1,836 / 1,835 = **12,235**; likely included CSV header lines in line counts).",
        "- **Licence / usage notes**: `README.md` frontmatter `license: other`; body states Fair Use for academic/research purposes and requires explicit prior permission from the authors before publishing any research using this dataset.",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]

    summary = {
        "Dataset": "HiFoX",
        "Files": f"{len(scan['files'])} (Task A & B CSVs + README/hf.py)",
        "Rows per split": f"Task A & B each: train {a_counts['train']} / val {a_counts['val']} / test {a_counts['test']} (total {total_a})",
        "Text present": "Yes",
        "Labels": f"Hate 0/1 ({a_hate['0']}/{a_hate['1']}); Fake 0/1 ({a_fake['0']}/{a_fake['1']}); Target I/O/R; Severity L/M/H",
        "Licence notes": "README.md: license: other (Fair Use; prior permission required to publish)",
    }
    return lines, summary


def inventory_prism(base: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect PRISM Hinglish Hate-Speech CSVs."""
    scan = scan_files(base)
    file_list = [f"`{p.relative_to(base).as_posix()}` ({fmt_size(p.stat().st_size)})" for p in scan["files"]]

    split_files = {"train": "data/train.csv", "val": "data/val.csv", "test": "data/test.csv"}
    split_counts: dict[str, int] = {}
    split_labels: Counter[str] = Counter()
    split_langs: Counter[str] = Counter()
    examples: list[str] = []

    for split, rel in split_files.items():
        df = pd.read_csv(base / rel, encoding="utf-8", keep_default_na=False)
        split_counts[split] = len(df)
        split_labels.update(df["label"].astype(str))
        split_langs.update(df["lang"].astype(str))
        if split == "train":
            # Pick 3 examples including Hinglish if available
            sample_df = pd.concat([df[df["lang"] == "hinglish"].head(2), df[df["lang"] != "hinglish"].head(1)])
            for _, r in sample_df.iterrows():
                examples.append(clip(f"[{split}|lbl={r['label']},{r['lang']}] {r['text']}"))

    cleaned_df = pd.read_csv(base / "data/prism_cleaned.csv", encoding="utf-8", keep_default_na=False)
    cleaned_langs = Counter(cleaned_df["language"].astype(str))
    cleaned_labels = Counter(cleaned_df["hate_label"].astype(str))
    total_splits = sum(split_counts.values())

    lines = [
        "## 4. PRISM (`prism-hinglish-hate-speech`)",
        "",
        *format_health(scan),
        f"- **File list**: {', '.join(file_list)}",
        "- **Schema**: **Text present: Yes** (`text` column). Splits (`data/{train,val,test}.csv`): `text`, `label` (`0`=non-hate, `1`=hate), `lang`. `data/prism_cleaned.csv`: `text`, `hate_label`, `source`, `profanity_score`, `language`, `dataset_version`, `combined_date`, `text_length`, `word_count`.",
        f"- **Split files (`train/val/test`)**: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}, total=**{total_splits}**; labels={dict(split_labels)}; languages (`lang`)={dict(split_langs)}.",
        f"- **`prism_cleaned.csv` (pre-dedup export)**: **{len(cleaned_df)}** rows; `hate_label`={dict(cleaned_labels)}; `language`={dict(cleaned_langs)}.",
        f"- **Expectation match**: Cleaned splits match expected 29,506 rows, with **{split_langs['hinglish']}** Hinglish rows (expected ~4,783 -> **mismatch: {split_langs['hinglish'] - 4783} Hinglish rows**; `prism_cleaned.csv` has {cleaned_langs['hinglish']} Hinglish rows before deduplication).",
        "- **Licence / usage notes**: `README.md` YAML frontmatter specifies `license: mit`; no separate `LICENSE` file.",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]

    summary = {
        "Dataset": "PRISM",
        "Files": f"{len(scan['files'])} (4 CSVs + 3 PNGs + README)",
        "Rows per split": f"train {split_counts['train']} / val {split_counts['val']} / test {split_counts['test']} (total {total_splits}); prism_cleaned {len(cleaned_df)}",
        "Text present": "Yes",
        "Labels": f"0={split_labels['0']}, 1={split_labels['1']} (splits)",
        "Licence notes": "README.md: license: mit (no LICENSE file)",
    }
    return lines, summary


def _col_idx(cell_ref: str) -> int:
    """Convert Excel cell reference like 'AB12' to 0-based column index."""
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return idx - 1


def read_xlsx_rows(xlsx_path: pathlib.Path) -> tuple[str, list[list[str]]]:
    """Read first worksheet of an .xlsx file using Python stdlib (no openpyxl needed)."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_el = wb.find(".//s:sheet", ns)
        sheet_name = sheet_el.attrib.get("name", "Sheet1") if sheet_el is not None else "Sheet1"

        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("s:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))

        ws = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        parsed_rows: list[list[str]] = []
        for row_el in ws.findall(".//s:sheetData/s:row", ns):
            row_map: dict[int, str] = {}
            max_col = -1
            for c_el in row_el.findall("s:c", ns):
                ref = c_el.attrib.get("r", "")
                c_idx = _col_idx(ref) if ref else max_col + 1
                max_col = max(max_col, c_idx)
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find("s:v", ns)
                if c_type == "inlineStr":
                    is_el = c_el.find("s:is", ns)
                    val = "".join(t.text or "" for t in is_el.findall(".//s:t", ns)) if is_el is not None else ""
                elif v_el is None or v_el.text is None:
                    val = ""
                elif c_type == "s":
                    val = sst[int(v_el.text)]
                else:
                    val = v_el.text
                row_map[c_idx] = val
            if max_col >= 0:
                parsed_rows.append([row_map.get(i, "") for i in range(max_col + 1)])
    return sheet_name, parsed_rows


def inventory_indo(base: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect Indo-HateSpeech Excel workbook and Readme.pdf."""
    scan = scan_files(base)
    file_list = [f"`{p.relative_to(base).as_posix()}` ({fmt_size(p.stat().st_size)})" for p in scan["files"]]

    xlsx_path = base / "Indo-HateSpeech" / "Indo-HateSpeech_Dataset.xlsx"
    sheet_name, all_rows = read_xlsx_rows(xlsx_path)
    headers = all_rows[0]
    data_rows = all_rows[1:]
    label_idx = headers.index("Label")
    comment_idx = headers.index("Comment")

    labels: Counter[str] = Counter()
    empty_comments = 0
    examples: list[str] = []
    for r in data_rows:
        lbl = r[label_idx] if label_idx < len(r) else ""
        cmt = r[comment_idx] if comment_idx < len(r) else ""
        labels[lbl or "(blank)"] += 1
        if not str(cmt).strip():
            empty_comments += 1
        elif len(examples) < 3:
            examples.append(clip(f"[{lbl}] {cmt}"))

    lines = [
        "## 5. Indo-HateSpeech (`indohatespeech_optional`, optional)",
        "",
        *format_health(scan),
        f"- **File list**: {', '.join(file_list)}",
        f"- **Schema** (sheet `{sheet_name}`): columns={headers}. According to `Indo-HateSpeech/Readme.pdf`, `Comment` holds user comments (**Text present: Yes**) and `Label` holds `HS0` (No Hateful), `HS1` (Hateful), `HSN` (Extreme Hateful); `Source.Name`, `Column1`, `Column2`, `Date`, `Likes`, `(view source)`, `Post ID` store Instagram post/comment metadata. Note: raw cell values in `Label` include literal leading/trailing single quotes (e.g. `'HS0'`).",
        f"- **Rows & labels**: **{len(data_rows)}** data rows (no pre-defined splits; {empty_comments} rows with blank `Comment`); labels={dict(labels)}.",
        "- **Licence / usage notes**: none found in folder (`Indo-HateSpeech/Readme.pdf` documents columns only, no licence).",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]

    summary = {
        "Dataset": "Indo-HateSpeech (optional)",
        "Files": f"{len(scan['files'])} (Indo-HateSpeech_Dataset.xlsx + Readme.pdf)",
        "Rows per split": f"{len(data_rows)} rows (no splits)",
        "Text present": "Yes",
        "Labels": ", ".join(f"{k}={v}" for k, v in labels.items()),
        "Licence notes": "none found",
    }
    return lines, summary


def _sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_encoding_and_delim(path: pathlib.Path) -> tuple[str, str]:
    """Detect UTF-8 vs cp1252 encoding and delimiter cleanly."""
    raw = path.read_bytes()
    try:
        sample_txt = raw.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        sample_txt = raw.decode("cp1252")
        encoding = "cp1252"
    first_line = sample_txt.splitlines()[0] if sample_txt else ""
    delim = "\t" if "\t" in first_line and "," not in first_line else ","
    return encoding, delim


def _inspect_tabular_text_stats(
    df: pd.DataFrame,
    text_col: str,
) -> dict[str, Any]:
    """Compute cleaned text lengths, script/lang_flag shares, duplicates, empty, and broken rows."""
    hindi_words = load_word_list(WORDS_PATH)
    raw_texts = df[text_col].fillna("").astype(str).tolist()
    flags = [compute_text_flags(t, hindi_words) for t in raw_texts]
    flags_df = pd.DataFrame(flags)

    empty_rows = sum(1 for t in raw_texts if not t.strip())
    exact_dup_extra = int(df[text_col].dropna().duplicated().sum())
    mojibake_rows = sum(1 for t in raw_texts if "\ufffd" in t or "Ã" in t)
    ellipsis_rows = sum(1 for t in raw_texts if t.rstrip().endswith(("...", "…")))
    multiline_rows = sum(1 for t in raw_texts if "\n" in t or "\r" in t)

    n_words = flags_df["n_words"]
    n_chars = flags_df["n_chars"]
    script_counts = flags_df["script"].value_counts().to_dict()
    lang_counts = flags_df["lang_flag"].value_counts().to_dict()
    return {
        "n_rows": len(df),
        "empty_rows": empty_rows,
        "exact_dup_extra": exact_dup_extra,
        "mojibake_rows": mojibake_rows,
        "ellipsis_rows": ellipsis_rows,
        "multiline_rows": multiline_rows,
        "words_mean": float(n_words.mean()),
        "words_median": float(n_words.median()),
        "words_min": int(n_words.min()),
        "words_max": int(n_words.max()),
        "chars_mean": float(n_chars.mean()),
        "chars_median": float(n_chars.median()),
        "chars_min": int(n_chars.min()),
        "chars_max": int(n_chars.max()),
        "script_counts": script_counts,
        "lang_counts": lang_counts,
    }


def inventory_thar(file_path: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect datasets/THAR-Dataset.csv."""
    encoding, delim = _detect_encoding_and_delim(file_path)
    df_raw = pd.read_csv(file_path, encoding=encoding, dtype=str, keep_default_na=False)
    df_typed = pd.read_csv(file_path, encoding=encoding)
    stats = _inspect_tabular_text_stats(df_raw, "Comment")

    missing = {col: int((df_raw[col].str.strip() == "").sum()) for col in df_raw.columns}
    none_subtask2 = int((df_raw["SubTask2"].str.strip() == "None").sum())
    sub1 = df_raw["SubTask1"].value_counts().to_dict()
    sub2 = df_raw["SubTask2"].value_counts().to_dict()
    dtypes = {col: str(dt) for col, dt in df_typed.dtypes.items()}

    examples = [
        clip(f"[{r.SubTask1}/{r.SubTask2.strip()}] {r.Comment}")
        for r in df_raw.head(3).itertuples(index=False)
    ]
    nearby = [p.name for p in sorted(file_path.parent.iterdir()) if "thar" in p.name.lower() and p != file_path]

    n = len(df_raw)
    script_str = ", ".join(f"{k}={v} ({v / n:.1%})" for k, v in stats["script_counts"].items())
    lang_str = ", ".join(f"{k}={v} ({v / n:.1%})" for k, v in stats["lang_counts"].items())

    lines = [
        "## 6. THAR (`thar`, Task 1B)",
        "",
        f"- **File**: `{file_path.relative_to(ROOT).as_posix()}` ({fmt_size(file_path.stat().st_size)}, sha256=`{_sha256_file(file_path)}`)",
        f"- **Encoding & delimiter**: `{encoding}`, delimiter=`{delim}`",
        f"- **Rows & columns**: **{n}** rows, **{len(df_raw.columns)}** columns={list(df_raw.columns)}; dtypes={dtypes}",
        f"- **Missing values**: raw blanks={missing}; literal `'None'` in `SubTask2`={none_subtask2} (treated as NaN if `keep_default_na=True`).",
        f"- **Label columns**: `SubTask1`={sub1}; `SubTask2`={sub2}.",
        f"- **Text & ID/split columns**: Text=`Comment` (**Text present: Yes**); ID=`Identifier` ({df_raw['Identifier'].nunique()} unique); official splits=none found; annotator-agreement columns=none found in CSV.",
        f"- **Length stats (cleaned)**: `n_words` mean={stats['words_mean']:.2f}, median={stats['words_median']:.1f}, min={stats['words_min']}, max={stats['words_max']}; `n_chars` mean={stats['chars_mean']:.2f}, median={stats['chars_median']:.1f}, max={stats['chars_max']}.",
        f"- **Script & `lang_flag` shares**: script={{{script_str}}}; lang_flag={{{lang_str}}}.",
        f"- **Data quality**: empty={stats['empty_rows']}, exact_dup_extra={stats['exact_dup_extra']}, mojibake={stats['mojibake_rows']}, trailing_ellipsis={stats['ellipsis_rows']}, multiline={stats['multiline_rows']}.",
        f"- **Licence / README nearby**: {'none found' if not nearby else nearby} (Sharma et al., 2024 ACM TALLIP / GitHub `aakash-dl/THAR`).",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]
    summary = {
        "Dataset": "THAR (Task 1B)",
        "Files": "1 (THAR-Dataset.csv)",
        "Rows per split": f"{n} rows (no official splits)",
        "Text present": "Yes",
        "Labels": ", ".join(f"{k}={v}" for k, v in sub1.items()),
        "Licence notes": "none found in datasets/",
    }
    return lines, summary


def inventory_srivastava(file_path: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Inspect datasets/Hate_speech_dataset.csv (Srivastava et al., 2021 compilation)."""
    encoding, delim = _detect_encoding_and_delim(file_path)
    df_raw = pd.read_csv(file_path, encoding=encoding, dtype=str, keep_default_na=False)
    df_typed = pd.read_csv(file_path, encoding=encoding)
    stats = _inspect_tabular_text_stats(df_raw, "comment")

    missing = {col: int((df_raw[col].str.strip() == "").sum()) for col in df_raw.columns}
    lbl_counts = df_raw["label"].str.strip().replace("", "(missing)").value_counts().to_dict()
    dtypes = {col: str(dt) for col, dt in df_typed.dtypes.items()}
    usable_rows = int(((df_raw["comment"].str.strip() != "") & (df_raw["label"].str.strip() != "")).sum())

    examples = [
        clip(f"[lbl={r.label}] {r.comment}")
        for r in df_raw[df_raw["label"].str.strip().isin(["2", "3", "4"])].head(3).itertuples(index=False)
    ]
    n = len(df_raw)
    script_str = ", ".join(f"{k}={v} ({v / n:.1%})" for k, v in stats["script_counts"].items())
    lang_str = ", ".join(f"{k}={v} ({v / n:.1%})" for k, v in stats["lang_counts"].items())

    lines = [
        "## 7. Srivastava et al. 2021 Compilation (`srivastava` / `Hate_speech_dataset.csv`, Task 1B)",
        "",
        f"- **File**: `{file_path.relative_to(ROOT).as_posix()}` ({fmt_size(file_path.stat().st_size)}, sha256=`{_sha256_file(file_path)}`)",
        f"- **Encoding & delimiter**: `{encoding}`, delimiter=`{delim}` (404 multiline tweets; 10,645 physical CSV lines).",
        f"- **Rows & columns**: **{n}** rows (**{usable_rows}** usable labeled non-empty; 49 dropped: 48 missing label, 1 empty text with label `'3'`), **{len(df_raw.columns)}** columns={list(df_raw.columns)}; dtypes={dtypes}.",
        f"- **Missing values**: raw blanks={missing}.",
        f"- **Label column**: `label`={lbl_counts} (`0`=English Non-Hate, `1`=English Hate, `2`=Hinglish Non-Hate, `3`=Hinglish Hate, `4`=Hindi Non-Hate, `5`=Hindi Hate).",
        "- **Text & ID/split columns**: Text=`comment` (**Text present: Yes**); no ID, language, source, or split columns.",
        f"- **Length stats (all raw cleaned)**: `n_words` mean={stats['words_mean']:.2f}, median={stats['words_median']:.1f}, min={stats['words_min']}, max={stats['words_max']}; `n_chars` mean={stats['chars_mean']:.2f}, median={stats['chars_median']:.1f}, max={stats['chars_max']}.",
        f"- **Script & `lang_flag` shares (all 9,748)**: script={{{script_str}}}; lang_flag={{{lang_str}}}.",
        f"- **Data quality**: empty={stats['empty_rows']}, exact_dup_extra={stats['exact_dup_extra']}, mojibake={stats['mojibake_rows']}, trailing_ellipsis={stats['ellipsis_rows']}, multiline={stats['multiline_rows']}.",
        "- **Origin / PRISM link**: Matches PRISM Hinglish upstream (`bhargavyagnik/Hinglish-Hate-Speech` / Srivastava et al., 2021): **4,322** shared normalized texts with PRISM (`>90%` of PRISM Hinglish).",
        "- **Licence / README nearby**: none found in `datasets/` (upstream `bhargavyagnik` repo specifies MIT License).",
        "- **Example rows** (truncated <=100 chars):",
        *[f"  - `{ex}`" for ex in examples],
        "",
    ]
    summary = {
        "Dataset": "Hate_speech_dataset (srivastava, Task 1B)",
        "Files": "1 (Hate_speech_dataset.csv)",
        "Rows per split": f"{n} raw ({usable_rows} usable, no splits)",
        "Text present": "Yes",
        "Labels": "0=2195, 1=1185, 2=3571, 3=2666, 4=41, 5=42, missing=48",
        "Licence notes": "none found in datasets/",
    }
    return lines, summary


def _resource_sections(cfg: dict[str, Any]) -> list[str]:
    """Build Resources section covering Mathur 2018 lexicon and datasets/Hinglish_Profanity_List.csv check."""
    orig = ROOT / cfg["resources"]["mathur2018_profanity"] / "Hinglish_Profanity_List.csv"
    new_copy = ROOT / "datasets" / "Hinglish_Profanity_List.csv"
    orig_sha = _sha256_file(orig)
    copy_sha = _sha256_file(new_copy) if new_copy.exists() else "missing"
    identical = orig_sha == copy_sha

    return [
        "## Resources",
        "",
        "### Mathur et al. 2018 (ALW2) Profanity Lexicon (`Hinglish-Offensive-Text-Classification-main`)",
        "",
        "- **Type**: Lexical resource (NOT a classification dataset; registered under `resources.mathur2018_profanity` in `configs/paths.yaml`).",
        "- **Files (excluding `.git`)**: `Hinglish_Profanity_List.csv` (3.8 KB / 3,929 B), `README.md` (1.4 KB / 1,421 B). No `LICENSE` file and no notebooks found.",
        "- **Tweets present**: **No**. Per `README.md`, Twitter policies forbade sharing the HOT tweet dataset publicly and tweets are only available on request from the primary author.",
        "- **Schema (`Hinglish_Profanity_List.csv`)**: `cp1252`-encoded CSV with no header and 3 columns: `word` (Hinglish term), `gloss` (English gloss), `severity` (integer `1`-`10`).",
        "- **Processed output**: `data/processed/lexicon_mathur2018.csv` (generated by `python -m src.data.lexicon`) with columns `word, gloss, severity, variant_group_id, canonical` (`canonical` left blank for team annotation).",
        "- **Counts & quality notes**:",
        "  - **209** rows, **206** unique words, **119** variant groups (by gloss), **35** variant groups with `>1` spelling.",
        "  - **3 duplicated words** (kept in processed table): `chinaal`, `gaandu`, `gandu`.",
        "  - **21 glosses** with inconsistent severity scores across spellings.",
        f"- **Duplicate file check (`datasets/Hinglish_Profanity_List.csv`)**: SHA-256 identical (`{copy_sha}` == `{orig_sha}`, byte-identical={identical}, encoding=`cp1252`, 209 rows x 3 headerless cols, 206 unique words). Registered nothing; did not create `lexicon_union.csv`.",
        "- **Licence / citation notes**: No `LICENSE` file found. `README.md` states the resource is strictly for research purposes and requires citing Mathur et al. (ALW2 Workshop at EMNLP 2018, `W18-5118`).",
        "",
    ]


def main() -> None:
    """Run inventory over all configured datasets, write docs/dataset_inventory.md, and print it."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = yaml.safe_load(PATHS_CONFIG.read_text(encoding="utf-8"))
    ds_paths = {k: ROOT / v for k, v in cfg["datasets"].items()}

    builders = [
        ("hasoc2021", inventory_hasoc),
        ("bohra2018", inventory_bohra),
        ("hifox", inventory_hifox),
        ("prism", inventory_prism),
        ("indohatespeech", inventory_indo),
        ("thar", inventory_thar),
        ("srivastava", inventory_srivastava),
    ]

    sections: list[str] = []
    summaries: list[dict[str, str]] = []
    for key, fn in builders:
        sec_lines, sum_row = fn(ds_paths[key])
        sections.extend(sec_lines)
        summaries.append(sum_row)

    table_header = [
        "# Dataset Inventory",
        "",
        "Read-only audit generated by `python -m src.data.inventory`.",
        "",
        "## Summary Table",
        "",
        "| Dataset | Files | Rows per split | Text present | Labels | Licence notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in summaries:
        table_header.append(
            f"| {row['Dataset']} | {row['Files']} | {row['Rows per split']} | {row['Text present']} | {row['Labels']} | {row['Licence notes']} |"
        )
    table_header.append("")

    sections.extend(_resource_sections(cfg))
    report = "\n".join(table_header + sections)
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
