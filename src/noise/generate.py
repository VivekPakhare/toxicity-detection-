"""Deterministic Hinglish synthetic noise generator, noisy dataset builder, and audits.

Run generation + automatic checks + human validation/annotation exports with:
    python -m src.noise.generate --all
"""

from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
import random
import re
import sys
from collections import Counter

import pandas as pd
import yaml
from scipy.stats import fisher_exact, mannwhitneyu

from src.data.text_utils import edit_distance
from src.noise.detect import HIFOX_EMOJI_TAGS, load_spelling_variants
from src.noise.run import load_dataset_splits

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
SPELLING_PATH = ROOT / "configs" / "spelling_variants.yaml"
DEVANAGARI_MAP_PATH = ROOT / "configs" / "devanagari_map.yaml"
NOISE_RATES_PATH = ROOT / "configs" / "noise_rates.yaml"
LEXICON_CSV = ROOT / "data" / "processed" / "lexicon_mathur2018.csv"
NOISY_DIR = ROOT / "data" / "noisy"
DATA_NOISE_DIR = ROOT / "data" / "noise"
RESULTS_NOISE_DIR = ROOT / "results" / "noise"

LEVEL_PROBS = {"low": 0.15, "medium": 0.35, "high": 0.70}
FAMILY_A = ["spelling_variation", "elongation", "emoji", "punct_repeat"]
FAMILY_B = ["masking", "leet", "script_mix", "missing_space"]
ALL_SINGLE_TYPES = FAMILY_A + FAMILY_B
MIXED_POOL = ["spelling_variation", "elongation", "emoji", "missing_space", "masking"]

UNICODE_EMOJIS = ["😂", "🤣", "👍", "🙏", "❤️", "😡", "😢", "🔥", "👏", "🤔", "😭", "💯"]
HIFOX_TAG_LIST = sorted(f"<{t}>" for t in HIFOX_EMOJI_TAGS)
LEET_MAP = {"a": "@", "o": "0", "s": "$", "e": "3", "i": "1"}
PUNCT_CHOICES = ["!!!", "???", "...."]

# Order matters: protected tokens first so URLs, tags, handles, hashtags, and digits are never split.
TOKENIZER_RE = re.compile(
    r"(?P<protected>"
    r"https?://\S+|www\.\S+"
    r"|<[a-zA-Z0-9_]+>"
    r"|(?<!\w)@\w+"
    r"|#\w+"
    r"|\b[\w.+-]+@[\w-]+\.[\w.-]+\b"
    r"|[A-Za-z0-9_]*\d[A-Za-z0-9_.,:-]*"
    r")"
    r"|(?P<alpha>[A-Za-z]+)"
    r"|(?P<space>\s+)"
    r"|(?P<other>.)",
    re.UNICODE,
)


def _load_resources() -> dict[str, object]:
    """Load spelling holdout splits, lexicon variant groups, and Devanagari mapping."""
    canon_map, _ = load_spelling_variants(SPELLING_PATH)
    non_canon_pairs: list[tuple[str, str]] = []
    for canon, forms in canon_map.items():
        for form in forms[1:]:
            non_canon_pairs.append((canon, form))
    rng_split = random.Random(13)
    shuffled = non_canon_pairs[:]
    rng_split.shuffle(shuffled)
    mid = len(shuffled) // 2

    def _to_lookup(pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for c, f in pairs:
            out.setdefault(c, []).append(f)
        return out

    train_forms = _to_lookup(shuffled[:mid])
    test_forms = _to_lookup(shuffled[mid:])
    all_forms = _to_lookup(non_canon_pairs)

    lex_df = pd.read_csv(LEXICON_CSV, encoding="utf-8", keep_default_na=False)
    lex_words = {str(w).strip().lower() for w in lex_df["word"] if str(w).strip().isalpha() and len(str(w).strip()) >= 3}
    lex_variants: dict[str, list[str]] = {}
    for _, grp in lex_df.groupby("variant_group_id"):
        forms = sorted({str(w).strip().lower() for w in grp["word"] if str(w).strip().isalpha() and len(str(w).strip()) >= 3})
        if len(forms) >= 2:
            for w in forms:
                alts = [a for a in forms if a != w and 1 <= edit_distance(w, a) <= 3]
                if alts:
                    lex_variants[w] = alts

    dev_map = yaml.safe_load(DEVANAGARI_MAP_PATH.read_text(encoding="utf-8"))
    dev_map = {str(k).lower(): str(v) for k, v in dev_map.items()}

    return {
        "train_forms": train_forms,
        "test_forms": test_forms,
        "all_forms": all_forms,
        "lex_words": lex_words,
        "lex_variants": lex_variants,
        "dev_map": dev_map,
    }


RESOURCES = _load_resources()


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split text into lossless `(kind, value)` spans."""
    return [(m.lastgroup or "other", m.group(0)) for m in TOKENIZER_RE.finditer(text)]


def _match_case(orig: str, repl: str) -> str:
    """Preserve ALLCAPS or Titlecase when replacing an alphabetic token."""
    if orig.isupper():
        return repl.upper()
    if orig.istitle():
        return repl.capitalize()
    return repl


def _phonetic_variants(tok_low: str) -> list[str]:
    """Generate rule-based phonetic Hinglish variants within edit distance 3."""
    cands: list[str] = []
    # (a) Drop interior vowels
    if len(tok_low) >= 4:
        v_dropped = tok_low[0] + re.sub(r"[aeiou]", "", tok_low[1:-1]) + tok_low[-1]
        if v_dropped != tok_low and 1 <= edit_distance(tok_low, v_dropped) <= 3:
            cands.append(v_dropped)
    # (b) Shorten or double vowels
    for pat, sub in [("aa", "a"), ("ee", "i"), ("oo", "u"), ("a", "aa"), ("i", "ee"), ("u", "oo")]:
        idx = tok_low.find(pat, 1)
        if idx != -1:
            v_mod = tok_low[:idx] + sub + tok_low[idx + len(pat) :]
            if v_mod != tok_low and 1 <= edit_distance(tok_low, v_mod) <= 3:
                cands.append(v_mod)
    # (c) Drop final n of -un words (kyun -> kyu)
    if tok_low.endswith("un") and len(tok_low) >= 4:
        cands.append(tok_low[:-1])
    # (d) Double a single interior consonant
    for i in range(1, len(tok_low) - 1):
        ch = tok_low[i]
        if ch not in "aeiou" and tok_low[i - 1] != ch and tok_low[i + 1] != ch:
            d_mod = tok_low[:i] + ch + tok_low[i:]
            if 1 <= edit_distance(tok_low, d_mod) <= 3:
                cands.append(d_mod)
                break
    return list(dict.fromkeys(cands))


def _choose_indices(eligible: list[int], prob: float, rng: random.Random) -> set[int]:
    """Select eligible indices with probability `prob`, guaranteeing >=1 if `eligible` is non-empty."""
    if not eligible:
        return set()
    chosen = {i for i in eligible if rng.random() < prob}
    if not chosen:
        chosen.add(rng.choice(eligible))
    return chosen


def _apply_spelling(tokens: list[tuple[str, str]], prob: float, rng: random.Random, variant_split: str) -> tuple[str, int]:
    dict_map = RESOURCES["train_forms"] if variant_split == "train_forms" else (
        RESOURCES["test_forms"] if variant_split == "test_forms" else RESOURCES["all_forms"]
    )
    lex_vars: dict[str, list[str]] = RESOURCES["lex_variants"]  # type: ignore[assignment]
    eligible = [i for i, (k, v) in enumerate(tokens) if k == "alpha" and len(v) >= 3]
    if not eligible:
        return "".join(v for _, v in tokens), 0

    chosen = _choose_indices(eligible, prob, rng)
    out = [v for _, v in tokens]
    changes = 0
    for i in sorted(chosen):
        orig = tokens[i][1]
        low = orig.lower()
        pool: list[str] = []
        if low in dict_map:
            pool.extend(dict_map[low])
        if low in lex_vars:
            pool.extend(lex_vars[low])
        if not pool:
            pool.extend(_phonetic_variants(low))
        pool = [p for p in pool if p != low and 1 <= edit_distance(low, p) <= 3]
        if pool:
            out[i] = _match_case(orig, rng.choice(pool))
            changes += 1
    return "".join(out), changes


def _apply_elongation(tokens: list[tuple[str, str]], prob: float, rng: random.Random) -> tuple[str, int]:
    eligible = [i for i, (k, v) in enumerate(tokens) if k == "alpha" and len(v) >= 3]
    if not eligible:
        return "".join(v for _, v in tokens), 0
    chosen = _choose_indices(eligible, prob, rng)
    out = [v for _, v in tokens]
    for i in chosen:
        tok = out[i]
        vowel_pos = [j for j, ch in enumerate(tok) if ch.lower() in "aeiou"]
        pos = rng.choice(vowel_pos) if vowel_pos else len(tok) - 1
        extra = rng.randint(2, 4)
        out[i] = tok[:pos] + tok[pos] * (extra + 1) + tok[pos + 1 :]
    return "".join(out), len(chosen)


def _apply_masking(tokens: list[tuple[str, str]], prob: float, rng: random.Random) -> tuple[str, int]:
    lex_words: set[str] = RESOURCES["lex_words"]  # type: ignore[assignment]
    eligible = [i for i, (k, v) in enumerate(tokens) if k == "alpha" and len(v) >= 3 and v.lower() in lex_words]
    if not eligible:
        return "".join(v for _, v in tokens), 0
    chosen = _choose_indices(eligible, prob, rng)
    out = [v for _, v in tokens]
    for i in chosen:
        tok = out[i]
        interior = list(range(1, len(tok) - 1))
        n_mask = 1 if len(interior) == 1 else rng.randint(1, 2)
        mask_idx = set(rng.sample(interior, n_mask))
        out[i] = "".join("*" if j in mask_idx else ch for j, ch in enumerate(tok))
    return "".join(out), len(chosen)


def _apply_leet(tokens: list[tuple[str, str]], prob: float, rng: random.Random) -> tuple[str, int]:
    eligible: list[int] = []
    for i, (k, v) in enumerate(tokens):
        if k == "alpha" and len(v) >= 4:
            if any(ch.lower() in LEET_MAP for ch in v[1:-1]):
                eligible.append(i)
    if not eligible:
        return "".join(v for _, v in tokens), 0
    chosen = _choose_indices(eligible, prob, rng)
    out = [v for _, v in tokens]
    changes = 0
    for i in chosen:
        tok = out[i]
        cands = [j for j in range(1, len(tok) - 1) if tok[j].lower() in LEET_MAP]
        pos = rng.choice(cands)
        out[i] = tok[:pos] + LEET_MAP[tok[pos].lower()] + tok[pos + 1 :]
        changes += 1
    return "".join(out), changes


def _apply_emoji(tokens: list[tuple[str, str]], prob: float, rng: random.Random, style: str, glued: bool = False) -> tuple[str, int]:
    eligible = [i for i, (k, v) in enumerate(tokens) if k == "alpha" and len(v) >= 3]
    if not eligible:
        return "".join(v for _, v in tokens), 0
    if glued and style != "unicode":
        return "".join(v for _, v in tokens), 0

    chosen = sorted(_choose_indices(eligible, prob, rng))
    # Cap inserted positions at 1..2 per text for naturalness unless high level asks for more; prompt says "insert 1 to 2 emojis after random tokens"
    n_insert = min(len(chosen), rng.randint(1, 2))
    chosen_set = set(rng.sample(chosen, n_insert))
    out = [v for _, v in tokens]
    for i in chosen_set:
        if glued:
            out[i] = out[i] + rng.choice(UNICODE_EMOJIS)
        elif style == "tag":
            out[i] = out[i] + " " + rng.choice(HIFOX_TAG_LIST)
        else:
            out[i] = out[i] + " " + rng.choice(UNICODE_EMOJIS)
    return "".join(out), len(chosen_set)


def _apply_script_mix(tokens: list[tuple[str, str]], prob: float, rng: random.Random) -> tuple[str, int]:
    dev_map: dict[str, str] = RESOURCES["dev_map"]  # type: ignore[assignment]
    eligible = [i for i, (k, v) in enumerate(tokens) if k == "alpha" and v.lower() in dev_map]
    if not eligible:
        return "".join(v for _, v in tokens), 0
    chosen = _choose_indices(eligible, prob, rng)
    out = [v for _, v in tokens]
    for i in chosen:
        out[i] = dev_map[out[i].lower()]
    return "".join(out), len(chosen)


def _apply_punct_repeat(tokens: list[tuple[str, str]], level: str, rng: random.Random) -> tuple[str, int]:
    has_alpha = any(k == "alpha" and len(v) >= 3 for k, v in tokens)
    if not has_alpha:
        return "".join(v for _, v in tokens), 0
    base = rng.choice(PUNCT_CHOICES)
    extra = 0 if level == "low" else (1 if level == "medium" else 2)
    suffix = base + base[-1] * extra
    raw = "".join(v for _, v in tokens).rstrip()
    return raw + suffix, 1


def _apply_missing_space(tokens: list[tuple[str, str]], prob: float, rng: random.Random) -> tuple[str, int]:
    # Site 1: space after [!?.,] before an alpha token; Site 2: single space between two alpha tokens (at least one <=4 chars)
    sites: list[int] = []
    for i, (k, v) in enumerate(tokens):
        if k != "space" or i == 0 or i == len(tokens) - 1:
            continue
        prev_k, prev_v = tokens[i - 1]
        next_k, next_v = tokens[i + 1]
        if prev_k == "other" and prev_v in {"!", "?", ".", ","} and next_k == "alpha":
            if i >= 2 and tokens[i - 2][0] == "alpha":
                sites.append(i)
        elif prev_k == "alpha" and next_k == "alpha" and (len(prev_v) <= 4 or len(next_v) <= 4):
            sites.append(i)
    if not sites:
        return "".join(v for _, v in tokens), 0
    chosen = _choose_indices(sites, prob, rng)
    out = ["" if i in chosen else v for i, (_, v) in enumerate(tokens)]
    return "".join(out), len(chosen)


def perturb(
    text: str,
    noise_type: str,
    level: str,
    rng: random.Random,
    style: str = "unicode",
    variant_split: str = "all",
) -> tuple[str, int]:
    """Apply a single synthetic noise perturbation deterministically, returning (text_noisy, n_changes)."""
    if level not in LEVEL_PROBS:
        raise ValueError(f"Unknown level: {level!r}")
    prob = LEVEL_PROBS[level]

    if noise_type == "mixed":
        pool = MIXED_POOL[:]
        rng.shuffle(pool)
        k_types = rng.randint(2, 3)
        chosen_types = pool[:k_types]
        cur = text
        total_changes = 0
        for sub_type in chosen_types:
            cur, ch = perturb(cur, sub_type, level, rng, style=style, variant_split=variant_split)
            total_changes += ch
        # Ensure at least one non-masking change if masking alone found no lexicon token
        if total_changes == 0:
            for sub_type in pool:
                if sub_type != "masking":
                    cur, ch = perturb(cur, sub_type, level, rng, style=style, variant_split=variant_split)
                    total_changes += ch
                    if total_changes > 0:
                        break
        return cur, total_changes

    tokens = _tokenize(text)
    if noise_type in {"spelling_variation", "spelling_seen", "spelling_unseen"}:
        v_split = "train_forms" if noise_type == "spelling_seen" else (
            "test_forms" if noise_type == "spelling_unseen" else variant_split
        )
        return _apply_spelling(tokens, prob, rng, v_split)
    if noise_type == "elongation":
        return _apply_elongation(tokens, prob, rng)
    if noise_type == "masking":
        return _apply_masking(tokens, prob, rng)
    if noise_type == "leet":
        return _apply_leet(tokens, prob, rng)
    if noise_type == "emoji":
        return _apply_emoji(tokens, prob, rng, style=style, glued=False)
    if noise_type == "emoji_glued":
        return _apply_emoji(tokens, prob, rng, style=style, glued=True)
    if noise_type == "script_mix":
        return _apply_script_mix(tokens, prob, rng)
    if noise_type == "punct_repeat":
        return _apply_punct_repeat(tokens, level, rng)
    if noise_type == "missing_space":
        return _apply_missing_space(tokens, prob, rng)
    raise ValueError(f"Unknown noise_type: {noise_type!r}")


def _stream_rng(base_seed: int, label: str) -> random.Random:
    """Create an isolated deterministic RNG from a base seed and stream tag."""
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _load_natural_rate_map() -> dict[tuple[str, str], float]:
    """Read per-text natural noise rates from configs/noise_rates.yaml."""
    raw = yaml.safe_load(NOISE_RATES_PATH.read_text(encoding="utf-8"))
    rate_map: dict[tuple[str, str], float] = {}
    for ds, ds_info in raw.items():
        for det, info in ds_info["detectors"].items():
            pt = info.get("per_text")
            if pt is not None:
                rate_map[(ds, det)] = float(pt["rate"])
    return rate_map


def _canonical_suggestion(text: str) -> str:
    """Suggest canonical text: map configs/spelling_variants back to canonical and collapse elongations."""
    _, non_canon = load_spelling_variants(SPELLING_PATH)
    tokens = _tokenize(text)
    out: list[str] = []
    for kind, val in tokens:
        if kind == "alpha":
            low = val.lower()
            if low in non_canon:
                out.append(_match_case(val, non_canon[low]))
            else:
                collapsed = re.sub(r"([A-Za-z])\1{2,}", r"\1", val)
                out.append(collapsed)
        else:
            out.append(val)
    return "".join(out)


def generate_noisy_datasets(test_seed: int, train_seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Generate test-time noisy CSVs, HiFoX train augmentations, and generator report metrics."""
    NOISY_DIR.mkdir(parents=True, exist_ok=True)
    rate_map = _load_natural_rate_map()

    indo_test_full = load_dataset_splits("indohatespeech", ["test"], usable_indo=True)
    indo_test_2k = indo_test_full.sample(n=min(2000, len(indo_test_full)), random_state=13).reset_index(drop=True)

    test_targets = [
        ("hifox", "val", load_dataset_splits("hifox", ["val"]), "tag"),
        ("hifox", "test", load_dataset_splits("hifox", ["test"]), "tag"),
        ("hasoc2021", "test", load_dataset_splits("hasoc2021", ["test"]), "unicode"),
        ("indohatespeech", "test", indo_test_2k, "unicode"),
    ]

    report_rows: list[dict[str, object]] = []
    file_inventory: list[dict[str, object]] = []

    rate_key_map = {
        "spelling_seen": "spelling_variant",
        "spelling_unseen": "spelling_variant",
        "punct_repeat": "repeated_punct",
    }

    for ds, sp, df, style in test_targets:
        types = [
            "spelling_seen",
            "spelling_unseen",
            "elongation",
            "masking",
            "leet",
            "emoji",
            "script_mix",
            "punct_repeat",
            "missing_space",
            "mixed",
        ]
        if style == "unicode":
            types.append("emoji_glued")

        for ntype in types:
            for level in ["low", "medium", "high"]:
                rng = _stream_rng(test_seed, f"{ds}:{sp}:{ntype}:{level}")
                noisy_texts: list[str] = []
                n_changes_list: list[int] = []
                changed_list: list[int] = []
                for txt in df["text"]:
                    t_noisy, n_ch = perturb(txt, ntype, level, rng, style=style)
                    noisy_texts.append(t_noisy)
                    n_changes_list.append(n_ch)
                    changed_list.append(int(n_ch > 0))

                out_df = pd.DataFrame(
                    {
                        "id": df["id"].values,
                        "text_orig": df["text"].values,
                        "text_noisy": noisy_texts,
                        "noise_type": ntype,
                        "level": level,
                        "changed": changed_list,
                        "n_changes": n_changes_list,
                        "hate": df["hate"].values,
                    }
                )
                fname = f"{ds}_{sp}_{ntype}_{level}.csv"
                out_df.to_csv(NOISY_DIR / fname, index=False, encoding="utf-8")
                file_inventory.append({"file": fname, "rows": len(out_df)})

                # Label-agnostic statistical check (Fisher exact on changed vs hate, Mann-Whitney on n_changes)
                h0 = out_df[out_df["hate"] == 0]
                h1 = out_df[out_df["hate"] == 1]
                c0, c1 = int(h0["changed"].sum()), int(h1["changed"].sum())
                table = [[c1, len(h1) - c1], [c0, len(h0) - c0]]
                _, fisher_p = fisher_exact(table, alternative="two-sided") if (len(h0) > 0 and len(h1) > 0) else (1.0, 1.0)
                _, mw_p = mannwhitneyu(h1["n_changes"], h0["n_changes"], alternative="two-sided") if (
                    len(h0) > 0 and len(h1) > 0 and (out_df["n_changes"].nunique() > 1)
                ) else (0.0, 1.0)

                nat_key = rate_key_map.get(ntype, ntype)
                nat_rate = rate_map.get((ds, nat_key), float("nan"))
                report_rows.append(
                    {
                        "dataset": ds,
                        "split": sp,
                        "noise_type": ntype,
                        "level": level,
                        "rows": len(out_df),
                        "changed_rows": int(out_df["changed"].sum()),
                        "unchanged_rows": int((out_df["changed"] == 0).sum()),
                        "changed_rate": round(float(out_df["changed"].mean()), 4),
                        "mean_n_changes": round(float(out_df["n_changes"].mean()), 4),
                        "natural_rate": round(nat_rate, 4) if not math.isnan(nat_rate) else "n/a",
                        "changed_rate_hate0": round(float(h0["changed"].mean()), 4),
                        "changed_rate_hate1": round(float(h1["changed"].mean()), 4),
                        "mean_edits_hate0": round(float(h0["n_changes"].mean()), 4),
                        "mean_edits_hate1": round(float(h1["n_changes"].mean()), 4),
                        "fisher_p_changed": float(f"{fisher_p:.4e}"),
                        "mw_p_edits": float(f"{mw_p:.4e}"),
                    }
                )

    # Train augmentations (HiFoX train only, train RNG stream seed=13, train_forms only)
    hifox_train = load_dataset_splits("hifox", ["train"])
    aug_specs = [
        ("hifox_train_augA.csv", FAMILY_A),
        ("hifox_train_augAll.csv", ALL_SINGLE_TYPES + ["mixed"]),
    ]
    for fname, type_pool in aug_specs:
        rng = _stream_rng(train_seed, fname)
        out_rows: list[dict[str, object]] = []
        for r in hifox_train.itertuples():
            ntype = rng.choice(type_pool)
            lvl = rng.choice(["low", "medium", "high"])
            t_noisy, _ = perturb(r.text, ntype, lvl, rng, style="tag", variant_split="train_forms")
            out_rows.append(
                {
                    "id": r.id,
                    "text_orig": r.text,
                    "text_noisy": t_noisy,
                    "noise_type": ntype,
                    "level": lvl,
                    "hate": r.hate,
                }
            )
        aug_df = pd.DataFrame(out_rows)
        aug_df.to_csv(NOISY_DIR / fname, index=False, encoding="utf-8")
        file_inventory.append({"file": fname, "rows": len(aug_df)})

    return report_rows, file_inventory


def export_human_files(seed: int) -> dict[str, int]:
    """Export generator validation pairs (HiFoX val medium) and stratified natural annotation sets."""
    RESULTS_NOISE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_NOISE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. generator_validation_sample.csv: 20 pairs per type (1..9) from HiFoX val medium
    hifox_val = load_dataset_splits("hifox", ["val"])
    val_types = [
        "spelling_variation",
        "elongation",
        "masking",
        "leet",
        "emoji",
        "script_mix",
        "punct_repeat",
        "missing_space",
        "mixed",
    ]
    val_rows: list[dict[str, object]] = []
    for ntype in val_types:
        rng = _stream_rng(seed, f"gen_val:{ntype}")
        # For masking, sample from rows that actually contain a lexicon hit so 20 pairs demonstrate masking
        if ntype == "masking":
            lex_words: set[str] = RESOURCES["lex_words"]  # type: ignore[assignment]
            elig_mask = hifox_val["text"].map(
                lambda t: any(k == "alpha" and len(v) >= 3 and v.lower() in lex_words for k, v in _tokenize(t))
            )
            pool_df = hifox_val[elig_mask]
        else:
            pool_df = hifox_val
        sampled = pool_df.sample(n=min(20, len(pool_df)), random_state=seed)
        for r in sampled.itertuples():
            t_noisy, _ = perturb(r.text, ntype, "medium", rng, style="tag", variant_split="test_forms")
            val_rows.append(
                {
                    "id": r.id,
                    "noise_type": ntype,
                    "text_orig": r.text,
                    "text_noisy": t_noisy,
                    "readable": "",
                    "meaning_preserved": "",
                    "realistic": "",
                    "notes": "",
                }
            )
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(RESULTS_NOISE_DIR / "generator_validation_sample.csv", index=False, encoding="utf-8")

    # 2. natural_annotation_{dataset}.csv: 120 rows each for HiFoX, HASOC, Indo from test natural_candidates
    counts: dict[str, int] = {"generator_validation_sample": len(val_df)}
    for ds in ["hifox", "hasoc2021", "indohatespeech"]:
        cand = pd.read_csv(DATA_NOISE_DIR / f"natural_candidates_{ds}.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        cand["_primary_det"] = cand["detectors_fired"].str.split(",").str[0]
        cand["_strata"] = cand["_primary_det"] + "|" + cand["hate"].astype(str)

        # Proportional stratified sample of 120 rows across (_primary_det, hate)
        rng_s = random.Random(seed)
        n_target = min(120, len(cand))
        strata_groups = list(cand.groupby("_strata", sort=True))
        selected_idx: list[int] = []
        total_n = len(cand)
        for _, grp in strata_groups:
            quota = max(1, round(n_target * len(grp) / total_n))
            pick_n = min(len(grp), quota)
            selected_idx.extend(grp.sample(n=pick_n, random_state=seed).index.tolist())
        if len(selected_idx) > n_target:
            selected_idx = pd.Series(selected_idx).sample(n=n_target, random_state=seed).tolist()
        elif len(selected_idx) < n_target:
            left = cand.drop(index=selected_idx)
            selected_idx.extend(left.sample(n=min(n_target - len(selected_idx), len(left)), random_state=seed).index.tolist())

        ann = cand.loc[selected_idx].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        double_idx = set(rng_s.sample(range(len(ann)), min(20, len(ann))))
        out = pd.DataFrame(
            {
                "id": ann["id"].values,
                "dataset": ds,
                "text": ann["text"].values,
                "detectors_fired": ann["detectors_fired"].values,
                "hate": ann["hate"].values,
                "canonical_suggested": [_canonical_suggestion(t) for t in ann["text"]],
                "canonical_final": "",
                "annotator": "",
                "double_annotate": [1 if i in double_idx else 0 for i in range(len(ann))],
                "notes": "",
            }
        )
        out.to_csv(DATA_NOISE_DIR / f"natural_annotation_{ds}.csv", index=False, encoding="utf-8")
        counts[f"natural_annotation_{ds}"] = len(out)

    return counts


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Generate noisy datasets, validation reports, and annotation samples.")
    parser.add_argument("--all", action="store_true", help="Run generation, checks, and exports.")
    args = parser.parse_args()
    if not args.all:
        parser.error("Pass --all to run noise generation.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    train_seed = int(cfg["seeds"][0])  # 13
    test_seed = int(cfg["seeds"][2])   # 2026

    report_rows, file_inventory = generate_noisy_datasets(test_seed=test_seed, train_seed=train_seed)
    report_df = pd.DataFrame(report_rows)
    RESULTS_NOISE_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(RESULTS_NOISE_DIR / "generator_report.csv", index=False, encoding="utf-8")
    pd.DataFrame(file_inventory).to_csv(RESULTS_NOISE_DIR / "noisy_files_inventory.csv", index=False, encoding="utf-8")

    ann_counts = export_human_files(seed=train_seed)

    print(f"Generated {len(file_inventory)} noisy files in data/noisy/.")
    print("Human annotation file counts:", ann_counts)
    sig = report_df[(report_df["fisher_p_changed"] < 0.05) | (report_df["mw_p_edits"] < 0.05)]
    print(f"Generator report rows: {len(report_df)}; rows with label difference p<0.05: {len(sig)}")
    if not sig.empty:
        print(sig[["dataset", "split", "noise_type", "level", "changed_rate_hate0", "changed_rate_hate1", "fisher_p_changed", "mw_p_edits"]].to_string(index=False))


if __name__ == "__main__":
    main()
