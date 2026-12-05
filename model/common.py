"""Shared helpers for the classifier: loading the data, label maps, and paths."""
from __future__ import annotations

import json
import os
import random

# Default dataset locations (the big files live on the Passport, not in git).
DEFAULT_DATA = r"D:/MSOE/CSC/NLP Data/processed/posts.jsonl"
DEFAULT_EXPLANATIONS = r"D:/MSOE/CSC/NLP Data/processed/explanations.jsonl"

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "out")
MODEL_DIR = os.path.join(OUT_DIR, "model")               # saved verdict classifier
EXPLAINER_DIR = os.path.join(OUT_DIR, "explainer")       # saved explanation generator
BASE_MODEL = "roberta-base"
BASE_EXPLAINER = "facebook/bart-base"

LABEL2ID = {"NTA": 0, "YTA": 1}
ID2LABEL = {0: "NTA", 1: "YTA"}
LABEL_NAMES = ["NTA", "YTA"]


def format_text(rec: dict) -> str:
    """Model input = title + body (title carries real signal on this subreddit)."""
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or "").strip()
    return (title + "\n\n" + body).strip() if title else body


def load_split(path: str, split: str, max_n: int | None = None, seed: int = 13):
    """Stream posts.jsonl and return (texts, labels) for one split.

    If max_n is set, keep a random (stratified-ish) sample of that size. We
    reservoir-sample while streaming so we never hold the whole file in memory.
    """
    rng = random.Random(seed)
    texts: list[str] = []
    labels: list[int] = []
    seen = 0
    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("split") != split:
                continue
            lab = LABEL2ID.get(rec.get("label"))
            if lab is None:
                continue
            txt = format_text(rec)
            if not txt:
                continue
            if max_n is None:
                texts.append(txt); labels.append(lab)
            else:
                # reservoir sampling
                seen += 1
                if len(texts) < max_n:
                    texts.append(txt); labels.append(lab)
                else:
                    j = rng.randint(0, seen - 1)
                    if j < max_n:
                        texts[j] = txt; labels[j] = lab
    return texts, labels


def class_weights(labels):
    """Inverse-frequency weights for the 2 classes (handles 76/24 imbalance)."""
    import collections
    c = collections.Counter(labels)
    n = len(labels)
    return [n / (2 * c.get(i, 1)) for i in range(2)]


# --- explanation generator (stage 6) -------------------------------------

def format_explainer_input(label: str, title: str, text: str) -> str:
    """Input the BART generator sees: the verdict plus the post.

    We prepend the verdict so the generator learns to write an explanation that
    argues FOR that verdict. At integration time (stage 7) we feed it the verdict
    the classifier predicted, so the two models stay consistent.
    """
    title = (title or "").strip()
    text = (text or "").strip()
    post = (title + "\n\n" + text).strip() if title else text
    return f"Verdict: {label}\nPost: {post}"


def _hash_split(key: str, seed: int, val_frac: float, test_frac: float) -> str:
    """Deterministic train/val/test bucket for one key (no global shuffle needed)."""
    import hashlib
    h = hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF            # stable float in [0, 1)
    if frac < test_frac:
        return "test"
    if frac < test_frac + val_frac:
        return "val"
    return "train"


def load_explanations(expl_path: str, posts_path: str, split: str | None = None,
                      max_n: int | None = None, seed: int = 13,
                      val_frac: float = 0.05, test_frac: float = 0.05,
                      min_score: int = 1):
    """Build (input, target) pairs for the explanation generator.

    Joins explanations.jsonl (post_id, label, explanation) to the post text in
    posts.jsonl. The explainer gets its OWN hashed random split, not the time
    split used by the classifier: every explanation target comes from a comment
    posted before the March-2019 comment cutoff, which the time split would dump
    almost entirely into `train`, leaving val/test empty.

    Returns (inputs, targets, labels) as parallel lists.
    """
    import random

    # 1) read the explanation targets (small file, ~50k lines). A post can have
    #    more than one agreeing top comment -- we keep them all as separate
    #    targets, which roughly doubles the training data.
    expls = []
    needed = set()
    with open(expl_path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            pid = rec.get("post_id")
            expl = (rec.get("explanation") or "").strip()
            if not pid or not expl:
                continue
            if (rec.get("score") or 0) < min_score:
                continue
            expls.append(rec)
            needed.add(pid)

    # 2) pull the matching post text out of the big posts file
    posts = {}
    with open(posts_path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            pid = rec.get("id")
            if pid in needed and pid not in posts:
                posts[pid] = rec

    # 3) assemble pairs, assign each a hashed split (by post id, so a post's
    #    several comments stay on the same side), keep the split asked for
    rng = random.Random(seed)
    inputs: list[str] = []
    targets: list[str] = []
    labels: list[str] = []
    seen = 0
    for erec in expls:
        pid = erec.get("post_id")
        prec = posts.get(pid)
        if prec is None:
            continue
        title, text = prec.get("title") or "", prec.get("text") or ""
        if not (title.strip() or text.strip()):
            continue
        label = erec.get("label") or prec.get("label")
        if label not in LABEL2ID:
            continue
        if split is not None and _hash_split(pid, seed, val_frac, test_frac) != split:
            continue

        src = format_explainer_input(label, title, text)
        tgt = erec["explanation"].strip()

        if max_n is None:
            inputs.append(src); targets.append(tgt); labels.append(label)
        else:
            seen += 1                             # reservoir sample
            if len(inputs) < max_n:
                inputs.append(src); targets.append(tgt); labels.append(label)
            else:
                j = rng.randint(0, seen - 1)
                if j < max_n:
                    inputs[j] = src; targets[j] = tgt; labels[j] = label
    return inputs, targets, labels
