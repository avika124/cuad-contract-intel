"""Shared prompts, parsing, retrieval, and metric helpers.

Every system (base model, QLoRA model, Claude) sees the IDENTICAL prompt,
so differences in scores come from the model, not the prompting. Training
builds its examples from the same two prompt functions the evals use.
"""
import difflib
import json
import math
import random
import re
from collections import Counter

NONE_LABEL = "None"
NOT_PRESENT = "NOT PRESENT"
META_CATS = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------- task 1: clause classification ----------

def build_prompt(text: str, categories: list[str]) -> str:
    cats = "; ".join(categories)
    return (
        "You are a contract analyst. Classify the clause below into exactly one "
        "category from this list, or answer None if no category fits.\n"
        f"Categories: {cats}; {NONE_LABEL}\n\n"
        'Clause:\n"""\n' + text.strip() + '\n"""\n\n'
        "Answer with the category name only."
    )


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_label(output: str, categories: list[str]) -> str:
    """Map raw model output to a category (or None). First line, normalized,
    exact match first, then substring containment (longest category wins)."""
    first = output.strip().splitlines()[0] if output.strip() else ""
    n = _norm(first)
    if not n or n == _norm(NONE_LABEL):
        return NONE_LABEL
    for c in categories:
        if _norm(c) == n:
            return c
    hits = [c for c in categories if _norm(c) in n or n in _norm(c)]
    if hits:
        return max(hits, key=len)
    return NONE_LABEL


def macro_f1(golds: list[str], preds: list[str]) -> tuple[float, dict]:
    labels = sorted(set(golds))
    per = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[lab] = round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0
    return round(sum(per.values()) / len(per), 3), per


def accuracy(golds: list[str], preds: list[str]) -> float:
    return sum(g == p for g, p in zip(golds, preds)) / len(golds)


def bootstrap_ci(golds, preds, metric, n_boot=1000, seed=13):
    """95% percentile interval for metric(golds, preds), resampling examples."""
    rng = random.Random(seed)
    n = len(golds)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(metric([golds[i] for i in idx], [preds[i] for i in idx]))
    vals.sort()
    return [round(vals[int(0.025 * n_boot)], 3), round(vals[int(0.975 * n_boot) - 1], 3)]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two sided exact test on the examples only one system got right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------- task 2: quote the clause from retrieved excerpts ----------

def chunk(text, size, overlap):
    out, i = [], 0
    while i < len(text):
        out.append((i, min(i + size, len(text)), text[i:i + size]))
        i += size - overlap
    return out


def extract_prompt(excerpts: list[str], cat: str, hint: str) -> str:
    joined = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(excerpts))
    return (
        "Below are excerpts from one commercial contract.\n\n" + joined +
        f"\n\nQuote the exact text of the clause related to '{cat}' ({hint}). "
        "Copy it verbatim from the excerpts. If no such clause appears in the "
        f"excerpts, answer exactly: {NOT_PRESENT}")


def token_jaccard(a: str, b: str) -> float:
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def copied_share(output: str, source: str, min_run: int = 4) -> float:
    """Share of the output's words that sit in a run of min_run or more words
    copied from the source. Near 1 for a verbatim quote, near 0 for invented text."""
    out, src = _norm(output).split(), _norm(source).split()
    if not out:
        return 0.0
    blocks = difflib.SequenceMatcher(None, out, src, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= min_run) / len(out)


def bm25_rank(texts: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Indices of texts, best match first. Plain BM25, no model download."""
    docs = [_norm(t).split() for t in texts]
    avg = sum(len(d) for d in docs) / max(1, len(docs))
    df = Counter(w for d in docs for w in set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for w in set(_norm(query).split()):
            if w in tf:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return sorted(range(len(texts)), key=lambda i: (-scores[i], i))
