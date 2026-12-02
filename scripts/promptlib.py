"""Shared prompt, parsing, and metric helpers.

Every system (base model, QLoRA model, Claude) sees the IDENTICAL prompt,
so differences in scores come from the model, not the prompting.
"""
import json
import re

NONE_LABEL = "None"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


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


def token_jaccard(a: str, b: str) -> float:
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
