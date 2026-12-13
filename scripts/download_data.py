"""Download CUAD v1 and build the clause classification dataset.

CUAD (Contract Understanding Atticus Dataset): 510 real commercial contracts,
41 annotation categories, 13k+ expert-labeled clause spans. Paper: Hendrycks
et al., NeurIPS 2021 Datasets track.

What this script builds:
    data/train.jsonl             {"text", "label", "contract", "also"} clause examples
    data/test.jsonl              held-out contracts only (split BY CONTRACT)
    data/meta.json               categories, per-category question hints, counts
    data/test_contracts.json     full held-out contracts + gold spans (RAG eval)
    data/train_none_clean.jsonl  None examples cut on sentence boundaries (training)
    data/none_probe.jsonl        the same kind of None example, held-out contracts
    data/train_extract.jsonl     quote-the-clause examples from training contracts

train.jsonl and test.jsonl hold the same rows, in the same order, as the first
version of this project, so scores stay comparable. "also" lists the other
categories whose labeled span covers at least half of the clause.

Design decisions (be ready to defend these):
- Split by CONTRACT, not by clause. Clauses from one contract share wording;
  splitting by clause would leak templates from train into test.
- 5 metadata categories (Document Name, Parties, dates) are excluded. A date
  string carries no signal about its category without surrounding context, so
  classifying it standalone is ill-posed. 36 clause categories remain.
- Spans under 100 characters are dropped for the same reason.
- "None" negatives are contract windows that overlap no gold span.
  Without them a model can score well while flagging every sentence; None
  teaches it to say "this is not a flagged clause."
- The first None windows were cut at random characters, so 83% start with a
  lowercase letter and almost none end a sentence. Real clauses do the reverse.
  A tuned model can learn that shortcut. The clean None windows start and end
  on sentence boundaries and copy the clause length distribution.
- Quote-the-clause examples use the RAG eval's prompt, with BM25 picking the
  distracting excerpts. Without them, training on labels alone taught the model
  to stop quoting.

Usage:
    python scripts/download_data.py                 # downloads ~100MB (Zenodo)
    python scripts/download_data.py --json CUAD_v1.json   # reuse local copy
"""
import argparse
import bisect
import io
import json
import os
import random
import re
import urllib.request
import zipfile

from promptlib import META_CATS, NOT_PRESENT, bm25_rank, chunk, dump_jsonl

ZENODO = "https://zenodo.org/record/4595826/files/CUAD_v1.zip"
MIN_SPAN = 100          # chars; shorter spans are not self-contained clauses
MAX_CLAUSE = 1500       # chars; truncate very long clauses for the prompt
NEG_PER_CONTRACT = 3
NEG_LEN = 400
SEED = 13
EXTRACT_K = 5           # excerpts per quote example, as in the RAG eval
CHUNK_CHARS, CHUNK_OVERLAP = 1200, 200
MISS_SHARE = 0.15       # quote examples where the clause exists but no excerpt holds it
ABSENT_PER_CONTRACT = 4
SENT_START = re.compile(r"(?:(?<=[.;:])[ \t]+|\n\s*)(?=[A-Z0-9(\"])")


def also_labels(contract, cat, s, e):
    """Other clause categories whose span covers at least half of span (s, e)."""
    out = set()
    for other, sp in contract["spans"].items():
        if other == cat or other in META_CATS:
            continue
        if any(min(e, e2) - max(s, s2) >= 0.5 * (e - s) for s2, e2, _ in sp):
            out.add(other)
    return sorted(out)


def clean_none(contract, rng, lengths, want):
    """None windows that start and end on a sentence boundary and overlap no gold span."""
    ctx = contract["context"]
    ranges = [(s, e) for v in contract["spans"].values() for s, e, _ in v]
    starts = [0] + [m.end() for m in SENT_START.finditer(ctx)]
    ends = sorted({m.start() for m in SENT_START.finditer(ctx)} | {len(ctx)})
    out, used, tries = [], [], 0
    while len(out) < want and tries < 200 and len(starts) > 1:
        tries += 1
        s = rng.choice(starts)
        target = s + rng.choice(lengths)
        j = bisect.bisect_left(ends, target)
        cands = [ends[i] for i in (j - 1, j) if 0 <= i < len(ends) and ends[i] > s]
        if not cands:
            continue
        e = min(cands, key=lambda x: abs(x - target))
        t = ctx[s:e].strip()
        if not MIN_SPAN <= len(t) <= MAX_CLAUSE:
            continue
        if any(s < ge and gs < e for gs, ge in ranges + used):
            continue
        used.append((s, e))
        out.append({"text": t, "label": "None", "contract": contract["title"]})
    return out


def extract_examples(contract, cats, hints, rng):
    """Quote-the-clause examples: EXTRACT_K excerpts, then the clause or NOT PRESENT."""
    chunks = chunk(contract["context"], CHUNK_CHARS, CHUNK_OVERLAP)
    if len(chunks) < EXTRACT_K + 1:
        return []
    texts = [t for _, _, t in chunks]
    spans = contract["spans"]

    def row(cat, picked, kind):
        rng.shuffle(picked)
        answer = NOT_PRESENT
        if kind == "present":      # the first full clause of this category, in reading order
            for i in picked:
                cs, ce, _ = chunks[i]
                inside = sorted((s, e) for s, e, _ in spans[cat]
                                if e - s >= MIN_SPAN and cs <= s and e <= ce)
                if inside:
                    answer = contract["context"][inside[0][0]:inside[0][1]].strip()
                    break
        return {"contract": contract["title"], "category": cat, "kind": kind,
                "excerpts": [texts[i] for i in picked], "answer": answer}

    out = []
    for cat in cats:
        if cat not in spans or not any(e - s >= MIN_SPAN for s, e, _ in spans[cat]):
            continue
        ranked = bm25_rank(texts, f"{cat}: {hints.get(cat, cat)}")
        clear = [i for i in ranked
                 if not any(chunks[i][0] < e and s < chunks[i][1] for s, e, _ in spans[cat])]
        holders = [i for i in ranked
                   if any(e - s >= MIN_SPAN and chunks[i][0] <= s and e <= chunks[i][1]
                          for s, e, _ in spans[cat])]
        if rng.random() < MISS_SHARE or not holders:
            if len(clear) >= EXTRACT_K:
                out.append(row(cat, clear[:EXTRACT_K], "miss"))
            continue
        gold = rng.choice(holders)
        others = [i for i in ranked if i != gold][:EXTRACT_K - 1]
        out.append(row(cat, [gold] + others, "present"))
    absent = [c for c in cats if c not in spans]
    rng.shuffle(absent)
    for cat in absent[:ABSENT_PER_CONTRACT]:
        ranked = bm25_rank(texts, f"{cat}: {hints.get(cat, cat)}")
        out.append(row(cat, ranked[:EXTRACT_K], "absent"))
    return out


def get_json(args) -> dict:
    if args.json:
        with open(args.json) as f:
            return json.load(f)
    os.makedirs("data", exist_ok=True)
    print("downloading CUAD_v1.zip (~100MB) ...")
    buf = io.BytesIO(urllib.request.urlopen(ZENODO, timeout=600).read())
    with zipfile.ZipFile(buf) as z:
        with z.open("CUAD_v1/CUAD_v1.json") as f:
            return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", help="path to an already-downloaded CUAD_v1.json")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    rng = random.Random(SEED)

    raw = get_json(args)
    contracts = []
    questions = {}          # category -> question hint (used as the RAG query)
    for c in raw["data"]:
        p = c["paragraphs"][0]
        spans = {}          # category -> [(start, end, text)]
        for qa in p["qas"]:
            cat = qa["id"].split("__")[-1]
            if cat not in questions and "Details:" in qa["question"]:
                questions[cat] = qa["question"].split("Details:")[1].strip()[:200]
            for a in qa["answers"]:
                spans.setdefault(cat, []).append(
                    (a["answer_start"], a["answer_start"] + len(a["text"]), a["text"]))
        contracts.append({"title": c["title"], "context": p["context"], "spans": spans})

    cats = sorted({c for c in questions if c not in META_CATS})
    titles = sorted(c["title"] for c in contracts)
    rng.shuffle(titles)
    cut = int(len(titles) * 0.8)
    train_titles = set(titles[:cut])

    def examples(contract):
        out = []
        all_ranges = [(s, e) for v in contract["spans"].values() for s, e, _ in v]
        for cat, sp in contract["spans"].items():
            if cat in META_CATS:
                continue
            for s, e, text in sp:
                t = text.strip()
                if len(t) >= MIN_SPAN:
                    out.append({"text": t[:MAX_CLAUSE], "label": cat,
                                "contract": contract["title"],
                                "also": also_labels(contract, cat, s, e)})
        ctx = contract["context"]
        tries, found = 0, 0
        while found < NEG_PER_CONTRACT and tries < 40 and len(ctx) > 2 * NEG_LEN:
            tries += 1
            s = rng.randrange(0, len(ctx) - NEG_LEN)
            e = s + NEG_LEN
            if any(s < ge and gs < e for gs, ge in all_ranges):
                continue
            t = ctx[s:e].strip()
            if len(t) >= MIN_SPAN:
                out.append({"text": t, "label": "None", "contract": contract["title"]})
                found += 1
        return out

    train, test = [], []
    for c in contracts:
        (train if c["title"] in train_titles else test).extend(examples(c))
    rng.shuffle(train)
    rng.shuffle(test)

    # Everything below draws from its own random stream, so the rows above stay as they were.
    rng2 = random.Random(SEED + 1)
    lengths = [len(r["text"]) for r in train if r["label"] != "None"]
    none_clean, none_probe, extract = [], [], []
    for c in contracts:
        in_train = c["title"] in train_titles
        (none_clean if in_train else none_probe).extend(
            clean_none(c, rng2, lengths, NEG_PER_CONTRACT))
        if in_train:
            extract.extend(extract_examples(c, cats, questions, rng2))
    for rows in (none_clean, none_probe, extract):
        rng2.shuffle(rows)

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("train", train), ("test", test), ("train_none_clean", none_clean),
                       ("none_probe", none_probe), ("train_extract", extract)):
        dump_jsonl(f"{args.out}/{name}.jsonl", rows)
    test_contracts = [c for c in contracts if c["title"] not in train_titles]
    with open(f"{args.out}/test_contracts.json", "w") as f:
        json.dump(test_contracts, f)

    def cues(rows):
        """Two surface features a model could use in place of reading the text."""
        return {"n": len(rows),
                "starts_lowercase": round(sum(r["text"][:1].islower() for r in rows) / len(rows), 3),
                "ends_sentence": round(sum(r["text"][-1:] in ".;:" for r in rows) / len(rows), 3)}

    from collections import Counter
    kinds = Counter(r["kind"] for r in extract)
    surface = {"clauses": cues([r for r in train if r["label"] != "None"]),
               "none_first_version": cues([r for r in train if r["label"] == "None"]),
               "none_clean": cues(none_clean)}
    with open(f"{args.out}/meta.json", "w") as f:
        json.dump({"categories": cats, "questions": questions,
                   "n_train": len(train), "n_test": len(test),
                   "n_train_contracts": len(train_titles),
                   "n_test_contracts": len(test_contracts), "seed": SEED,
                   "n_none_clean": len(none_clean), "n_none_probe": len(none_probe),
                   "n_extract": dict(kinds), "surface_cues": surface}, f, indent=2)

    dist = Counter(r["label"] for r in train)
    print(f"categories: {len(cats)}  train: {len(train)}  test: {len(test)}")
    print(f"contracts  train/test: {len(train_titles)}/{len(test_contracts)}")
    print("top-5 train labels:", dist.most_common(5))
    print("'None' share:", round(dist['None'] / len(train), 3))
    print(f"clean None  train: {len(none_clean)}  probe: {len(none_probe)}")
    print("quote examples:", dict(kinds))
    for name, c in surface.items():
        print(f"  {name:20s} starts lowercase {c['starts_lowercase']:.3f}  "
              f"ends a sentence {c['ends_sentence']:.3f}")


if __name__ == "__main__":
    main()
