"""Download CUAD v1 and build the clause classification dataset.

CUAD (Contract Understanding Atticus Dataset): 510 real commercial contracts,
41 annotation categories, 13k+ expert-labeled clause spans. Paper: Hendrycks
et al., NeurIPS 2021 Datasets track.

What this script builds:
    data/train.jsonl             {"text", "label", "contract"} clause examples
    data/test.jsonl              held-out contracts only (split BY CONTRACT)
    data/meta.json               categories, per-category question hints, counts
    data/test_contracts.json     full held-out contracts + gold spans (RAG eval)

Design decisions (be ready to defend these):
- Split by CONTRACT, not by clause. Clauses from one contract share wording;
  splitting by clause would leak templates from train into test.
- 5 metadata categories (Document Name, Parties, dates) are excluded. A date
  string carries no signal about its category without surrounding context, so
  classifying it standalone is ill-posed. 36 clause categories remain.
- Spans under 100 characters are dropped for the same reason.
- "None" negatives are random contract windows that overlap no gold span.
  Without them a model can score well while flagging every sentence; None
  teaches it to say "this is not a flagged clause."

Usage:
    python scripts/download_data.py                 # downloads ~100MB (Zenodo)
    python scripts/download_data.py --json CUAD_v1.json   # reuse local copy
"""
import argparse
import io
import json
import os
import random
import urllib.request
import zipfile

ZENODO = "https://zenodo.org/record/4595826/files/CUAD_v1.zip"
META_CATS = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}
MIN_SPAN = 100          # chars; shorter spans are not self-contained clauses
MAX_CLAUSE = 1500       # chars; truncate very long clauses for the prompt
NEG_PER_CONTRACT = 3
NEG_LEN = 400
SEED = 13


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
                                "contract": contract["title"]})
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

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(f"{args.out}/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    test_contracts = [c for c in contracts if c["title"] not in train_titles]
    with open(f"{args.out}/test_contracts.json", "w") as f:
        json.dump(test_contracts, f)
    with open(f"{args.out}/meta.json", "w") as f:
        json.dump({"categories": cats, "questions": questions,
                   "n_train": len(train), "n_test": len(test),
                   "n_train_contracts": len(train_titles),
                   "n_test_contracts": len(test_contracts), "seed": SEED}, f, indent=2)

    from collections import Counter
    dist = Counter(r["label"] for r in train)
    print(f"categories: {len(cats)}  train: {len(train)}  test: {len(test)}")
    print(f"contracts  train/test: {len(train_titles)}/{len(test_contracts)}")
    print("top-5 train labels:", dist.most_common(5))
    print("'None' share:", round(dist['None'] / len(train), 3))


if __name__ == "__main__":
    main()
