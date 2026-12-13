"""Is the gap between two systems larger than chance would give?

Reads the per-answer files in results/raw and compares every pair of systems on
the same test items:
    classification   exact McNemar test on right/wrong, and a paired bootstrap
                     interval for the macro F1 gap
    RAG              exact McNemar test on correct quotes (clause present) and on
                     NOT PRESENT answers (clause absent)

Usage:
    python scripts/significance.py

Writes results/significance.json.
"""
import glob
import itertools
import json
import os
import random

from promptlib import load_jsonl, macro_f1, mcnemar_exact


def paired(a_right, b_right):
    only_a = sum(x and not y for x, y in zip(a_right, b_right))
    only_b = sum(y and not x for x, y in zip(a_right, b_right))
    return {"only_a_right": only_a, "only_b_right": only_b,
            "both_right": sum(x and y for x, y in zip(a_right, b_right)),
            "p_mcnemar": round(mcnemar_exact(only_a, only_b), 4)}


def f1_gap_ci(golds, a, b, n_boot=1000, seed=13):
    """95% interval for macro F1 of a minus macro F1 of b, resampling test items."""
    rng = random.Random(seed)
    n = len(golds)
    gaps = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        g = [golds[i] for i in idx]
        gaps.append(macro_f1(g, [a[i] for i in idx])[0] - macro_f1(g, [b[i] for i in idx])[0])
    gaps.sort()
    return [round(gaps[int(0.025 * n_boot)], 3), round(gaps[int(0.975 * n_boot) - 1], 3)]


def load(kind, raw_dir):
    out = {}
    for path in sorted(glob.glob(f"{raw_dir}/{kind}_*.jsonl")):
        out[os.path.basename(path)[len(kind) + 1:-len(".jsonl")]] = load_jsonl(path)
    return out


def compare(raw_dir="results/raw"):
    res = {"classification": {}, "rag_present": {}, "rag_absent": {}}
    cls = {tag: [r for r in rows if r["set"] == "test"]
           for tag, rows in load("classification", raw_dir).items()}
    for a, b in itertools.combinations(cls, 2):
        ga, gb = [r["gold"] for r in cls[a]], [r["gold"] for r in cls[b]]
        if ga != gb:
            print(f"skipping {a} vs {b}: not scored on the same test clauses")
            continue
        pa, pb = [r["pred"] for r in cls[a]], [r["pred"] for r in cls[b]]
        entry = paired([p == g for p, g in zip(pa, ga)], [p == g for p, g in zip(pb, ga)])
        entry["macro_f1_gap_ci95"] = f1_gap_ci(ga, pa, pb)
        res["classification"][f"{a} vs {b}"] = entry
    rag = load("rag", raw_dir)
    for a, b in itertools.combinations(rag, 2):
        key = lambda rows: [(r["kind"], r["contract"], r["category"]) for r in rows]
        if key(rag[a]) != key(rag[b]):
            print(f"skipping {a} vs {b}: not scored on the same RAG questions")
            continue
        for kind, field in (("present", "correct"), ("absent", "abstained")):
            xa = [r[field] for r in rag[a] if r["kind"] == kind]
            xb = [r[field] for r in rag[b] if r["kind"] == kind]
            if xa:
                res[f"rag_{kind}"][f"{a} vs {b}"] = paired(xa, xb)
    return res


def main() -> None:
    res = compare()
    for section, pairs in res.items():
        for name, e in pairs.items():
            extra = f"  F1 gap {e['macro_f1_gap_ci95']}" if "macro_f1_gap_ci95" in e else ""
            print(f"{section:15s} {name:28s} only first right {e['only_a_right']:3d}  "
                  f"only second right {e['only_b_right']:3d}  p = {e['p_mcnemar']:.4f}{extra}")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/significance.json", "w"), indent=2)
    print("written to results/significance.json")


if __name__ == "__main__":
    main()
