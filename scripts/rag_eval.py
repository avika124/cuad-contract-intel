"""RAG over full contracts: retrieval quality, extraction quality, hallucination.

For each held-out contract and each category, we ask: "find the clause about X."
The retriever embeds contract chunks (MiniLM) and pulls top-k; the generator
must quote the clause from those chunks or answer NOT PRESENT.

Three numbers come out:
    retrieval_recall_at_k   did a retrieved chunk actually contain the gold clause
    extract_acc             when the clause exists, did the model quote it
                            (token Jaccard vs gold span >= 0.3)
    not_present_acc         when the clause does NOT exist, did the model say so
                            (1 - this = hallucination rate, the number that
                            matters in legal settings)

Usage:
    python scripts/rag_eval.py --system none      # retrieval-only, no LLM, free
    ANTHROPIC_API_KEY=... python scripts/rag_eval.py --system claude
    python scripts/rag_eval.py --system qlora     # your tuned model as extractor
"""
import argparse
import json
import os
import random

import numpy as np

from promptlib import load_jsonl, token_jaccard  # noqa: F401 (load_jsonl unused, kept for symmetry)

META_CATS = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}


def chunk(text, size, overlap):
    out, i = [], 0
    while i < len(text):
        out.append((i, min(i + size, len(text)), text[i:i + size]))
        i += size - overlap
    return out


def extract_prompt(excerpts, cat, hint):
    joined = "\n\n".join(f"[{i+1}] {t}" for i, (_, _, t) in enumerate(excerpts))
    return (
        "Below are excerpts from one commercial contract.\n\n" + joined +
        f"\n\nQuote the exact text of the clause related to '{cat}' ({hint}). "
        "Copy it verbatim from the excerpts. If no such clause appears in the "
        "excerpts, answer exactly: NOT PRESENT")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", default="none", choices=["none", "claude", "base", "qlora"])
    ap.add_argument("--contracts", type=int, default=15)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--absent-per-contract", type=int, default=5)
    ap.add_argument("--chunk-chars", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="outputs/qlora-adapter")
    ap.add_argument("--claude-model", default="claude-sonnet-5-5")
    args = ap.parse_args()
    rng = random.Random(13)

    meta = json.load(open(f"{args.data}/meta.json"))
    cats, hints = meta["categories"], meta["questions"]
    contracts = json.load(open(f"{args.data}/test_contracts.json"))
    rng.shuffle(contracts)
    contracts = contracts[: args.contracts]

    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    present_q, absent_q = [], []   # (contract, cat, chunks_topk, gold_spans)
    hits = total = 0
    for c in contracts:
        chunks = chunk(c["context"], args.chunk_chars, args.overlap)
        vecs = emb.encode([t for _, _, t in chunks], normalize_embeddings=True)
        gold_cats = {k: v for k, v in c["spans"].items()
                     if k not in META_CATS and any(len(t) >= 100 for _, _, t in v)}
        absent = [k for k in cats if k not in c["spans"]]
        rng.shuffle(absent)
        for cat in list(gold_cats) + absent[: args.absent_per_contract]:
            q = emb.encode([f"{cat}: {hints.get(cat, cat)}"], normalize_embeddings=True)
            top = np.argsort(-(vecs @ q.T).ravel())[: args.k]
            sel = [chunks[i] for i in top]
            if cat in gold_cats:
                total += 1
                spans = gold_cats[cat]
                hit = any(cs < ge and gs < ce
                          for cs, ce, _ in sel for gs, ge, _ in spans)
                hits += hit
                present_q.append((cat, sel, [t for _, _, t in spans]))
            else:
                absent_q.append((cat, sel))

    res = {"n_contracts": len(contracts), "k": args.k,
           "n_present": total, "n_absent": len(absent_q),
           "retrieval_recall_at_k": round(hits / total, 3)}
    print("retrieval recall@%d: %.3f  (%d/%d)" % (args.k, hits / total, hits, total))

    if args.system != "none":
        prompts = ([extract_prompt(sel, cat, hints.get(cat, "")) for cat, sel, _ in present_q]
                   + [extract_prompt(sel, cat, hints.get(cat, "")) for cat, sel in absent_q])
        if args.system == "claude":
            from anthropic import Anthropic
            from tqdm import tqdm
            from eval_classify import claude_reply
            client = Anthropic()
            outs = []
            for p in tqdm(prompts):
                outs.append(claude_reply(client, args.claude_model,
                                         [{"role": "user", "content": p}], 500))
            sys_name = args.claude_model
        else:
            from eval_classify import local_generate
            outs = local_generate(args.model,
                                  args.adapter if args.system == "qlora" else None, prompts,
                                  max_new_tokens=500)
            sys_name = args.model + (" + QLoRA" if args.system == "qlora" else "")

        pres_out = outs[: len(present_q)]
        abs_out = outs[len(present_q):]
        ok = sum(1 for o, (_, _, golds) in zip(pres_out, present_q)
                 if max(token_jaccard(o, g) for g in golds) >= 0.3
                 and "not present" not in o.lower())
        np_ok = sum(1 for o in abs_out if "not present" in o.lower())
        res.update({"system": sys_name,
                    "extract_acc": round(ok / len(present_q), 3),
                    "not_present_acc": round(np_ok / len(abs_out), 3) if abs_out else None,
                    "hallucination_rate": round(1 - np_ok / len(abs_out), 3) if abs_out else None})
        print(json.dumps({k: res[k] for k in ("extract_acc", "not_present_acc")}, indent=2))

    os.makedirs("results", exist_ok=True)
    path = "results/rag.json"
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[args.system] = res
    json.dump(all_res, open(path, "w"), indent=2)
    print("written to", path)


if __name__ == "__main__":
    main()
