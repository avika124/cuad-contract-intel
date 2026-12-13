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

And five that explain them:
    retrieval_recall_half        the retrieved chunks hold at least half of a gold clause
                                 (retrieval_recall_at_k counts one shared character)
    retrieval_recall_at_k_all    the same recall over every held-out contract
    extract_acc_when_retrieved   extract_acc on the questions where retrieval worked
    abstain_rate_present         the model said NOT PRESENT although the clause exists
    absent_breakdown             what the model did when the clause does not exist:
                                 said NOT PRESENT, quoted some other excerpt text, or other
Every raw answer is saved to results/raw/rag_<tag>.jsonl.

Usage:
    python scripts/rag_eval.py --system none      # retrieval-only, no LLM, free
    python scripts/rag_eval.py --system none --retriever bm25   # keyword baseline
    ANTHROPIC_API_KEY=... python scripts/rag_eval.py --system claude
    python scripts/rag_eval.py --system qlora     # your tuned model as extractor
"""
import argparse
import json
import os
import random

from promptlib import (META_CATS, bm25_rank, chunk, copied_share, dump_jsonl, extract_prompt,
                       token_jaccard)


def minilm_ranker():
    """Returns make_ranker(chunk_texts) -> rank(query) -> chunk indices, best first."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def make_ranker(texts):
        vecs = emb.encode(texts, normalize_embeddings=True)

        def rank(query):
            q = emb.encode([query], normalize_embeddings=True)
            return [int(i) for i in np.argsort(-(vecs @ q.T).ravel())]
        return rank
    return make_ranker


def bm25_ranker():
    return lambda texts: (lambda query: bm25_rank(texts, query))


def covers_half(sel, spans):
    """True if the selected chunks together hold at least half of one gold span."""
    for gs, ge, _ in spans:
        cuts = sorted((max(gs, cs), min(ge, ce)) for cs, ce, _ in sel if cs < ge and gs < ce)
        covered, reach = 0, gs
        for a, b in cuts:
            covered += max(0, b - max(a, reach))
            reach = max(reach, b)
        if ge > gs and covered >= 0.5 * (ge - gs):
            return True
    return False


def build_queries(contracts, cats, hints, make_ranker, rng, k, absent_per_contract,
                  chunk_chars, overlap):
    """One question per category that has a clause, plus a few categories that have none."""
    present_q, absent_q = [], []
    for c in contracts:
        chunks = chunk(c["context"], chunk_chars, overlap)
        rank = make_ranker([t for _, _, t in chunks])
        gold_cats = {cat: v for cat, v in c["spans"].items()
                     if cat not in META_CATS and any(len(t) >= 100 for _, _, t in v)}
        absent = [cat for cat in cats if cat not in c["spans"]]
        rng.shuffle(absent)
        for cat in list(gold_cats) + absent[:absent_per_contract]:
            sel = [chunks[i] for i in rank(f"{cat}: {hints.get(cat, cat)}")[:k]]
            q = {"contract": c["title"], "cat": cat, "excerpts": [t for _, _, t in sel]}
            if cat in gold_cats:
                spans = gold_cats[cat]
                q["golds"] = [t for _, _, t in spans]
                q["hit"] = any(cs < ge and gs < ce for cs, ce, _ in sel for gs, ge, _ in spans)
                q["half"] = covers_half(sel, spans)
                present_q.append(q)
            else:
                absent_q.append(q)
    return present_q, absent_q


def score(present_q, absent_q, outs):
    """Metrics for one generator, plus one row per answer for results/raw."""
    rows = []
    for q, o in zip(present_q + absent_q, outs):
        row = {"kind": "present" if "golds" in q else "absent", "contract": q["contract"],
               "category": q["cat"], "abstained": "not present" in o.lower(),
               "copied": round(copied_share(o, "\n".join(q["excerpts"])), 3)}
        if "golds" in q:
            row["retrieved"] = q["hit"]
            row["jaccard"] = round(max(token_jaccard(o, g) for g in q["golds"]), 3)
            row["correct"] = row["jaccard"] >= 0.3 and not row["abstained"]
        row["output"] = o
        rows.append(row)
    pres = [r for r in rows if r["kind"] == "present"]
    absn = [r for r in rows if r["kind"] == "absent"]
    found = [r for r in pres if r["retrieved"]]
    ok = sum(r["correct"] for r in pres)
    np_ok = sum(r["abstained"] for r in absn)
    res = {"extract_acc": round(ok / len(pres), 3),
           "not_present_acc": round(np_ok / len(absn), 3) if absn else None,
           "hallucination_rate": round(1 - np_ok / len(absn), 3) if absn else None,
           "extract_acc_when_retrieved":
               round(sum(r["correct"] for r in found) / len(found), 3) if found else None,
           "abstain_rate_present": round(sum(r["abstained"] for r in pres) / len(pres), 3)}
    if absn:
        quoted = sum(not r["abstained"] and r["copied"] >= 0.5 for r in absn)
        res["absent_breakdown"] = {"not_present": np_ok, "quotes_excerpt": quoted,
                                   "other": len(absn) - np_ok - quoted}
    return res, rows


def recall(present_q, key="hit"):
    return round(sum(q[key] for q in present_q) / len(present_q), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="none", choices=["none", "claude", "base", "qlora"])
    ap.add_argument("--tag", help="key in the results file (default: the system name)")
    ap.add_argument("--retriever", default="minilm", choices=["minilm", "bm25"])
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
    rest, contracts = contracts[args.contracts:], contracts[: args.contracts]

    make_ranker = minilm_ranker() if args.retriever == "minilm" else bm25_ranker()
    build = lambda cs: build_queries(cs, cats, hints, make_ranker, rng, args.k,
                                     args.absent_per_contract, args.chunk_chars, args.overlap)
    present_q, absent_q = build(contracts)

    res = {"n_contracts": len(contracts), "k": args.k,
           "n_present": len(present_q), "n_absent": len(absent_q),
           "retrieval_recall_at_k": recall(present_q),
           "retrieval_recall_half": recall(present_q, "half"),
           "retriever": args.retriever}
    print("retrieval recall@%d: %.3f  (%d/%d)" % (
        args.k, res["retrieval_recall_at_k"], sum(q["hit"] for q in present_q), len(present_q)))
    tag = args.tag or (args.system if args.retriever == "minilm"
                       else f"{args.system}_{args.retriever}")

    if args.system == "none":
        everything = present_q + build(rest)[0]
        res.update({"n_contracts_all": len(contracts) + len(rest),
                    "n_present_all": len(everything),
                    "retrieval_recall_at_k_all": recall(everything),
                    "retrieval_recall_half_all": recall(everything, "half")})
        print("all %d held-out contracts: recall@%d %.3f, half of the clause %.3f" % (
            res["n_contracts_all"], args.k, res["retrieval_recall_at_k_all"],
            res["retrieval_recall_half_all"]))
    else:
        prompts = [extract_prompt(q["excerpts"], q["cat"], hints.get(q["cat"], ""))
                   for q in present_q + absent_q]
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

        scores, rows = score(present_q, absent_q, outs)
        res.update({"system": sys_name, **scores})
        os.makedirs("results/raw", exist_ok=True)
        dump_jsonl(f"results/raw/rag_{tag}.jsonl", rows)
        print(json.dumps(scores, indent=2))

    os.makedirs("results", exist_ok=True)
    path = "results/rag.json"
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[tag] = res
    json.dump(all_res, open(path, "w"), indent=2)
    print("written to", path)


if __name__ == "__main__":
    main()
