"""Evaluate one system on held-out clause classification; merge into results.

Systems:
    base    the small model, zero-shot, no fine-tuning (the floor)
    qlora   the same model + your trained adapter (the lift you bought)
    claude  a frontier model, zero-shot by default (the ceiling to compare against)

All three see the IDENTICAL prompt from promptlib.build_prompt.

Usage:
    python scripts/eval_classify.py --system base
    python scripts/eval_classify.py --system qlora
    ANTHROPIC_API_KEY=... python scripts/eval_classify.py --system claude
    python scripts/eval_classify.py --system claude --shots 5   # few-shot variant
    python scripts/eval_classify.py --system qlora --adapter outputs/qlora-labels-only \
        --tag qlora_labels                                      # a second adapter

Writes/updates results/classification.json. Test sample is seeded and balanced
across categories, so every system is scored on the SAME examples.

Beyond accuracy and macro F1, each entry holds:
    accuracy_ci95, macro_f1_ci95   bootstrap intervals over the test clauses
    lenient_accuracy               a second label that CUAD gave the clause also counts
    none_probe                     recall on None windows cut on sentence boundaries,
                                   which lack the lowercase cue of the None test rows
Every raw answer is saved to results/raw/classification_<tag>.jsonl.
"""
import argparse
import json
import os
import random
from collections import defaultdict

from promptlib import (NONE_LABEL, accuracy, bootstrap_ci, build_prompt, dump_jsonl,
                       load_jsonl, macro_f1, parse_label)


def pick_test(rows, n):
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    rng = random.Random(13)
    for v in by.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n:
        added = False
        for lab in sorted(by):
            if i < len(by[lab]):
                out.append(by[lab][i])
                added = True
                if len(out) == n:
                    break
        if not added:
            break
        i += 1
    return out


def local_generate(model_id, adapter, prompts, max_new_tokens=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if adapter and not os.path.isdir(adapter):
        raise SystemExit(f"adapter folder '{adapter}' not found: run scripts/train_qlora.py first")
    tok = AutoTokenizer.from_pretrained(adapter or model_id)
    if torch.cuda.is_available():
        bf16 = torch.cuda.get_device_capability()[0] >= 8   # same T4 fix as training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb,
                                                     device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    outs = []
    from tqdm import tqdm
    for p in tqdm(prompts):
        msgs = [{"role": "user", "content": p}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs.append(tok.decode(gen[0, enc["input_ids"].shape[1]:],
                               skip_special_tokens=True))
    return outs


def claude_reply(client, model_id, msgs, max_tokens):
    """One Claude call. No temperature: SDK 2.x removed it and the API rejects it. Thinking is
    off ("between_tools", a Sonnet 5.5 only setting) so Claude answers directly,
    like the local models. Text is read by block type, not by position."""
    r = client.messages.create(model=model_id, max_tokens=max_tokens,
                               thinking={"type": "between_tools"}, messages=msgs)
    if r.stop_reason == "refusal":
        print("warning: Claude refused one prompt. It is scored as an empty answer.")
    return "".join(b.text for b in r.content if b.type == "text")


def claude_generate(model_id, prompts, shots):
    from anthropic import Anthropic
    from tqdm import tqdm
    client = Anthropic()
    outs = []
    for p in tqdm(prompts):
        msgs = []
        for s in shots:
            msgs += [{"role": "user", "content": s["prompt"]},
                     {"role": "assistant", "content": s["label"]}]
        msgs.append({"role": "user", "content": p})
        outs.append(claude_reply(client, model_id, msgs, 20))
    return outs


def score(test, probe, raw, cats):
    """Metrics for one system, plus one row per answer for results/raw."""
    preds = [parse_label(o, cats) for o in raw]
    main_preds, probe_preds = preds[: len(test)], preds[len(test):]
    golds = [r["label"] for r in test]
    mf1, per = macro_f1(golds, main_preds)
    ranked = sorted(per.items(), key=lambda kv: kv[1])
    lenient = sum(p == r["label"] or p in r.get("also", [])
                  for r, p in zip(test, main_preds)) / len(test)
    res = {"n": len(golds), "accuracy": round(accuracy(golds, main_preds), 3), "macro_f1": mf1,
           "accuracy_ci95": bootstrap_ci(golds, main_preds, accuracy),
           "macro_f1_ci95": bootstrap_ci(golds, main_preds, lambda g, p: macro_f1(g, p)[0]),
           "lenient_accuracy": round(lenient, 3),
           "worst_5_categories": ranked[:5], "best_5_categories": ranked[-5:]}
    if probe:
        res["none_probe"] = {"n": len(probe), "recall": round(
            sum(p == NONE_LABEL for p in probe_preds) / len(probe), 3)}
    rows = [{"set": "test" if i < len(test) else "none_probe", "gold": r["label"],
             "also": r.get("also", []), "pred": p, "raw": o}
            for i, (r, p, o) in enumerate(zip(test + probe, preds, raw))]
    return res, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=["base", "qlora", "claude"])
    ap.add_argument("--tag", help="key in the results file (default: the system name)")
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--n-probe", type=int, default=100, help="clean None windows, 0 to skip")
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="outputs/qlora-adapter")
    ap.add_argument("--claude-model", default="claude-sonnet-5-5")
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples for claude")
    args = ap.parse_args()

    meta = json.load(open(f"{args.data}/meta.json"))
    cats = meta["categories"]
    test = pick_test(load_jsonl(f"{args.data}/test.jsonl"), args.n_test)
    probe_path = f"{args.data}/none_probe.jsonl"
    probe = load_jsonl(probe_path)[: args.n_probe] if os.path.exists(probe_path) else []
    prompts = [build_prompt(r["text"], cats) for r in test + probe]

    if args.system == "claude":
        shots = []
        if args.shots:
            train = load_jsonl(f"{args.data}/train.jsonl")
            random.Random(7).shuffle(train)
            shots = [{"prompt": build_prompt(r["text"], cats), "label": r["label"]}
                     for r in train[: args.shots]]
        raw = claude_generate(args.claude_model, prompts, shots)
        model_name = f"{args.claude_model} ({args.shots}-shot)"
    else:
        raw = local_generate(args.model, args.adapter if args.system == "qlora" else None,
                             prompts)
        model_name = args.model + (" + QLoRA" if args.system == "qlora" else " zero-shot")

    res, rows = score(test, probe, raw, cats)
    tag = args.tag or args.system

    os.makedirs("results/raw", exist_ok=True)
    dump_jsonl(f"results/raw/classification_{tag}.jsonl", rows)
    path = "results/classification.json"
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[tag] = {"model": model_name, **res}
    json.dump(all_res, open(path, "w"), indent=2)
    print(json.dumps(all_res[tag], indent=2))


if __name__ == "__main__":
    main()
