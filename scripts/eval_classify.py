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

Writes/updates results/classification.json. Test sample is seeded and balanced
across categories, so every system is scored on the SAME examples.
"""
import argparse
import json
import os
import random
from collections import defaultdict

from promptlib import build_prompt, load_jsonl, macro_f1, parse_label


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True, choices=["base", "qlora", "claude"])
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="outputs/qlora-adapter")
    ap.add_argument("--claude-model", default="claude-sonnet-5-5")
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples for claude")
    args = ap.parse_args()

    meta = json.load(open(f"{args.data}/meta.json"))
    cats = meta["categories"]
    test = pick_test(load_jsonl(f"{args.data}/test.jsonl"), args.n_test)
    prompts = [build_prompt(r["text"], cats) for r in test]
    golds = [r["label"] for r in test]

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

    preds = [parse_label(o, cats) for o in raw]
    acc = round(sum(g == p for g, p in zip(golds, preds)) / len(golds), 3)
    mf1, per = macro_f1(golds, preds)
    ranked = sorted(per.items(), key=lambda kv: kv[1])

    os.makedirs("results", exist_ok=True)
    path = "results/classification.json"
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[args.system] = {"model": model_name, "n": len(golds),
                            "accuracy": acc, "macro_f1": mf1,
                            "worst_5_categories": ranked[:5],
                            "best_5_categories": ranked[-5:]}
    json.dump(all_res, open(path, "w"), indent=2)
    print(json.dumps(all_res[args.system], indent=2))


if __name__ == "__main__":
    main()
