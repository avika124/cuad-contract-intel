"""QLoRA fine-tune a small instruct model on two contract tasks.

QLoRA = the frozen base model is quantized to 4-bit (NF4), and small LoRA
adapter matrices are trained in 16-bit on top. A 3B model trains comfortably
on a free Colab T4 (16GB). On a machine without a GPU the script falls back
to plain LoRA in full precision (only useful for smoke tests).

Tasks (both use the exact prompts the evals use):
    classify   name the clause category, or None
    extract    quote the clause from five excerpts, or answer NOT PRESENT

The first version trained on classify alone. That adapter then stopped quoting
clauses in the RAG eval (24 correct quotes fell to 5 of 110), so extract
examples are now mixed in. Three more changes from the first version:
    - the loss covers the answer only, not the prompt (--loss full brings it back)
    - the learning rate warms up over the first 3% of steps (--warmup 0 turns it off)
    - None examples are cut on sentence boundaries (--none first brings the old ones back)

Usage (T4):
    python scripts/train_qlora.py                      # both tasks
    python scripts/train_qlora.py --tasks classify --loss full --warmup 0 --none first \\
        --out outputs/qlora-labels-only                # the first version's recipe

Output: outputs/qlora-adapter (adapter weights only, not a full model)
"""
import argparse
import inspect
import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)

from promptlib import NONE_LABEL, build_prompt, extract_prompt, load_jsonl

CLASSIFY_BATCH = 4      # as in the first version
SORT_WINDOW = 64        # classify examples are sorted by length inside windows this big
STEP_BATCHES = 4        # batches per optimizer step (gradient accumulation)
IGNORE = -100           # label value the loss skips


def make_training_args(**wanted):
    """Keep only kwargs this transformers version accepts (the API moves)."""
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "activation_checkpointing" in accepted and "gradient_checkpointing" in wanted:   # renamed
        wanted["activation_checkpointing"] = wanted.pop("gradient_checkpointing")
    dropped = sorted(k for k in wanted if k not in accepted)
    if dropped:
        print("note: this transformers version does not take:", dropped)
    return TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})


def encode(tok, prompt, answer, loss="answer"):
    """Token ids for one chat turn, plus labels. With loss="answer" every prompt
    token is labeled IGNORE, so only the answer and the end-of-turn token are learned."""
    user = [{"role": "user", "content": prompt}]
    head = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": answer}],
                                   tokenize=False)
    if not full.startswith(head):
        raise ValueError("chat template: the prompt is not a prefix of prompt + answer")
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    n_head = next((i for i, (start, _) in enumerate(enc["offset_mapping"])
                   if start >= len(head)), len(ids))
    labels = list(ids) if loss == "full" else [IGNORE] * n_head + list(ids[n_head:])
    return {"input_ids": list(ids), "labels": labels}


def make_batches(classify, extract, seed):
    """Classify examples go four to a batch, as before. Extract examples are several
    times longer and go one to a batch, which keeps memory use near the first version's.
    Each batch is one dataset item; the Trainer shuffles them."""
    rng = random.Random(seed)
    classify = list(classify)
    rng.shuffle(classify)
    batches = []
    for i in range(0, len(classify), SORT_WINDOW):
        window = sorted(classify[i:i + SORT_WINDOW], key=lambda e: len(e["input_ids"]))
        batches += [window[j:j + CLASSIFY_BATCH] for j in range(0, len(window), CLASSIFY_BATCH)]
    batches += [[e] for e in extract]
    rng.shuffle(batches)
    return batches


class Collate:
    """The Trainer hands over a list holding one ready-made batch. Pad it."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        if len(items) != 1:
            raise ValueError("one ready-made batch per step: run on a single GPU")
        batch = items[0]
        width = max(len(e["input_ids"]) for e in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, e in enumerate(batch):
            n = len(e["input_ids"])
            ids[i, :n] = torch.tensor(e["input_ids"])
            labels[i, :n] = torch.tensor(e["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def load_examples(args, cats, hints):
    """(prompt, answer) pairs per task, sampled with fixed seeds."""
    rows = load_jsonl(f"{args.data}/train.jsonl")
    if args.none == "clean":
        rows = ([r for r in rows if r["label"] != NONE_LABEL]
                + load_jsonl(f"{args.data}/train_none_clean.jsonl"))
    random.Random(13).shuffle(rows)
    classify = [(build_prompt(r["text"], cats), r["label"]) for r in rows[: args.max_train]]
    extract = []
    if "extract" in args.tasks:
        ex = load_jsonl(f"{args.data}/train_extract.jsonl")
        random.Random(13).shuffle(ex)
        extract = [(extract_prompt(r["excerpts"], r["category"], hints.get(r["category"], "")),
                    r["answer"]) for r in ex[: args.n_extract]]
    return (classify if "classify" in args.tasks else []), extract


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/qlora-adapter")
    ap.add_argument("--tasks", default="classify,extract",
                    type=lambda s: [t for t in s.split(",") if t])
    ap.add_argument("--max-train", type=int, default=6000, help="classify examples")
    ap.add_argument("--n-extract", type=int, default=1000, help="extract examples")
    ap.add_argument("--loss", default="answer", choices=["answer", "full"])
    ap.add_argument("--none", default="clean", choices=["clean", "first"])
    ap.add_argument("--warmup", type=float, default=0.03, help="share of steps")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=2048, help="longer examples are skipped")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.tasks or not set(args.tasks) <= {"classify", "extract"}:
        raise SystemExit("--tasks takes classify, extract, or both")

    meta = json.load(open(f"{args.data}/meta.json"))
    cats = meta["categories"]
    classify, extract = load_examples(args, cats, meta["questions"])
    print(f"examples: {len(classify)} classify, {len(extract)} extract; "
          f"{len(cats)} categories + None")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    encoded, skipped = [], 0
    for pairs in (classify, extract):
        enc = [encode(tok, p, a, args.loss) for p, a in pairs]
        skipped += sum(len(e["input_ids"]) > args.max_len for e in enc)
        encoded.append([e for e in enc if len(e["input_ids"]) <= args.max_len])
    batches = make_batches(encoded[0], encoded[1], args.seed)
    steps = math.ceil(args.epochs * math.ceil(len(batches) / STEP_BATCHES))   # as the Trainer counts
    warmup_steps = int(round(args.warmup * steps))
    longest = max(len(b) * max(len(e["input_ids"]) for e in b) for b in batches)
    print(f"{len(batches)} batches, {steps} optimizer steps, {warmup_steps} warmup steps; "
          f"largest batch {longest} tokens; skipped {skipped} examples over {args.max_len} tokens")

    cuda = torch.cuda.is_available()
    # torch reports bf16 on a T4 through emulation. Real bf16 needs compute 8.0+.
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    if cuda:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                     device_map="auto")
        model = prepare_model_for_kbit_training(model)
    else:
        print("no GPU: plain LoRA on CPU (smoke-test mode, very slow)")
        model = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules="all-linear"))
    model.print_trainable_parameters()

    # One dataset item is one batch, so the batch size here is 1. warmup_steps is a
    # count because recent transformers versions dropped warmup_ratio.
    targs = make_training_args(
        output_dir="outputs/ckpt", num_train_epochs=args.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=STEP_BATCHES,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=warmup_steps,
        bf16=bf16, fp16=cuda and not bf16, logging_steps=20, save_strategy="no",
        gradient_checkpointing=cuda, seed=args.seed,
        optim="paged_adamw_8bit" if cuda else "adamw_torch",
        report_to="none")
    trainer = Trainer(model=model, args=targs, train_dataset=batches,
                      data_collator=Collate(tok.pad_token_id))
    # Each batch counts once: its loss is the mean over its own answer tokens. The Trainer's
    # default pools tokens across the batches of a step, so one long quote would outweigh
    # several labels and NOT PRESENT answers.
    trainer.model_accepts_loss_kwargs = False
    out = trainer.train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(f"{args.out}/train_info.json", "w") as f:
        json.dump({"model": args.model, "tasks": args.tasks, "loss": args.loss,
                   "none": args.none, "warmup": args.warmup, "epochs": args.epochs,
                   "lr": args.lr, "seed": args.seed, "n_classify": len(encoded[0]),
                   "n_extract": len(encoded[1]), "skipped_too_long": skipped,
                   "batches": len(batches), "optimizer_steps": steps,
                   "warmup_steps": warmup_steps, "largest_batch_tokens": longest,
                   "train_loss": round(out.training_loss, 4)}, f, indent=2)
    print("adapter saved to", args.out)


if __name__ == "__main__":
    main()
