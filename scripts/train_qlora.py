"""QLoRA fine-tune a small instruct model for 36-way clause classification.

QLoRA = the frozen base model is quantized to 4-bit (NF4), and small LoRA
adapter matrices are trained in 16-bit on top. A 3B model trains comfortably
on a free Colab T4 (16GB). On a machine without a GPU the script falls back
to plain LoRA in full precision (only useful for smoke tests).

Usage (Colab T4, ~60-90 min at defaults):
    python scripts/train_qlora.py
    python scripts/train_qlora.py --model meta-llama/Llama-3.2-3B-Instruct  # gated, needs HF login
    python scripts/train_qlora.py --max-train 12000 --epochs 2              # bigger run

Output: outputs/qlora-adapter (adapter weights only, not a full model)
"""
import argparse
import inspect
import json
import random

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)

from promptlib import build_prompt, load_jsonl


def make_training_args(**wanted):
    """Keep only kwargs this transformers version accepts (the API moves)."""
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in wanted if k not in accepted)
    if dropped:
        print("note: this transformers version does not take:", dropped)
    return TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/qlora-adapter")
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()

    meta = json.load(open(f"{args.data}/meta.json"))
    cats = meta["categories"]
    rows = load_jsonl(f"{args.data}/train.jsonl")
    random.Random(13).shuffle(rows)
    rows = rows[: args.max_train]
    print(f"training on {len(rows)} examples, {len(cats)} categories + None")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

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

    def to_text(r):
        msgs = [{"role": "user", "content": build_prompt(r["text"], cats)},
                {"role": "assistant", "content": r["label"]}]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list(rows).map(to_text, remove_columns=["text", "label", "contract"])
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                batched=True, remove_columns=["text"])

    # No warmup: the reported run's transformers version dropped warmup_ratio, so it stays off to match.
    targs = make_training_args(
        output_dir="outputs/ckpt", num_train_epochs=args.epochs,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        learning_rate=args.lr, lr_scheduler_type="cosine",
        bf16=bf16, fp16=cuda and not bf16, logging_steps=20, save_strategy="no",
        gradient_checkpointing=cuda,
        optim="paged_adamw_8bit" if cuda else "adamw_torch",
        report_to="none")
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False))
    trainer.train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("adapter saved to", args.out)


if __name__ == "__main__":
    main()
