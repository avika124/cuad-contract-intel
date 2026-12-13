"""Fixtures that need no network: a made-up CUAD file and a tiny random chat model."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

CATS = ["Governing Law", "Audit Rights", "Cap On Liability", "Insurance"]
CLAUSES = {
    "Governing Law": "This Agreement shall be governed by and construed in accordance with "
                     "the laws of the State of {s}, without regard to its conflict of laws rules.",
    "Audit Rights": "Licensor may, upon thirty days written notice, audit the books and records "
                    "of Licensee {s} to verify the royalties reported under this Agreement.",
    "Cap On Liability": "In no event shall the total liability of either party under this "
                        "Agreement exceed the fees paid in the twelve months before the claim {s}.",
    "Insurance": "Each party shall maintain commercial general liability insurance of not less "
                 "than one million dollars per occurrence during the term {s}.",
}
FILLER = ("The parties met in the ordinary course of business and agreed to cooperate in good "
          "faith. Notices shall be sent in writing to the addresses listed on the signature "
          "page. Headings are for convenience only and do not affect interpretation. ")


def fake_contract(i):
    """About 9000 characters. Contract i has every category except CATS[i % 4]."""
    parts, answers = [], {c: [] for c in CATS}
    pos = 0

    def add(text):
        nonlocal pos
        parts.append(text)
        pos += len(text)

    add(f"SERVICES AGREEMENT {i}\n\n")
    for n, cat in enumerate(CATS):
        add(FILLER * 9 + "\n")
        if n == i % 4:
            continue
        clause = CLAUSES[cat].format(s=f"number {i}")
        answers[cat].append({"text": clause, "answer_start": pos})
        add(clause + "\n")
    add(FILLER * 9)
    qas = [{"id": f"contract{i}__{cat}", "question": f"Highlight the parts related to {cat}. "
            f"Details: Is there a clause about {cat.lower()}?", "answers": answers[cat]}
           for cat in CATS]
    qas.append({"id": f"contract{i}__Document Name", "question": "Details: The name of the contract",
                "answers": [{"text": f"SERVICES AGREEMENT {i}", "answer_start": 0}]})
    return {"title": f"contract{i}", "paragraphs": [{"context": "".join(parts), "qas": qas}]}


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """data/ built by scripts/download_data.py from 20 made-up contracts."""
    import download_data
    root = tmp_path_factory.mktemp("cuad")
    raw = root / "fake_cuad.json"
    raw.write_text(json.dumps({"data": [fake_contract(i) for i in range(20)]}))
    argv, sys.argv = sys.argv, ["download_data.py", "--json", str(raw), "--out", str(root / "data")]
    try:
        download_data.main()
    finally:
        sys.argv = argv
    return str(root / "data")


CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + "
          "'<|im_end|>' + '\n' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """A two-layer random model with Qwen's architecture and chat format, saved to disk.
    The weights start ten times wider than usual. With the usual start, the frozen
    output layer is too flat for a LoRA adapter to make the model confident of anything."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    corpus = list(CLAUSES.values()) + [FILLER, "; ".join(CATS), "None NOT PRESENT",
                                       "system user assistant Classify Quote excerpts"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=600, special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")
    tok.chat_template = CHATML
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=4096, initializer_range=0.2,
                      eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id, bos_token_id=None)
    path = str(tmp_path_factory.mktemp("tiny-qwen"))
    Qwen2ForCausalLM(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path
