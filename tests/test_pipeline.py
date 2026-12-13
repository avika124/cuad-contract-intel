"""Training and both evals, end to end, on a tiny random model. No GPU, no downloads.

The tiny model cannot learn contracts. These tests check the plumbing: which tokens
carry loss, how batches are built, that an adapter saves and loads, and that every
result field the README quotes is written.
"""
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import promptlib as pl  # noqa: E402


def run(module, argv):
    old, sys.argv = sys.argv, [module.__name__ + ".py"] + argv
    try:
        module.main()
    finally:
        sys.argv = old


@pytest.fixture(scope="module")
def tok(tiny_model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tiny_model)


def test_only_the_answer_carries_loss(tok):
    import train_qlora as tq
    prompt = pl.build_prompt("Each party shall maintain insurance.", ["Insurance", "Audit Rights"])
    e = tq.encode(tok, prompt, "Insurance")
    assert len(e["input_ids"]) == len(e["labels"])
    kept = [t for t in e["labels"] if t != tq.IGNORE]
    assert tok.decode(kept) == "Insurance<|im_end|>\n"
    n_prompt = len(e["labels"]) - len(kept)
    assert e["labels"][:n_prompt] == [tq.IGNORE] * n_prompt       # the prompt is one masked block
    head = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    assert tok.decode(e["input_ids"][:n_prompt]) == head           # and it is the whole prompt
    full = tq.encode(tok, prompt, "Insurance", loss="full")
    assert full["labels"] == full["input_ids"] == e["input_ids"]


def test_batches_use_every_example_once():
    import train_qlora as tq
    classify = [{"input_ids": [0] * n, "labels": [0] * n} for n in range(10, 111)]   # 101
    extract = [{"input_ids": [1] * n, "labels": [1] * n} for n in (900, 1500, 2000)]
    batches = tq.make_batches(classify, extract, seed=7)
    assert sorted(len(e["input_ids"]) for b in batches for e in b) == \
        sorted(list(range(10, 111)) + [900, 1500, 2000])
    assert all(len(b) <= tq.CLASSIFY_BATCH for b in batches)
    assert all(len(b) == 1 for b in batches if b[0]["input_ids"][0] == 1)
    assert len(batches) == 26 + 3                                   # ceil(101 / 4) + 3
    assert batches == tq.make_batches(classify, extract, seed=7)
    assert batches != tq.make_batches(classify, extract, seed=8)


def test_collate_pads_with_ignored_labels():
    import train_qlora as tq
    with pytest.raises(ValueError):
        tq.Collate(pad_id=0)([[], []])
    batch = [{"input_ids": [5, 6, 7], "labels": [tq.IGNORE, 6, 7]},
             {"input_ids": [8], "labels": [8]}]
    out = tq.Collate(pad_id=0)([batch])
    assert out["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert out["labels"].tolist() == [[tq.IGNORE, 6, 7], [8, tq.IGNORE, tq.IGNORE]]


@pytest.fixture(scope="module")
def trained(tiny_model, data_dir, tmp_path_factory):
    """Train both tasks for a few steps inside a scratch working directory."""
    import train_qlora as tq
    work = tmp_path_factory.mktemp("run")
    old = os.getcwd()
    os.chdir(work)
    try:
        run(tq, ["--model", tiny_model, "--data", data_dir, "--max-train", "40",
                 "--n-extract", "8", "--lr", "5e-3", "--epochs", "20"])
    finally:
        os.chdir(old)
    return work


def test_training_saves_an_adapter_and_its_recipe(trained):
    out = trained / "outputs" / "qlora-adapter"
    assert (out / "adapter_config.json").exists()
    info = json.load(open(out / "train_info.json"))
    assert info["tasks"] == ["classify", "extract"] and info["loss"] == "answer"
    assert info["n_classify"] == 40 and info["n_extract"] == 8 and info["skipped_too_long"] == 0
    assert info["batches"] == 10 + 8
    assert info["optimizer_steps"] == 100 and info["warmup_steps"] == 3
    assert 0 < info["train_loss"] < 3            # a uniform guess over 600 tokens scores 6.4


def test_adapter_lowers_the_loss_on_both_tasks(trained, tiny_model, data_dir, tok):
    """Twenty epochs on 48 examples must fit their answers far better than no training."""
    import train_qlora as tq
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    meta = json.load(open(f"{data_dir}/meta.json"))
    labels = [(pl.build_prompt(r["text"], meta["categories"]), r["label"])
              for r in pl.load_jsonl(f"{data_dir}/train.jsonl")[:8]]
    quotes = [(pl.extract_prompt(r["excerpts"], r["category"],
                                 meta["questions"].get(r["category"], "")), r["answer"])
              for r in pl.load_jsonl(f"{data_dir}/train_extract.jsonl")[:4]]

    def loss(model, pairs):
        batch = [tq.encode(tok, p, a) for p, a in pairs]
        with torch.no_grad():
            return model(**tq.Collate(tok.pad_token_id)([batch])).loss.item()

    base = AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    before = loss(base, labels), loss(base, quotes)
    tuned = PeftModel.from_pretrained(base, str(trained / "outputs" / "qlora-adapter")).eval()
    after = loss(tuned, labels), loss(tuned, quotes)
    assert after[0] < 0.5 * before[0], (before, after)
    assert after[1] < 0.8 * before[1], (before, after)


def test_first_version_recipe_still_runs(tiny_model, data_dir, tmp_path, monkeypatch):
    import train_qlora as tq
    monkeypatch.chdir(tmp_path)
    run(tq, ["--model", tiny_model, "--data", data_dir, "--max-train", "12", "--tasks", "classify",
             "--loss", "full", "--warmup", "0", "--none", "first", "--out", "outputs/labels-only"])
    info = json.load(open("outputs/labels-only/train_info.json"))
    assert info["n_extract"] == 0 and info["warmup_steps"] == 0 and info["none"] == "first"


def test_classification_eval_writes_every_field(trained, tiny_model, data_dir, monkeypatch):
    import eval_classify as ec
    monkeypatch.chdir(trained)
    for system, extra in (("base", []), ("qlora", ["--tag", "qlora_test"])):
        run(ec, ["--system", system, "--model", tiny_model, "--data", data_dir,
                 "--n-test", "20", "--n-probe", "6"] + extra)
    res = json.load(open("results/classification.json"))
    assert set(res) == {"base", "qlora_test"}
    for entry in res.values():
        assert entry["n"] == 20 and entry["none_probe"]["n"] == 6
        assert 0 <= entry["accuracy"] <= entry["lenient_accuracy"] <= 1
        lo, hi = entry["accuracy_ci95"]
        assert lo <= entry["accuracy"] <= hi
        assert len(entry["macro_f1_ci95"]) == 2
    raw = pl.load_jsonl("results/raw/classification_qlora_test.jsonl")
    assert [r["set"] for r in raw] == ["test"] * 20 + ["none_probe"] * 6
    assert all(r["gold"] == "None" for r in raw[20:])
    assert round(sum(r["pred"] == r["gold"] for r in raw[:20]) / 20, 3) == \
        res["qlora_test"]["accuracy"]


def test_rag_eval_and_significance(trained, tiny_model, data_dir, monkeypatch):
    import rag_eval
    import significance
    monkeypatch.chdir(trained)
    common = ["--retriever", "bm25", "--data", data_dir, "--contracts", "3",
              "--absent-per-contract", "1", "--model", tiny_model]
    run(rag_eval, ["--system", "none"] + common)
    run(rag_eval, ["--system", "base"] + common)
    run(rag_eval, ["--system", "qlora"] + common)
    res = json.load(open("results/rag.json"))
    assert set(res) == {"none_bm25", "base_bm25", "qlora_bm25"}
    none = res["none_bm25"]
    assert none["n_present"] == 9 and none["n_absent"] == 3      # 3 of 4 categories per contract
    assert none["retrieval_recall_at_k"] == 1.0 and none["retrieval_recall_half"] == 1.0
    assert none["n_contracts_all"] == 4 and none["n_present_all"] == 12
    for tag in ("base_bm25", "qlora_bm25"):
        e = res[tag]
        assert e["hallucination_rate"] == round(1 - e["not_present_acc"], 3)
        assert sum(e["absent_breakdown"].values()) == 3
        rows = pl.load_jsonl(f"results/raw/rag_{tag}.jsonl")
        assert [r["kind"] for r in rows] == ["present"] * 9 + ["absent"] * 3
        assert round(sum(r["correct"] for r in rows[:9]) / 9, 3) == e["extract_acc"]
    run(significance, [])
    sig = json.load(open("results/significance.json"))
    assert "base vs qlora_test" in sig["classification"]
    assert "base_bm25 vs qlora_bm25" in sig["rag_present"]
    assert 0 <= sig["classification"]["base vs qlora_test"]["p_mcnemar"] <= 1


def test_rag_scoring_on_known_answers():
    import rag_eval
    clause = "Licensor may audit the books and records of Licensee once per year on notice"
    excerpts = ["Some unrelated text about notices and headings.", "Preamble. " + clause + ". End."]
    present = [{"contract": "c", "cat": "Audit Rights", "excerpts": excerpts, "golds": [clause],
                "hit": True, "half": True}] * 3
    absent = [{"contract": "c", "cat": "Insurance", "excerpts": excerpts}] * 3
    outs = [clause, "NOT PRESENT", "Audit Rights",                 # quote, wrong refusal, a label
            "NOT PRESENT", "Some unrelated text about notices and headings.",
            "I am sorry, there is no insurance clause here."]
    res, rows = rag_eval.score(present, absent, outs)
    assert res["extract_acc"] == round(1 / 3, 3) and res["abstain_rate_present"] == round(1 / 3, 3)
    assert res["not_present_acc"] == round(1 / 3, 3) and res["hallucination_rate"] == round(2 / 3, 3)
    assert res["absent_breakdown"] == {"not_present": 1, "quotes_excerpt": 1, "other": 1}
    assert [r["correct"] for r in rows[:3]] == [True, False, False]


def test_covers_half():
    import rag_eval
    span = [(100, 300, "")]
    assert rag_eval.covers_half([(0, 150, ""), (250, 400, "")], span)        # 50 + 50 of 200
    assert not rag_eval.covers_half([(0, 150, ""), (290, 400, "")], span)    # 50 + 10
    assert rag_eval.covers_half([(0, 180, ""), (150, 220, "")], span)        # overlap counted once: 120
    assert not rag_eval.covers_half([(0, 160, ""), (120, 190, "")], span)    # 90, not 60 + 70
