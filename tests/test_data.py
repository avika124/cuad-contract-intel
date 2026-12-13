import json

import download_data as dd
import promptlib as pl


def rows(data_dir, name):
    return pl.load_jsonl(f"{data_dir}/{name}.jsonl")


def test_split_is_by_contract(data_dir):
    train = {r["contract"] for r in rows(data_dir, "train")}
    test = {r["contract"] for r in rows(data_dir, "test")}
    held_out = {c["title"] for c in json.load(open(f"{data_dir}/test_contracts.json"))}
    assert train and test and not train & test
    assert test <= held_out and not train & held_out
    for name, allowed in (("train_none_clean", train), ("train_extract", train),
                          ("none_probe", held_out)):
        assert {r["contract"] for r in rows(data_dir, name)} <= allowed, name


def test_metadata_categories_are_left_out(data_dir):
    meta = json.load(open(f"{data_dir}/meta.json"))
    assert meta["categories"] == ["Audit Rights", "Cap On Liability", "Governing Law", "Insurance"]
    assert {r["label"] for r in rows(data_dir, "train")} <= set(meta["categories"]) | {"None"}


def test_clean_none_windows_sit_on_sentence_boundaries(data_dir):
    clean = rows(data_dir, "train_none_clean") + rows(data_dir, "none_probe")
    assert len(clean) >= 40
    assert not any(r["text"][:1].islower() for r in clean)
    assert sum(r["text"][-1:] in ".;:" for r in clean) / len(clean) > 0.8
    assert all(dd.MIN_SPAN <= len(r["text"]) <= dd.MAX_CLAUSE for r in clean)
    clause_words = {"governed by", "audit the books", "total liability", "liability insurance"}
    assert not any(w in r["text"] for r in clean for w in clause_words)


def test_also_lists_overlapping_categories():
    contract = {"spans": {"A": [(0, 100, "")], "B": [(40, 200, "")], "C": [(90, 300, "")],
                          "Parties": [(0, 100, "")]}}
    assert dd.also_labels(contract, "A", 0, 100) == ["B"]       # B covers 60%, C 10%
    assert dd.also_labels(contract, "B", 40, 200) == ["C"]      # C covers 69%, A 37%
    assert dd.also_labels(contract, "C", 90, 300) == ["B"]


def test_quote_examples_have_true_answers(data_dir):
    ex = rows(data_dir, "train_extract")
    kinds = {r["kind"] for r in ex}
    assert {"present", "absent"} <= kinds
    for r in ex:
        assert len(r["excerpts"]) == dd.EXTRACT_K
        joined = "\n".join(r["excerpts"])
        if r["kind"] == "present":
            assert r["answer"] != pl.NOT_PRESENT and r["answer"] in joined
        else:
            assert r["answer"] == pl.NOT_PRESENT
    words = {"Governing Law": "governed by", "Audit Rights": "audit the books",
             "Cap On Liability": "total liability", "Insurance": "liability insurance"}
    for r in ex:
        has_clause = words[r["category"]] in "\n".join(r["excerpts"])
        assert has_clause == (r["kind"] == "present"), (r["kind"], r["category"])


def test_meta_reports_the_shortcut(data_dir):
    cues = json.load(open(f"{data_dir}/meta.json"))["surface_cues"]
    assert cues["none_clean"]["starts_lowercase"] == 0.0
    assert set(cues) == {"clauses", "none_first_version", "none_clean"}
