import promptlib as pl

CATS = ["Governing Law", "Audit Rights", "License Grant", "Non-Transferable License"]


def test_parse_label():
    assert pl.parse_label("Governing Law", CATS) == "Governing Law"
    assert pl.parse_label("  audit rights.\nbecause...", CATS) == "Audit Rights"
    assert pl.parse_label("The category is License Grant", CATS) == "License Grant"
    assert pl.parse_label("non transferable license", CATS) == "Non-Transferable License"
    assert pl.parse_label("None", CATS) == pl.NONE_LABEL
    assert pl.parse_label("", CATS) == pl.NONE_LABEL
    assert pl.parse_label("Indemnification", CATS) == pl.NONE_LABEL


def test_macro_f1_and_accuracy():
    golds = ["a", "a", "b", "b"]
    preds = ["a", "b", "b", "b"]
    mf1, per = pl.macro_f1(golds, preds)
    assert per == {"a": 0.667, "b": 0.8}
    assert mf1 == round((0.667 + 0.8) / 2, 3)
    assert pl.accuracy(golds, preds) == 0.75


def test_bootstrap_ci_brackets_the_estimate_and_repeats():
    golds = ["a"] * 60 + ["b"] * 40
    preds = ["a"] * 45 + ["b"] * 15 + ["b"] * 30 + ["a"] * 10
    lo, hi = pl.bootstrap_ci(golds, preds, pl.accuracy)
    assert lo < 0.75 < hi and hi - lo < 0.25
    assert [lo, hi] == pl.bootstrap_ci(golds, preds, pl.accuracy)
    assert pl.bootstrap_ci(golds, golds, pl.accuracy) == [1.0, 1.0]


def test_mcnemar_exact():
    assert pl.mcnemar_exact(0, 0) == 1.0
    assert pl.mcnemar_exact(5, 5) == 1.0
    assert abs(pl.mcnemar_exact(0, 6) - 2 * 0.5 ** 6) < 1e-12
    assert pl.mcnemar_exact(1, 9) == pl.mcnemar_exact(9, 1)
    assert abs(pl.mcnemar_exact(1, 9) - 2 * (1 + 10) / 2 ** 10) < 1e-12


def test_chunk_covers_text_with_overlap():
    text = "x" * 2500
    chunks = pl.chunk(text, 1200, 200)
    assert [(s, e) for s, e, _ in chunks] == [(0, 1200), (1000, 2200), (2000, 2500)]
    assert all(text[s:e] == t for s, e, t in chunks)


def test_extract_prompt_matches_the_first_version():
    """The eval prompt must not drift: the first version's results depend on it."""
    def first_version(excerpts, cat, hint):
        joined = "\n\n".join(f"[{i+1}] {t}" for i, (_, _, t) in enumerate(excerpts))
        return (
            "Below are excerpts from one commercial contract.\n\n" + joined +
            f"\n\nQuote the exact text of the clause related to '{cat}' ({hint}). "
            "Copy it verbatim from the excerpts. If no such clause appears in the "
            "excerpts, answer exactly: NOT PRESENT")
    ex = [(0, 5, "alpha"), (5, 9, "beta")]
    assert pl.extract_prompt(["alpha", "beta"], "Audit Rights", "a hint") == \
        first_version(ex, "Audit Rights", "a hint")


def test_copied_share():
    source = "the licensee shall keep accurate books and records for three years after termination"
    assert pl.copied_share("Licensee shall keep accurate books and records", source) == 1.0
    assert pl.copied_share("I could not find any such clause in the text", source) == 0.0
    mixed = "The clause says: shall keep accurate books and records"
    assert 0.5 < pl.copied_share(mixed, source) < 1.0
    assert pl.copied_share("", source) == 0.0


def test_bm25_rank_puts_the_matching_text_first():
    texts = ["payment is due in thirty days", "the laws of the state of new york govern",
             "notices must be in writing", ""]
    assert pl.bm25_rank(texts, "Governing Law: which state's laws govern")[0] == 1
    assert sorted(pl.bm25_rank(texts, "anything")) == [0, 1, 2, 3]
