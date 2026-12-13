# Contract Intelligence: QLoRA vs Claude on CUAD

This repo fine tunes Qwen2.5 3B with QLoRA to classify contract clauses, then compares it with Claude Sonnet 5.5 on identical prompts. The data is CUAD: 510 commercial contracts with expert clause labels.

The tuned 3B model ties Claude on classification. Fine tuning also made it much worse at quoting clauses in a RAG pipeline.

Version 2 of the training recipe targets that second result. Its code is here and tested, but it has not been trained on a GPU yet. Every model score below is from version 1. See [Version 2](#version-2).

## Results (version 1)

**Classification**, 300 held out clauses, 36 categories plus None:

| System | Accuracy | Macro F1 |
|---|---|---|
| Qwen2.5 3B zero shot | 0.433 | 0.417 |
| Qwen2.5 3B + QLoRA | 0.627 | 0.612 |
| Claude Sonnet 5.5 zero shot | 0.610 | 0.630 |

![Classification results](results/classification.png)

**RAG**, 15 held out contracts. MiniLM retrieves the top 5 chunks, and the model quotes the clause or answers NOT PRESENT. 110 clauses exist and 75 do not. Retrieval recall@5 is 0.845.

| System | Extraction accuracy | Hallucination rate |
|---|---|---|
| Claude Sonnet 5.5 | 0.709 | 0.133 |
| Qwen2.5 3B zero shot | 0.218 | 0.013 |
| Qwen2.5 3B + QLoRA | 0.045 | 0.000 |

![RAG results](results/rag.png)

What this shows:

1. QLoRA lifted macro F1 from 0.417 to 0.612. QLoRA and Claude are within 0.02 on both metrics, and a second run tied them exactly on macro F1.
2. Fine tuning cut correct extractions from 24 to 5 of 110. The zero hallucination rate is not a win, since always answering NOT PRESENT would score the same. Likely cause: every training answer was a short label. Raw outputs were not saved, so this is unconfirmed.
3. Claude's hallucination rate is an upper bound. Any answer on an absent clause that lacks the words "not present" counts, even a polite refusal.

A second run on Colab, with its own adapter, matched within 4 of 300 classification answers and 1 RAG query. See `results/v1/colab_replication/`.

## Version 2

Version 2 changes the training recipe and adds measurements. It keeps the test set: the 300 test clauses and the 185 RAG questions are the same as in version 1, checked row by row, so new scores can go in the tables above.

**Status.** The code runs end to end on CPU with a tiny random model, and 26 tests pass. It has not been trained on a GPU, so there are no version 2 model scores yet. `results/` still holds the version 1 files, with a copy in `results/v1/`.

| Weakness in version 1 | Change in version 2 |
|---|---|
| Training on labels alone taught the model to stop quoting (finding 2) | 1000 quote-the-clause examples from training contracts are mixed in. They use the RAG eval's prompt: five excerpts, then the clause or NOT PRESENT |
| The loss covered the whole prompt, and there was no warmup | The loss covers the answer only. The learning rate warms up over the first 3% of steps |
| 83% of None examples start with a lowercase letter, a shortcut | New None examples are cut on sentence boundaries. 0% start lowercase (clauses: 4%) and 86% end a sentence (clauses: 90%, old None: 3%). 100 of them from held out contracts are scored as a separate probe |
| Raw outputs were not saved | Every answer is saved in `results/raw/` |
| "Ties Claude" had no test behind it | Bootstrap 95% intervals on accuracy and macro F1, and an exact McNemar test for each pair of systems |
| One label per clause is harsh: 81 of 291 test clauses have a second | A lenient accuracy also accepts the second label |
| A chunk counted as retrieved with one shared character | Recall is also reported for "the chunks hold at least half of a clause", and over all 102 held out contracts |
| Claude's hallucination rate is an upper bound | Answers on absent clauses are split into NOT PRESENT, text quoted from the excerpts, and other |

**One new result needs no GPU.** A keyword retriever (BM25) was run on the same questions as MiniLM:

| Retriever | Recall@5, 15 contracts | Recall@5, all 102 contracts |
|---|---|---|
| MiniLM (version 1 runs) | 0.845 | 0.751 |
| BM25 | 0.873 | 0.784 |

With BM25, the top 5 chunks hold at least half of a clause for 0.827 of the questions on the 15 contracts, and 0.745 on all 102. The embedding model does not beat plain keyword search here.

**What the GPU run will tell.** The base model is scored as before, so it should land within an answer or two of 0.433 and 0.218. If it does not, the new code changed something it should not have. Whether the quote examples restore extraction is the open question.

**Limits of version 2.**

1. It changes four things at once: quote examples, answer-only loss, warmup, and clean None examples. A gain cannot be pinned on one of them without more runs. Each has a flag in `train_qlora.py` for that.
2. Quote examples pick their distracting excerpts with BM25. The eval retrieves with MiniLM, so its excerpts will differ somewhat.
3. A quote example is several times longer than a label example. It trains alone in its batch, capped at 2048 tokens. That has not been run on a T4. The 2 hour training time is an estimate.
4. The 9 None clauses in the test sample still carry the lowercase shortcut. Version 2 no longer trains on it, so it may score lower on those 9.

## Setup

1. CUAD is split 80/20 by contract (408 and 102 contracts), so wording from one contract never lands in both train and test. That gives 8381 train and 1880 test examples.
2. None examples are random contract text that overlaps no labeled clause. They teach the model to decline.
3. Qwen2.5 3B Instruct in 4 bit NF4, with LoRA r 16 and alpha 32 on all linear layers (0.96% of weights trainable). Version 1: 6000 examples, 1 epoch, 74 minutes on one T4.
4. All systems get the same prompt. Claude runs with thinking off, like the local models.

## Run

Kaggle: open `notebooks/cuad_kaggle.ipynb`, choose GPU T4 x2, turn Internet on, add `ANTHROPIC_API_KEY` as a secret, and use Save Version > Save & Run All. On Colab, use `notebooks/cuad_colab.ipynb`. The notebooks now run version 2. Set `RETRAIN_LABELS_ONLY = True` in the notebook to also retrain the version 1 recipe and keep its raw answers.

Locally, in order:

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/train_qlora.py
python scripts/eval_classify.py --system base     # then qlora, claude
python scripts/rag_eval.py --system none          # then claude, qlora, base
python scripts/significance.py
python scripts/plot_results.py
```

The Claude steps need `ANTHROPIC_API_KEY` (see `.env.example`).

The version 1 recipe is still available:

```bash
python scripts/train_qlora.py --tasks classify --loss full --warmup 0 --none first --out outputs/qlora-labels-only
```

Tests need no GPU and no downloads, and take about 30 seconds:

```bash
pip install pytest
python -m pytest tests
```

The notebooks carry a copy of every script. After changing a script, rebuild them:

```bash
python scripts/build_notebooks.py
```

## Limitations of the version 1 scores

1. The loss covers the whole prompt, not just the answer, and there was no warmup.
2. The None windows are easy to spot. 83% start with a lowercase letter, a cue only the tuned model saw in training. The test set has just 9 of them.
3. CUAD often gives one clause two labels. For 81 of 291 test clauses, another category's span covers at least half the text, so single label scoring is harsh.
4. Some categories are tiny. `Source Code Escrow` has one test clause.
5. The RAG sample is the easy slice. Retrieval is 0.845 there and 0.751 on all 102 contracts. A chunk counts as retrieved with one character of overlap.
6. Claude's answers vary slightly between runs.

Version 2 addresses 1, 2, 3 and the retrieval half of 5. Points 4 and 6 stand, and the model answers are still scored on the 15 contract slice.

## Data

CUAD v1 by The Atticus Project (CC BY 4.0), via Zenodo record 4595826.
