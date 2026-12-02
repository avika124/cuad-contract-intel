# Contract Intelligence: QLoRA vs Claude on CUAD

This repo fine tunes Qwen2.5 3B with QLoRA to classify contract clauses, then compares it with Claude Sonnet 5.5 on identical prompts. The data is CUAD: 510 commercial contracts with expert clause labels.

The tuned 3B model ties Claude on classification. Fine tuning also made it much worse at quoting clauses in a RAG pipeline.

## Results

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

A second run on Colab, with its own adapter, matched within 4 of 300 classification answers and 1 RAG query. See `results/colab_replication/`.

## Setup

1. CUAD is split 80/20 by contract (408 and 102 contracts), so wording from one contract never lands in both train and test. That gives 8381 train and 1880 test examples.
2. None examples are random contract text that overlaps no labeled clause. They teach the model to decline.
3. Qwen2.5 3B Instruct in 4 bit NF4, with LoRA r 16 and alpha 32 on all linear layers (0.96% of weights trainable). 6000 examples, 1 epoch, 74 minutes on one T4.
4. All systems get the same prompt. Claude runs with thinking off, like the local models.

## Run

Kaggle: open `notebooks/cuad_kaggle.ipynb`, choose GPU T4 x2, turn Internet on, add `ANTHROPIC_API_KEY` as a secret, and run all. On Colab, use `notebooks/cuad_colab.ipynb`.

Locally, in order:

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/train_qlora.py
python scripts/eval_classify.py --system base     # then qlora, claude
python scripts/rag_eval.py --system none          # then claude, qlora, base
python scripts/plot_results.py
```

The Claude steps need `ANTHROPIC_API_KEY` (see `.env.example`).

## Limitations

1. The loss covers the whole prompt, not just the answer, and there was no warmup.
2. The None windows are easy to spot. 83% start with a lowercase letter, a cue only the tuned model saw in training. The test set has just 9 of them.
3. CUAD often gives one clause two labels. For 81 of 291 test clauses, another category's span covers at least half the text, so single label scoring is harsh.
4. Some categories are tiny. `Source Code Escrow` has one test clause.
5. The RAG sample is the easy slice. Retrieval is 0.845 there and 0.751 on all 102 contracts. A chunk counts as retrieved with one character of overlap.
6. Claude's answers vary slightly between runs.

## Data

CUAD v1 by The Atticus Project (CC BY 4.0), via Zenodo record 4595826.
