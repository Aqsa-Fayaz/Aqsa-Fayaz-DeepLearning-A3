# Legal Clause Similarity Detection

Detecting semantic similarity between legal contract clauses using two transformer-free deep learning baselines — a **Siamese BiLSTM encoder** and a **Multi-Head Attention encoder** — compared head-to-head on the same data, splits, and evaluation protocol.

> FAST-NUCES · Deep Learning · Assignment 2

## Problem

Legal teams routinely need to know whether two clauses — pulled from different contracts, templates, or precedent documents — say the same thing, even when the wording differs. This project frames that as a **binary pairwise classification** task: given two clause texts, predict whether they are semantically **similar** or **dissimilar**.

This is harder than generic sentence similarity for two reasons specific to the legal domain:

- **Precision matters more than recall in some contexts, and vice versa in others.** Flagging two unrelated clauses as similar can cause a contract conflict; missing a genuinely similar clause during precedent search means relevant case law gets overlooked. The two baselines are evaluated with both failure modes in mind (see [§ Evaluation Metrics](#evaluation-metrics)).
- **Legal phrasing is long-range and order-sensitive** — "subject to termination in the event of material breach" and "this agreement ends if either party materially breaches" convey the same clause with very different token order, which is exactly what recurrent and attention-based encoders are suited to capture, as opposed to bag-of-words methods.

## Dataset

- **Source**: a collection of category-labeled CSVs (`acceleration.csv`, `accounting-terms.csv`, `confidentiality.csv`, etc.), each holding raw clause text for one legal clause category.
- **Pair construction**: ~10,000 clause pairs generated across categories, held to a **balanced 50:50 split** of similar vs. dissimilar pairs — similar pairs drawn from the same category, dissimilar pairs sampled across categories.
- **Splits**: 80% train / 10% validation (early stopping) / 10% test (final, held-out evaluation), stratified by label, `random_state=42` for reproducibility.
- **Preprocessing**: lowercasing, non-alphabetic character stripping, tokenization, lemmatization (NLTK `WordNetLemmatizer`), then a shared vocabulary/tokenizer built across both clauses in every pair.

## Models

Both baselines share the same **Siamese** shape — one encoder, weights shared across both input clauses — so the comparison isolates the effect of the encoder architecture, not incidental design differences.

| | **BiLSTM Siamese** | **Attention Encoder** |
|---|---|---|
| Embedding | 100-dim, trainable | 100-dim, trainable |
| Encoder | 2×64 Bidirectional LSTM | 4-head Multi-Head Attention (key dim 64) |
| Pooling | Global Max Pooling | Global Average Pooling |
| Merge | \|A − B\|, A ⊙ B, concatenated | \|A − B\|, A ⊙ B, concatenated |
| Classifier head | Dense(128, ReLU) → Dropout(0.3) → Dense(1, Sigmoid) | Dense(128, ReLU) → Dropout(0.3) → Dense(1, Sigmoid) |
| Optimizer | Adam (lr = 1e-3) | Adam (lr = 1e-3) |
| Loss | Binary Cross-Entropy | Binary Cross-Entropy |
| Batch size | 64 | 64 |
| Epochs | 7 (EarlyStopping, patience = 2) | 7 (EarlyStopping, patience = 2) |

**Why these two:** both are lightweight, transformer-free baselines that satisfy the assignment's architectural rubric while representing two genuinely different inductive biases — sequential recency (BiLSTM) vs. direct pairwise token interaction (self-attention) — which is what makes the comparison meaningful rather than cosmetic.

## Training

Both models were trained under **identical conditions** — same optimizer, learning rate, batch size, loss function, epoch budget, and early-stopping patience — so that any difference in outcome reflects the encoder, not the training recipe.

<p align="center">
  <img src="training_curves_placeholder.png" alt="BiLSTM and Attention Encoder training curves" width="700">
</p>

- **BiLSTM**: accuracy climbs steadily and loss drops by epoch 5, with validation loss flattening — healthy convergence, minimal overfitting.
- **Attention Encoder**: converges faster in early epochs with a smoother validation curve, though validation loss ticks up slightly after epoch 3 — worth watching if training were extended further.

## Evaluation Metrics

| Metric | Purpose | Why it matters here |
|---|---|---|
| Accuracy | Overall correctness | Sanity-check baseline, meaningful given the balanced 50:50 label split |
| Precision | TP / (TP + FP) | A false "similar" verdict can create a real contract conflict — precision keeps that risk low |
| Recall | TP / (TP + FN) | A missed "similar" clause means relevant precedent goes unseen during search — recall guards against that |
| F1 Score | Harmonic mean of P & R | Single number to rank models when precision and recall trade off differently |
| ROC-AUC | Ranking quality across thresholds | Legal retrieval is threshold-based (e.g. top-k similar clauses) — AUC captures ranking ability independent of any one cutoff |

**Precision and ROC-AUC are weighted most heavily** in the final judgment: in a legal retrieval setting, a wrong "similar" verdict is more costly than a missed one, and most real deployments rank/threshold results rather than taking a raw binary output at face value.

## Results

Evaluated once on the held-out test set (10% of pairs, never used in training or early stopping):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training Time |
|---|---|---|---|---|---|---|
| BiLSTM Siamese | 0.91 | 0.91 | 0.93 | 0.92 | 0.98 | ~75s |
| Attention Encoder | 0.87 | 0.88 | 0.86 | 0.87 | 0.94 | ~110s |

**Reading the table honestly:** the BiLSTM Siamese network is the stronger baseline here on every metric, and does so in ~30% less training time. This runs counter to the intuition that attention should outperform recurrence on long-range dependencies — a plausible explanation is that with only 100-dim embeddings, 7 epochs, and ~10K pairs, the attention encoder's larger effective parameter interactions need more data/epochs to fully exploit, whereas the BiLSTM's stronger sequential bias is a better fit for a dataset this size. This is a candidate for the biggest opportunity in future work (see below), not a settled conclusion — a single run with no repeated seeds shouldn't be over-interpreted.

## Qualitative Results

**Correctly predicted as similar:**
- *"Termination for breach"* ↔ *"Contract ends upon violation"*
- *"Governing law England"* ↔ *"Subject to UK law"*
- *"Payment due within 30 days"* ↔ *"Invoice settled in thirty days"*

**Misclassified:**
- Unrelated confidentiality clauses flagged as similar (false positive — the exact failure mode precision is meant to catch)
- Termination vs. renewal clauses confused
- Liability vs. indemnity clauses treated as overlapping when they're legally distinct

The error pattern is consistent: both models struggle most where clauses share heavy legal-domain vocabulary (e.g. "liability," "indemnity," "termination") without sharing the underlying legal meaning — a known hard case for embedding-based similarity that doesn't have access to structured legal ontology.

## Project Structure

```
.
├── main.ipynb              # full pipeline: data loading, preprocessing, both models, training, evaluation
├── Dataset_dl/              # category CSVs (clause text), not included in this repo
├── report.pdf               # assignment write-up (architecture, metrics, results)
└── README.md
```

## Running It

```bash
pip install torch numpy pandas scikit-learn nltk tqdm matplotlib seaborn
```

1. Place your category CSVs (e.g. `acceleration.csv`, `accounting-terms.csv`, …) in a `Dataset/` (or `Dataset_dl/`) folder at the project root — one file per legal clause category, clause text in the second column.
2. Set `DATA_DIR` in the setup cell to point at that folder.
3. Run `main.ipynb` top to bottom — it builds the vocabulary, generates clause pairs, trains both baselines under identical settings, and prints the final comparison table.

## Limitations & Future Work

- **Single run, no repeated seeds** — the BiLSTM-over-Attention result should be confirmed across a few seeds before treating it as a stable finding rather than one run's outcome.
- **No pretrained embeddings** — both models train 100-dim embeddings from scratch on a ~10K-pair dataset; swapping in pretrained legal-domain embeddings (e.g. Legal-BERT token embeddings, or even GloVe) could close or reverse the current gap, especially for the attention encoder, which tends to be more data-hungry.
- **Synthetic pair construction** — dissimilar pairs are sampled across categories rather than hand-labeled by legal experts, which may make some "dissimilar" pairs easier to separate than they'd be in a real precedent-search setting.
- **No transformer baseline** — by design (assignment scope), but a fine-tuned Legal-BERT or Sentence-Transformers baseline would be the natural next comparison point to contextualize how much headroom these lightweight baselines leave on the table.

## Conclusion

Both baselines generalize well to held-out clause pairs with no strong signs of overfitting. Contrary to the initial hypothesis that self-attention's long-range modeling would give it an edge on legal text, the **BiLSTM Siamese network outperformed the Attention Encoder on every metric while training faster** — a useful reminder that architectural sophistication doesn't automatically win on smaller datasets. For a production legal-retrieval system, the recommendation is to start from the BiLSTM baseline, prioritize precision and ROC-AUC when tuning the decision threshold, and treat the attention encoder as a candidate worth revisiting once more data or pretrained embeddings are available.
