# BudgetRoute-RAG: Retrieval Ablation Report

## 1. Objective

This report evaluates different retrieval strategies in BudgetRoute-RAG, a cost-aware hybrid Retrieval-Augmented Generation (RAG) system.

The objective is to determine whether additional retrieval techniques improve the relevance and ranking of retrieved documentation chunks compared with the original BGE semantic retrieval baseline.

The original ablation experiments used the earlier relevance labels. The final baseline was reevaluated after a manual relevance-label audit. Historical experiment results are identified separately where applicable.

## 2. Evaluation Setup

| Component | Configuration |
|---|---|
| Document collection | scikit-learn documentation |
| Number of source documents | 220 |
| Number of chunks | 2,952 |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Evaluation questions | 20 |
| Retrieval depth | Top 5 |
| Generation model | Llama 3.2 3B via Ollama |
| Evaluation metrics | Precision@5, Recall@5, MRR |

### Evaluation metrics

- **Precision@5:** Fraction of the five retrieved chunks that are relevant, averaged across questions.
- **Recall@5:** Fraction of all labeled relevant chunks retrieved in the top five, averaged across questions.
- **MRR (Mean Reciprocal Rank):** Average reciprocal rank of the first relevant result. Higher values mean relevant results tend to appear earlier.

## 3. Baseline

The original retrieval system uses BGE embeddings and cosine similarity to rank documentation chunks.

| Metric | Corrected baseline |
|---|---:|
| Precision@5 | 0.2000 |
| Recall@5 | 0.7167 |
| MRR | 0.6392 |

These results use the corrected relevance labels following a manual
audit of the evaluation dataset.

The corrected labels removed two questionable relevance assignments:
- Q10: removed `modules/cross_validation.rst`, chunk 21.
- Q17: removed `modules/clustering.rst`, chunk 4.

The other relevance labels were retained.

**Evaluation comparability:** The experiments in Sections 4 and 5
were originally evaluated using the earlier relevance labels. Their
reported results are retained as historical experiment results.
They have not all been rerun using the corrected labels, so their
metrics should not be compared directly with the corrected baseline.

## 4. Experiments

**Historical results:** The metrics in this section were obtained before the relevance-label corrections described in Section 3. They are retained to document the experiments, not as direct comparisons against the corrected baseline.

### 4.1 Maximum Marginal Relevance (MMR)

**Purpose:** Reduce redundant results by balancing query relevance with diversity among retrieved chunks.

**Observation:** MMR did not outperform the baseline in the earlier evaluation.

**Decision:** Not selected as the default retrieval strategy.

### 4.2 Cross-Encoder Reranking

**Purpose:** Retrieve an initial candidate set and use a cross-encoder to rerank candidates based on query-document relevance.

**Model:** cross-encoder/ms-marco-MiniLM-L-12-v2.

**Observation:** The reranking experiment did not demonstrate a consistent aggregate improvement over the baseline.

**Decision:** Retained as an experiment, not selected as the default.

### 4.3 BM25 and Hybrid Retrieval

**Purpose:** Combine lexical retrieval with semantic retrieval to improve matching of exact technical terms and API names.

**Approach:** BM25 lexical retrieval combined with semantic retrieval using Reciprocal Rank Fusion (RRF).

**Observation:** Hybrid retrieval improved some individual queries but did not produce a consistent overall improvement.

**Decision:** Not selected as the default.

### 4.4 Multi-Query Retrieval

**Purpose:** Generate alternative queries and combine their retrieval results to improve coverage.

**Approach:** Local Ollama model generates additional queries; results are combined using rank fusion.

**Observation:** At candidate depth 5:

| Metric | Multi-query |
|---|---:|
| Precision@5 | 0.2000 |
| Recall@5 | 0.6750 |
| MRR | 0.6183 |

The experiment did not outperform the original BGE baseline.

**Decision:** Not selected as the default.

### 4.5 Contextual Embeddings

**Purpose:** Add document-level context to each chunk before generating its embedding.

**Approach:** Prefix each chunk with its source document title, then generate a separate contextual embedding matrix.

**Results:**

| Metric | Baseline | Contextual |
|---|---:|---:|
| Precision@5 | 0.2100 | 0.2100 |
| Recall@5 | 0.7083 | 0.7333 |
| MRR | 0.6392 | 0.6533 |

Contextual embeddings improved recall and MRR slightly without changing precision.

**Decision:** Promising experiment, but the improvement is small. Keep the original embedding index as the default until further validation.

### 4.6 LLM Query Rewriting

**Purpose:** Use a local LLM to rewrite user questions into search-oriented queries.

**Model:** Llama 3.2 3B via Ollama.

**Results:**

| Metric | Baseline | Rewritten |
|---|---:|---:|
| Precision@5 | 0.2100 | 0.1600 |
| Recall@5 | 0.7083 | 0.5333 |
| MRR | 0.6392 | 0.4700 |

Some rewritten queries changed the original meaning or introduced unrelated technical concepts.

**Decision:** Rejected as a default retrieval strategy.

### 4.7 Unrestricted LLM Query Expansion

**Purpose:** Preserve the original question while appending additional terms generated by a local LLM.

**Model:** Llama 3.2 3B via Ollama.

**Results:**

| Metric | Baseline | Expanded |
|---|---:|---:|
| Precision@5 | 0.2100 | 0.2000 |
| Recall@5 | 0.7083 | 0.7125 |
| MRR | 0.6392 | 0.6767 |

MRR improved, and recall increased slightly, but precision decreased.

Some questions improved substantially, while others lost relevant results.

**Decision:** Interesting experimental result, but not sufficiently consistent to replace the baseline.

### 4.8 Constrained LLM Query Expansion

**Purpose:** Reduce query expansion noise by restricting the LLM to a maximum of five directly relevant technical terms.

**Model:** Llama 3.2 3B via Ollama.

**Results:**

| Metric | Baseline | Constrained |
|---|---:|---:|
| Precision@5 | 0.2100 | 0.1900 |
| Recall@5 | 0.7083 | 0.6583 |
| MRR | 0.6392 | 0.5958 |

The constrained version performed worse across all three aggregate metrics.

Even with explicit instructions, the LLM sometimes introduced adjacent concepts or irrelevant terms.

**Decision:** Not selected as the default.

## 5. Comparison of Query Expansion Experiments

**Historical results:** This comparison also uses the earlier evaluation labels.

| Approach | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|
| Original BGE | 0.2100 | 0.7083 | 0.6392 |
| Unrestricted expansion | 0.2000 | 0.7125 | 0.6767 |
| Constrained expansion | 0.1900 | 0.6583 | 0.5958 |

The unrestricted expansion achieved the highest MRR of these three approaches, while the original BGE baseline achieved the highest precision.

Constrained expansion did not solve the problem of irrelevant query terms.

## 6. Important Retrieval Error: Decision Tree Regressor

One recurring failure involved the question:

"How does a decision tree regressor make predictions?"

The expected relevant chunk is `modules/tree.rst`, chunk 8.

The original query did not retrieve this chunk in the top five. Experiments showed that more technically specific wording, such as explicitly mentioning `DecisionTreeRegressor` and numerical predictions, could improve its ranking.

This suggests that retrieval errors can arise from a mismatch between natural-language questions and the technical terminology used in documentation.

## 7. Overall Findings

The experiments demonstrate that adding retrieval complexity does not automatically improve retrieval quality.

Key observations:

1. The original BGE semantic retrieval provides a strong reference baseline.
2. MMR and cross-encoder reranking did not demonstrate consistent improvements.
3. BM25 hybrid retrieval can help with lexical matching but did not consistently improve aggregate performance.
4. Contextual embeddings produced a small improvement in recall and MRR.
5. LLM query rewriting introduced semantic drift.
6. Unrestricted query expansion improved MRR but reduced precision.
7. Constrained query expansion performed worse across all three aggregate metrics.

## 8. Selected Retrieval Strategy

**Current selection: Original BGE semantic retrieval.**

The original retrieval pipeline remains the default because the additional approaches have not demonstrated sufficiently consistent improvements.

Experimental implementations are retained separately for comparison rather than being integrated into the primary retrieval path.

## 9. Future Work

Potential next steps:

- Rerun all retrieval ablation experiments using the corrected relevance labels.
- Investigate difficult queries such as the decision tree regressor question.
- Evaluate different embedding models using the same dataset and metrics.
- Investigate hierarchical retrieval using document and section metadata.
- Evaluate retrieval quality separately from answer-generation quality.
- Measure latency and memory usage alongside retrieval quality.

## 10. Conclusion

BudgetRoute-RAG uses an experimental, measurement-driven approach to retrieval engineering.

Rather than assuming that more complex retrieval techniques are always better, the project compares them against a consistent baseline and retains only approaches supported by evaluation results.

The corrected evaluation supports keeping BGE semantic retrieval as the current default. Earlier experiments provide useful historical observations, but a complete comparison requires rerunning them with the corrected relevance labels.
