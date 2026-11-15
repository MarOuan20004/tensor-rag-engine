# Resilience Engineering & Retrieval Failure Modes Analysis

This document provides a formal catalog of five architectural and algorithmic failure modes identified in two-stage hybrid retrieval (Qdrant Dense + Sparse BM25) and neural cross-encoder reranking under ONNX Runtime, along with concrete mitigations.

---

## Failure Modes Summary Matrix

| Failure Mode | Sample Query & Symptom | Algorithmic Root Cause | Implemented Mitigation / Roadmap |
| :--- | :--- | :--- | :--- |
| **1. Inter-version temporal drift** | Query returns legacy syntax (`search_batch` Qdrant v1.7) ahead of current API (`query_points` v1.16). | Neither BM25 nor static bi-encoders penalize stale documentation without explicit temporal signals. | Payload filtering on `metadata.version` and optional exponential recency decay scoring. |
| **2. Markdown / JSON tables split across chunks** | Cell lookup at row 25 fails because table headers remained in the previous chunk. | Fixed-window chunking isolates table cells from header context, depriving cross-encoder of column semantics. | Structural chunking prefixing document title and table headers to each chunk (`title + section + table_header`). |
| **3. Ultra-long queries (Raw Stacktraces)** | Pasting a 350-token Python stacktrace drops the relevant diagnostic chunk out of Top-5. | With `max_length=256` and `longest_first` truncation, query tokens crowd out the candidate document tokens. | Enforce `truncation="only_second"` and pre-extract the error message / exception type (cap query to 96 tokens). |
| **4. Negation on rare technical symbols** | *"Which endpoints do NOT use ThreadPoolExecutor?"* promotes chunks explaining where it IS used. | Strong lexical bias in MS MARCO weights rare technical entities heavily while attending weakly to negation markers (`not`). | Negative query detection combined with a natural language inference (NLI) entailment/contradiction gate. |
| **5. Polysemic cross-domain acronyms** | Query *"ORT arena configuration"* returns medical therapy documents ahead of ONNX Runtime. | WordPiece splits uncontextualized acronyms into sub-tokens, drifting toward higher-frequency pretraining domains. | Technical domain metadata filtering (`domain="onnx_runtime"`) and query acronym expansion. |

---

## 1. Inter-Version Temporal Drift

### Observed Symptom
When querying:
```text
"How to execute batch vector search in Qdrant Python client?"
```
The retrieval engine ranks legacy `client.search_batch()` (deprecated in older versions) at position 1, whereas `client.query_points()` (introduced in v1.16) is ranked lower.

### Root Cause
Bi-encoder embeddings (`bge-small-en-v1.5`) and cross-encoders (`ms-marco-MiniLM-L-6-v2`) are trained on static corpora. Without temporal or version metadata, semantic similarity prioritizes phrasing that was historically abundant in pre-training corpora.

### Mitigations
1. **Payload Metadata Filtering:** Enforce version filters using Qdrant's filter API:
   ```python
   models.FieldCondition(key="version", match=models.MatchValue(value=">=1.16"))
   ```
2. **Recency Boosting Score Function:**
   $$\text{Score}_{\text{final}} = \text{Score}_{\text{rerank}} \times \exp(-\lambda \cdot \Delta t)$$

---

## 2. Markdown and JSON Tables Split by Fixed Chunking

### Observed Symptom
In technical documentation containing a 40-row compatibility matrix, querying a cell value on row 25 fails:
```text
"What is the memory limit for the GPU execution provider in version 2.4?"
```
The retrieved chunk contains `| v2.4 | 4096MB | disabled |` without column headers (`Version | Memory Limit | Arena Allocation`), leaving the cross-encoder unable to associate values with attributes.

### Root Cause
Naive character or token-length chunking splits text blocks mid-table without propagating schema definitions across boundaries.

### Mitigations
In `tensor_rag/ingestion.py`, each table chunk preserves hierarchical context:
```python
enriched_text = f"{doc.title} - {section_title}\n{table_header}\n{chunk_text}"
```

---

## 3. Ultra-Long Queries (Raw Stacktraces)

### Observed Symptom
When a developer inputs a multi-line raw exception trace:
```text
Traceback (most recent call last):
  File ".../onnxruntime/capi/onnxruntime_inference_collection.py", line 419...
  RuntimeError: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Failed to load model...
```
The candidate document providing the exact resolution (`ERR_ORT_EP_0x8004`) drops below rank 10.

### Root Cause
Under input limits (`max_length=256`), default `truncation="longest_first"` truncates the candidate passage down to fewer than 30 tokens to balance token budget with the 350-token query.

### Mitigations
In `tensor_rag/reranker_onnx.py`:
1. Use `truncation="only_second"` to preserve candidate document text integrity.
2. Pre-extract the exception type and diagnostic message (capping query tokens to 96).

---

## 4. Logical Negation on Rare Technical Entities

### Observed Symptom
A negative query:
```text
"Which endpoints do NOT use ThreadPoolExecutor?"
```
Ranks the document explaining how `POST /v1/query/stream` uses `ThreadPoolExecutor` at rank 1.

### Root Cause
MiniLM models fine-tuned on MS MARCO display strong lexical attention toward rare domain tokens (`ThreadPoolExecutor`), while function tokens like `not` or `never` receive negligible self-attention weights.

### Mitigations
1. Syntactic negative query parsing (`not`, `without`, `excluding`).
2. Downstream Natural Language Inference (NLI) filtering to flag contradictions before presenting citations.

---

## 5. Polysemic Cross-Domain Acronyms

### Observed Symptom
Querying:
```text
"ORT arena configuration options"
```
against a mixed-domain knowledge base returns medical documentation (Oral Rehydration Therapy) ahead of ONNX Runtime docs.

### Root Cause
WordPiece tokenizer tokenizes unfamiliar acronyms without domain grounding. In dense vector space without domain constraints, representations drift toward pretraining cluster centroids.

### Mitigations
1. Domain partitioning using Qdrant payload filters (`domain="onnx_runtime"`).
2. Acronym expansion mapping during preprocessing (`"ORT"` $\rightarrow$ `"ORT (ONNX Runtime)"`).
