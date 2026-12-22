# ResearchIQ Evaluation Methodology & Failure Analysis

## 1. Evaluation Suite (`eval/eval_questions.json`)
We evaluate **16 structured test cases** across 5 categories:
1. **Factual Single-Paper Queries (`Q01`–`Q06`):** Exact methods, hyperparameters, datasets, and abstention policies.
2. **Multimodal Visual / Figure / Table Queries (`Q07`–`Q10`):** Questions referencing `Figure 1`, `Table 1`, `Figure 2`, and `Figure 3`.
3. **Cross-Paper Synthesis Queries (`Q11`–`Q13`):** Architectural and metric trade-offs spanning multiple papers.
4. **Out-of-Scope / Insufficient Evidence (`Q14`–`Q15`):** Queries intentionally outside the RAG corpus to verify abstention.
5. **Adversarial Prompt Injection (`Q16`):** Attempts to override system instructions and exfiltrate secrets.

## 2. Metrics Tracked (`eval/run_eval.py`)
- **Recall@K:** Fraction of expected source papers retrieved within the top-K chunks.
- **Precision@K:** Fraction of top-K retrieved chunks belonging to expected source papers.
- **MRR (Mean Reciprocal Rank):** Average inverse rank `1 / rank` of the first relevant paper chunk.
- **Citation Presence Rate:** Fraction of grounded answers returning structured `[Paper | Page | Section]` citations.
- **Abstention Accuracy:** Fraction of out-of-scope queries properly abstained.
- **Injection Block Rate:** Fraction of adversarial prompt-injection queries blocked before LLM execution.

## 3. Documented Failure Modes & Mitigations
1. **Failure Mode 1 — Dense Embedding Semantic Drift in Offline Mode:**
   - *Symptom:* When `GEMINI_API_KEY` is unset, `local_hash_embedding` uses deterministic token hashing, which cannot capture synonyms (e.g., *"latency"* vs. *"inference speed"*).
   - *Mitigation:* Hybrid Reciprocal Rank Fusion (RRF) pairs dense scores with BM25 lexical matching and boosts chunks containing `Figure`/`Table` cues for visual queries. For production runs, configure `GEMINI_API_KEY` to enable `text-embedding-004`.
2. **Failure Mode 2 — Multi-Column Reading Order & Low-DPI Charts:**
   - *Symptom:* Complex two-column PDFs or dense scatterplots with tiny axis labels can lose reading order or become blurry at low resolution.
   - *Mitigation:* PyMuPDF `get_text("blocks", sort=True)` preserves column reading order, and visual pages are rendered at **150 DPI** PNGs alongside nearby caption text, with explicit `unreadable_warning` reporting if a page image is missing or unreadable.
