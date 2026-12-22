# ResearchIQ — Multimodal AI Research Assistant

**Selected Track:** Topic 1 — Advanced Retrieval-Augmented Generation (RAG): Hybrid Search, Reciprocal Rank Fusion (RRF), Contextual Chunking, and Multimodal Figure/Chart Understanding.

## Architecture Overview

```mermaid
flowchart LR
    U[User / Streamlit UI] --> API[FastAPI Backend]
    API --> SEC[Security Guardrails: PDF Magic-Byte Check & Prompt-Injection Filter]
    SEC --> PDF[PyMuPDF Extractor: Multi-Column Text + Captions + 150 DPI Page PNGs]
    PDF --> CHK[Section-Aware Chunker]
    CHK --> IDX[Hybrid Index: BM25 + Dense Embeddings + RRF + Visual Boost]
    API --> IDX
    IDX --> LLM[Gemini 2.5 Flash / Offline Grounded Fallback]
    LLM --> CIT[Structured Citations & Abstention Guard]
```

## Tech Stack
- **Backend API:** FastAPI, Uvicorn, Pydantic v2
- **PDF & Visual Processing:** PyMuPDF (`fitz`) for multi-column reading-order extraction, caption detection, and 150 DPI PNG rendering
- **Hybrid Retrieval & Reranking:** BM25 lexical scoring + Dense Cosine Similarity (`text-embedding-004` with deterministic offline hash fallback) fused via **Reciprocal Rank Fusion (RRF)** and visual-cue reranking
- **LLM & Multimodal Vision:** Google Gemini API (`gemini-2.5-flash`) with strict grounding & *"Insufficient evidence"* abstention policy
- **Frontend UI:** Streamlit (`ui/streamlit_app.py`) + Swagger UI (`/docs`)
- **Testing & Evaluation:** `pytest` + repeatable 16-question evaluation harness (`eval/run_eval.py`)

## Key Design Decisions & Security Controls
1. **Untrusted PDF Isolation & Validation:** All uploaded PDFs are validated for `.pdf` extension, `%PDF-` magic header, size cap (`25 MB`), and non-empty readable pages before indexing.
2. **Prompt-Injection Defense:** Both user queries and extracted PDF excerpts are scanned for injection directives (`detect_prompt_injection`, `sanitize_untrusted_text`) before reaching the LLM.
3. **Strict Evidence Grounding:** Every answer returns `[Paper | Page | Section | Figure/Table]` citations. Out-of-scope questions trigger explicit *"Insufficient evidence"* abstention.
4. **Copyright-Safe Paper Catalogue:** Raw PDFs (`data/papers/*.pdf`) are excluded via `.gitignore`. Use `scripts/fetch_papers.py` to download verified open-access papers from `arXiv` and `OpenReview` directly.

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env
# Add your GEMINI_API_KEY in .env (optional: offline deterministic fallback works without it)

# 4. (Optional) Fetch & ingest open-access Advanced RAG papers
python scripts/fetch_papers.py --arxiv-count 7 --openreview-count 3

# 5. Start FastAPI backend
uvicorn app.main:app --reload --port 8000

# 6. Start Streamlit UI (in a second terminal)
streamlit run ui/streamlit_app.py
```

## Verification & Evaluation

```bash
# Run automated tests
pytest -v

# Run 16-question evaluation harness (Recall@5, Precision@5, MRR, Abstention, Injection Defense)
python eval/run_eval.py
```

## Known Limitations
- Without `GEMINI_API_KEY`, embeddings fall back to deterministic token hashing (`local_hash_embedding`) and answers use extractive grounded summaries instead of Gemini synthesis.
- Very dense multi-panel figures with small axis fonts may require higher rendering DPI (>150 DPI) or cropped figure bounding boxes.
