# Contributing — HCL Tech AI Hackathon (Team of 5)

## Branch Strategy
- **`main`** — Production / demo branch (protected; only merge tested changes from `dev`).
- **`dev`** — Shared integration branch where all 5 teammates open Pull Requests.
- **Feature Branches (1 per teammate / workstream):**
  1. `feat/pdf-ingestion` — PDF parsing, chunking, and `data/catalogue.csv`
  2. `feat/hybrid-retrieval` — BM25 + dense embeddings + RRF reranking (`app/retriever.py`)
  3. `feat/llm-multimodal` — Groq / OpenRouter / Gemini synthesis & visual analysis (`app/llm_service.py`)
  4. `feat/streamlit-ui` — Streamlit UI tabs, UX, and hosting (`ui/streamlit_app.py`)
  5. `feat/eval-security` — Evaluation harness, prompt-injection & PDF security tests (`eval/`, `tests/`)

## Daily Workflow
```bash
# 1. Sync with dev before starting work
git checkout dev
git pull origin dev

# 2. Switch to your assigned branch and rebase/merge dev
git checkout feat/your-branch
git merge dev

# 3. Make changes, test, and push
pytest -v
git add .
git commit -m "Describe your change"
git push origin feat/your-branch

# 4. Open a Pull Request on GitHub: feat/your-branch -> dev
```
