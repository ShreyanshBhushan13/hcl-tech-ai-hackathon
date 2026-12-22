# ResearchIQ Paper Catalogue (Topic 1: Advanced RAG)

This catalogue tracks the open-access research papers used by **ResearchIQ**.
Per repository hygiene and copyright rules, **raw PDF binaries are excluded from Git** (`.gitignore` ignores `data/papers/*.pdf`).
Run `python scripts/fetch_papers.py` to download the papers from official open-access APIs (`arXiv`, `ACL Anthology`, `CVF Open Access`, `OpenReview`, `PMLR`), verify their metadata, and populate `data/paper_catalogue.json`.

## Target Collection Criteria (Specification §4)
- **Count:** 8–10 open-access papers
- **Recency:** Prefer papers published between **January 2025 and November 2026**
- **Source Diversity:** At least **2 distinct open-access repositories** (e.g., `arXiv` + `ACL Anthology` / `OpenReview`)
- **Multimodal Density:** At least **5 papers** containing meaningful architecture diagrams, charts, or comparative tables
- **Original Research:** At least **3 original research papers** (alongside surveys/benchmarks)

## Tracked Metadata Schema (`data/paper_catalogue.json`)
Each entry in `data/paper_catalogue.json` records:
- `paper_id`: Short unique slug (e.g., `arxiv-2501-xxxxx`)
- `title`: Official paper title fetched from repository metadata
- `authors`: List of author names
- `year`: Publication year
- `source`: Repository name (`arXiv`, `ACL Anthology`, `OpenReview`, `PMLR`, `CVF Open Access`)
- `identifier`: Official repository ID (e.g., arXiv ID or ACL Anthology ID)
- `url`: Canonical abstract/landing URL
- `pdf_url`: Direct open-access PDF URL
- `local_filename`: Local filename under `data/papers/`
- `has_visuals`: Boolean indicating whether architecture figures/tables were detected during ingestion
