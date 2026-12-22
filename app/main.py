"""FastAPI backend for ResearchIQ: ingestion, cited Q&A, cross-paper comparison, and multimodal visual analysis."""
import csv
import json
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

from app.config import settings
from app.llm_service import analyze_visual_page, answer_question, compare_papers
from app.pdf_processor import extract_paper_pages
from app.retriever import HybridIndex, chunk_pages
from app.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    CompareRequest,
    CompareResponse,
    PaperMetadata,
    VisualAnalyzeRequest,
    VisualAnalyzeResponse,
)
from app.security import detect_prompt_injection, validate_pdf_bytes

app = FastAPI(
    title="ResearchIQ — Multimodal AI Research Assistant",
    version="1.0.0",
    description="Hybrid RAG + Multimodal Figure/Chart Analysis for AI/ML Research Papers",
)


def _get_index() -> HybridIndex:
    return HybridIndex(settings.index_dir / "hybrid_index.json")


def _load_catalogue() -> List[PaperMetadata]:
    if settings.catalogue_path.exists():
        raw = json.loads(settings.catalogue_path.read_text(encoding="utf-8"))
        return [PaperMetadata(**item) for item in raw]
    csv_path = settings.data_dir / "catalogue.csv"
    if not csv_path.exists():
        return []
    items: List[PaperMetadata] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            title = row.get("title", "").strip()
            items.append(
                PaperMetadata(
                    paper_id=row["paper_id"].strip(),
                    title=title,
                    authors=row.get("authors", "Unknown").strip(),
                    year=int(row.get("year") or 2025),
                    source=row.get("source_site", "arXiv").strip(),
                    identifier=row.get("identifier", "").strip(),
                    url=row.get("pdf_url", "").strip(),
                    local_filename=row.get("filename", f"{row['paper_id'].strip()}.pdf").strip(),
                    has_visuals=True,
                    paper_type="survey" if "survey" in title.lower() else "original_research",
                )
            )
    return items


@app.get("/health")
def health() -> dict:
    index = _get_index()
    llm_ok = bool(settings.groq_api_key or (settings.llm_api_key and settings.llm_base_url) or settings.gemini_api_key)
    return {
        "status": "ok",
        "indexed_chunks": len(index.chunks),
        "gemini_configured": bool(settings.gemini_api_key),
        "llm_configured": llm_ok,
        "provider": settings.active_provider,
    }


@app.get("/papers", response_model=List[PaperMetadata])
def list_papers() -> List[PaperMetadata]:
    return _load_catalogue()


@app.post("/catalogue/ingest")
def ingest_catalogue_paper(paper_id: str = Query(..., description="Paper ID from catalogue.csv, e.g. P01")) -> dict:
    catalogue = _load_catalogue()
    entry = next((p for p in catalogue if p.paper_id == paper_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Paper ID '{paper_id}' not found in catalogue.")

    settings.papers_dir.mkdir(parents=True, exist_ok=True)
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = settings.papers_dir / entry.local_filename

    if not pdf_path.exists():
        try:
            resp = httpx.get(entry.url, timeout=45.0, follow_redirects=True)
            resp.raise_for_status()
            validate_pdf_bytes(entry.local_filename, resp.content, max_mb=settings.max_pdf_mb)
            pdf_path.write_bytes(resp.content)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to download {entry.paper_id}: {exc}") from exc

    pages = extract_paper_pages(pdf_path, entry.paper_id, entry.title, settings.extracted_dir / "images")
    pages_file = settings.extracted_dir / f"{entry.paper_id}_pages.json"
    pages_file.write_text(json.dumps(pages, indent=2), encoding="utf-8")

    chunks = chunk_pages(pages)
    index = _get_index()
    added = index.upsert_paper_chunks(entry.paper_id, chunks)
    return {
        "paper_id": entry.paper_id,
        "title": entry.title,
        "pages_extracted": len(pages),
        "chunks_indexed": added,
        "visual_pages": sum(1 for p in pages if p.get("visual_image_path")),
    }


@app.post("/ingest")
async def ingest_pdf(
    paper_id: str = Form(...),
    title: str = Form(...),
    file: UploadFile = File(...),
) -> dict:
    raw_bytes = await file.read()
    try:
        validate_pdf_bytes(file.filename or "", raw_bytes, max_mb=settings.max_pdf_mb)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings.papers_dir.mkdir(parents=True, exist_ok=True)
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c for c in paper_id if c.isalnum() or c in ("-", "_")) or "paper"
    pdf_path = settings.papers_dir / f"{safe_id}.pdf"
    pdf_path.write_bytes(raw_bytes)

    try:
        pages = extract_paper_pages(pdf_path, safe_id, title.strip(), settings.extracted_dir / "images")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to process uploaded PDF safely.") from exc

    pages_file = settings.extracted_dir / f"{safe_id}_pages.json"
    pages_file.write_text(json.dumps(pages, indent=2), encoding="utf-8")

    chunks = chunk_pages(pages)
    index = _get_index()
    added = index.upsert_paper_chunks(safe_id, chunks)
    return {
        "paper_id": safe_id,
        "pages_extracted": len(pages),
        "chunks_indexed": added,
        "visual_pages": sum(1 for p in pages if p.get("visual_image_path")),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    flagged_q, matched_patterns = detect_prompt_injection(req.question)
    if flagged_q:
        return AskResponse(
            answer="Request blocked: potential prompt-injection or instruction-override pattern detected.",
            grounded=False,
            insufficient_evidence=True,
            injection_detected=True,
            citations=[],
            warnings=[f"Blocked adversarial query pattern: {matched_patterns[0]}"],
        )

    index = _get_index()
    hits = index.search(req.question, top_k=req.top_k, paper_ids=req.paper_ids)
    try:
        result = answer_question(req.question, hits)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="AI provider temporarily unavailable. Please retry.") from exc

    citations = [
        Citation(
            paper_id=h["paper_id"],
            paper_title=h["paper_title"],
            page=h["page"],
            section=h.get("section", "Body"),
            figure_or_table=", ".join(h.get("figure_refs") or []) or None,
            excerpt=h["text"][:320],
        )
        for h in hits
    ]
    warnings = ["Adversarial text inside a retrieved paper was sanitized."] if result.get("injection_detected") else []
    return AskResponse(
        answer=result["answer"],
        grounded=result["grounded"],
        insufficient_evidence=result["insufficient_evidence"],
        injection_detected=result["injection_detected"],
        citations=citations,
        warnings=warnings,
    )


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest) -> CompareResponse:
    index = _get_index()
    collected = []
    for pid in req.paper_ids:
        collected.extend(index.search(req.focus, top_k=3, paper_ids=[pid]))

    if not collected:
        raise HTTPException(status_code=404, detail="No indexed excerpts found for the requested paper IDs.")

    try:
        md = compare_papers(req.paper_ids, req.focus, collected)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Unable to complete cross-paper comparison right now.") from exc

    citations = [
        Citation(
            paper_id=h["paper_id"],
            paper_title=h["paper_title"],
            page=h["page"],
            section=h.get("section", "Body"),
            figure_or_table=", ".join(h.get("figure_refs") or []) or None,
            excerpt=h["text"][:280],
        )
        for h in collected
    ]
    return CompareResponse(
        comparison_markdown=md,
        papers_compared=req.paper_ids,
        citations=citations,
    )


@app.post("/visual/analyze", response_model=VisualAnalyzeResponse)
def analyze_visual(req: VisualAnalyzeRequest) -> VisualAnalyzeResponse:
    safe_id = "".join(c for c in req.paper_id if c.isalnum() or c in ("-", "_"))
    pages_file = settings.extracted_dir / f"{safe_id}_pages.json"
    if not pages_file.exists():
        raise HTTPException(status_code=404, detail="Paper pages not found. Ingest the paper first.")

    pages = json.loads(pages_file.read_text(encoding="utf-8"))
    target = next((p for p in pages if p["page"] == req.page), None)
    if not target:
        raise HTTPException(status_code=404, detail="Requested page number not found in paper.")

    try:
        interpretation = analyze_visual_page(
            paper_id=safe_id,
            page=req.page,
            question=req.question,
            image_path=target.get("visual_image_path"),
            nearby_text=target.get("text", ""),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Visual analysis failed. Please try again.") from exc

    return VisualAnalyzeResponse(
        paper_id=safe_id,
        page=req.page,
        figure_refs=target.get("figure_refs", []),
        interpretation=interpretation,
        visual_image_path=target.get("visual_image_path"),
        unreadable_warning=target.get("extraction_warning"),
    )
