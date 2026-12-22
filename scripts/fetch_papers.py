"""Fetch open-access Advanced RAG papers (2025-2026) from arXiv and OpenReview/ACL,
record metadata in data/paper_catalogue.json, and optionally ingest them into ResearchIQ.
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import httpx

from app.config import settings
from app.pdf_processor import extract_paper_pages
from app.retriever import HybridIndex, chunk_pages

ARXIV_API = "https://export.arxiv.org/api/query"
OPENREVIEW_API = "https://api2.openreview.net/notes/search"


def search_arxiv_rag_papers(max_results: int = 8) -> List[Dict[str, Any]]:
    """Query the official arXiv Atom API for recent Advanced RAG papers (2025-2026)."""
    query = (
        '(ti:"Retrieval-Augmented Generation" OR ti:"RAG" OR abs:"hybrid retrieval" '
        'OR abs:"multimodal RAG" OR abs:"contextual retrieval") '
        'AND submittedDate:[202501010000 TO 202611302359]'
    )
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    resp = httpx.get(url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", "", ns) or "").strip()
        arxiv_id = raw_id.split("/abs/")[-1]
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        published = (entry.findtext("atom:published", "", ns) or "")[:4]
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        paper_slug = f"arxiv-{arxiv_id.replace('/', '-').replace('.', '-')}"
        papers.append(
            {
                "paper_id": paper_slug,
                "title": title,
                "authors": ", ".join(authors) if authors else "Unknown",
                "year": int(published) if published.isdigit() else 2025,
                "source": "arXiv",
                "identifier": arxiv_id,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                "local_filename": f"{paper_slug}.pdf",
                "paper_type": "original_research",
            }
        )
    return papers


def search_openreview_rag_papers(max_results: int = 3) -> List[Dict[str, Any]]:
    """Query OpenReview public search API for recent RAG / reranking papers."""
    params = {
        "term": "Retrieval Augmented Generation reranking multimodal",
        "limit": max_results,
    }
    try:
        resp = httpx.get(OPENREVIEW_API, params=params, timeout=20.0)
        resp.raise_for_status()
        notes = resp.json().get("notes", [])
    except Exception:
        return []

    papers: List[Dict[str, Any]] = []
    for note in notes:
        content = note.get("content", {})
        title_obj = content.get("title", {})
        title = title_obj.get("value") if isinstance(title_obj, dict) else str(title_obj)
        if not title:
            continue
        authors_obj = content.get("authors", {})
        authors = authors_obj.get("value", []) if isinstance(authors_obj, dict) else []
        note_id = note.get("id", "")
        paper_slug = f"openreview-{note_id}"
        authors_str = ", ".join(authors) if isinstance(authors, list) else str(authors)
        papers.append(
            {
                "paper_id": paper_slug,
                "title": title,
                "authors": authors_str or "Unknown",
                "year": 2025,
                "source": "OpenReview",
                "identifier": note_id,
                "url": f"https://openreview.net/forum?id={note_id}",
                "pdf_url": f"https://openreview.net/pdf?id={note_id}",
                "local_filename": f"{paper_slug}.pdf",
                "paper_type": "original_research",
            }
        )
    return papers


def download_and_ingest(papers: List[Dict[str, Any]], ingest: bool = True) -> List[Dict[str, Any]]:
    """Download PDFs to data/papers/ and optionally extract + index them."""
    settings.papers_dir.mkdir(parents=True, exist_ok=True)
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    index_path = settings.index_dir / "hybrid_index.json"

    index = HybridIndex(index_path) if ingest else None
    catalogue: List[Dict[str, Any]] = []

    for p in papers:
        pdf_path = settings.papers_dir / p["local_filename"]
        try:
            if not pdf_path.exists():
                r = httpx.get(p["pdf_url"], timeout=45.0, follow_redirects=True)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF-"):
                    continue
                pdf_path.write_bytes(r.content)

            if ingest and index is not None:
                pages = extract_paper_pages(
                    pdf_path,
                    p["paper_id"],
                    p["title"],
                    settings.extracted_dir / "images",
                )
                pages_file = settings.extracted_dir / f"{p['paper_id']}_pages.json"
                pages_file.write_text(json.dumps(pages, indent=2), encoding="utf-8")
                chunks = chunk_pages(pages)
                index.upsert_paper_chunks(p["paper_id"], chunks)
                p["has_visuals"] = any(bool(pg.get("visual_image_path")) for pg in pages)

            catalogue.append(p)
        except Exception as exc:
            print(f"[WARN] Skipping {p.get('paper_id')}: {exc}")

    settings.catalogue_path.write_text(json.dumps(catalogue, indent=2), encoding="utf-8")
    print(f"Saved {len(catalogue)} papers to {settings.catalogue_path}")
    return catalogue


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & ingest open-access Advanced RAG papers.")
    parser.add_argument("--arxiv-count", type=int, default=7)
    parser.add_argument("--openreview-count", type=int, default=3)
    parser.add_argument("--no-ingest", action="store_true")
    args = parser.parse_args()

    arxiv_papers = search_arxiv_rag_papers(max_results=args.arxiv_count)
    or_papers = search_openreview_rag_papers(max_results=args.openreview_count)
    combined = arxiv_papers + or_papers
    download_and_ingest(combined, ingest=not args.no_ingest)


if __name__ == "__main__":
    main()
