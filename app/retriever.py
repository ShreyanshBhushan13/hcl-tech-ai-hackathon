"""Contextual chunking and Hybrid Search (BM25 + Vector + RRF + Figure/Table reranking)."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from app.config import settings

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


def local_hash_embedding(text: str, dim: int = 256) -> List[float]:
    """Deterministic unit-normalized feature-hashed embedding fallback when no API key is set."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    for idx, tok in enumerate(tokens):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
        if idx + 1 < len(tokens):
            bigram = f"{tok}_{tokens[idx + 1]}"
            hb = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16)
            vec[hb % dim] += 0.7
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def embed_text_sync(text: str) -> List[float]:
    """Use Gemini embeddings if configured, otherwise fallback to local hashed embedding."""
    if not settings.gemini_api_key:
        return local_hash_embedding(text)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_embed_model}:embedContent"
    try:
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": settings.gemini_api_key},
            json={"content": {"parts": [{"text": text[:6000]}]}},
            timeout=10.0,
        )
        resp.raise_for_status()
        values = resp.json().get("embedding", {}).get("values")
        if values:
            arr = np.asarray(values, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            return arr.tolist()
    except Exception:
        pass
    return local_hash_embedding(text)


def chunk_pages(pages: List[Dict[str, Any]], chunk_chars: int = 1100, overlap_chars: int = 200) -> List[Dict[str, Any]]:
    """Split pages into overlapping contextual chunks preserving page, section, captions, and PNG path."""
    chunks: List[Dict[str, Any]] = []
    for p in pages:
        text = p.get("text") or ""
        if not text:
            continue
        captions_prefix = ""
        if p.get("captions"):
            captions_prefix = "Captions on page: " + " | ".join(p["captions"][:4]) + "\n"

        start = 0
        part = 0
        while start < len(text):
            end = min(len(text), start + chunk_chars)
            body = text[start:end].strip()
            if body:
                part += 1
                chunk_id = f"{p['paper_id']}_p{p['page']}_c{part}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "paper_id": p["paper_id"],
                    "paper_title": p["paper_title"],
                    "page": p["page"],
                    "section": p.get("section", "Body"),
                    "figure_refs": p.get("figure_refs", []),
                    "visual_image_path": p.get("visual_image_path"),
                    "text": f"{captions_prefix}{body}" if part == 1 and captions_prefix else body,
                })
            if end == len(text):
                break
            start = max(0, end - overlap_chars)
    return chunks


class HybridIndex:
    """In-memory + JSON-persisted Hybrid Retriever (BM25 + Dense Cosine + RRF + Reranker)."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: List[List[float]] = []
        self.doc_freqs: Counter = Counter()
        self.avg_dl: float = 1.0
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.chunks = data.get("chunks", [])
            self.embeddings = data.get("embeddings", [])
            self._rebuild_bm25()

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps({"chunks": self.chunks, "embeddings": self.embeddings}),
            encoding="utf-8",
        )

    def _rebuild_bm25(self) -> None:
        self.doc_freqs = Counter()
        total_len = 0
        for ch in self.chunks:
            toks = tokenize(ch["text"] + " " + ch.get("paper_title", "") + " " + " ".join(ch.get("figure_refs", [])))
            total_len += len(toks)
            for t in set(toks):
                self.doc_freqs[t] += 1
        self.avg_dl = total_len / max(1, len(self.chunks))

    def upsert_paper_chunks(self, paper_id: str, new_chunks: List[Dict[str, Any]]) -> int:
        kept_chunks = []
        kept_embs = []
        for ch, emb in zip(self.chunks, self.embeddings):
            if ch["paper_id"] != paper_id:
                kept_chunks.append(ch)
                kept_embs.append(emb)

        for ch in new_chunks:
            kept_chunks.append(ch)
            kept_embs.append(embed_text_sync(ch["text"]))

        self.chunks = kept_chunks
        self.embeddings = kept_embs
        self._rebuild_bm25()
        self.save()
        return len(new_chunks)

    def _bm25_scores(self, query: str, candidate_indices: List[int]) -> Dict[int, float]:
        q_tokens = tokenize(query)
        n_docs = max(1, len(self.chunks))
        k1, b = 1.5, 0.75
        scores: Dict[int, float] = {}
        for idx in candidate_indices:
            ch = self.chunks[idx]
            doc_tokens = tokenize(ch["text"] + " " + ch.get("paper_title", "") + " " + " ".join(ch.get("figure_refs", [])))
            dl = max(1, len(doc_tokens))
            tf = Counter(doc_tokens)
            score = 0.0
            for qt in q_tokens:
                if tf[qt] == 0:
                    continue
                df = self.doc_freqs.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[qt] + k1 * (1.0 - b + b * (dl / self.avg_dl))
                score += idf * ((tf[qt] * (k1 + 1.0)) / denom)
            scores[idx] = score
        return scores

    def _dense_scores(self, query: str, candidate_indices: List[int]) -> Dict[int, float]:
        q_vec = np.asarray(embed_text_sync(query), dtype=np.float32)
        scores: Dict[int, float] = {}
        for idx in candidate_indices:
            d_vec = np.asarray(self.embeddings[idx], dtype=np.float32)
            if d_vec.shape == q_vec.shape:
                scores[idx] = float(np.dot(q_vec, d_vec))
            else:
                scores[idx] = 0.0
        return scores

    def search(self, query: str, top_k: int = 6, paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        candidates = [
            i for i, ch in enumerate(self.chunks)
            if not paper_ids or ch["paper_id"] in paper_ids
        ]
        if not candidates:
            return []

        bm25 = self._bm25_scores(query, candidates)
        dense = self._dense_scores(query, candidates)

        bm25_ranked = sorted(candidates, key=lambda i: bm25[i], reverse=True)
        dense_ranked = sorted(candidates, key=lambda i: dense[i], reverse=True)
        bm25_pos = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        dense_pos = {idx: rank + 1 for rank, idx in enumerate(dense_ranked)}

        # Reciprocal Rank Fusion + Figure/Table keyword boost reranker
        fig_match = re.findall(r"\b(figure|fig\.|table)\s+\d+[a-z]?\b", query, re.IGNORECASE)
        want_visual = bool(fig_match or any(w in query.lower() for w in ("diagram", "architecture", "chart", "plot", "graph", "table")))

        fused: List[tuple[int, float]] = []
        for idx in candidates:
            rrf = (1.0 / (60 + bm25_pos[idx])) + (1.0 / (60 + dense_pos[idx]))
            if want_visual and self.chunks[idx].get("figure_refs"):
                rrf += 0.012
            if bm25[idx] == 0.0 and dense[idx] <= 0.05:
                continue
            fused.append((idx, rrf))

        fused.sort(key=lambda pair: pair[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for idx, score in fused[:top_k]:
            item = dict(self.chunks[idx])
            item["score"] = round(score, 5)
            results.append(item)
        return results
