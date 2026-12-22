"""Streamlit UI for ResearchIQ — Multimodal AI Research Assistant."""
import os
import sys
from pathlib import Path
from typing import List

import httpx
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Forward Streamlit Cloud secrets into environment before importing app.config
try:
    for _secret_key in (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_VISION_MODEL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_TEXT_MODEL",
        "GEMINI_EMBED_MODEL",
        "RESEARCHIQ_API_URL",
    ):
        if _secret_key in st.secrets and not os.getenv(_secret_key):
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    pass

API_BASE = os.getenv("RESEARCHIQ_API_URL", "").strip()


@st.cache_resource
def _get_inprocess_client():
    from fastapi.testclient import TestClient
    from app.main import app as fastapi_app

    return TestClient(fastapi_app)


def _use_remote_api() -> str | None:
    if API_BASE:
        return API_BASE.rstrip("/")
    try:
        r = httpx.get("http://localhost:8000/health", timeout=0.5)
        if r.status_code == 200:
            return "http://localhost:8000"
    except Exception:
        pass
    return None


def _api_get(path: str, timeout: float = 10.0):
    remote = _use_remote_api()
    if remote:
        return httpx.get(f"{remote}{path}", timeout=timeout)
    return _get_inprocess_client().get(path)


def _api_post(path: str, timeout: float = 60.0, **kwargs):
    remote = _use_remote_api()
    if remote:
        return httpx.post(f"{remote}{path}", timeout=timeout, **kwargs)
    return _get_inprocess_client().post(path, **kwargs)


st.set_page_config(page_title="ResearchIQ — AI Research Assistant", layout="wide")
st.title("ResearchIQ — Multimodal AI Research Assistant")
st.caption("Topic 1: Advanced RAG (Hybrid Search + RRF Reranking + Multimodal Figure/Chart Analysis)")

with st.sidebar:
    st.header("LLM Provider (Free Tier / BYOK)")
    provider_choice = st.selectbox(
        "Provider",
        [
            "Groq (Free Tier — Llama 3.3 70B)",
            "OpenRouter (Free Models)",
            "xAI Grok",
            "Google Gemini",
        ],
        index=0,
    )
    user_key = st.text_input(
        "API Key (session only, never saved)",
        type="password",
        placeholder="Paste key or set in Streamlit Secrets",
    )
    if user_key:
        if provider_choice.startswith("Groq"):
            os.environ["GROQ_API_KEY"] = user_key.strip()
            os.environ.pop("LLM_API_KEY", None)
        elif provider_choice.startswith("OpenRouter"):
            os.environ["LLM_API_KEY"] = user_key.strip()
            os.environ["LLM_BASE_URL"] = "https://openrouter.ai/api/v1"
            os.environ["LLM_MODEL"] = "meta-llama/llama-3.3-70b-instruct:free"
            os.environ.pop("GROQ_API_KEY", None)
        elif provider_choice.startswith("xAI"):
            os.environ["LLM_API_KEY"] = user_key.strip()
            os.environ["LLM_BASE_URL"] = "https://api.x.ai/v1"
            os.environ["LLM_MODEL"] = "grok-2-latest"
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = user_key.strip()
            os.environ.pop("GROQ_API_KEY", None)
            os.environ.pop("LLM_API_KEY", None)

    st.header("Backend Status")
    try:
        health = _api_get("/health", timeout=5.0).json()
        mode_label = _use_remote_api() or "Embedded In-Process"
        provider_label = health.get("provider", "Offline Extractive Fallback")
        st.success(f"API Online ({mode_label}) | Chunks: {health.get('indexed_chunks', 0)}")
        st.caption(f"Active LLM: **{provider_label}**")
        if not health.get("llm_configured", health.get("gemini_configured")):
            st.warning(
                "No API key configured — running in offline extractive mode. "
                "Get a free Groq key at console.groq.com/keys and paste it above."
            )
    except Exception as exc:
        st.error(f"Backend error: {exc}")

tab1, tab2, tab3 = st.tabs([
    "1. Upload & Paper Catalogue",
    "2. Cited Q&A & Visual Analysis",
    "3. Cross-Paper Comparison",
])

with tab1:
    st.subheader("Ingest Research Paper PDF")
    with st.form("ingest_form"):
        col1, col2 = st.columns(2)
        paper_id = col1.text_input("Paper ID (slug)", placeholder="e.g., arxiv-2501-hybrid-rag")
        paper_title = col2.text_input("Paper Title", placeholder="e.g., Hybrid Retrieval-Augmented Generation")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        submitted = st.form_submit_button("Ingest & Index Paper")
        if submitted:
            if not paper_id or not paper_title or not uploaded_file:
                st.error("Please provide Paper ID, Title, and a PDF file.")
            else:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                data = {"paper_id": paper_id, "title": paper_title}
                resp = _api_post("/ingest", data=data, files=files, timeout=60.0)
                if resp.status_code == 200:
                    st.success(f"Ingested: {resp.json()}")
                else:
                    st.error(f"Ingestion error ({resp.status_code}): {resp.text}")

    st.subheader("Paper Catalogue")
    try:
        papers = _api_get("/papers", timeout=10.0).json()
        if papers:
            paper_options = [p["paper_id"] for p in papers]
            selected_ids = st.multiselect(
                "Select catalogue papers to download & index from arXiv",
                options=paper_options,
                default=paper_options,
            )
            if st.button("Fetch & Index Selected Catalogue Papers"):
                if not selected_ids:
                    st.warning("Select at least one paper ID.")
                else:
                    progress = st.progress(0)
                    status_box = st.empty()
                    results = []
                    for idx, pid in enumerate(selected_ids):
                        status_box.info(f"Downloading & indexing {pid} ({idx + 1}/{len(selected_ids)})...")
                        r = _api_post(f"/catalogue/ingest?paper_id={pid}", timeout=120.0)
                        if r.status_code == 200:
                            results.append(r.json())
                        else:
                            st.error(f"Failed {pid}: {r.text}")
                        progress.progress((idx + 1) / len(selected_ids))
                    status_box.success(f"Indexed {len(results)}/{len(selected_ids)} catalogue papers!")
                    st.rerun()
            st.dataframe(papers, use_container_width=True)
        else:
            st.info("No catalogued papers yet. Run `python scripts/fetch_papers.py` or upload a PDF above.")
    except Exception as exc:
        st.info(f"Unable to load catalogue: {exc}")

with tab2:
    st.subheader("Evidence-Grounded Q&A")
    question = st.text_area(
        "Ask a technical question across indexed papers:",
        placeholder="e.g., How does Figure 1 illustrate the hybrid BM25 + dense RRF reranking pipeline?",
    )
    col_a, col_b = st.columns([3, 1])
    paper_filter_raw = col_a.text_input("Optional Paper IDs (comma-separated)", "")
    top_k = col_b.slider("Top-K Excerpts", min_value=2, max_value=12, value=6)

    if st.button("Ask ResearchIQ"):
        if len(question.strip()) < 3:
            st.warning("Enter a question with at least 3 characters.")
        else:
            paper_ids: List[str] | None = [p.strip() for p in paper_filter_raw.split(",") if p.strip()] or None
            resp = _api_post(
                "/ask",
                json={"question": question, "paper_ids": paper_ids, "top_k": top_k},
                timeout=60.0,
            )
            if resp.status_code == 200:
                res = resp.json()
                if res.get("injection_detected"):
                    st.error("Prompt injection detected and blocked.")
                elif res.get("insufficient_evidence"):
                    st.warning("Insufficient evidence in the indexed papers.")
                st.markdown(res["answer"])
                if res.get("warnings"):
                    for w in res["warnings"]:
                        st.caption(f"Warning: {w}")
                with st.expander("Source Citations"):
                    for c in res.get("citations", []):
                        fig_tag = f" | {c['figure_or_table']}" if c.get("figure_or_table") else ""
                        st.markdown(f"**[{c['paper_title']} | Page {c['page']} | {c['section']}{fig_tag}]**")
                        st.code(c["excerpt"], language=None)
            else:
                st.error(f"Error ({resp.status_code}): {resp.text}")

    st.divider()
    st.subheader("Multimodal Visual / Figure / Table Analysis")
    vc1, vc2 = st.columns(2)
    v_paper_id = vc1.text_input("Paper ID for Visual Inspection", placeholder="e.g., rag-survey-2025")
    v_page = vc2.number_input("Page Number", min_value=1, value=1, step=1)
    v_question = st.text_input(
        "Visual Question",
        value="Explain the architecture diagram, chart, or table on this page, including axes, labels, and key trends.",
    )
    if st.button("Analyze Page Visual"):
        if not v_paper_id.strip():
            st.warning("Enter a Paper ID.")
        else:
            resp = _api_post(
                "/visual/analyze",
                json={"paper_id": v_paper_id.strip(), "page": int(v_page), "question": v_question},
                timeout=60.0,
            )
            if resp.status_code == 200:
                vres = resp.json()
                st.info(vres["ai_generated_note"])
                if vres.get("unreadable_warning"):
                    st.warning(vres["unreadable_warning"])
                if vres.get("visual_image_path") and Path(vres["visual_image_path"]).exists():
                    st.image(vres["visual_image_path"], caption=f"{v_paper_id} — Page {v_page}")
                st.markdown(vres["interpretation"])
            else:
                st.error(f"Visual analysis error ({resp.status_code}): {resp.text}")

with tab3:
    st.subheader("Cross-Paper Comparison & Research Gap Synthesis")
    cmp_ids_raw = st.text_input(
        "Paper IDs to Compare (at least 2, comma-separated)",
        placeholder="e.g., paper-a, paper-b",
    )
    cmp_focus = st.text_input(
        "Comparison Focus",
        value="objectives, methodology, architecture, datasets, evaluation metrics, and limitations",
    )
    if st.button("Compare Papers"):
        cmp_ids = [p.strip() for p in cmp_ids_raw.split(",") if p.strip()]
        if len(cmp_ids) < 2:
            st.warning("Provide at least 2 Paper IDs.")
        else:
            resp = _api_post(
                "/compare",
                json={"paper_ids": cmp_ids, "focus": cmp_focus},
                timeout=60.0,
            )
            if resp.status_code == 200:
                cres = resp.json()
                st.info(cres["ai_generated_note"])
                st.markdown(cres["comparison_markdown"])
            else:
                st.error(f"Comparison error ({resp.status_code}): {resp.text}")
