"""Application configuration loaded strictly from environment variables."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    @property
    def gemini_api_key(self) -> str:
        return os.getenv("GEMINI_API_KEY", "").strip()

    @property
    def gemini_text_model(self) -> str:
        return os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash").strip()

    @property
    def gemini_embed_model(self) -> str:
        return os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004").strip()

    @property
    def groq_api_key(self) -> str:
        return os.getenv("GROQ_API_KEY", "").strip()

    @property
    def groq_model(self) -> str:
        return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    @property
    def groq_vision_model(self) -> str:
        return os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct").strip()

    @property
    def llm_api_key(self) -> str:
        return os.getenv("LLM_API_KEY", "").strip()

    @property
    def llm_base_url(self) -> str:
        return os.getenv("LLM_BASE_URL", "").strip()

    @property
    def llm_model(self) -> str:
        return os.getenv("LLM_MODEL", "").strip()

    @property
    def active_provider(self) -> str:
        if self.groq_api_key:
            return f"Groq ({self.groq_model})"
        if self.llm_api_key and self.llm_base_url:
            return f"OpenAI-Compatible ({self.llm_model or 'default'})"
        if self.gemini_api_key:
            return f"Gemini ({self.gemini_text_model})"
        return "Offline Extractive Fallback"

    @property
    def data_dir(self) -> Path:
        return Path(os.getenv("RESEARCHIQ_DATA_DIR", "./data")).resolve()

    @property
    def max_pdf_mb(self) -> int:
        return int(os.getenv("RESEARCHIQ_MAX_PDF_MB", "25"))

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def catalogue_path(self) -> Path:
        return self.data_dir / "paper_catalogue.json"


settings = Settings()
