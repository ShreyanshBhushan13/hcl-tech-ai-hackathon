"""Application configuration loaded strictly from environment variables."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    def __init__(self) -> None:
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_text_model: str = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash").strip()
        self.gemini_embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004").strip()
        self.data_dir: Path = Path(os.getenv("RESEARCHIQ_DATA_DIR", "./data")).resolve()
        self.max_pdf_mb: int = int(os.getenv("RESEARCHIQ_MAX_PDF_MB", "25"))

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
