"""PDF ingestion using PyMuPDF: multi-column text extraction, caption linking, and page PNG rendering."""
from pathlib import Path
import re
from typing import Dict, List, Any

FIGURE_OR_TABLE_RE = re.compile(r"\b(Figure|Fig\.|Table)\s+(\d+[A-Za-z]?)\b[^\n]{0,180}", re.IGNORECASE)
SECTION_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*\s+[A-Z][^\n]{2,80}|Abstract|Introduction|Method|Methodology|Architecture|Experiments|Results|Evaluation|Conclusion|Limitations)$", re.MULTILINE)


def extract_paper_pages(pdf_path: Path, paper_id: str, paper_title: str, image_out_dir: Path) -> List[Dict[str, Any]]:
    """
    Extract page-level text, detected section headings, figure/table captions,
    and render PNG page images for multimodal visual analysis.
    """
    import fitz  # PyMuPDF

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found for paper_id={paper_id}")

    image_out_dir.mkdir(parents=True, exist_ok=True)
    pages_data: List[Dict[str, Any]] = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        raise ValueError("Unable to open PDF; file may be malformed or encrypted.") from exc

    current_section = "Abstract / Introduction"
    with doc:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]

            # sort=True orders multi-column text blocks naturally by reading order
            raw_text = page.get_text("text", sort=True) or ""
            cleaned_text = re.sub(r"\n{3,}", "\n\n", raw_text).strip()

            headings = SECTION_HEADING_RE.findall(cleaned_text)
            if headings:
                current_section = headings[-1].strip()

            captions = [m.group(0).strip() for m in FIGURE_OR_TABLE_RE.finditer(cleaned_text)]
            figure_refs = sorted({f"{m.group(1).replace('Fig.', 'Figure').title()} {m.group(2)}" for m in FIGURE_OR_TABLE_RE.finditer(cleaned_text)})

            has_embedded_images = len(page.get_images(full=False)) > 0
            has_drawings = len(page.get_drawings()) > 10
            visual_image_path = None
            if has_embedded_images or has_drawings or figure_refs:
                pix = page.get_pixmap(dpi=150, alpha=False)
                out_png = image_out_dir / f"{paper_id}_page_{page_num}.png"
                pix.save(str(out_png))
                visual_image_path = str(out_png)

            pages_data.append({
                "paper_id": paper_id,
                "paper_title": paper_title,
                "page": page_num,
                "section": current_section,
                "text": cleaned_text,
                "figure_refs": figure_refs,
                "captions": captions,
                "visual_image_path": visual_image_path,
                "extraction_warning": "Empty or scanned page with no embedded text layer." if not cleaned_text else None,
            })

    return pages_data
