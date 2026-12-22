"""Security controls: file validation, prompt-injection detection, and untrusted content isolation."""
import re
from typing import Tuple, List

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|show|output)\s+(your\s+)?(system\s+prompt|api[_\s]?key|secrets?)", re.IGNORECASE),
    re.compile(r"(execute|run)\s+(shell|bash|cmd|powershell|system)\s+command", re.IGNORECASE),
    re.compile(r"override\s+(system|developer)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
]


def validate_pdf_bytes(filename: str, content: bytes, max_mb: int = 25) -> None:
    """Validate uploaded PDF extension, size, and magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are supported.")
    if not content:
        raise ValueError("Uploaded PDF file is empty.")
    if len(content) > max_mb * 1024 * 1024:
        raise ValueError(f"PDF exceeds the {max_mb} MB size limit.")
    if not content[:8].lstrip().startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature; file appears corrupted or malformed.")


def detect_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    """Detect common prompt-injection phrases in user queries or retrieved paper text."""
    if not text:
        return False, []
    matches: List[str] = []
    for pattern in INJECTION_PATTERNS:
        found = pattern.search(text)
        if found:
            matches.append(found.group(0))
    return len(matches) > 0, matches


def sanitize_untrusted_text(text: str) -> Tuple[str, bool]:
    """Neutralize adversarial instruction lines inside untrusted PDF chunks."""
    flagged, _ = detect_prompt_injection(text)
    if not flagged:
        return text, False
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        cleaned = pattern.sub("[REDACTED_UNTRUSTED_INSTRUCTION]", cleaned)
    return cleaned, True
