from __future__ import annotations

import re
from pathlib import Path

import pytesseract
from PIL import Image
from pypdf import PdfReader


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    return extract_text_from_image(file_path)


def extract_text_from_pdf(file_path: Path) -> str:
    pages: list[str] = []
    reader = PdfReader(str(file_path))
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def extract_text_from_image(file_path: Path) -> str:
    image = Image.open(file_path)
    text = pytesseract.image_to_string(image)
    return normalize_spaces(text)


def find_evidence_snippet(text: str, pattern: str, max_len: int = 220) -> str:
    if not text:
        return "not found"
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    if not match:
        return "not found"

    start = max(0, match.start() - 50)
    end = min(len(text), match.end() + 120)
    snippet = normalize_spaces(text[start:end])
    if len(snippet) > max_len:
        return snippet[:max_len].rstrip() + "..."
    return snippet
