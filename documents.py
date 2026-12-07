"""Validation and text extraction for uploaded project documents and answer audio."""
import io
import re
import zipfile
from typing import Optional, Tuple

MAX_DOC_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 300
MAX_TEXT_CHARS = 300_000
MIN_TEXT_CHARS = 200


class DocumentError(Exception):
    pass


def detect_kind(data: bytes) -> Optional[str]:
    # real file type from the content (magic bytes), not from the file name
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return "pptx" if "ppt/presentation.xml" in z.namelist() else "docx"
        except zipfile.BadZipFile:
            return None
    if b"\x00" not in data:
        try:
            data.decode("utf-8")
            return "txt"
        except UnicodeDecodeError:
            return None
    return None


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("Encrypted PDFs are not supported.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentError(f"The PDF has too many pages (max {MAX_PDF_PAGES}).")
    parts, total = [], 0
    for page in reader.pages:
        t = page.extract_text() or ""
        parts.append(t)
        total += len(t)
        if total > MAX_TEXT_CHARS:
            break
    return "\n".join(parts)


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist()) > 100 * 1024 * 1024:
            raise DocumentError("The file is too large after decompression.")
        if "word/document.xml" not in z.namelist():
            raise DocumentError("This is not a valid DOCX file.")
    from docx import Document
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def _pptx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist()) > 100 * 1024 * 1024:
            raise DocumentError("The file is too large after decompression.")
    from pptx import Presentation
    parts = []
    for slide in Presentation(io.BytesIO(data)).slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            parts.append(slide.notes_slide.notes_text_frame.text)
    return "\n".join(parts)


def extract_text(data: bytes, min_chars: int = MIN_TEXT_CHARS) -> Tuple[str, str]:
    kind = detect_kind(data)
    if kind is None:
        raise DocumentError("Only PDF, DOCX, PPTX or TXT files are allowed.")
    try:
        readers = {"pdf": _pdf_text, "docx": _docx_text, "pptx": _pptx_text,
                   "txt": lambda d: d.decode("utf-8-sig")}
        text = readers[kind](data)
    except DocumentError:
        raise
    except Exception:
        raise DocumentError("Could not read this file. Make sure it is a valid, non-encrypted document.")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()[:MAX_TEXT_CHARS]
    if len(text) < min_chars:
        raise DocumentError("The document has too little readable text (scanned PDFs are not supported yet).")
    return text, kind


def detect_audio(data: bytes) -> Optional[str]:
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "audio/webm"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mp3"
    if data[4:8] == b"ftyp":
        return "audio/mp4"
    return None


# ---------- quick summary shown to the student before the discussion (simple heuristics, no AI) ----------
_SENT_START = re.compile(r"(?<=[.!?\u061F])\s+|\n+")
_TERM = re.compile(r"\b(?:[A-Z][A-Za-z0-9+#.-]{2,}|[A-Za-z]+\d+[A-Za-z0-9]*)\b")
_COMMON = frozenset("The This That These Those There Then They Their Our Your For And But With From Introduction Abstract "
                    "Conclusion Chapter Section Figure Table Results Method Methods System Project Page".split())


def analyze_text(text: str) -> dict:
    head = text[:4000]
    sents = [s.strip() for s in _SENT_START.split(head) if 40 <= len(s.strip()) <= 300]
    summary = " ".join(sents[:2])[:300] or head[:300].strip()
    counts = {}
    for line in text[:100_000].split("\n"):
        for m in _TERM.finditer(line):
            if m.start() == 0 or m.group() in _COMMON:       # skip the first word of a line (capitalised anyway)
                continue
            counts[m.group()] = counts.get(m.group(), 0) + 1
    techs = [w for w, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= 2][:6]
    topics, seen = [], set()
    for line in text.split("\n"):
        line = line.strip()
        if 2 <= len(line.split()) <= 8 and len(line) <= 60 and not line.endswith((".", ",", ":", "\u060C")) \
                and sum(c.isalpha() for c in line) >= 0.7 * len(line) and line.lower() not in seen:
            seen.add(line.lower())
            topics.append(line)
        if len(topics) >= 5:
            break
    return {"summary": summary, "technologies": techs, "topics": topics or techs[:5], "gaps": []}