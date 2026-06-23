from pathlib import Path
from typing import List, Dict
import shutil
import pdfplumber

from src.database import add_or_replace_document, add_chunks

UPLOAD_DIR = Path('uploads')
SAMPLE_DIR = Path('sample_pdfs')


def save_uploaded_file(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name.replace(' ', '_')
    out_path = UPLOAD_DIR / safe_name
    out_path.write_bytes(uploaded_file.getbuffer())
    return out_path


def chunk_text(text: str, chunk_size: int = 850, overlap: int = 120) -> List[str]:
    words = (text or '').split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(' '.join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def extract_pdf_chunks(pdf_path: Path) -> tuple[int, List[Dict]]:
    rows = []
    pages = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        pages = len(pdf.pages)
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ''
            for part in chunk_text(text):
                rows.append({'page_number': idx, 'text': part})
    return pages, rows


def ingest_pdf(pdf_path: Path) -> dict:
    pdf_path = Path(pdf_path)
    pages, rows = extract_pdf_chunks(pdf_path)
    doc_id = add_or_replace_document(
        filename=pdf_path.name,
        path=str(pdf_path),
        size_bytes=pdf_path.stat().st_size if pdf_path.exists() else 0,
        pages=pages,
        chunks=len(rows)
    )
    add_chunks(doc_id, pdf_path.name, rows)
    return {'document_id': doc_id, 'filename': pdf_path.name, 'pages': pages, 'chunks': len(rows)}


def copy_sample_pdfs() -> List[Path]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for sample in SAMPLE_DIR.glob('*.pdf'):
        target = UPLOAD_DIR / sample.name
        shutil.copyfile(sample, target)
        paths.append(target)
    return paths
