from pathlib import Path


def ensure_dirs():
    for folder in ['data', 'uploads', 'vector_store', 'sample_pdfs', 'assets', 'src', 'utils']:
        Path(folder).mkdir(parents=True, exist_ok=True)


def format_file_size(size_bytes: int) -> str:
    size = float(size_bytes or 0)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f'{size:.1f} {unit}'
        size /= 1024
    return f'{size:.1f} TB'


def safe_text(text: str, limit: int = 900) -> str:
    text = ' '.join((text or '').split())
    return text[:limit] + ('...' if len(text) > limit else '')
