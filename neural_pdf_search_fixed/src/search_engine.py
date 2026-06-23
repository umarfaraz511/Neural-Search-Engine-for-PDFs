from typing import List, Dict
import numpy as np

from src.database import get_chunks, add_search
from utils.helpers import safe_text


def _cosine(a, b):
    a_norm = np.linalg.norm(a, axis=1) + 1e-10
    b_norm = np.linalg.norm(b) + 1e-10
    return np.dot(a, b) / (a_norm * b_norm)


def _sentence_transformer_search(query: str, rows: List[Dict], top_k: int):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [r['chunk_text'] for r in rows]
    doc_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = np.dot(doc_emb, q_emb)
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]


def _tfidf_search(query: str, rows: List[Dict], top_k: int):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    texts = [r['chunk_text'] for r in rows]
    vectorizer = TfidfVectorizer(stop_words='english', max_features=6000)
    matrix = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]


def semantic_search(query: str, top_k: int = 5, threshold: float = 0.0) -> List[Dict]:
    rows = get_chunks(limit=10000)
    if not rows or not query.strip():
        add_search(query, 0)
        return []

    try:
        ranked = _sentence_transformer_search(query, rows, top_k)
        engine = 'SentenceTransformers'
    except Exception:
        ranked = _tfidf_search(query, rows, top_k)
        engine = 'TF-IDF fallback'

    results = []
    for idx, score in ranked:
        if score >= threshold:
            row = rows[idx]
            results.append({
                'filename': row['filename'],
                'page_number': row['page_number'],
                'text': safe_text(row['chunk_text'], 1100),
                'score': score,
                'engine': engine
            })
    add_search(query, len(results))
    return results


def build_answer_from_results(query: str, results: List[Dict]) -> str:
    if not results:
        return 'No grounded answer found. Upload relevant PDFs or reduce the similarity threshold.'
    top = results[:3]
    combined = ' '.join([r['text'] for r in top])
    sentences = [s.strip() for s in combined.replace('\n', ' ').split('.') if len(s.strip()) > 35]
    answer_sentences = sentences[:4]
    answer = '. '.join(answer_sentences).strip()
    if answer:
        answer += '.'
    sources = '; '.join([f"{r['filename']} p.{r['page_number']}" for r in top])
    return f"{answer}\n\nSources: {sources}"
