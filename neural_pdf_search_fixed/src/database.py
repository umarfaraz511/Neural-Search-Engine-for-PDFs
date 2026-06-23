import sqlite3
from pathlib import Path
from typing import List, Dict, Any

DB_PATH = Path('data/app.db')


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _connect()
    cur = conn.cursor()
    cur.execute('''CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT UNIQUE,
        path TEXT,
        size_bytes INTEGER DEFAULT 0,
        pages INTEGER DEFAULT 0,
        chunks INTEGER DEFAULT 0,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    cur.execute('''CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER,
        filename TEXT,
        page_number INTEGER,
        chunk_text TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(document_id) REFERENCES documents(id)
    )''')
    cur.execute('''CREATE TABLE IF NOT EXISTS searches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query TEXT,
        result_count INTEGER DEFAULT 0,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()


def add_or_replace_document(filename: str, path: str, size_bytes: int, pages: int, chunks: int) -> int:
    init_db()
    conn = _connect()
    cur = conn.cursor()
    old = cur.execute('SELECT id FROM documents WHERE filename=?', (filename,)).fetchone()
    if old:
        doc_id = old['id']
        cur.execute('DELETE FROM chunks WHERE document_id=?', (doc_id,))
        cur.execute('UPDATE documents SET path=?, size_bytes=?, pages=?, chunks=?, created_at=CURRENT_TIMESTAMP WHERE id=?',
                    (path, size_bytes, pages, chunks, doc_id))
    else:
        cur.execute('INSERT INTO documents(filename,path,size_bytes,pages,chunks) VALUES(?,?,?,?,?)',
                    (filename, path, size_bytes, pages, chunks))
        doc_id = cur.lastrowid
    conn.commit()
    conn.close()
    return int(doc_id)


def add_chunks(document_id: int, filename: str, chunk_rows: List[Dict[str, Any]]) -> None:
    init_db()
    conn = _connect()
    conn.executemany('INSERT INTO chunks(document_id,filename,page_number,chunk_text) VALUES(?,?,?,?)',
                     [(document_id, filename, r['page_number'], r['text']) for r in chunk_rows])
    conn.commit()
    conn.close()


def get_documents() -> List[Dict[str, Any]]:
    init_db()
    conn = _connect()
    rows = conn.execute('SELECT * FROM documents ORDER BY created_at DESC').fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_chunks(limit: int = 5000) -> List[Dict[str, Any]]:
    init_db()
    conn = _connect()
    rows = conn.execute('SELECT * FROM chunks ORDER BY id DESC LIMIT ?', (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_document_chunks(document_id: int) -> List[Dict[str, Any]]:
    init_db()
    conn = _connect()
    rows = conn.execute('SELECT * FROM chunks WHERE document_id=? ORDER BY page_number,id', (document_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_search(query: str, result_count: int = 0) -> None:
    init_db()
    conn = _connect()
    conn.execute('INSERT INTO searches(query,result_count) VALUES(?,?)', (query, result_count))
    conn.commit()
    conn.close()


def get_recent_searches(limit: int = 8) -> List[Dict[str, Any]]:
    init_db()
    conn = _connect()
    rows = conn.execute('SELECT * FROM searches ORDER BY id DESC LIMIT ?', (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats() -> Dict[str, int]:
    init_db()
    conn = _connect()
    cur = conn.cursor()
    documents = cur.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
    chunks = cur.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
    searches = cur.execute('SELECT COUNT(*) FROM searches').fetchone()[0]
    conn.close()
    return {'documents': documents, 'chunks': chunks, 'searches': searches}


def delete_document(doc_id: int) -> None:
    init_db()
    conn = _connect()
    conn.execute('DELETE FROM chunks WHERE document_id=?', (doc_id,))
    conn.execute('DELETE FROM documents WHERE id=?', (doc_id,))
    conn.commit()
    conn.close()


def clear_database() -> None:
    init_db()
    conn = _connect()
    conn.execute('DELETE FROM chunks')
    conn.execute('DELETE FROM documents')
    conn.execute('DELETE FROM searches')
    conn.commit()
    conn.close()
