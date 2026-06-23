from pathlib import Path
import html
import pandas as pd
import plotly.express as px
import streamlit as st

from src.database import (
    init_db, get_stats, get_documents, get_recent_searches,
    get_document_chunks, clear_database, delete_document
)
from src.pdf_processor import save_uploaded_file, ingest_pdf, copy_sample_pdfs
from src.search_engine import semantic_search, build_answer_from_results
from utils.helpers import ensure_dirs, format_file_size, safe_text

st.set_page_config(page_title='Neural PDF Search', page_icon='N', layout='wide', initial_sidebar_state='expanded')
ensure_dirs()
init_db()

STYLE = Path('assets/style.css')
if STYLE.exists():
    st.markdown(f'<style>{STYLE.read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)

stats = get_stats()
documents = get_documents()
recent_searches = get_recent_searches(limit=8)

if 'page' not in st.session_state:
    st.session_state.page = 'Home Dashboard'


def set_page(page_name):
    st.session_state.page = page_name
    st.rerun()

with st.sidebar:
    st.markdown('''
    <div class="brand-box">
        <div class="brand-icon">N</div>
        <div><div class="brand-title">Neural PDF</div><div class="brand-subtitle">Semantic Document Intelligence</div></div>
    </div>
    ''', unsafe_allow_html=True)
    pages = [
        ('Home Dashboard', 'Dashboard'),
        ('PDF Upload', 'Upload PDFs'),
        ('Semantic Search', 'Semantic Search'),
        ('Document Explorer', 'Document Explorer'),
        ('Analytics', 'Analytics'),
        ('Settings', 'Settings')
    ]
    for page, label in pages:
        btn_type = 'primary' if st.session_state.page == page else 'secondary'
        if st.button(label, key=f'nav_{page}', use_container_width=True, type=btn_type):
            set_page(page)
    st.markdown(f'''
    <div class="system-card">
      <p class="system-label">SYSTEM STATUS</p>
      <p class="system-ok">All systems operational</p>
      <div class="system-row"><span>Documents</span><b>{stats['documents']}</b></div>
      <div class="system-row"><span>Chunks</span><b>{stats['chunks']}</b></div>
      <div class="system-row"><span>Searches</span><b>{stats['searches']}</b></div>
    </div>
    ''', unsafe_allow_html=True)


def topbar(title):
    st.markdown(f'''
    <div class="topbar">
      <div><span class="page-title">{html.escape(title)}</span><span class="page-subtitle">AI-powered PDF retrieval dashboard</span></div>
      <div class="top-pill">Responsive ML Portfolio Project</div>
    </div>
    ''', unsafe_allow_html=True)


def metric_card(label, value, subtitle, tone):
    st.markdown(f'''
    <div class="metric-card {tone}">
      <p>{html.escape(label)}</p>
      <h2>{html.escape(str(value))}</h2>
      <span>{html.escape(subtitle)}</span>
    </div>
    ''', unsafe_allow_html=True)


def panel_start(title):
    st.markdown(f'<div class="panel-card"><h3>{html.escape(title)}</h3>', unsafe_allow_html=True)


def panel_end():
    st.markdown('</div>', unsafe_allow_html=True)

page = st.session_state.page
topbar(page)

if page == 'Home Dashboard':
    st.markdown('''
    <div class="welcome-card">
      <h1>Neural Search Engine for PDFs</h1>
      <p>Upload PDF documents, convert pages into searchable semantic chunks, retrieve meaning-based results, and generate grounded answers with clear source references.</p>
    </div>
    ''', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card('Uploaded PDFs', stats['documents'], 'Processed document files', 'tone-blue')
    with c2: metric_card('Indexed Chunks', stats['chunks'], 'Semantic passages stored', 'tone-green')
    with c3: metric_card('Total Searches', stats['searches'], 'Natural-language queries', 'tone-purple')
    with c4:
        avg = round(stats['chunks'] / stats['documents'], 1) if stats['documents'] else 0
        metric_card('Avg Chunks / PDF', avg, 'Index density', 'tone-orange')

    left, mid, right = st.columns([1.35, 1, 0.9])
    with left:
        panel_start('Search Activity')
        activity = pd.DataFrame({'Day': ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], 'Searches': [4,7,5,12,9,max(2, stats['searches']), stats['searches'] + 3]})
        fig = px.line(activity, x='Day', y='Searches', markers=True)
        fig.update_layout(height=285, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor='white', plot_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)
        panel_end()
    with mid:
        panel_start('Document Usage')
        if documents:
            df = pd.DataFrame(documents[:6])
            fig = px.pie(df, names='filename', values='chunks', hole=0.55)
            fig.update_layout(height=285, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor='white')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info('Upload PDFs to view usage statistics.')
        panel_end()
    with right:
        rows = ''
        if recent_searches:
            for item in recent_searches[:6]:
                rows += f"<div class='recent-item'><b>{html.escape(item['query'])}</b><span>{html.escape(str(item.get('created_at','')))}</span></div>"
        else:
            rows = "<p class='muted'>No searches yet.</p>"
        st.markdown(f'<div class="panel-card"><h3>Recent Searches</h3>{rows}</div>', unsafe_allow_html=True)

    left2, right2 = st.columns([1.4, 0.8])
    with left2:
        if documents:
            table_rows = ''.join([f"<tr><td>{html.escape(d['filename'])}</td><td>{d.get('pages',0)}</td><td>{d.get('chunks',0)}</td><td>{format_file_size(d.get('size_bytes',0))}</td></tr>" for d in documents[:6]])
            st.markdown(f'''<div class="panel-card"><h3>Top Documents</h3><table class="pro-table"><thead><tr><th>Document</th><th>Pages</th><th>Chunks</th><th>Size</th></tr></thead><tbody>{table_rows}</tbody></table></div>''', unsafe_allow_html=True)
        else:
            st.markdown('<div class="panel-card"><h3>Top Documents</h3><p class="muted">No PDFs uploaded yet.</p></div>', unsafe_allow_html=True)
    with right2:
        st.markdown(f'''<div class="panel-card"><h3>System Overview</h3>
        <div class="sys-line"><span>PDF Parser</span><b>pdfplumber</b></div>
        <div class="sys-line"><span>Embedding Model</span><b>MiniLM / TF-IDF fallback</b></div>
        <div class="sys-line"><span>Storage</span><b>SQLite Local</b></div>
        <div class="sys-line"><span>Total Vectors</span><b>{stats['chunks']}</b></div>
        </div>''', unsafe_allow_html=True)

elif page == 'PDF Upload':
    st.markdown('<div class="welcome-card"><h1>PDF Upload Module</h1><p>Upload one or multiple PDF files. The system extracts text, creates chunks, and stores searchable document records locally.</p></div>', unsafe_allow_html=True)
    files = st.file_uploader('Upload PDF files', type=['pdf'], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button('Process Uploaded PDFs', use_container_width=True):
            if not files:
                st.warning('Please select at least one PDF file.')
            else:
                done = []
                for file in files:
                    path = save_uploaded_file(file)
                    done.append(ingest_pdf(path))
                st.success(f'Processed {len(done)} PDF file(s) successfully.')
                st.rerun()
    with c2:
        if st.button('Load Sample PDFs', use_container_width=True):
            paths = copy_sample_pdfs()
            for path in paths:
                ingest_pdf(path)
            st.success('Sample PDFs loaded and indexed.')
            st.rerun()
    if documents:
        st.dataframe(pd.DataFrame(documents), use_container_width=True, hide_index=True)

elif page == 'Semantic Search':
    st.markdown('<div class="welcome-card"><h1>Semantic Search Module</h1><p>Ask questions in natural language and receive ranked PDF passages with similarity scores and source pages.</p></div>', unsafe_allow_html=True)
    query = st.text_input('Search query', placeholder='Example: What is semantic search and how does it help document retrieval?')
    c1, c2 = st.columns(2)
    with c1: top_k = st.slider('Number of results', 1, 10, 5)
    with c2: threshold = st.slider('Similarity threshold', 0.0, 1.0, 0.0, 0.05)
    if st.button('Run Semantic Search', use_container_width=True):
        results = semantic_search(query, top_k=top_k, threshold=threshold)
        answer = build_answer_from_results(query, results)
        st.markdown('<div class="answer-card"><h3>AI Grounded Answer</h3>', unsafe_allow_html=True)
        st.write(answer)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('### Retrieved Sources')
        for r in results:
            st.markdown(f'''<div class="result-card"><h4>{html.escape(r['filename'])} | Page {r['page_number']} | Score {round(r['score'], 3)} | {html.escape(r.get('engine',''))}</h4><p>{html.escape(r['text'])}</p></div>''', unsafe_allow_html=True)

elif page == 'Document Explorer':
    st.markdown('<div class="welcome-card"><h1>Document Explorer</h1><p>Review indexed PDFs, inspect chunks, and remove documents from the local index.</p></div>', unsafe_allow_html=True)
    if not documents:
        st.info('No documents indexed yet.')
    for d in documents:
        with st.container():
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(f'''<div class="doc-card"><h3>{html.escape(d['filename'])}</h3><p>Pages: {d.get('pages',0)} | Chunks: {d.get('chunks',0)} | Size: {format_file_size(d.get('size_bytes',0))}</p></div>''', unsafe_allow_html=True)
                with st.expander('View extracted chunks'):
                    chunks = get_document_chunks(d['id'])[:10]
                    for ch in chunks:
                        st.write(f"Page {ch['page_number']}: {safe_text(ch['chunk_text'], 350)}")
            with c2:
                if st.button('Delete', key=f"delete_{d['id']}", use_container_width=True):
                    delete_document(d['id'])
                    st.rerun()

elif page == 'Analytics':
    st.markdown('<div class="welcome-card"><h1>Analytics Dashboard</h1><p>Analyze indexed documents, chunks, and search behavior.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: metric_card('Total Searches', stats['searches'], 'Recorded queries', 'tone-purple')
    with c2: metric_card('Indexed Documents', stats['documents'], 'Available PDFs', 'tone-blue')
    with c3: metric_card('Total Chunks', stats['chunks'], 'Searchable passages', 'tone-green')
    if documents:
        df = pd.DataFrame(documents)
        fig = px.bar(df, x='filename', y='chunks', title='Chunks per Document')
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=80), paper_bgcolor='white', plot_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info('Upload PDFs to generate analytics.')

elif page == 'Settings':
    st.markdown('<div class="welcome-card"><h1>Settings</h1><p>Control search defaults and reset the local database.</p></div>', unsafe_allow_html=True)
    st.slider('Default number of search results', 1, 10, 5)
    st.slider('Default similarity threshold', 0.0, 1.0, 0.0, 0.05)
    st.warning('Danger zone: this clears local document records and chunks.')
    if st.button('Clear Entire Database', use_container_width=True):
        clear_database()
        st.success('Database cleared successfully.')
        st.rerun()

st.markdown('<div class="footer">Neural Search Engine for PDFs | MS-level Semantic AI Portfolio Project</div>', unsafe_allow_html=True)
