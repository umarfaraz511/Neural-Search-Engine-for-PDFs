# Neural Search Engine for PDFs
[screen-capture (8).webm](https://github.com/user-attachments/assets/f68a869f-0203-4b39-a36c-c221917d2f2d)


A professional MS-level AI/ML portfolio project for semantic PDF search and document intelligence.

## Features

- Upload single or multiple PDF files
- Extract PDF text using pdfplumber
- Split text into searchable chunks
- Semantic search using SentenceTransformers with TF-IDF fallback
- Grounded answer generation from retrieved PDF context
- SQLite local storage
- Document explorer with chunk preview and delete option
- Analytics dashboard with Plotly charts
- Professional responsive Streamlit UI

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
neural_pdf_search_fixed/
├── app.py
├── requirements.txt
├── README.md
├── assets/style.css
├── data/
├── uploads/
├── vector_store/
├── sample_pdfs/
├── src/
│   ├── database.py
│   ├── pdf_processor.py
│   ├── search_engine.py
│   └── config.py
└── utils/
    └── helpers.py
```

## Notes

The app is stable on Windows because it uses pdfplumber instead of PyMuPDF/fitz. If SentenceTransformers cannot load on a machine, the app automatically falls back to TF-IDF search so the dashboard still works.
