# RAG-Based Document Q&A System

A Streamlit application for asking questions over uploaded documents using a Retrieval-Augmented Generation pipeline built with Python, LangChain, FAISS, and Gemini.

## Features

- Upload PDF, TXT, and DOCX documents.
- Split large files into semantic chunks.
- Generate Gemini embeddings and store them in a local FAISS vector index.
- Retrieve relevant chunks for each query.
- Answer questions with Gemini using a grounded prompt template.
- View source snippets used to produce the answer.

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Google Gemini

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file:

```bash
copy .env.example .env
```

4. Add your Gemini API key to `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-1.5-flash
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
```

## Run

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit.

## Project Flow

1. Upload documents from the sidebar.
2. Click **Build Knowledge Base**.
3. Ask questions in the main chat area.
4. Review answer citations under **Sources**.

## Notes

- The FAISS index is saved locally in `faiss_index/`.
- The app only answers from the uploaded documents. If the answer is not present, it says so.
- You can change the Gemini chat or embedding model in `.env`.
- Keep sensitive documents local and avoid committing `.env` or generated indexes.
