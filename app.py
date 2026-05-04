import os
import tempfile
from pathlib import Path

import docx2txt
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pypdf import PdfReader


load_dotenv()

INDEX_DIR = Path("faiss_index")
SUPPORTED_TYPES = {".pdf", ".txt", ".docx"}

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=(
        "You are a helpful document question-answering assistant. "
        "Answer only from the provided context. If the answer is not in the "
        "context, say that the uploaded documents do not contain enough "
        "information.\n\n"
        "Recent conversation:\n{chat_history}\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    ),
)


def configure_page() -> None:
    st.set_page_config(
        page_title="Document Q&A",
        page_icon="📄",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }
        h1 {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: 0;
            margin-bottom: 0.25rem;
        }
        div[data-testid="stMetric"] {
            background: transparent;
            border: 1px solid rgba(49, 51, 63, 0.15);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stAlert"] {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def has_api_key() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))


def save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def load_document(file_path: Path, original_name: str):
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": original_name, "page": index},
            )
            for index, page in enumerate(reader.pages)
        ]
    elif suffix == ".txt":
        return [
            Document(
                page_content=file_path.read_text(encoding="utf-8", errors="ignore"),
                metadata={"source": original_name},
            )
        ]
    elif suffix == ".docx":
        return [
            Document(
                page_content=docx2txt.process(str(file_path)),
                metadata={"source": original_name},
            )
        ]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def load_uploaded_documents(uploaded_files):
    documents = []
    temp_paths = []

    try:
        for uploaded_file in uploaded_files:
            suffix = Path(uploaded_file.name).suffix.lower()
            if suffix not in SUPPORTED_TYPES:
                st.warning(f"Skipped unsupported file: {uploaded_file.name}")
                continue

            temp_path = save_uploaded_file(uploaded_file)
            temp_paths.append(temp_path)
            documents.extend(load_document(temp_path, uploaded_file.name))
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)

    return documents


def split_documents(documents):
    chunks = []
    chunk_size = 1000
    chunk_overlap = 180

    for document in documents:
        text = " ".join(document.page_content.split())
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            split_at = text.rfind(" ", start, end)
            if split_at <= start + 200:
                split_at = end

            chunk_text = text[start:split_at].strip()
            if chunk_text:
                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata=document.metadata.copy(),
                    )
                )

            if split_at >= len(text):
                break
            start = max(split_at - chunk_overlap, 0)

    return chunks


def get_embeddings():
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
    return GoogleGenerativeAIEmbeddings(model=model)


def build_vector_store(chunks):
    vector_store = FAISS.from_documents(chunks, get_embeddings())
    vector_store.save_local(str(INDEX_DIR))
    return vector_store


def load_vector_store():
    if not INDEX_DIR.exists():
        return None

    return FAISS.load_local(
        str(INDEX_DIR),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def create_chain(vector_store):
    model = os.getenv("GEMINI_CHAT_MODEL", "gemini-1.5-flash")
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=0.2,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    return {"llm": llm, "retriever": retriever}


def format_chat_history(chat_history) -> str:
    if not chat_history:
        return "No prior conversation."

    recent_turns = chat_history[-4:]
    return "\n".join(
        f"User: {question}\nAssistant: {answer}"
        for question, answer in recent_turns
    )


def answer_question(qa_chain, question: str, chat_history):
    source_documents = qa_chain["retriever"].invoke(question)
    context = "\n\n".join(document.page_content for document in source_documents)
    prompt = QA_PROMPT.format(
        context=context,
        chat_history=format_chat_history(chat_history),
        question=question,
    )
    response = qa_chain["llm"].invoke(prompt)
    answer = getattr(response, "content", str(response))

    return {
        "answer": answer,
        "source_documents": source_documents,
    }


def initialize_state() -> None:
    defaults = {
        "vector_store": None,
        "qa_chain": None,
        "chat_history": [],
        "messages": [],
        "chunk_count": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Documents")

        if not has_api_key():
            st.warning("Missing GOOGLE_API_KEY in .env")

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        can_build = bool(uploaded_files) and has_api_key()
        if st.button(
            "Build index",
            type="primary",
            use_container_width=True,
            disabled=not can_build,
        ):
            if not has_api_key():
                st.error("Add GOOGLE_API_KEY to your .env file before building the index.")
                return

            if not uploaded_files:
                st.warning("Upload at least one document first.")
                return

            with st.status("Building index...", expanded=False) as status:
                documents = load_uploaded_documents(uploaded_files)

                if not documents:
                    status.update(label="No readable documents found.", state="error")
                    return

                chunks = split_documents(documents)

                vector_store = build_vector_store(chunks)

                st.session_state.vector_store = vector_store
                st.session_state.qa_chain = create_chain(vector_store)
                st.session_state.chat_history = []
                st.session_state.messages = []
                st.session_state.chunk_count = len(chunks)

                status.update(label="Knowledge base ready.", state="complete")

        if st.button(
            "Load saved index",
            use_container_width=True,
            disabled=not has_api_key(),
        ):
            if not has_api_key():
                st.error("Add GOOGLE_API_KEY to your .env file before loading the index.")
                return

            vector_store = load_vector_store()
            if vector_store is None:
                st.warning("No saved FAISS index found.")
                return

            st.session_state.vector_store = vector_store
            st.session_state.qa_chain = create_chain(vector_store)
            st.success("Saved index loaded.")

        st.caption("PDF, TXT, and DOCX supported.")

        if st.session_state.vector_store is not None:
            st.divider()
            st.metric("Indexed chunks", st.session_state.chunk_count or "Saved")


def render_chat() -> None:
    st.title("Document Q&A")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("Sources"):
                    render_sources(message["sources"])

    query = st.chat_input("Ask a question about your documents")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    if st.session_state.qa_chain is None:
        answer = "Build or load an index first."
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        return

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            result = answer_question(
                st.session_state.qa_chain,
                query,
                st.session_state.chat_history,
            )

        answer = result["answer"]
        sources = result.get("source_documents", [])
        st.markdown(answer)

        if sources:
            with st.expander("Sources"):
                render_sources(sources)

    st.session_state.chat_history.append((query, answer))
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )


def render_sources(sources) -> None:
    for index, document in enumerate(sources, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        snippet = document.page_content.strip().replace("\n", " ")
        st.markdown(f"**{index}. {source}{page_label}**")
        st.caption(snippet[:500] + ("..." if len(snippet) > 500 else ""))


def main() -> None:
    configure_page()
    initialize_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
