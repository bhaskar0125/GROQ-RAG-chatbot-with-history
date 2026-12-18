"""GROQ RAG chatbot with chat history.

Upload PDF, CSV or TXT files, index them in FAISS with OpenAI embeddings, and ask
questions that a Groq-hosted LLM answers only from those documents.

Run with:  streamlit run Groq_rag.py
"""
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import CSVLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ---------- Settings ----------
MAX_FILES = 5
MAX_FILE_MB = 20
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 2                  # chunks sent to the LLM per question
MAX_HISTORY_MESSAGES = 4   # Groq's free tier allows ~8,000 tokens a minute; long history causes 413 errors
LLM_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "text-embedding-3-small"
NO_ANSWER = "Sorry! I do not have sufficient context related to your query."

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the question so it can be "
     "understood without the chat history. Do not answer it. Return only the rewritten question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful AI assistant. Answer the user's question using only the context below. "
     f"If the context does not contain the answer, reply exactly: \"{NO_ANSWER}\"\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# ---------- Helpers ----------
def files_fingerprint(files) -> tuple:
    """Identifies an upload set, so we know when the user has changed their files."""
    return tuple(sorted((f.name, f.size) for f in files))


def check_uploads(files) -> list:
    """Return a list of problems with the uploads (empty list = all good)."""
    problems = []
    if len(files) > MAX_FILES:
        problems.append(f"Upload at most {MAX_FILES} files. You uploaded {len(files)}.")
    for f in files:
        if f.size > MAX_FILE_MB * 1024 * 1024:
            problems.append(f"{f.name} is larger than {MAX_FILE_MB} MB.")
    return problems


def load_file(path: str, name: str) -> list:
    """PDFs go through Docling (keeps layout and tables); CSV and TXT use lightweight loaders."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from langchain_docling import DoclingLoader  # heavy, so only imported when a PDF is uploaded
        docs = DoclingLoader(file_path=path).load()
    elif ext == ".csv":
        docs = CSVLoader(file_path=path, encoding="utf-8").load()  # one document per row
    else:
        docs = TextLoader(file_path=path, encoding="utf-8").load()
    for doc in docs:
        doc.metadata["source"] = name
    return docs


def build_vector_store(files, openai_key: str):
    """Load every uploaded file, chunk it, embed the chunks and index them in FAISS."""
    all_docs, failed = [], []
    for file in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name
        try:
            all_docs.extend(load_file(tmp_path, file.name))
        except Exception:
            failed.append(file.name)
        finally:
            os.remove(tmp_path)

    if not all_docs:
        raise ValueError("None of the files could be read. Check that they are valid PDF, CSV or UTF-8 text files.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(all_docs)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=openai_key)
    return FAISS.from_documents(chunks, embeddings), len(chunks), failed


def build_rag_chain(vector_store, groq_key: str):
    llm = ChatGroq(model=LLM_MODEL, api_key=groq_key, temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    history_aware_retriever = create_history_aware_retriever(llm, retriever, REWRITE_PROMPT)
    answer_chain = create_stuff_documents_chain(llm, QA_PROMPT)
    return create_retrieval_chain(history_aware_retriever, answer_chain)


def friendly_error(service: str, exc: Exception) -> str:
    """Turn OpenAI / Groq exceptions into a message the user can act on."""
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status == 401 or name == "AuthenticationError":
        return f"{service} rejected the API key. Check that it is correct and active."
    if status == 413:
        return "The request was too large for Groq's free tier. Ask a shorter question or click Clear chat."
    if status == 429 or name == "RateLimitError":
        return f"{service} rate limit reached. Wait a minute and try again."
    if name == "APIConnectionError":
        return f"Could not connect to {service}. Check your internet connection and try again."
    return f"{service} error: {name}: {str(exc)[:300]}"


def show_sources(docs) -> None:
    if not docs:
        return
    with st.expander(f"Sources ({len(docs)})"):
        for doc in docs:
            st.markdown(f"**{doc.metadata.get('source', 'document')}**")
            text = doc.page_content
            st.caption(text[:400] + ("..." if len(text) > 400 else ""))


def api_key_input(label: str, env_name: str) -> str:
    """A key typed in the sidebar wins; otherwise fall back to .env or Streamlit secrets."""
    typed = st.sidebar.text_input(label, type="password",
                                  help=f"Leave empty to use {env_name} from your .env file or app secrets.")
    return typed.strip() or os.getenv(env_name, "")


# ---------- Page ----------
st.set_page_config(page_title="GROQ RAG Chatbot", page_icon="📄")
st.title("📄 GROQ RAG chatbot with chat history")
st.caption("Upload documents, generate embeddings, then ask questions. Answers come only from your files.")

for key, default in {"messages": [], "vector_store": None, "indexed_files": None, "chunk_count": 0}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("API keys")
openai_key = api_key_input("OpenAI API key (for embeddings)", "OPENAI_API_KEY")
groq_key = api_key_input("Groq API key (for answers)", "GROQ_API_KEY")
with st.sidebar:
    st.caption("Keys stay in your browser session and are not stored.")
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------- Upload and index ----------
uploaded_files = st.file_uploader(
    f"Upload up to {MAX_FILES} documents (PDF, CSV or TXT)",
    type=["pdf", "csv", "txt"],
    accept_multiple_files=True,
    max_upload_size=MAX_FILE_MB,
)

problems = check_uploads(uploaded_files) if uploaded_files else []
for problem in problems:
    st.error(problem)

if uploaded_files:
    for f in uploaded_files:
        st.write(f"📎 {f.name} ({f.size / (1024 * 1024):.2f} MB)")

current_files = files_fingerprint(uploaded_files) if uploaded_files else None
files_changed = (
    uploaded_files
    and st.session_state.vector_store is not None
    and current_files != st.session_state.indexed_files
)
if files_changed:
    st.info("Your files have changed. Click Generate Embeddings to answer from the new set.")

if st.button("Generate Embeddings", disabled=not uploaded_files or bool(problems)):
    if not openai_key:
        st.warning("Enter your OpenAI API key in the sidebar first. It's used to create the embeddings.")
    else:
        try:
            with st.spinner("Reading files and generating embeddings..."):
                store, n_chunks, failed = build_vector_store(uploaded_files, openai_key)
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(friendly_error("OpenAI", exc))
        else:
            st.session_state.vector_store = store
            st.session_state.indexed_files = current_files
            st.session_state.chunk_count = n_chunks
            for name in failed:
                st.warning(f"Skipped {name}: it could not be read.")
            st.success(f"Embeddings generated: {n_chunks} chunks from {len(uploaded_files) - len(failed)} file(s).")

if st.session_state.vector_store is not None and not files_changed:
    st.caption(f"Ready: {st.session_state.chunk_count} chunks indexed.")

# ---------- Chat ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask a question about your documents")

if question:
    if st.session_state.vector_store is None:
        st.warning("Upload your files and click Generate Embeddings before asking a question.")
        st.stop()
    if not groq_key:
        st.warning("Enter your Groq API key in the sidebar to get answers.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)

    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages[-MAX_HISTORY_MESSAGES:]
    ]
    rag_chain = build_rag_chain(st.session_state.vector_store, groq_key)
    sources = []

    def stream_answer():
        """Yield the answer as it streams, and collect the retrieved chunks on the way."""
        for chunk in rag_chain.stream({"input": question, "chat_history": history}):
            if "context" in chunk:
                sources.extend(chunk["context"])
            if "answer" in chunk:
                yield chunk["answer"]

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_answer())
        except Exception as exc:
            st.error(friendly_error("Groq", exc))
            st.stop()
        if not answer:
            answer = NO_ANSWER
            st.markdown(answer)
        show_sources(sources)

    st.session_state.messages.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources},
    ])
