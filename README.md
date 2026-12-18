# GROQ RAG Chatbot with Chat History

**Live demo:** [groq-rag-chatbot-with-history.streamlit.app](https://groq-rag-chatbot-with-history-wcjsqx9acvhy8qps3wva8m.streamlit.app/)

A Streamlit app that lets you upload your own documents (PDF, CSV or TXT) and ask questions about them. It uses **RAG (Retrieval-Augmented Generation)**: the app finds the parts of your documents that match your question and gives them to a Groq language model, which answers **only from those parts**. If the documents don't contain the answer, it says so instead of guessing.

The chatbot remembers the conversation, so you can ask follow-up questions like *"explain that in simpler words"* or *"how does it compare to the first one?"*.

## Features

- Upload up to **5 files**, each up to **20 MB** (PDF, CSV, TXT). The limits are enforced before indexing.
- **PDFs** are read with **Docling**, which keeps layout and tables. **CSV** files are split into one document per row, and **TXT** files are read as plain text.
- Text is chunked and stored in a **FAISS** vector store using **OpenAI embeddings**.
- Answers come from **Groq** (`openai/gpt-oss-120b`) and **stream word by word**.
- **Chat history:** follow-up questions are rewritten so they make sense on their own. Only the **last 4 messages** are sent to Groq, to stay within the free-tier token limit.
- **Sources** under every answer show which file each passage came from.
- **Changed files are detected.** If you upload a different set of files, the app asks you to regenerate embeddings instead of answering from the old ones.
- **Clear chat** button, plus friendly messages for a missing or invalid key, rate limits and oversized requests.

## How it works

```mermaid
flowchart LR
    F[Your files<br/>PDF, CSV, TXT] --> L[Loaders<br/>Docling / CSV / text]
    L --> S[Text splitter<br/>1000 chars, 200 overlap]
    S --> E[OpenAI embeddings]
    E --> V[(FAISS vector store)]
    Q[Your question<br/>+ last 4 messages] --> R[Groq rewrites<br/>follow-up questions]
    R --> V
    V -->|top 2 chunks| A[Groq answers<br/>only from the chunks]
    A --> O[Streamed answer<br/>+ sources]
```

1. **Load:** each uploaded file is turned into text. PDFs go through Docling, CSVs become one document per row, and TXT files are read directly.
2. **Split:** the text is cut into 1,000-character chunks with a 200-character overlap, so sentences aren't lost at the edges.
3. **Embed:** each chunk becomes an embedding, a list of numbers that represents its meaning.
4. **Store:** FAISS keeps the embeddings so it can quickly find chunks with a similar meaning.
5. **Rewrite:** if there's chat history, Groq rewrites your question so it stands on its own. For example, *"How old is he?"* becomes *"How old is the CEO of Tesla?"*
6. **Retrieve:** FAISS finds the 2 chunks closest to the question.
7. **Answer:** Groq answers using only those chunks and the recent chat history, streaming the reply with its sources.

## Tech stack

| Part | Tool |
|---|---|
| Web app | Streamlit |
| Document loading | Docling (`langchain-docling`) for PDF; LangChain `CSVLoader` and `TextLoader` |
| Text splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | FAISS |
| Language model | Groq `openai/gpt-oss-120b` |
| Chains | LangChain (`create_history_aware_retriever`, `create_retrieval_chain`) |

## Setup

You need Python 3.10 or newer, an [OpenAI API key](https://platform.openai.com/api-keys) for embeddings and a [Groq API key](https://console.groq.com/keys) for answers.

```bash
git clone https://github.com/bhaskar0125/GROQ-RAG-chatbot-with-history.git
cd GROQ-RAG-chatbot-with-history
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run Groq_rag.py
```

The app opens at http://localhost:8501. The first time Docling reads a PDF it downloads some models, so that first run is slower.

**API keys:** paste them into the sidebar. Or, to avoid typing them each time, create a `.env` file next to `Groq_rag.py`:

```
OPENAI_API_KEY=your-openai-key-here
GROQ_API_KEY=your-groq-key-here
```

`.env` is listed in `.gitignore`, so it is never uploaded to GitHub.

## How to use

1. Enter your API keys in the sidebar.
2. Upload up to 5 files.
3. Click **Generate Embeddings** and wait for the success message.
4. Ask questions in the chat box. Open **Sources** under an answer to see where it came from.
5. Ask follow-up questions. The chatbot remembers the recent conversation.

Refreshing the page clears the chat and the embeddings.

## Deploying (Streamlit Community Cloud)

The live demo runs on Streamlit Community Cloud with the main file set to `Groq_rag.py`. Visitors paste their own API keys in the sidebar. Don't add your own paid keys to the app's secrets, or anyone with the link could use your credit.

## Project structure

```
GROQ-RAG-chatbot-with-history/
├── Groq_rag.py        # the Streamlit app
├── requirements.txt   # Python packages
├── README.md          # this file
└── .gitignore         # keeps .env, .venv and caches out of Git
```

## Settings you can change

All settings are constants at the top of `Groq_rag.py`.

| Setting | Default | What it does |
|---|---|---|
| `MAX_FILES` | 5 | Maximum number of files |
| `MAX_FILE_MB` | 20 | Maximum size per file, in MB |
| `CHUNK_SIZE` | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | 200 | Characters shared between neighbouring chunks |
| `TOP_K` | 2 | Number of chunks sent to Groq per question |
| `MAX_HISTORY_MESSAGES` | 4 | Number of previous messages sent to Groq |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model used for answers |

Bigger values can give better answers but use more tokens.

## Common errors

| Message in the app | Cause | Fix |
|---|---|---|
| "The request was too large for Groq's free tier" | Groq's free tier limits tokens per request | Ask a shorter question, click **Clear chat**, or lower `TOP_K` / `MAX_HISTORY_MESSAGES` |
| "Groq rate limit reached" | Too many tokens used in one minute | Wait a minute and try again |
| "Upload your files and click Generate Embeddings…" | No embeddings yet, or the page was refreshed | Upload files and click **Generate Embeddings** |
| "…rejected the API key" | Key missing or wrong | Check the key in the sidebar or your `.env` |
| "Skipped <file>: it could not be read" | The file is damaged, or a text file isn't UTF-8 | Re-save it as UTF-8 or try another file |

## Limitations

- Chat history and embeddings last only while the browser tab is open.
- The Groq free tier allows about 8,000 tokens a minute, so very long answers or many quick questions can hit the limit.
- Scanned PDFs (images of text) may load slowly or give poor text.

## Future ideas

- Save the FAISS index to disk so embeddings don't need to be rebuilt
- Show the page number next to each source
- Hybrid search (keyword + vector) for better retrieval on exact terms
