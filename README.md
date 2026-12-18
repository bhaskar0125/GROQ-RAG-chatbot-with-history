# GROQ RAG Chatbot with Chat History

A Streamlit app that lets you upload your own documents (PDF, CSV or TXT) and ask questions about them. It uses **RAG (Retrieval-Augmented Generation)**: the app finds the parts of your documents that match your question and gives them to a Groq language model to write the answer.

The chatbot also remembers the conversation, so you can ask follow-up questions like *"explain that in simpler words"* or *"what was my previous question?"*.

## Features

- Upload up to **5 files**, each up to **20 MB** (PDF, CSV, TXT)
- Reads documents with **Docling**
- Splits text into chunks and stores them in a **FAISS** vector store using **OpenAI embeddings**
- Answers questions with **Groq** (`openai/gpt-oss-120b`)
- **Chat history**: follow-up questions are rewritten so they make sense on their own, and old messages are shown as chat bubbles
- Sends only the **last 4 messages** to Groq, to stay under the free-tier token limit

## How it works

```
Your files ──► Docling ──► Text splitter ──► OpenAI embeddings ──► FAISS vector store
                                                                         │
Your question + chat history ──► Groq rewrites the question ──► search ──┘
                                                                         │
                                        top 2 matching chunks ◄──────────┘
                                                 │
                     Groq writes the answer from the chunks + chat history
```

1. **Load**: Docling reads each uploaded file and turns it into text.
2. **Split**: the text is cut into chunks of 1000 characters, with 200 characters of overlap so sentences are not lost at the edges.
3. **Embed**: each chunk is turned into a list of numbers (an embedding) that represents its meaning.
4. **Store**: FAISS keeps the embeddings so it can quickly find chunks with a similar meaning.
5. **Rewrite**: if there is chat history, Groq rewrites your question so it is complete. Example: *"How old is he?"* becomes *"How old is the CEO of Tesla?"*
6. **Retrieve**: FAISS finds the 2 chunks closest to the question.
7. **Answer**: Groq answers using those chunks and the recent chat history.

## Tech stack

| Part | Tool |
|---|---|
| Web app | Streamlit |
| Document loading | Docling (`langchain-docling`) |
| Text splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | FAISS |
| Language model | Groq `openai/gpt-oss-120b` |
| Chains | LangChain (`langchain-classic`, `langchain-core`) |

## Setup

### 1. Requirements

- Python 3.10 or newer
- An **OpenAI API key** (for embeddings): https://platform.openai.com/api-keys
- A **Groq API key** (for answers): https://console.groq.com/keys

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the packages

```bash
pip install streamlit langchain-docling langchain-text-splitters langchain-openai langchain-classic langchain-community langchain-groq langchain-core faiss-cpu python-dotenv
```

The first time Docling reads a PDF it downloads some models, so the first run can be slow.

### 4. Add your API keys

Create a file named `.env` in the project folder:

```
OPENAI_API_KEY=your-openai-key-here
GROQ_API_KEY=your-groq-key-here
```

Never upload your `.env` file to GitHub. Add it to `.gitignore`.

## Run the app

```bash
streamlit run Groq_rag.py
```

The app opens in your browser at http://localhost:8501.

## How to use

1. Upload one or more files.
2. Click **Generate Embeddings** and wait for *"Embeddings generated successfully!"*.
3. Type your question in the chat box at the bottom.
4. Ask follow-up questions. The chatbot remembers the conversation.

Refreshing the browser page clears everything, so you need to upload your files and generate embeddings again.

## Project structure

```
module 16 RAG Chatbot/
├── Groq_rag.py      # the Streamlit app
├── .env             # your API keys (not shared)
├── README.md        # this file
└── .venv/           # virtual environment
```

## Settings you can change

| Setting | Where | Default | What it does |
|---|---|---|---|
| `MAX_FILE` | top of file | 5 | Maximum number of files |
| `FILE_SIZE` | top of file | 20 MB | Maximum size per file |
| `chunk_size` | `generate_embeddings()` | 1000 | Characters per chunk |
| `chunk_overlap` | `generate_embeddings()` | 200 | Characters shared between chunks |
| `k` | `as_retriever(...)` | 2 | Number of chunks sent to Groq |
| `[-4:]` | `short_history` | 4 | Number of old messages sent to Groq |

Bigger values can give better answers but use more tokens.

## Common errors

| Error | Cause | Fix |
|---|---|---|
| `Error code: 413 ... Limit 8000, Requested ...` | The request to Groq was too big, usually because of a long chat history | Send fewer old messages (`[-4:]` → `[-2:]`) or lower `k` |
| `Error code: 429` | Too many tokens used in one minute | Wait one minute and try again |
| `Embedding not generated` | You asked a question before clicking **Generate Embeddings**, or the page was refreshed | Upload files and click **Generate Embeddings** first |
| `st.session_state has no attribute "vector_store"` | Same as above | Same as above |
| `AuthenticationError` / `401` | API key missing or wrong | Check your `.env` file and restart the app |

## Limitations

- Chat history and embeddings are kept only while the browser tab is open.
- The Groq free tier allows about 8000 tokens per minute, so very long answers or many quick questions can hit the limit.
- Scanned PDFs (images of text) may load slowly or give poor text.

## Future ideas

- Save the FAISS index to disk so embeddings don't need to be rebuilt
- Show which document and page each answer came from
- Add a **Clear chat** button
- Stream the answer word by word
