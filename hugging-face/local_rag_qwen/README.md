# Local RAG: ask questions about your own documents

Upload PDF, TXT or Markdown files and ask questions about them. Answers come **only from your documents** and list the passages they used. Everything runs on your Mac: no API key, and your files never leave your computer.

## What is RAG?

**RAG = Retrieval-Augmented Generation.** A model only knows what it learned in training. RAG gives it the relevant parts of *your* documents at question time:

```
Upload:   file ──▶ 1. LOAD ──▶ 2. CHUNK ──▶ 3. EMBED ──▶ vector store (store/)
                    text        ~800-char     384 numbers
                                pieces        per chunk

Question: "How many days to return?"
            │
            ▼
          3. EMBED the question ──▶ 4. RETRIEVE the 4 most similar chunks
                                                │
                                                ▼
                                     5. GENERATE: Qwen3 reads ONLY those chunks
                                                and writes an answer with [1] [2] citations
```

| Step | What happens | Code |
|---|---|---|
| 1. Load | Read the text from a PDF (page by page) or a text file | `load_file()` in `rag.py` |
| 2. Chunk | Split it into ~800-character pieces that overlap by 150 | `chunk_text()` |
| 3. Embed | Turn each piece into a vector with `all-MiniLM-L6-v2` | `VectorStore.embed()` |
| 4. Retrieve | Compare the question's vector with every chunk (cosine similarity), keep the top 4 | `VectorStore.search()` |
| 5. Generate | Give those chunks + the question to Qwen3-0.6B, ask it to cite them | `Answerer.stream()` |

## Files

| File | What it does |
|---|---|
| `rag.py` | All the RAG logic (the 5 steps above) |
| `chat_app.py` | FastAPI web server: upload, list, delete documents, and ask questions |
| `chat.html` | The web page: documents on the left, chat on the right, sources under each answer |
| `rag_walkthrough.ipynb` | Notebook that runs each step one cell at a time so you can see inside |
| `sample_docs/` | A sample document (notes on the Llama model) to try first |
| `documents/`, `store/` | Created when you upload: your files and the vector index (not saved in git) |

## Install (once)

```bash
pip install "transformers[torch,serving]" sentence-transformers pypdf
```

The first run downloads two models into `~/.cache/huggingface/`: Qwen3-0.6B (about 1.2 GB) and all-MiniLM-L6-v2 (about 90 MB).

## Run the web app

Run these two commands in Terminal:

```bash
cd "/Users/soundarya/FDE/FDE Course by Naresh IT/Oct 2026/FDE/GEN-AI/hugging-face/local_rag_qwen"
python3 chat_app.py
```

Wait until you see `Uvicorn running on http://127.0.0.1:8091`, then open http://localhost:8091.

1. Drag `sample_docs/llama_architecture_notes.md` (or your own PDF) onto **Upload a file**.
2. Ask something like *"How much smaller does GQA make the KV cache?"*
3. Click **Sources** under the answer to see which passages were used.

Press `Ctrl+C` in the terminal to stop. Your uploaded documents are kept in `store/` and are still there next time.

The API documentation (Swagger) is at http://localhost:8091/docs. You can try every endpoint from that page.

If you see `address already in use`, the app is already running in another terminal window. Stop it there with `Ctrl+C`, or run `lsof -i :8091` to find which program is using the port.

## Run the notebook

Open `rag_walkthrough.ipynb` in VS Code, pick the **base (Python 3.14)** kernel, and run the cells from top to bottom. The notebook keeps its own index in memory, so it doesn't change the app's documents.

## Settings to experiment with (top of `rag.py`)

| Setting | Default | Try |
|---|---|---|
| `LLM_MODEL` | `Qwen/Qwen3-0.6B` | `Qwen/Qwen3-1.7B` for noticeably better answers (3.4 GB download) |
| `CHUNK_SIZE` | 800 | Smaller (300) for precise facts, larger (1500) for summaries |
| `TOP_K` | 4 | More chunks = more context, but slower and can confuse a small model |

After changing `CHUNK_SIZE` or the embedding model, delete the `store/` folder and upload your files again, because the old chunks were made with the old settings.

## Limits

- **Scanned PDFs** (photos of pages) have no text to extract, so the upload is refused. They need OCR first.
- **Qwen3-0.6B is small.** It handles direct questions well, but it can miss details or misread long passages. Use a bigger model for real work.
- **Every question is answered separately.** The app doesn't remember the previous question, so ask complete questions.
