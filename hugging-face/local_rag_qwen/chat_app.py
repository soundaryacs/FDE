"""Web app: upload documents and ask questions about them (RAG), fully local.

Run:   python3 chat_app.py
Open:  http://localhost:8091
API docs (Swagger): http://localhost:8091/docs
"""

import json

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from rag import DOCS_DIR, EMBED_MODEL, HERE, LLM_MODEL, SUPPORTED, TOP_K, Answerer, VectorStore, device

PORT = 8091  # 8090 is used by the plain Qwen chat, so both can run together
MAX_UPLOAD_MB = 25

store = VectorStore()
answerer = Answerer()
app = FastAPI(title="Local RAG with Qwen")


class Question(BaseModel):
    question: str
    top_k: int = TOP_K


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(HERE / "chat.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "llm": LLM_MODEL, "embedder": EMBED_MODEL, "device": device}


@app.get("/api/documents")
def list_documents():
    return store.documents()


@app.post("/api/upload")
def upload(file: UploadFile):
    """Save the file, then load → chunk → embed it into the vector store."""
    name = (file.filename or "").replace("/", "_").replace("\\", "_").strip()
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED))}")
    data = file.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"File is larger than {MAX_UPLOAD_MB} MB")

    DOCS_DIR.mkdir(exist_ok=True)
    path = DOCS_DIR / name
    path.write_bytes(data)
    chunks = store.add_file(path)
    if chunks == 0:
        raise HTTPException(400, "No text found in this file (is it a scanned PDF?)")
    return {"name": name, "chunks": chunks}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    store.remove_file(name)
    (DOCS_DIR / name).unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/api/search")
def search(q: Question):
    """Only the RETRIEVE step: which chunks match the question?"""
    return store.search(q.question, q.top_k)


@app.post("/api/ask")
def ask(q: Question):
    """RETRIEVE + GENERATE, streamed.

    The first line of the response is JSON with the sources;
    everything after it is the answer text, a few words at a time.
    """
    sources = store.search(q.question, q.top_k)

    def body():
        yield json.dumps({"sources": sources}) + "\n"
        if not sources:
            yield "No documents yet. Upload a file on the left first."
            return
        yield from answerer.stream(q.question, sources)

    return StreamingResponse(body(), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT} in your browser")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
