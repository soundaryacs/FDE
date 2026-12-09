"""Local AI Studio: chat, documents (RAG), speech-to-text and image generation in one app.

Run:    python3 app.py
Open:   http://localhost:8092
Swagger API docs: http://localhost:8092/docs

Local models work offline. Groq models need internet and a GROQ_API_KEY in .env.
"""

import os
from pathlib import Path

# Use only models already on disk, so the app never waits on the internet.
# (Run download_models.py once while online.) Must be set before importing Hugging Face libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv  # noqa: E402

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

import json  # noqa: E402
import time  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import engines  # noqa: E402
import rag  # noqa: E402
from models import CATALOG, DEFAULT_CHAT  # noqa: E402
from personas import PERSONAS  # noqa: E402

PORT = 8092
MAX_UPLOAD_MB = 25
OUTPUTS = HERE / "data" / "images"
OUTPUTS.mkdir(parents=True, exist_ok=True)

store = rag.VectorStore()
app = FastAPI(title="Local AI Studio", description="Chat, documents, speech and images with local and Groq models.")
app.mount("/images", StaticFiles(directory=OUTPUTS), name="images")


# ---------------------------------------------------------------- status
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/status")
def status():
    """Which models exist, which are downloaded/loaded, and whether Groq is usable."""
    online = engines.groq_online()
    has_key = bool(engines.groq_key())
    models = []
    for key, m in CATALOG.items():
        if m["provider"] == "local":
            ready = engines.is_downloaded(key)
            note = "" if ready else "not downloaded"
        else:
            ready = online and has_key
            note = "" if ready else ("no GROQ_API_KEY" if not has_key else "offline")
        models.append({"key": key, "label": m["label"], "kind": m["kind"], "provider": m["provider"],
                       "vision": m.get("vision", False), "ready": ready, "note": note})
    return {
        "device": engines.DEVICE, "online": online, "groq_key": has_key, "default_chat": DEFAULT_CHAT,
        "loaded": engines.manager.names(), "models": models,
        "personas": {k: {kk: v[kk] for kk in ("label", "icon", "examples")} for k, v in PERSONAS.items()},
    }


# ---------------------------------------------------------------- chat
class ChatMessage(BaseModel):
    role: str
    content: str
    images: list[str] = []  # data URLs (base64) of attached images


class ChatRequest(BaseModel):
    model: str = DEFAULT_CHAT
    persona: str = "general"
    messages: list[ChatMessage]
    max_new_tokens: int = 1024


@app.post("/api/chat")
def chat(req: ChatRequest):
    """Streams the reply as plain text."""
    system = PERSONAS.get(req.persona, PERSONAS["general"])["prompt"]
    msgs = [m.model_dump() for m in req.messages]
    return StreamingResponse(engines.stream_chat(req.model, msgs, system, req.max_new_tokens),
                             media_type="text/plain; charset=utf-8")


# ---------------------------------------------------------------- documents (RAG)
@app.get("/api/documents")
def list_documents():
    return store.documents()


@app.post("/api/documents")
def upload_document(file: UploadFile):
    name = Path(file.filename or "").name.strip()
    if Path(name).suffix.lower() not in rag.SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Use: {', '.join(sorted(rag.SUPPORTED))}")
    data = file.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"File is larger than {MAX_UPLOAD_MB} MB")
    rag.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = rag.DOCS_DIR / name
    path.write_bytes(data)
    chunks = store.add_file(path)
    if chunks == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "No text found in this file (is it a scanned PDF?)")
    return {"name": name, "chunks": chunks}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    store.remove_file(name)
    (rag.DOCS_DIR / Path(name).name).unlink(missing_ok=True)
    return {"deleted": name}


class AskRequest(BaseModel):
    question: str
    model: str = DEFAULT_CHAT
    source: str | None = None  # limit to one document; None = all documents
    top_k: int = rag.TOP_K


@app.post("/api/documents/ask")
def ask_documents(req: AskRequest):
    """First line: JSON with the sources. After that: the answer text, streamed."""
    sources = store.search(req.question, req.top_k, req.source)

    def body():
        yield json.dumps({"sources": sources}) + "\n"
        if not sources:
            yield "No documents yet. Upload a file first."
            return
        msgs = [{"role": "user", "content": rag.build_question(req.question, sources)}]
        yield from engines.stream_chat(req.model, msgs, rag.SYSTEM_PROMPT, 600, sample=False)

    return StreamingResponse(body(), media_type="text/plain; charset=utf-8")


# ---------------------------------------------------------------- speech to text
@app.post("/api/speech")
def speech(file: UploadFile, engine: str = Form("whisper-turbo"), language: str = Form(""),
           translate: bool = Form(False)):
    """Upload 16-bit WAV audio (the web page converts recordings and other formats for you)."""
    if CATALOG.get(engine, {}).get("kind") != "speech":
        raise HTTPException(400, f"Unknown speech engine: {engine}")
    data = file.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"Audio is larger than {MAX_UPLOAD_MB} MB")
    try:
        return engines.transcribe(engine, data, language, translate)
    except Exception as e:
        raise HTTPException(500, str(e))


# ---------------------------------------------------------------- image generation
class ImageRequest(BaseModel):
    prompt: str
    steps: int = 2
    seed: int | None = None


@app.post("/api/image")
def image(req: ImageRequest):
    if not req.prompt.strip():
        raise HTTPException(400, "Write a prompt first")
    try:
        img, seed, seconds = engines.generate_image(req.prompt, req.steps, req.seed)
    except Exception as e:
        raise HTTPException(500, str(e))
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    img.save(OUTPUTS / name)
    (OUTPUTS / f"{name}.txt").write_text(req.prompt)
    return {"url": f"/images/{name}", "seed": seed, "seconds": seconds}


@app.get("/api/images")
def list_images():
    files = sorted(OUTPUTS.glob("*.png"), reverse=True)[:40]
    return [{"url": f"/images/{f.name}", "prompt": (f.with_suffix(".png.txt").read_text()
             if f.with_suffix(".png.txt").exists() else "")} for f in files]


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT} in your browser")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
