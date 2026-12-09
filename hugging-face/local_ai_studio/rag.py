"""Document search (RAG): load → chunk → embed → store → retrieve.

The answer itself is written by whichever chat model you pick (local or Groq), in app.py.
"""

import json
import re
from pathlib import Path
from threading import Lock

import numpy as np
from pypdf import PdfReader

from models import CATALOG, EMBED_MODEL

HERE = Path(__file__).parent
DOCS_DIR = HERE / "data" / "documents"
STORE_DIR = HERE / "data" / "store"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 800, 150, 4
SUPPORTED = {".pdf", ".txt", ".md", ".log", ".yaml", ".yml", ".json", ".csv", ".py", ".sh", ".tf"}

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passages you use like [1] or [2]. "
    "If the answer is not in the passages, say: \"I couldn't find that in the documents.\" "
    "Keep answers short and clear."
)


def load_file(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text). Non-PDF files count as one page."""
    if path.suffix.lower() == ".pdf":
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages)]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)
        if space != -1:
            start = space + 1
    return [c for c in chunks if c]


class VectorStore:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        # The embedding model is tiny, so it runs on the CPU and leaves the GPU to the big models.
        self.embedder = SentenceTransformer(CATALOG[EMBED_MODEL]["repo"], device="cpu")
        self.chunks: list[dict] = []
        self.vectors = np.zeros((0, self.embedder.get_embedding_dimension()), dtype=np.float32)
        self.lock = Lock()
        if (STORE_DIR / "chunks.json").exists():
            self.chunks = json.loads((STORE_DIR / "chunks.json").read_text())
            self.vectors = np.load(STORE_DIR / "embeddings.npy")

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def add_file(self, path: Path) -> int:
        self.remove_file(path.name)
        new = [{"text": c, "source": path.name, "page": p} for p, t in load_file(path) for c in chunk_text(t)]
        if not new:
            return 0
        vecs = self.embed([c["text"] for c in new])
        with self.lock:
            self.chunks += new
            self.vectors = np.vstack([self.vectors, vecs])
            self._save()
        return len(new)

    def remove_file(self, name: str) -> None:
        with self.lock:
            keep = [i for i, c in enumerate(self.chunks) if c["source"] != name]
            if len(keep) != len(self.chunks):
                self.chunks = [self.chunks[i] for i in keep]
                self.vectors = self.vectors[keep]
                self._save()

    def documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        return [{"name": n, "chunks": k} for n, k in sorted(counts.items())]

    def search(self, question: str, k: int = TOP_K, source: str | None = None) -> list[dict]:
        """Top-k chunks for the question; `source` limits the search to one file."""
        if not self.chunks:
            return []
        q = self.embed([question])[0]
        with self.lock:
            scores = self.vectors @ q
            if source:
                scores = np.where([c["source"] == source for c in self.chunks], scores, -np.inf)
            best = [i for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]
            return [{**self.chunks[i], "score": float(scores[i])} for i in best]

    def _save(self) -> None:
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        (STORE_DIR / "chunks.json").write_text(json.dumps(self.chunks, indent=1))
        np.save(STORE_DIR / "embeddings.npy", self.vectors)


def build_question(question: str, sources: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] (from {s['source']}, page {s['page']})\n{s['text']}" for i, s in enumerate(sources, 1))
    return f"Context passages:\n\n{context}\n\nQuestion: {question}"
