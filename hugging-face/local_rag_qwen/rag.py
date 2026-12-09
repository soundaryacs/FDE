"""RAG (Retrieval-Augmented Generation) over your own documents, 100% local.

The 4 steps:
    1. LOAD      read a PDF / TXT / MD file into text (keeping page numbers)
    2. CHUNK     split the text into small overlapping pieces
    3. EMBED     turn each chunk into a vector (a list of numbers that captures its meaning)
                 and save the vectors to disk = the "vector database"
    4. RETRIEVE + GENERATE
                 turn the question into a vector, find the most similar chunks,
                 and give ONLY those chunks to the LLM to write the answer

Used by both rag_walkthrough.ipynb and chat_app.py.
"""

import json
import re
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

HERE = Path(__file__).parent
DOCS_DIR = HERE / "documents"  # the original files you upload
STORE_DIR = HERE / "store"  # chunks.json + embeddings.npy (the vector database)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small (~90 MB), fast embedding model
LLM_MODEL = "Qwen/Qwen3-0.6B"  # try "Qwen/Qwen3-1.7B" for better answers (3.4 GB)

CHUNK_SIZE = 800  # characters per chunk
CHUNK_OVERLAP = 150  # characters shared between neighbouring chunks, so sentences aren't cut in half
TOP_K = 4  # how many chunks to give the LLM per question
SUPPORTED = {".pdf", ".txt", ".md"}

device = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- 1. LOAD
def load_file(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text). Text files count as one page."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


# ---------------------------------------------------------------- 2. CHUNK
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into pieces of about `size` characters, breaking at spaces."""
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # don't cut a word in half
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)  # start the next chunk on a whole word
        if space != -1:
            start = space + 1
    return [c for c in chunks if c]


# ---------------------------------------------------------------- 3. EMBED + STORE
class VectorStore:
    """A tiny vector database: a list of chunks plus a matrix of their embeddings."""

    def __init__(self):
        print(f"Loading embedding model {EMBED_MODEL}...")
        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        self.chunks: list[dict] = []  # {"text", "source", "page"}
        self.vectors = np.zeros((0, self.embedder.get_embedding_dimension()), dtype=np.float32)
        self.lock = Lock()
        self.load()

    def embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True makes every vector length 1,
        # so a simple dot product equals cosine similarity.
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def add_file(self, path: Path) -> int:
        """Load, chunk and embed one file. Returns the number of chunks added."""
        self.remove_file(path.name)  # re-uploading a file replaces its old chunks
        new_chunks = [
            {"text": piece, "source": path.name, "page": page}
            for page, text in load_file(path)
            for piece in chunk_text(text)
        ]
        if not new_chunks:
            return 0
        new_vectors = self.embed([c["text"] for c in new_chunks])
        with self.lock:
            self.chunks += new_chunks
            self.vectors = np.vstack([self.vectors, new_vectors])
            self.save()
        return len(new_chunks)

    def remove_file(self, name: str) -> None:
        with self.lock:
            keep = [i for i, c in enumerate(self.chunks) if c["source"] != name]
            if len(keep) != len(self.chunks):
                self.chunks = [self.chunks[i] for i in keep]
                self.vectors = self.vectors[keep]
                self.save()

    def documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        return [{"name": n, "chunks": k} for n, k in sorted(counts.items())]

    # ------------------------------------------------------------ 4a. RETRIEVE
    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        """Return the k chunks most similar to the question, best first."""
        if not self.chunks:
            return []
        q = self.embed([question])[0]
        with self.lock:
            scores = self.vectors @ q  # cosine similarity with every chunk
            best = np.argsort(-scores)[:k]
            return [{**self.chunks[i], "score": float(scores[i])} for i in best]

    def save(self) -> None:
        STORE_DIR.mkdir(exist_ok=True)
        (STORE_DIR / "chunks.json").write_text(json.dumps(self.chunks, indent=1))
        np.save(STORE_DIR / "embeddings.npy", self.vectors)

    def load(self) -> None:
        if (STORE_DIR / "chunks.json").exists():
            self.chunks = json.loads((STORE_DIR / "chunks.json").read_text())
            self.vectors = np.load(STORE_DIR / "embeddings.npy")
            print(f"Loaded {len(self.chunks)} chunks from {STORE_DIR.name}/")


# ---------------------------------------------------------------- 4b. GENERATE
SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages below. "
    "Cite the passages you use like [1] or [2]. "
    "If the answer is not in the passages, say: \"I couldn't find that in the documents.\" "
    "Keep answers short and clear."
)


class Answerer:
    """Loads the LLM and writes answers grounded in retrieved chunks."""

    def __init__(self):
        print(f"Loading LLM {LLM_MODEL} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype="auto").to(device)
        self.lock = Lock()  # one answer at a time

    @staticmethod
    def build_messages(question: str, sources: list[dict]) -> list[dict]:
        context = "\n\n".join(
            f"[{i}] (from {s['source']}, page {s['page']})\n{s['text']}" for i, s in enumerate(sources, 1)
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context passages:\n\n{context}\n\nQuestion: {question}"},
        ]

    def stream(self, question: str, sources: list[dict], max_new_tokens: int = 400):
        """Yield the answer piece by piece."""
        from threading import Thread

        inputs = self.tokenizer.apply_chat_template(
            self.build_messages(question, sources),
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 option: answer directly
            return_tensors="pt",
            return_dict=True,
        ).to(device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        def run():
            with self.lock:
                self.model.generate(**inputs, streamer=streamer, max_new_tokens=max_new_tokens, do_sample=False)

        Thread(target=run).start()
        yield from streamer

    def answer(self, question: str, sources: list[dict], max_new_tokens: int = 400) -> str:
        return "".join(self.stream(question, sources, max_new_tokens))
