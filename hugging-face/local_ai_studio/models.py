"""The list of models the studio can use. Add or swap models here."""

# "files" limits the download to what the app needs (skips duplicate weight formats).
CATALOG = {
    # ---------- chat (also understands images) ----------
    "qwen3.5-4b": {
        "provider": "local", "kind": "chat", "repo": "Qwen/Qwen3.5-4B", "size_gb": 9.3,
        "label": "Qwen3.5-4B · best local", "vision": True,
    },
    "qwen3.5-0.8b": {
        "provider": "local", "kind": "chat", "repo": "Qwen/Qwen3.5-0.8B", "size_gb": 1.7,
        "label": "Qwen3.5-0.8B · fast local", "vision": True,
    },
    "groq:openai/gpt-oss-120b": {
        "provider": "groq", "kind": "chat", "repo": "openai/gpt-oss-120b",
        "label": "GPT-OSS-120B · Groq (online)", "vision": False,
    },
    "groq:openai/gpt-oss-20b": {
        "provider": "groq", "kind": "chat", "repo": "openai/gpt-oss-20b",
        "label": "GPT-OSS-20B · Groq (online)", "vision": False,
    },
    "groq:qwen/qwen3.8-27b": {
        "provider": "groq", "kind": "chat", "repo": "qwen/qwen3.8-27b",
        "label": "Qwen3.8-27B · Groq (online)", "vision": False,
    },
    # ---------- speech to text ----------
    "whisper-turbo": {
        "provider": "local", "kind": "speech", "repo": "openai/whisper-large-v3-turbo", "size_gb": 1.6,
        "label": "Whisper large-v3-turbo · local",
        "files": ["*.json", "*.txt", "model.safetensors"],
    },
    "groq:whisper-large-v3-turbo": {
        "provider": "groq", "kind": "speech", "repo": "whisper-large-v3-turbo",
        "label": "Whisper large-v3-turbo · Groq (online)",
    },
    # ---------- text to image ----------
    "sd-turbo": {
        "provider": "local", "kind": "image", "repo": "stabilityai/sd-turbo", "size_gb": 2.6,
        "label": "SD-Turbo · local",
        "files": ["model_index.json", "*/*.json", "*/*.txt", "*/*fp16.safetensors"],
    },
    # ---------- document search (RAG) ----------
    "minilm": {
        "provider": "local", "kind": "embed", "repo": "sentence-transformers/all-MiniLM-L6-v2", "size_gb": 0.1,
        "label": "all-MiniLM-L6-v2 · local",
    },
}

DEFAULT_CHAT = "qwen3.5-4b"
EMBED_MODEL = "minilm"
