# Local AI Studio

One web app for everyday AI work: **chat, documents, speech-to-text and image generation**. Local models run on your Mac and **work offline**. When you're online, you can also pick bigger, faster **Groq** models from the same menu.

| Tab | What you can do | Local model (offline) | Online option (Groq) |
|---|---|---|---|
| 💬 **Chat** | Ask questions, write and fix code, Dockerfiles, Kubernetes YAML, CI pipelines; attach or paste screenshots, diagrams and designs | Qwen3.5-4B (best), Qwen3.5-0.8B (fast). Both can read images | GPT-OSS-120B, GPT-OSS-20B, Qwen3.8-27B (text only) |
| 📄 **Documents** | Upload PDFs, logs, YAML, Terraform, runbooks; ask questions and get answers with sources | all-MiniLM-L6-v2 finds the passages; the chat model writes the answer | Any Groq chat model can write the answer |
| 🎙️ **Speech** | Record or upload meetings and voice notes; transcribe in English, Hindi, Telugu, Tamil and more; translate to English; summarize into action items | Whisper large-v3-turbo | Whisper large-v3-turbo |
| 🖼️ **Images** | Generate illustrations, mock-up ideas, icons and banners from a text prompt | SD-Turbo (512×512) | — |

Chat has four **assistant roles**: General, Developer, DevOps engineer and Designer. Each is a system prompt in `personas.py` that you can edit.

## How it works

```
                       ┌──────────────────────── app.py (FastAPI) ────────────────────────┐
 static/index.html ──▶ │ /api/chat ─────────┐                                             │
  (the web page)       │ /api/documents/ask ┼─▶ engines.stream_chat ─┬─▶ local Qwen3.5 (GPU)│
                       │                    │      ▲ rag.py finds    └─▶ Groq API (online) │
                       │ /api/speech ───────┼─▶ engines.transcribe ──┬─▶ local Whisper      │
                       │                    │                        └─▶ Groq Whisper      │
                       │ /api/image ────────┴─▶ engines.generate_image ─▶ local SD-Turbo   │
                       └──────────────────────────────────────────────────────────────────┘
```

- Models load the **first time you use them** (the first answer takes longer).
- To save memory, the app keeps up to **11 GB** of models loaded at once. Using another model first unloads the one used least recently. You can change the limit with `MEMORY_BUDGET_GB=8` in `.env`.
- The page converts any recording or audio file to 16 kHz WAV **in the browser**, so you don't need ffmpeg.

## Files

| File | What it does |
|---|---|
| `app.py` | Web server and all API endpoints. Swagger docs at `/docs` |
| `engines.py` | Loads and runs models: chat (local + Groq), Whisper, SD-Turbo; memory manager |
| `rag.py` | Document search: load → chunk → embed → retrieve |
| `models.py` | **The list of models.** Add, remove or swap models here |
| `personas.py` | The assistant roles (system prompts) and example questions |
| `static/index.html` | The web page (no internet needed, no external libraries) |
| `download_models.py` | Downloads all local models once (~15 GB) |
| `.env` | Your `GROQ_API_KEY` (never committed to git) |
| `data/` | Created at runtime: uploaded documents, search index, generated images (not in git) |

## Setup (once, while online)

```bash
pip install "transformers[torch,serving]" sentence-transformers pypdf diffusers torchvision python-dotenv
cd "/Users/soundarya/FDE/FDE Course by Naresh IT/Oct 2026/FDE/GEN-AI/hugging-face/local_ai_studio"
python3 download_models.py
```

For Groq, put your key in `.env` in this folder:

```
GROQ_API_KEY=gsk_...
```

## Run

```bash
cd "/Users/soundarya/FDE/FDE Course by Naresh IT/Oct 2026/FDE/GEN-AI/hugging-face/local_ai_studio"
python3 app.py
```

Wait until you see `Uvicorn running on http://127.0.0.1:8092`, then open http://localhost:8092. Press `Ctrl+C` to stop.

The top bar shows **Online · Groq ready** or **Offline · local models**. When you're offline, Groq models are greyed out and everything else keeps working.

If you see `address already in use`, the app is already running in another terminal window. Stop it there with `Ctrl+C`, or run `lsof -i :8092`.

## Tips

- **Screenshots:** in Chat, press ⌘V to paste a screenshot, or drag one in. Ask "What's wrong with this error?" or "Review this UI".
- **Dictation:** the 🎤 button in Chat turns your voice into the message text.
- **Meetings:** Speech tab → record → **Summarize + action items**, or **Save to documents** to search it later.
- **Private files:** keep a local model selected in the Documents tab. With a Groq model, the matching passages are sent to Groq.
- **Speed:** the 0.8B model answers fastest but makes more mistakes; the 4B model is better for code and DevOps. Groq models are the strongest but need internet.
- **Memory:** close apps you don't need. Each local model needs RAM while loaded (4B ≈ 9 GB).

## Adding a model

Add an entry to `CATALOG` in `models.py`, run `python3 download_models.py`, and restart the app. Local chat models must be ones that Transformers can load with `AutoModelForImageTextToText` (for example other Qwen3.5 or Qwen3-VL sizes). Groq models only need the model ID from the Groq console.

## Licences

Qwen3.5 (Apache 2.0), Whisper (MIT), all-MiniLM-L6-v2 (Apache 2.0). SD-Turbo is released by Stability AI as a research model: fine for learning and personal projects; for commercial use, see https://stability.ai/license.
