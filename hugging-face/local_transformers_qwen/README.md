# Local Qwen3-0.6B with Hugging Face Transformers

Runs the [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) model on your own Mac. No API key, no internet after the first download.

## Files

| File | What it does |
|---|---|
| `local_transformers_qwen.ipynb` | Notebook: load the model, ask questions, look at its layers and tokens |
| `chat_app.py` | Web server (FastAPI) that loads the model and answers chat requests |
| `chat.html` | The chat page that `chat_app.py` shows in the browser |

## Run the notebook

Open `local_transformers_qwen.ipynb` in VS Code, pick the **base (Python 3.14)** kernel, and run the cells from top to bottom.

## Run the chat UI

Run these two commands in Terminal:

```bash
cd "/Users/soundarya/FDE/FDE Course by Naresh IT/Oct 2026/FDE/GEN-AI/hugging-face/local_transformers_qwen"
python3 chat_app.py
```

Wait until you see `Uvicorn running on http://127.0.0.1:8090`, then open http://localhost:8090. Press `Ctrl+C` in the terminal to stop.

If you see `address already in use`, the app is already running in another terminal window. Stop it there with `Ctrl+C`, or run `lsof -i :8090` to find which program is using the port.

How it works:

```
chat.html (browser)  --POST /api/chat-->  chat_app.py (FastAPI)  -->  Qwen3-0.6B
                     <--reply, word by word--
```

## Requirements

```bash
pip install "transformers[torch,serving]"
```

The first run downloads the model (about 1.2 GB) into `~/.cache/huggingface/`.

## Trying another model

Copy this whole folder so this one stays unchanged:

```bash
cd hugging-face
cp -R local_transformers_qwen local_transformers_<new-model>
```

In the copy, change:
- `MODEL_NAME` in `chat_app.py`
- the model name in the notebook's "Load the model" cell
- `PORT` in `chat_app.py` (for example `8091`) if you want both chats running at the same time

Remove `enable_thinking=False` if the new model isn't Qwen3; other models don't use that option.
