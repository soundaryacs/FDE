"""Chat UI for a local model.

Run:   python chat_app.py
Open:  http://localhost:8090

How it fits together:
    chat.html (browser)  --POST /api/chat-->  this file (FastAPI)  -->  Qwen3-0.6B (Transformers)
                         <--text, word by word--
"""

from pathlib import Path
from threading import Lock, Thread

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_NAME = "Qwen/Qwen3-0.6B"
PORT = 8090
HERE = Path(__file__).parent

# 1. Load the model once, when the app starts (same model as local_transformers_qwen.ipynb).
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Loading {MODEL_NAME} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype="auto").to(device)
generate_lock = Lock()  # the model answers one request at a time

app = FastAPI()


class ChatRequest(BaseModel):
    messages: list[dict]  # [{"role": "user", "content": "..."}, {"role": "assistant", ...}, ...]
    max_new_tokens: int = 512


# 2. Serve the web page.
@app.get("/")
def home():
    return FileResponse(HERE / "chat.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": device}


# 3. Receive the conversation, generate a reply, and stream it back piece by piece.
@app.post("/api/chat")
def chat(req: ChatRequest):
    inputs = tokenizer.apply_chat_template(
        req.messages,
        add_generation_prompt=True,
        enable_thinking=False,  # Qwen3 option: answer directly, no <think> section
        return_tensors="pt",
        return_dict=True,
    ).to(device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    def run_generation():
        with generate_lock:
            model.generate(**inputs, streamer=streamer, max_new_tokens=req.max_new_tokens)

    # generate() runs in a background thread; the streamer hands us text as it is produced.
    Thread(target=run_generation).start()
    return StreamingResponse(streamer, media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT} in your browser")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
