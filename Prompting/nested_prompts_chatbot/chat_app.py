"""Chatbot UI for the nested prompts in nested_prompts.py.

Run:   python chat_app.py
Open:  http://localhost:8091

How it fits together:
    chat.html (browser)  --POST /api/chat----->  this file (FastAPI)  -->  nested_prompts.py  -->  Groq model
                         --POST /api/nested--->
                         <--JSON (answer + the prompt that was sent)--
"""

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from nested_prompts import ROLES, STYLES, assistant_chain, assistant_prompt, clean, run_nested_chain

PORT = 8091
HERE = Path(__file__).parent

app = FastAPI()


class ChatRequest(BaseModel):
    role: str
    style: str
    question: str
    history: list[list[str]] = []  # [["human", "..."], ["ai", "..."], ...]


class NestedRequest(BaseModel):
    question: str
    level: str = "beginner"


def error_response(err: Exception) -> JSONResponse:
    message = str(err)
    if "rate_limit" in message or "429" in message:
        message = "Groq rate limit reached (free tier). Wait about a minute and try again."
    return JSONResponse({"error": message}, status_code=500)


# 1. Serve the web page and the dropdown choices.
@app.get("/")
def home():
    return FileResponse(HERE / "chat.html")


@app.get("/api/options")
def options():
    return {"roles": list(ROLES), "styles": list(STYLES)}


# 2. Mode 1 - nested templates: persona + rules + history + question.
@app.post("/api/chat")
def chat(req: ChatRequest):
    values = {
        "role": req.role,
        "bot_name": ROLES.get(req.role, "Assistant"),
        "style": STYLES.get(req.style, req.style),
        "max_words": 120,
        "history": [tuple(m) for m in req.history],
        "question": req.question,
    }
    # The full prompt the pieces produce, so students can see what the model receives
    sent = [{"role": m.type, "content": m.content} for m in assistant_prompt.invoke(values).to_messages()]
    try:
        answer = clean(assistant_chain.invoke(values))
    except Exception as err:
        return error_response(err)
    return {"answer": answer, "prompt": sent}


# 3. Mode 2 - nested chains: improve question -> answer -> summary.
@app.post("/api/nested")
def nested(req: NestedRequest):
    try:
        return run_nested_chain(req.question, req.level)
    except Exception as err:
        return error_response(err)


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT} in your browser")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
