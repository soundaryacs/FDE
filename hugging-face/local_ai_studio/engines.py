"""Loads the models and runs them: chat (local or Groq), speech-to-text and image generation.

Big models are loaded the first time they are used, and the least recently used one is
unloaded when memory gets tight, so everything fits on a 24 GB Mac.
"""

import base64
import gc
import io
import json
import os
import queue
import time
from collections import OrderedDict
from threading import Lock, Thread

import numpy as np
import requests
import torch
from PIL import Image

from models import CATALOG

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# Max GB of local models kept loaded at the same time. 11 GB fits the 4B chat model + Whisper on a 24 GB Mac
# with VS Code and a browser open; loading another model first unloads the least recently used one.
MEMORY_BUDGET_GB = float(os.environ.get("MEMORY_BUDGET_GB", 11))
GROQ_URL = "https://api.groq.com/openai/v1"

gpu_lock = Lock()  # the GPU runs one job at a time; other requests wait their turn


# ====================================================================== model manager
class ModelManager:
    def __init__(self, budget_gb: float):
        self.budget = budget_gb
        self.loaded: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def get(self, key: str, loader):
        """Return a loaded model, loading it (and unloading old ones) if needed. Call inside gpu_lock."""
        if key in self.loaded:
            self.loaded.move_to_end(key)
            return self.loaded[key][0]
        size = CATALOG[key].get("size_gb", 1)
        while self.loaded and sum(s for _, s in self.loaded.values()) + size > self.budget:
            old, _ = self.loaded.popitem(last=False)
            print(f"[models] unloading {old} to free memory")
            gc.collect()
            if DEVICE == "mps":
                torch.mps.empty_cache()
        print(f"[models] loading {key} ...")
        t = time.time()
        obj = loader()
        print(f"[models] {key} ready in {time.time() - t:.1f}s")
        self.loaded[key] = (obj, size)
        return obj

    def names(self) -> list[str]:
        return list(self.loaded)


manager = ModelManager(MEMORY_BUDGET_GB)


def is_downloaded(key: str) -> bool:
    from huggingface_hub import snapshot_download

    m = CATALOG[key]
    try:
        snapshot_download(m["repo"], allow_patterns=m.get("files"), local_files_only=True)
        return True
    except Exception:
        return False


def groq_key() -> str | None:
    return os.environ.get("GROQ_API_KEY") or None


_online_cache = {"t": 0.0, "ok": False}


def groq_online() -> bool:
    """True if api.groq.com is reachable (checked at most every 30 s)."""
    if time.time() - _online_cache["t"] > 30:
        try:
            requests.head(GROQ_URL, timeout=2)
            _online_cache["ok"] = True
        except requests.RequestException:
            _online_cache["ok"] = False
        _online_cache["t"] = time.time()
    return _online_cache["ok"]


def data_url_to_image(url: str) -> Image.Image:
    b64 = url.split(",", 1)[1] if "," in url else url
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    img.thumbnail((1280, 1280))  # big screenshots are shrunk to keep it fast
    return img


# ====================================================================== chat
def _load_chat(key: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    repo = CATALOG[key]["repo"]
    processor = AutoProcessor.from_pretrained(repo)
    model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16).to(DEVICE)
    return model, processor


def _stream_local(key: str, messages: list[dict], system: str, max_new_tokens: int, sample: bool):
    from transformers import TextIteratorStreamer

    out: queue.Queue = queue.Queue()

    def work():
        try:
            with gpu_lock:
                model, processor = manager.get(key, lambda: _load_chat(key))
                msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
                for m in messages:
                    content = [{"type": "image", "image": data_url_to_image(u)} for u in m.get("images", [])]
                    content.append({"type": "text", "text": m["content"]})
                    msgs.append({"role": m["role"], "content": content})
                inputs = processor.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                    return_tensors="pt", enable_thinking=False,
                ).to(DEVICE)
                streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
                kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_new_tokens)
                if sample:  # Qwen's recommended settings for normal chat
                    kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
                else:  # deterministic: best for answering from documents
                    kwargs.update(do_sample=False)
                errors = []

                def generate():
                    try:
                        model.generate(**kwargs)
                    except Exception as e:  # make sure the streamer still finishes
                        errors.append(e)
                        streamer.text_queue.put(streamer.stop_signal)

                t = Thread(target=generate)
                t.start()
                for text in streamer:
                    out.put(text)
                t.join()
                if errors:
                    raise errors[0]
        except Exception as e:
            out.put(f"\n\n⚠️ Error: {e}")
        finally:
            out.put(None)

    Thread(target=work, daemon=True).start()
    while (item := out.get()) is not None:
        yield item


def _stream_groq(model: str, messages: list[dict], system: str, max_new_tokens: int, sample: bool):
    key = groq_key()
    if not key:
        yield "⚠️ No GROQ_API_KEY found. Add it to the .env file in this folder, or choose a local model."
        return
    if any(m.get("images") for m in messages):
        yield "⚠️ This Groq model can't read images. Choose a local Qwen3.5 model for images."
        return
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    body = {"model": model, "messages": msgs, "stream": True, "max_completion_tokens": max_new_tokens,
            "temperature": 0.7 if sample else 0.0}
    try:
        with requests.post(f"{GROQ_URL}/chat/completions", json=body, stream=True, timeout=(5, 120),
                           headers={"Authorization": f"Bearer {key}"}) as r:
            if r.status_code != 200:
                yield f"⚠️ Groq error {r.status_code}: {r.text[:300]}"
                return
            r.encoding = "utf-8"
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or [{}]
                text = choices[0].get("delta", {}).get("content")
                if text:
                    yield text
    except requests.ConnectionError:
        yield "⚠️ Can't reach Groq: you seem to be offline. Choose a local model to keep working offline."
    except requests.RequestException as e:
        yield f"⚠️ Groq request failed: {e}"


def stream_chat(model_key: str, messages: list[dict], system: str = "", max_new_tokens: int = 1024, sample: bool = True):
    m = CATALOG.get(model_key)
    if not m or m["kind"] != "chat":
        yield f"⚠️ Unknown chat model: {model_key}"
        return
    if m["provider"] == "groq":
        yield from _stream_groq(m["repo"], messages, system, max_new_tokens, sample)
    else:
        yield from _stream_local(model_key, messages[-12:], system, max_new_tokens, sample)  # keep the last 12 turns


# ====================================================================== speech to text
def _load_whisper(key: str):
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model=CATALOG[key]["repo"], dtype=torch.float16, device=DEVICE)


def wav_to_array(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("Expected 16-bit WAV audio")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def transcribe(engine_key: str, wav_bytes: bytes, language: str = "", translate: bool = False) -> dict:
    """wav_bytes: 16-bit WAV (the web page converts any recording or file to 16 kHz mono WAV)."""
    m = CATALOG[engine_key]
    t = time.time()
    if m["provider"] == "groq":
        key = groq_key()
        if not key:
            raise RuntimeError("No GROQ_API_KEY found. Choose the local Whisper model.")
        # Groq only offers translation with whisper-large-v3
        endpoint, model = ("translations", "whisper-large-v3") if translate else ("transcriptions", m["repo"])
        data = {"model": model, "response_format": "json"}
        if language and not translate:
            data["language"] = language
        try:
            r = requests.post(f"{GROQ_URL}/audio/{endpoint}", headers={"Authorization": f"Bearer {key}"},
                              data=data, files={"file": ("audio.wav", wav_bytes, "audio/wav")}, timeout=(5, 300))
        except requests.ConnectionError:
            raise RuntimeError("Can't reach Groq: you seem to be offline. Choose the local Whisper model.")
        if r.status_code != 200:
            raise RuntimeError(f"Groq error {r.status_code}: {r.text[:300]}")
        text = r.json().get("text", "")
    else:
        audio, rate = wav_to_array(wav_bytes)
        generate_kwargs = {"task": "translate" if translate else "transcribe"}
        if language:
            generate_kwargs["language"] = language
        with gpu_lock:
            asr = manager.get(engine_key, lambda: _load_whisper(engine_key))
            result = asr({"raw": audio, "sampling_rate": rate}, chunk_length_s=30, batch_size=4,
                         generate_kwargs=generate_kwargs)
        text = result["text"]
    return {"text": text.strip(), "seconds": round(time.time() - t, 1), "engine": m["label"]}


# ====================================================================== text to image
def _load_sd(key: str):
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(CATALOG[key]["repo"], dtype=torch.float16, variant="fp16")
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(DEVICE)


def generate_image(prompt: str, steps: int = 2, seed: int | None = None, key: str = "sd-turbo") -> tuple[Image.Image, int, float]:
    seed = seed if seed is not None else int(time.time()) % 1_000_000
    t = time.time()
    with gpu_lock:
        pipe = manager.get(key, lambda: _load_sd(key))
        generator = torch.Generator("cpu").manual_seed(seed)
        image = pipe(prompt=prompt, num_inference_steps=max(1, min(steps, 4)), guidance_scale=0.0,
                     width=512, height=512, generator=generator).images[0]
    return image, seed, round(time.time() - t, 1)
