# LLM Calling – Setup & Reference Guide

This guide explains how to run [practice.ipynb](practice.ipynb). The notebook calls Large Language Models (LLMs) from Python in three ways:

1. **Without an SDK**: plain HTTP requests with `requests`
2. **With the OpenAI SDK**, pointed at Groq (Groq accepts OpenAI-style requests)
3. **With each provider's own SDK**: `groq`, `google-genai`, `anthropic`

---

## 1. Quick start (checklist)

1. Install the Python packages (Section 3).
2. Create a **Groq** API key and a **Gemini** API key (Section 5).
3. Put both keys in `LLM-calling/.env` (Section 6).
4. Open `practice.ipynb` in VS Code, pick the **base** (Python 3) kernel, **Restart** the kernel, then run the cells from top to bottom.

---

## 2. Prerequisites

| Item | What we use |
|---|---|
| Python | Python 3.14 (Miniconda `base` environment) |
| Editor | VS Code with the **Python** and **Jupyter** extensions |
| Notebook kernel | `base` (shown at the top right of the notebook) |

Check your Python and pip versions:

```bash
python --version
pip --version
```

---

## 3. Dependencies

| Package | Why it is needed | Used in |
|---|---|---|
| `requests` | Sends raw HTTP requests (the "without SDK" method) | Groq raw HTTP cell |
| `python-dotenv` | Loads API keys from the `.env` file into environment variables | All cells |
| `openai` | OpenAI SDK; works with Groq by changing `base_url` | Groq via OpenAI SDK |
| `groq` | Groq's own SDK | Groq SDK cell |
| `google-genai` | Google's Gemini SDK | Gemini cells |
| `anthropic` | Anthropic's Claude SDK (optional, needs a paid key) | Claude cell |
| `ipykernel` / `jupyter` | Runs `.ipynb` notebooks | VS Code notebook |

### Install everything with one command

```bash
pip install requests python-dotenv openai groq google-genai anthropic ipykernel
```

You can also run the `%pip install ...` cells inside the notebook. `%pip` installs into the same Python environment the notebook kernel uses.

### Versions tested (December 2026)

| Package | Version |
|---|---|
| openai | 3.63.0 |
| groq | 1.7.0 |
| google-genai | 3.7.0 |
| requests | 2.34.2 |
| ipykernel | 6.31.0 |

---

## 4. Models

### Open-weight vs closed-weight

- **Open-weight models**: the model files are public, so many companies can host them. Example: `openai/gpt-oss-20b` hosted on **Groq**.
- **Closed-weight models**: only the company that made the model can run it. Examples: **Gemini** (Google) and **Claude** (Anthropic).

### Models used in the notebook

| Provider | Model | Type | Free? | Status when tested |
|---|---|---|---|---|
| Groq | `openai/gpt-oss-120b` | Open-weight | ✅ Free tier | ✅ Works |
| Groq | `openai/gpt-oss-20b` | Open-weight | ✅ Free tier | ✅ Works |
| Gemini | `gemini-3.5-flash-lite` | Closed | ✅ Free tier | ✅ Works (recommended) |
| Gemini | `gemini-3.5-flash` | Closed | ✅ Free tier | ⚠️ Often `503 high demand` |
| Gemini | `gemini-2.5-flash`, `gemini-2.5-flash-lite` | Closed | — | ❌ `404 no longer available` |
| Claude | `claude-opus-5-5` (or cheaper `claude-haiku-5-5`) | Closed | ❌ Paid only | Needs Anthropic credits |

To see every Gemini model your key can list:

```python
for model in client.models.list():
    print(model.name)
```

> **Note:** `models.list()` also shows retired models. A model being in the list doesn't mean you can call it.

---

## 5. Creating API keys

### ⚠️ Groq is not Grok

| | **Groq** ✅ (what we use) | **Grok** ❌ (different company) |
|---|---|---|
| Website | **console.groq.com** (with a **q**) | grok.com / x.ai (with a **k**) |
| Company | Groq (fast hosting of open-weight models) | xAI |
| Free tier | Yes, no card needed | No, needs prepaid credits |
| Key starts with | `gsk_` | `xai-` |

If a site asks you to "add a payment method" before creating a key, you are probably on **Grok**, not **Groq**.

### 5.1 Groq API key (free)

1. Open **https://console.groq.com** and sign in with Google, GitHub or email.
2. Click **API Keys** in the left menu.
3. Click **Create API Key** and give it a name (for example `practice`).
4. **Copy the key right away.** It starts with `gsk_` and is shown only once.
5. Paste it into `.env` as `GROQ_API_KEY=...` (Section 6).

The free tier has per-minute and per-day limits. Going over them gives a `429` error; wait and retry. Check your limits under **Limits** in the Groq console.

### 5.2 Gemini API key (free tier)

1. Open **https://aistudio.google.com** and sign in with a Google account. A **personal Gmail** account works best.
2. Click **Get API key** in the left menu.
3. Click **Create API key**. If asked, choose **Create API key in new project**.
4. Copy the key.
5. Paste it into `.env` as `GEMINI_API_KEY=...` (Section 6).

You don't need billing for practice. Free-tier models can sometimes be busy or limited (see Troubleshooting).

### 5.3 Claude API key (optional, paid)

1. Open **https://console.anthropic.com** and sign up.
2. Add credits under **Billing**. The API has no free tier, and it is billed separately from a Claude.ai subscription.
3. Go to **API Keys**, click **Create Key**, and copy it.
4. Paste it into `.env` as `ANTHROPIC_API_KEY=...`.

---

## 6. Storing keys safely (`.env` + `.gitignore`)

Create a file named `.env` **in the same folder as the notebook** (`LLM-calling/.env`):

```
GROQ_API_KEY=gsk_your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
ANTHROPIC_API_KEY=your_claude_key_here
```

Rules:
- One key per line, in the format `NAME=value`.
- No quotes and no spaces around `=`.
- **Save the file** (Cmd+S on Mac, Ctrl+S on Windows).

### Never commit `.env`

The repo root has a `.gitignore` containing:

```
.env
```

This stops git from uploading your keys to GitHub. Before every push, check that `.env` is **not** listed by `git status`.

### Loading the keys in Python

```python
import os
from dotenv import load_dotenv

load_dotenv(override=True)          # read .env into environment variables
api_key = os.getenv("GROQ_API_KEY")  # read one key
```

> **Why `override=True`?** Without it, `load_dotenv()` keeps a key that is already loaded. If you change a key in `.env`, the notebook would keep using the **old** key until you restart the kernel. `override=True` always reads the latest value from `.env`.

---

## 7. How each integration works

### 7.1 Groq without an SDK (raw HTTP with `requests`)

This method does each step by hand: build the URL, add the auth header, prepare the JSON body, send the request, and handle the response and errors.

```python
import requests, os
from dotenv import load_dotenv

load_dotenv(override=True)
api_key = os.getenv("GROQ_API_KEY")

url = "https://api.groq.com/openai/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}
data = {
    "model": "openai/gpt-oss-120b",
    "messages": [{"role": "user", "content": "What is AWS in two lines?"}],
}

response = requests.post(url, headers=headers, json=data)
result = response.json()

if response.status_code == 200:
    print(result["choices"][0]["message"]["content"])
else:
    print("Error", response.status_code, ":", result.get("error", {}).get("message"))
```

### 7.2 Groq with the OpenAI SDK

Groq accepts OpenAI-style requests, so the OpenAI SDK works if you change `base_url` to Groq's address.

```python
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv(override=True)
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",   # send requests to Groq, not OpenAI
)

response = client.responses.create(
    model="openai/gpt-oss-20b",
    input="Explain AWS in two lines",
)
print(response.output_text)
```

### 7.3 Groq with the Groq SDK

```python
from groq import Groq
import os                      # needed for os.getenv
from dotenv import load_dotenv

load_dotenv(override=True)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

chat_completion = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Explain the importance of fast language models in two lines"}],
)
print(chat_completion.choices[0].message.content)
```

> In the notebook, this cell uses `os` without `import os`. It only works if an earlier cell already imported it. Add `import os` at the top so the cell also runs on its own.

### 7.4 Gemini with the `google-genai` SDK

```python
from google import genai
from dotenv import load_dotenv
import os

load_dotenv(override=True)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Explain how AI works in a few words",
)
print(interaction.output_text)
```

### 7.5 Claude with the `anthropic` SDK (optional, paid)

```python
import anthropic, os
from dotenv import load_dotenv

load_dotenv(override=True)
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

response = client.messages.create(
    model="claude-opus-5-5",          # or "claude-haiku-5-5" (cheaper)
    max_tokens=16000,
    messages=[{"role": "user", "content": "Explain AWS in two lines"}],
)

if response.stop_reason == "refusal":
    print("Claude declined this request.")
else:
    for block in response.content:   # the reply is a list of blocks
        if block.type == "text":
            print(block.text)
```

The cell in the notebook also turns on automatic fallback (`client.beta.messages.create` with `betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"`). If Claude declines a request for safety reasons, the API retries it on another Claude model.

### 7.6 Comparing the response formats

| Method | How to read the answer |
|---|---|
| Raw HTTP (Groq) | `result["choices"][0]["message"]["content"]` |
| OpenAI SDK, Responses API | `response.output_text` |
| Groq SDK, Chat Completions | `chat_completion.choices[0].message.content` |
| Gemini SDK | `interaction.output_text` |
| Claude SDK | loop over `response.content`, print `block.text` for blocks with `block.type == "text"` |

---

## 8. Troubleshooting

| Error / symptom | Cause | Fix |
|---|---|---|
| `KeyError: 'choices'` (raw HTTP cell) | The API returned an **error** instead of an answer, usually a bad key | Print `response.status_code` and `result["error"]` to see why (the notebook cell now does this) |
| `401 Invalid API Key` (Groq) | Wrong key, or a key from a different site (for example **Grok** instead of **Groq**) | Create a new key at console.groq.com; it must start with `gsk_` |
| Still `401` after fixing `.env` | The kernel still has the old key in memory | Use `load_dotenv(override=True)`, or **Restart** the kernel |
| "Add a payment method to create API keys" | You're on **grok.com** (xAI), not Groq | Go to **console.groq.com** |
| `429 Too Many Requests` | Free-tier rate limit reached | Wait a minute and retry |
| `503 … currently experiencing high demand` (Gemini) | Google's servers are busy for that model | Retry later, or switch to `gemini-3.5-flash-lite` |
| `403 The Gemini API free tier is not available for this project` | Google temporarily blocked free use for that project, or the account doesn't qualify (work/school accounts) | Wait and retry; if it continues, create a key in a **new project** or with a **personal Gmail** account |
| `404 This model … is no longer available` | The model is retired (for example `gemini-2.5-flash`) | Use a current model such as `gemini-3.5-flash-lite` |
| `ModuleNotFoundError: No module named 'groq'` (or `openai`, `google`) | Package not installed in the kernel's environment | Run the `%pip install ...` cell, then restart the kernel |
| `NameError: name 'os' is not defined` | The cell uses `os` without importing it | Add `import os` at the top of the cell |
| Works on one computer but not another (for example Mac vs Windows) | `.env` isn't in git, so each computer needs its **own** `.env` | Create `LLM-calling/.env` with your keys on each computer |

---

## 9. Folder layout

```
GEN-AI/
├── .gitignore            # contains ".env" so keys are never committed
└── LLM-calling/
    ├── .env              # your API keys (local only, NOT in git)
    ├── practice.ipynb    # the practice notebook
    ├── local_transformers_qwen.ipynb  # run Qwen3-0.6B locally with Hugging Face Transformers (no API key)
    └── README.md         # this guide
```

---

## 10. Practice task

> Try calling an **open-weight model** through a provider **other than Groq**, for example Together AI, Fireworks, OpenRouter or Hugging Face Inference. Most of them accept OpenAI-style requests, so you can reuse the **OpenAI SDK** pattern from Section 7.2: change only `base_url`, the API key and the model name.
