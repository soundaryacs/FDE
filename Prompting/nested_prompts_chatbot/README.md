# Nested Prompts Chatbot

A localhost chatbot that shows **nested prompts** with LangChain `ChatPromptTemplate` and a Groq model.

## Files

| File | What it does |
|---|---|
| `nested_prompts.py` | The prompts. Run it on its own to see the examples in the terminal. |
| `chat_app.py` | FastAPI server that connects the web page to the prompts. |
| `chat.html` | The chatbot page. |

## Run

```bash
cd Prompting/nested_prompts_chatbot
python chat_app.py
```

Open http://localhost:8091

The Groq API key is read from `Prompting/.env` (`GROQ_API_KEY=...`).

## The two kinds of nesting

**1. Nested templates (tab 1).** Small templates are joined with `+` into one prompt:

```python
assistant_prompt = persona_prompt + rules_prompt + conversation_prompt
```

- `persona_prompt`: who the bot is (role and name)
- `rules_prompt`: how to answer (style and word limit)
- `conversation_prompt`: `MessagesPlaceholder("history")` plus the new question, so the bot remembers the chat

The right-hand panel shows the final prompt that is sent to the model.

**2. Nested chains (tab 2).** The answer of one prompt becomes a `{variable}` in the next:

```
question -> improve_prompt -> {better_question} -> answer_prompt -> {answer} -> summary_prompt -> summary
```

This makes 3 model calls per question.

## Note

The Groq free tier allows about 1000 output tokens per minute. If you see a rate-limit message, wait a minute and try again.
