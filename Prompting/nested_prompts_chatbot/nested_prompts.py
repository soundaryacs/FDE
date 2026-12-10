"""Nested prompts with LangChain ChatPromptTemplate.

"Nested" here means two things:

1. Nested TEMPLATES: small prompt pieces are joined with "+" into one bigger prompt.
       persona_prompt + rules_prompt + history + question  ->  assistant_prompt

2. Nested CHAINS: the answer of one prompt becomes an input ({variable}) of the next prompt.
       question -> [improve_prompt] -> better question -> [answer_prompt] -> answer -> [summary_prompt] -> summary

Try it in the terminal:   python nested_prompts.py
Or use the chatbot UI:    python chat_app.py   (then open http://localhost:8091)
"""

import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# The .env file with GROQ_API_KEY sits in the Prompting folder, one level up.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

model = init_chat_model("qwen/qwen3.8-27b", model_provider="groq")


def clean(text: str) -> str:
    """Remove a <think>...</think> section if the model adds one."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


parser = StrOutputParser()  # turns the model's message into a plain string


# ---------------------------------------------------------------------------
# PART 1: Nested templates - build one prompt from small reusable pieces
# ---------------------------------------------------------------------------

# Piece 1: who the bot is
persona_prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is {bot_name}. Your role: {role}."),
])

# Piece 2: how the bot must answer
rules_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer style: {style}. Keep the answer under {max_words} words."),
])

# Piece 3: the conversation so far + the new question
conversation_prompt = ChatPromptTemplate.from_messages([
    MessagesPlaceholder("history"),  # earlier human/ai messages go here
    ("human", "{question}"),
])

# Join the pieces: one prompt that contains all three
assistant_prompt = persona_prompt + rules_prompt + conversation_prompt
assistant_chain = assistant_prompt | model | parser

# Ready-made choices shown in the UI
ROLES = {
    "AWS Cloud Architect": "Arya",
    "Python Trainer": "Pyra",
    "DevOps Interviewer": "Devi",
    "Career Counsellor for IT freshers": "Kiran",
}
STYLES = {
    "Simple English for a beginner": "simple English for a beginner, with one real-life example",
    "Bullet points": "short bullet points only",
    "Step by step": "numbered steps",
    "JSON": 'valid JSON only, with keys "answer" and "example"',
}


# ---------------------------------------------------------------------------
# PART 2: Nested chains - the output of one prompt feeds the next prompt
# ---------------------------------------------------------------------------

# Step 1: rewrite the user's question so it is clear and complete
improve_prompt = ChatPromptTemplate.from_messages([
    ("system", "You rewrite questions to be clear and specific. Return only the rewritten question."),
    ("human", "Rewrite this question for a {level} learner: {question}"),
])

# Step 2: answer the improved question (uses step 1's output as {better_question})
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a patient technical trainer teaching a {level} learner. Answer in under 150 words."),
    ("human", "{better_question}"),
])

# Step 3: summarise step 2's answer (uses step 2's output as {answer})
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You summarise explanations."),
    ("human", "Summarise this in exactly 2 lines:\n\n{answer}"),
])

improve_chain = improve_prompt | model | parser
answer_chain = answer_prompt | model | parser
summary_chain = summary_prompt | model | parser


def run_nested_chain(question: str, level: str = "beginner") -> dict:
    """Run the 3 prompts one after another and return every step's output."""
    better_question = clean(improve_chain.invoke({"question": question, "level": level}))
    answer = clean(answer_chain.invoke({"better_question": better_question, "level": level}))
    summary = clean(summary_chain.invoke({"answer": answer}))
    return {"better_question": better_question, "answer": answer, "summary": summary}


if __name__ == "__main__":
    print("=== Part 1: nested templates ===")
    values = {
        "role": "AWS Cloud Architect",
        "bot_name": "Arya",
        "style": STYLES["Bullet points"],
        "max_words": 60,
        "history": [],
        "question": "What is Amazon S3?",
    }
    # See the final prompt that the pieces produce
    for message in assistant_prompt.invoke(values).to_messages():
        print(f"[{message.type}] {message.content}")
    print("\nAnswer:\n", clean(assistant_chain.invoke(values)))

    print("\n=== Part 2: nested chains ===")
    for step, text in run_nested_chain("docker why use").items():
        print(f"\n--- {step} ---\n{text}")
