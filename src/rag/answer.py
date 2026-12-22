"""Step 3: give the best chunks to a language model and ask for an answer with citations."""

import os
import re

from dotenv import load_dotenv
from groq import Groq

from .load import ROOT

load_dotenv(ROOT / ".env")

ANSWER_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"
NOT_FOUND = "I couldn't find this in the papers."

PROMPT = """Answer the question using only the numbered passages from research papers below.
Keep it to 2 to 4 plain sentences. After each fact, cite its passage like [1] or [2][3].
If the passages don't contain the answer, reply with exactly: {not_found}

Passages:
{passages}

Question: {question}"""


def client():
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Add GROQ_API_KEY to the .env file first.")
    return Groq(max_retries=5)  # waits and retries when we hit the per-minute limit


def build_prompt(question, chunks):
    passages = "\n\n".join(
        f"[{n}] ({c['title']}, page {c['page']}) {c['text']}" for n, c in enumerate(chunks, 1)
    )
    return PROMPT.format(not_found=NOT_FOUND, passages=passages, question=question)


def stream_answer(question, chunks):
    """Yield the answer piece by piece as the model writes it."""
    stream = client().chat.completions.create(
        model=ANSWER_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        temperature=0,
        max_completion_tokens=1500,
        reasoning_effort="low",
        stream=True,
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def answer(question, chunks):
    return "".join(stream_answer(question, chunks)).strip()


def cited(text):
    """Which passage numbers the answer points to. The model sometimes writes 【1】."""
    return sorted({int(n) for n in re.findall(r"[\[【](\d+)", text)})


def refused(text):
    return "couldn't find this in the papers" in text.replace("’", "'").lower()
