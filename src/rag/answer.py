"""Step 3: give the best chunks to a language model and ask for an answer with citations."""

import os
import re

from dotenv import load_dotenv
from groq import Groq

from .load import ROOT
from .questions import split_question

load_dotenv(ROOT / ".env")

ANSWER_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"
NOT_FOUND = "I couldn't find this in the papers."
DAY_USED_UP = ("Today's free answers are used up. You can still see the chunks that match "
               "your question, or try one of the examples.")

PROMPT = """Answer the question using only the numbered passages from research papers below.
Keep it to 2 to 4 plain sentences. After each fact, cite its passage like [1] or [2][3].
If the passages don't contain the answer, reply with exactly: {not_found}

Passages:
{passages}

Question: {question}"""

# For a message with several questions. Without this, one missing answer made the model give up on all of them
PARTS_PROMPT = """Answer each question below using only the numbered passages from research papers.
Give each question its own short paragraph of 1 to 3 plain sentences, starting with its number. Don't repeat the question. After each fact, cite its passage like [1] or [2][3].
If the passages don't answer one of the questions, say in its paragraph that you couldn't find that part in the papers, and still answer the others.
If they don't answer any of the questions, reply with exactly: {not_found}

Passages:
{passages}

Questions:
{question}"""


def client(retries=5):
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Add GROQ_API_KEY to the .env file first.")
    return Groq(max_retries=retries)  # each retry waits for the per-minute limit to pass


def build_prompt(question, chunks):
    passages = "\n\n".join(
        f"[{n}] ({c['title']}, page {c['page']}) {c['text']}" for n, c in enumerate(chunks, 1)
    )
    parts = split_question(question)
    if len(parts) == 1:
        return PROMPT.format(not_found=NOT_FOUND, passages=passages, question=question)
    numbered = "\n".join(f"{n}. {part}?" for n, part in enumerate(parts, 1))
    return PARTS_PROMPT.format(not_found=NOT_FOUND, passages=passages, question=numbered)


def stream_answer(question, chunks, retries=5):
    """Yield the answer piece by piece as the model writes it."""
    stream = client(retries).chat.completions.create(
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


def limit_message(error):
    """Groq says in the error whether the per-minute or the daily limit was reached."""
    if "per day" in str(error).lower():
        return DAY_USED_UP
    return "Too many questions at once. Try again in a minute."


def cited(text):
    """Which passage numbers the answer points to. The model sometimes writes 【1】."""
    return sorted({int(n) for n in re.findall(r"[\[【](\d+)", text)})


def refused(text):
    """An answer with citations isn't a refusal, even if one part of it is missing."""
    return "couldn't find this in the papers" in text.replace("’", "'").lower() and not cited(text)
