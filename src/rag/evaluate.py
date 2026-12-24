"""Step 4: measure how well it works.

Searching is tested on this computer, as often as we like.
Answers use Groq's free limits, so they run a few questions at a time and save as they go:

    uv run python -m rag.evaluate search
    uv run python -m rag.evaluate log
    uv run python -m rag.evaluate multi
    uv run python -m rag.evaluate final --batch 5
    uv run python -m rag.evaluate new --batch 5
"""

import argparse
import json
import re
import time

import pandas as pd
from groq import RateLimitError

from .answer import answer, client, refused
from .load import ROOT
from .questions import split_question
from .store import BEST, Store

QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
# Written after the setup was final and never used to choose anything, so they are the fairest test
NEW_QUESTIONS = json.loads((ROOT / "eval" / "new_questions.json").read_text(encoding="utf-8"))
RESULTS = ROOT / "eval" / "results"

# Not the model that writes the answers, so it isn't marking its own homework
JUDGE_MODEL = "qwen/qwen3.8-27b"

# The setups whose answers we send to Groq
SETUPS = {
    "start": {"chunk_size": 1000, "titles": False, "mode": "meaning", "rerank": False},
    "final": BEST,
    "new": BEST,  # the same setup, on the new questions
}

JUDGE_PROMPT = """You are checking an answer to a question about research papers.

Question: {question}
Correct answer: {reference}

Passages the answer was based on:
{passages}

Answer to check: {answer}

Reply with JSON only:
{{"correct": true if the answer agrees with the correct answer on the main point,
 "supported": true if every claim in the answer is backed by the passages,
 "reason": "one short sentence"}}"""


# ---------- searching ----------

def simplify(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def is_right(chunk, question):
    """A chunk is right if it comes from the right paper and contains one of the evidence phrases."""
    if chunk["paper"] != question["paper"]:
        return False
    text = simplify(chunk["text"])
    return any(simplify(phrase) in text for phrase in question["evidence"])


def reciprocal_rank(flags):
    """1 if the first result is right, 1/2 if the second is, and so on."""
    return next((1 / n for n, right in enumerate(flags, 1) if right), 0)


def score_search(store, mode, rerank, k=5, questions=QUESTIONS):
    rows = []
    for q in questions:
        if not q["answerable"]:
            continue
        top, shortlist = store.search(q["question"], mode, rerank, k)
        flags = [is_right(c, q) for c in top]
        rows.append({
            "id": q["id"],
            "theme": q["theme"],
            "found": any(flags),
            "reciprocal_rank": reciprocal_rank(flags),
            "in_shortlist": any(is_right(c, q) for c in shortlist),
        })
    return pd.DataFrame(rows)


def compare_search():
    """Pick the chunk size, then try titles, then the way of searching. One change at a time."""
    rows = []

    def add(size, titles, mode, rerank):
        store = Store(size, titles)
        store.search("warm up", mode, rerank)  # so loading the models isn't timed
        start = time.perf_counter()
        scores = score_search(store, mode, rerank)
        rows.append({
            "chunk_size": size,
            "titles": titles,
            "search": mode + (" + rerank" if rerank else ""),
            "found_in_top_5": int(scores["found"].sum()),
            "questions": len(scores),
            "mrr": round(float(scores["reciprocal_rank"].mean()), 3),
            "found_in_shortlist": int(scores["in_shortlist"].sum()),
            "seconds_per_question": round((time.perf_counter() - start) / len(scores), 2),
        })
        print(rows[-1])

    def best():
        return max(rows, key=lambda r: (r["found_in_top_5"], r["mrr"]))

    for size in (500, 1000, 1500):
        add(size, False, "meaning", False)
    size = best()["chunk_size"]
    add(size, True, "meaning", False)
    titles = best()["titles"]
    for mode, rerank in [("words", False), ("hybrid", False), ("meaning", True), ("hybrid", True)]:
        add(size, titles, mode, rerank)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "search.csv", index=False)
    return table


def log_search():
    """Save how each setup did on every single question, not just the totals."""
    tables = []
    for name, setup in SETUPS.items():
        store = Store(setup["chunk_size"], setup["titles"])
        questions = NEW_QUESTIONS if name == "new" else QUESTIONS
        scores = score_search(store, setup["mode"], setup["rerank"], questions=questions)
        scores.insert(0, "setup", name)
        tables.append(scores)
    table = pd.concat(tables).round(3)
    table.to_csv(RESULTS / "search_log.csv", index=False)
    return table


def compare_multi():
    """Ask two or three test questions in one message. Does each one still get its right chunk?"""
    store = Store(BEST["chunk_size"], BEST["titles"])
    how = BEST["mode"], BEST["rerank"]
    single = [q for q in QUESTIONS if q["answerable"] and len(split_question(q["question"])) == 1]
    # Questions far apart in the list are about different papers
    messages = [(single[i], single[i + 12]) for i in range(12)]
    messages += [(single[i], single[i + 8], single[i + 16]) for i in range(8)]

    rows = []
    for asked in messages:
        message = " ".join(q["question"] for q in asked)
        whole, _ = store.search(message, *how, k=3 * len(asked))
        split, _ = store.search_parts(message, *how)
        for q in asked:
            rows.append({
                "questions_in_message": len(asked),
                "one_search": any(is_right(c, q) for c in whole[:5]),
                "one_search_more_chunks": any(is_right(c, q) for c in whole),  # as many as the split gets
                "split": any(is_right(c, q) for c in split),
            })
    rows = pd.DataFrame(rows)
    table = rows.groupby("questions_in_message").sum()
    table["questions"] = rows.groupby("questions_in_message").size()
    table.to_csv(RESULTS / "multi.csv")
    print(table)
    return table


# ---------- answers ----------

def pending(questions, path):
    """Questions that don't have a saved result yet."""
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()}
    return [q for q in questions if q["id"] not in done]


def judge(q, text, chunks):
    passages = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, 1))
    reply = client().chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=q["question"], reference=q["reference"], passages=passages, answer=text)}],
        temperature=0,
        max_completion_tokens=500,
        reasoning_effort="none",
        response_format={"type": "json_object"},
    )
    return json.loads(reply.choices[0].message.content)


def run_answers(name, batch=5):
    """Answer and judge the next few questions, saving each one straight away."""
    setup = SETUPS[name]
    questions = NEW_QUESTIONS if name == "new" else QUESTIONS
    path = RESULTS / f"{name}.jsonl"
    todo = pending(questions, path)
    store = Store(setup["chunk_size"], setup["titles"])

    for q in todo[:batch]:
        chunks, _ = store.search(q["question"], setup["mode"], setup["rerank"])
        try:
            text = answer(q["question"], chunks)
            row = {"id": q["id"], "answerable": q["answerable"], "refused": refused(text), "answer": text}
            # Nothing to judge when it refused, or should have
            if q["answerable"] and not row["refused"]:
                row.update(judge(q, text, chunks))
        except RateLimitError:
            print("Groq's free limit is used up for now. Run this again later to continue.")
            break
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"question {q['id']:>2} saved")

    print(f"{name}: {len(questions) - len(pending(questions, path))} of {len(questions)} done")


def load_marks(name):
    """The judge's marks, with the mistakes found in the second check put right."""
    rows = pd.read_json(RESULTS / f"{name}.jsonl", lines=True).set_index("id")
    rows = rows.astype({"correct": object, "supported": object})  # refused answers have no marks
    for fix in json.loads((ROOT / "eval" / "second_check.json").read_text(encoding="utf-8")):
        if fix["setup"] == name:
            for column, value in fix["change"].items():
                rows.loc[fix["id"], column] = value
    return rows


def summarise(name):
    rows = load_marks(name)
    can, cannot = rows[rows["answerable"]], rows[~rows["answerable"]]
    judged = can[~can["refused"]]
    return {
        "setup": name,
        "correct answers": f"{int(judged['correct'].sum())} of {len(can)}",
        "gave up too early": f"{int(can['refused'].sum())} of {len(can)}",
        "fully backed by the passages": f"{int(judged['supported'].sum())} of {len(judged)}",
        "rightly said it doesn't know": f"{int(cannot['refused'].sum())} of {len(cannot)}",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("setup", choices=["search", "log", "multi", *SETUPS])
    parser.add_argument("--batch", type=int, default=5)
    args = parser.parse_args()
    if args.setup == "search":
        compare_search()
    elif args.setup == "log":
        log_search()
    elif args.setup == "multi":
        compare_multi()
    else:
        run_answers(args.setup, args.batch)
