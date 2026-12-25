"""The second page. How well the app does on the test questions. It only reads saved files, so it's quick."""

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

EVAL = Path(__file__).parents[1] / "eval"
RESULTS = EVAL / "results"
REPO = "https://github.com/avishkar-rawal/research-paper-rag/blob/main"


def load_questions(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def load_answers(name):
    """The LLM's marks, with the mistakes found in the second check put right."""
    rows = pd.read_json(RESULTS / f"{name}.jsonl", lines=True).set_index("id")
    rows = rows.astype({"correct": object, "supported": object})  # refused answers have no marks
    for fix in second_check:
        if fix["setup"] == name:
            for column, value in fix["change"].items():
                rows.loc[fix["id"], column] = value
    return rows


def bar(label, right, total, key=False):
    """A bar with its label above it, so long labels still fit on a phone."""
    share = right / total
    st.markdown(
        f'<div class="bar{" key" if key else ""}"><p><span>{html.escape(label)}</span>'
        f'<b>{right} of {total} ({share:.0%})</b></p>'
        f'<div class="track"><div style="width: {share:.1%}"></div></div></div>',
        unsafe_allow_html=True,
    )


def place(row):
    """Turn a reciprocal rank back into a position. 0.333 means the third chunk."""
    return f"Ranked #{round(1 / row.reciprocal_rank)}" if row.found else "Not found"


def verdict(row):
    if row.refused:
        return "Gave up"
    return "Correct" if row.correct else "Wrong"


log = pd.read_csv(RESULTS / "search_log.csv").set_index("id")
start, final, new = (log[log["setup"] == name] for name in ("start", "final", "new"))
new_questions = load_questions("new_questions.json")
second_check = load_questions("second_check.json")
answers = {name: load_answers(name) for name in ("start", "final", "new")}

st.title("How well does it work?")
st.write("I chose the setup using a first set of questions, then tested it once on new ones (a held-out test set). The new questions are the fairer test.")

st.header("Did the search find the right chunk?")
st.write("The LLM reads the five chunks (short pieces of the papers) that the search ranks highest. "
         "These bars show how often the right one was among them (hit rate@5).")
bar("First setup, first set of questions", int(start["found"].sum()), len(start))
bar("Final setup, same questions", int(final["found"].sum()), len(final))
bar("Final setup, new questions", int(new["found"].sum()), len(new), key=True)
st.caption("There are only 12 new questions, so each one is worth 8 percentage points.")

st.header("Were the written answers right?")


def answer_scores(name):
    rows = answers[name]
    can, cannot = rows[rows["answerable"]], rows[~rows["answerable"]]
    written = can[~can["refused"]]
    return [
        f"{int(written['correct'].sum())} of {len(can)}",
        f"{int(can['refused'].sum())} of {len(can)}",
        f"{int(written['supported'].sum())} of {len(written)}",
        f"{int(cannot['refused'].sum())} of {len(cannot)}",
    ]


st.table(pd.DataFrame(
    {"First setup": answer_scores("start"), "Final setup": answer_scores("final"),
     "Final setup, new questions": answer_scores("new")},
    index=["Correct answers", "Gave up when the answer was there", "Every claim backed by the chunks (faithfulness)",
           "Said it doesn't know when it should"],
))
st.caption(f"Marked with LLM-as-a-judge, then checked again. [The {len(second_check)} corrections are on GitHub]({REPO}/eval/second_check.json).")

st.header("Every new question")


def result(q):
    row = answers["new"].loc[q["id"]]
    if q["answerable"]:
        return verdict(row)
    return "Rightly refused" if row.refused else "Should have refused"


st.table(pd.DataFrame({
    "Answer": [result(q) for q in new_questions],
    "Right chunk": [place(new.loc[q["id"]]) if q["answerable"] else "Not in the papers" for q in new_questions],
}, index=[q["question"] for q in new_questions]))
st.caption("Ranked #1 is the best. Not found means the right chunk wasn't in the five that the LLM reads. "
           f"[The full answers are on GitHub]({REPO}/eval/results/new.jsonl).")

st.header("The setups I compared")
st.write("How often each one found the right chunk, on the same 25 questions (an ablation study). Semantic search matches meaning, "
         "keyword search matches words, and hybrid search combines the two.")
setups = pd.read_csv(RESULTS / "search.csv")
ways = {"meaning": "Semantic search", "words": "Keyword search (BM25)", "hybrid": "Hybrid search",
        "meaning + rerank": "Semantic search + reranking", "hybrid + rerank": "Hybrid search + reranking"}
for s in setups.itertuples():
    label = f"{ways[s.search]}, {s.chunk_size:,}-character chunks" + (" with paper titles" if s.titles else "")
    bar(label, s.found_in_top_5, s.questions, key=s.search == "hybrid + rerank")
