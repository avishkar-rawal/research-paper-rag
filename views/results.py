"""The second page. How well the app does on the test questions. It only reads saved files, so it's quick."""

import html
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

EVAL = Path(__file__).parents[1] / "eval"
RESULTS = EVAL / "results"

# Two answers the marking model passed, but shouldn't have
TOO_KIND = {
    33: "The conclusion is right, but it compares two averages from different tables. The marking model missed this.",
    37: "It uses a result about maths questions to answer a question about answer order. "
        "The marking model said this answer was backed by the passages.",
}


def load_questions(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def load_answers(name):
    rows = pd.read_json(RESULTS / f"{name}.jsonl", lines=True)
    return rows.set_index("id")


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
    """Turn a reciprocal rank back into a position. 0.333 means the third passage."""
    return f"Ranked #{round(1 / row.reciprocal_rank)}" if row.found else "Not found"


def verdict(row):
    if row.refused:
        return "Gave up"
    return "Correct" if row.correct else "Wrong"


log = pd.read_csv(RESULTS / "search_log.csv").set_index("id")
start, final, new = (log[log["setup"] == name] for name in ("start", "final", "new"))
old_questions, new_questions = load_questions("questions.json"), load_questions("new_questions.json")
answers = {name: load_answers(name) for name in ("start", "final", "new")}

st.title("How well does it work?")
st.write("I tested the app on questions with known answers and checked how often it got them right. "
         "The first set helped me choose the best setup. The second set was written after the setup was finished, "
         "so it's the fairer test.")

st.header("Did the search find the right passage?")
st.write("The search passes five passages to the LLM. If the right one isn't among them, the answer will probably be wrong.")
bar("First setup, first set of questions", int(start["found"].sum()), len(start))
bar("Final setup, same questions", int(final["found"].sum()), len(final))
bar("Final setup, new questions", int(new["found"].sum()), len(new), key=True)
st.caption("The first two bars use the same 25 questions, so the only difference between them is the setup. "
           "There are only 12 new questions, so each one is worth 8 percentage points.")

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
    index=["Correct answers", "Gave up when the answer was there", "Every claim backed by the passages",
           "Said it doesn't know when it should"],
))
st.caption("A different LLM from the one writing the answers did the marking. It was too kind to two of the new answers. "
           "Reading them again, 8 of 11 were fully backed by the passages, not 10.")

st.header("What went wrong on the new questions")
st.write("All three misses began in the search. The right passage wasn't in the five that the LLM reads, "
         "so it gave up once and answered wrongly twice. In one case the right passage was third until the reranker "
         "moved it down to seventh. I haven't changed the setup since, because these questions would no longer be a fair test.")

for q in new_questions:
    row = answers["new"].loc[q["id"]]
    if q["answerable"]:
        result = verdict(row)
    else:
        result = "Rightly refused" if row.refused else "Should have refused"
    icon = ":material/check:" if result in ("Correct", "Rightly refused") else ":material/close:"
    with st.expander(f"{q['question']} **{result}**", icon=icon):
        said = re.sub(r"\s*[\[【]\d+[\]】]", "", row.answer)  # the passages aren't listed here, so drop [1]
        st.markdown(f"**The app said**\n\n{html.escape(said).replace('$', '&#36;')}")
        if q["answerable"]:
            st.markdown(f"**The correct answer**\n\n{q['reference']}")
        else:
            st.markdown("The papers don't answer this, so refusing is right.")
        if q["id"] in TOO_KIND:
            st.markdown(f"**On a second reading**\n\n{TOO_KIND[q['id']]}")

st.header("The setups I compared")
st.write("Each setup was tested on the same 25 questions. I changed the passage size first, then added paper titles, "
         "then tried different ways of searching.")
setups = pd.read_csv(RESULTS / "search.csv")
ways = {"meaning": "By meaning", "words": "By words", "hybrid": "Both",
        "meaning + rerank": "By meaning, then reranked", "hybrid + rerank": "Both, then reranked"}
for s in setups.itertuples():
    label = f"{ways[s.search]}, {s.chunk_size:,} characters" + (", with titles" if s.titles else "")
    bar(label, s.found_in_top_5, s.questions, key=s.search == "hybrid + rerank")

st.header("Every question in the first set")
st.write("This shows where the right passage came among the five that the LLM reads. Ranked #1 is the best. "
         "Not found means it wasn't in the five, so the LLM never saw it.")
st.table(pd.DataFrame({
    "First setup": [place(r) for r in start.itertuples()],
    "Final setup": [place(r) for r in final.itertuples()],
}, index=[q["question"] for q in old_questions if q["answerable"]]))
