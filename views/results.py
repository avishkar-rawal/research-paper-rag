"""The second page. How well the app does on the test questions. It only reads saved files, so it's quick."""

import html
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

EVAL = Path(__file__).parents[1] / "eval"
RESULTS = EVAL / "results"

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
    """Turn a reciprocal rank back into a position. 0.333 means the third passage."""
    return f"Ranked #{round(1 / row.reciprocal_rank)}" if row.found else "Not found"


def verdict(row):
    if row.refused:
        return "Gave up"
    return "Correct" if row.correct else "Wrong"


def change(fix):
    """Say what the second check decided."""
    (column, value), = fix["change"].items()
    return f"changed to {'' if value else 'not '}{'correct' if column == 'correct' else 'fully backed'}"


log = pd.read_csv(RESULTS / "search_log.csv").set_index("id")
start, final, new = (log[log["setup"] == name] for name in ("start", "final", "new"))
old_questions, new_questions = load_questions("questions.json"), load_questions("new_questions.json")
second_check = load_questions("second_check.json")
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
st.caption("An answer can be correct and still include a detail that the passages don't back up.")
with st.expander("How the answers were marked"):
    written = sum(int((rows["answerable"] & ~rows["refused"]).sum()) for rows in answers.values())
    st.write("Every answer got a yes or no on two things. Is it correct, and is every claim in it backed by the passages? "
             "An LLM that didn't write the answers decided first. Then an AI assistant read each answer again next to "
             "its passages and corrected the decisions that were wrong. The table shows the numbers after both checks.")
    st.write(f"The second check corrected {len(second_check)} of the {written * 2} decisions, two for each of the "
             f"{written} answers. Here is each one, with the reason.")
    names = {"start": "first setup", "final": "final setup", "new": "final setup, new questions"}
    asked = {q["id"]: q["question"] for q in old_questions + new_questions}
    for fix in second_check:
        st.markdown(f"- **{asked[fix['id']]}** ({names[fix['setup']]}, {change(fix)}) {fix['reason']}")

st.header("Every new question")
st.write("Twelve of these have an answer in the papers, and the app got nine right. All three misses began in the search. The right passage wasn't in the five that the LLM reads, "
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
        st.markdown(f"**The app's answer**\n\n{html.escape(said).replace('$', '&#36;')}")
        if q["answerable"]:
            st.markdown(f"**The correct answer**\n\n{q['reference']}")
            st.markdown(f"**Where the right passage came**\n\n{place(new.loc[q['id']])}")
        else:
            st.markdown("The papers don't answer this, so refusing is right.")
        for fix in second_check:
            if (fix["setup"], fix["id"]) == ("new", q["id"]):
                st.markdown(f"**Why it isn't fully backed by the passages**\n\n{fix['reason']}")

st.header("The setups I compared")
st.write("Each setup was tested on the same 25 questions. I changed the passage size first, then added paper titles, "
         "then tried different ways of searching.")
setups = pd.read_csv(RESULTS / "search.csv")
ways = {"meaning": "By meaning", "words": "By words", "hybrid": "Both",
        "meaning + rerank": "By meaning, then reranked", "hybrid + rerank": "Both, then reranked"}
for s in setups.itertuples():
    label = f"{ways[s.search]}, {s.chunk_size:,} characters" + (", with titles" if s.titles else "")
    bar(label, s.found_in_top_5, s.questions, key=s.search == "hybrid + rerank")

st.header("Where the right passage came, for the first set")
st.write("These are the questions I used to choose the setup, so this compares the first setup with the final one. "
         "It shows where the right passage came among the five that the LLM reads. Ranked #1 is the best. "
         "Not found means it wasn't in the five, so the LLM never saw it.")
st.table(pd.DataFrame({
    "First setup": [place(r) for r in start.itertuples()],
    "Final setup": [place(r) for r in final.itertuples()],
}, index=[q["question"] for q in old_questions if q["answerable"]]))
