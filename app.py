"""Ask the papers a question in the browser. Run with: uv run streamlit run app.py"""

import html
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

STYLE = """
<style>
.block-container { max-width: 1180px; padding-top: 3.5rem; }
h1 { color: #8C1D2F !important; font-weight: 700 !important; letter-spacing: -0.02em; font-size: clamp(2.4rem, 6vw, 4.2rem) !important; line-height: 1 !important; }
h2 { font-weight: 600 !important; letter-spacing: -0.01em; font-size: 1.5rem !important; }
mark { color: #222222; -webkit-box-decoration-break: clone; box-decoration-break: clone; padding: 0.05em 0.2em; border-radius: 0.2em 0.5em 0.3em 0.45em; }
mark.rag { background: #F2C14E; }
mark.vision { background: #8FB8E8; }
.answer { background: #F6F6F7; border-left: 4px solid #8C1D2F; padding: 1.6rem 1.8rem; font-size: 1.12rem; line-height: 1.7; }
.passage { line-height: 1.7; padding-bottom: 1rem; }
[data-testid="stPopoverButton"] [data-testid="stIconMaterial"] { font-size: 1.5rem; }
[data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }
[data-testid="stHorizontalBlock"]:has(> [data-testid="stElementContainer"] h2) { padding-top: 0.65rem; }
[class*="st-key-map"] [data-testid="stPlotlyChart"] { border: 1.5px solid #A3A3AD; border-radius: 4px; overflow: hidden; }
[data-testid="stCaptionContainer"] { opacity: 0.8 !important; }
[data-testid="stTextInput"] input { font-size: 1.15rem; padding: 0.8rem; }
</style>
"""

st.set_page_config(page_title="Research Paper Q&A with RAG", page_icon="🖍️", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

st.title("Research Paper Q&A with RAG")
st.markdown(
    'Hybrid search and a reranker find the right passages in 12 papers on <mark class="rag">RAG</mark> and '
    '<mark class="vision">computer vision</mark>. An LLM then writes the answer and cites the pages it used.',
    unsafe_allow_html=True,
)

# These are slow to load, so they come after the title is on the page
with st.spinner("Getting ready..."):
    from groq import APIError, RateLimitError
    from sklearn.manifold import TSNE

    from rag.answer import cited, limit_message, refused, stream_answer
    from rag.load import DATA, PAPERS
    from rag.store import BEST, Store, embedder

INK, PAPER = "#222222", "#FFFFFF"
MARKER = {"RAG": "#F2C14E", "Computer vision": "#8FB8E8"}
# Saved answers, so the examples work even when Groq's free limit is used up
EXAMPLES = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Opening the papers. The first time takes a few minutes...")
def load_store():
    return Store(BEST["chunk_size"], BEST["titles"])


@st.cache_data(show_spinner="Drawing the map...")
def map_positions(chunk_size):
    """Squash each 384-number embedding down to 2 numbers, keeping neighbours together."""
    saved = DATA / f"map_{chunk_size}.npz"
    if not saved.exists():
        stored = load_store().collection.get(include=["embeddings"])
        xy = TSNE(metric="cosine", init="pca", random_state=0).fit_transform(np.array(stored["embeddings"]))
        np.savez(saved, ids=stored["ids"], xy=xy)
    data = np.load(saved)
    return dict(zip(data["ids"].tolist(), data["xy"].tolist()))


def css_class(chunk):
    return "rag" if chunk["theme"] == "RAG" else "vision"


def show_answer(box, text, chunks):
    """Turn [1] into a highlighted source name."""
    def source(match):
        n = int(match.group(1))
        if not 1 <= n <= len(chunks):
            return ""
        c = chunks[n - 1]
        return f'<mark class="{css_class(c)}">{html.escape(c["title"])}, p. {c["page"]}</mark>'

    safe = html.escape(text).replace("$", "&#36;")
    safe = re.sub(r"\*|\\[()]", "", safe)  # drop bold and maths marks
    safe = re.sub(r"[\[【](\d+)[^\]】]*[\]】]", source, safe)
    safe = safe.replace("</mark><mark", "</mark> <mark")
    safe = re.sub(r"(<mark[^>]*>[^<]*</mark>)(\s*\1)+", r"\1", safe)  # same page cited twice in a row
    box.markdown(f'<div class="answer">{safe}</div>', unsafe_allow_html=True)


def show_passage(chunk, answer_text):
    """Show the passage with the sentence closest to the answer highlighted."""
    sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
    vectors = embedder().encode(sentences + [answer_text], normalize_embeddings=True)
    best = int(np.argmax(vectors[:-1] @ vectors[-1]))
    parts = [html.escape(s).replace("$", "&#36;") for s in sentences]
    parts[best] = f'<mark class="{css_class(chunk)}">{parts[best]}</mark>'
    st.markdown(f'<div class="passage">{" ".join(parts)}</div>', unsafe_allow_html=True)


def plain(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, dragmode=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'Source Serif 4', Georgia, serif", color=INK, size=13),
        hoverlabel=dict(bgcolor=PAPER, font_color=INK),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def paper_map(store, top=None, close_up=False):
    """Every passage is a dot. The passages used for the answer are joined to the question."""
    xy = map_positions(BEST["chunk_size"])
    fig = go.Figure()
    for theme, colour in MARKER.items():
        chunks = [c for c in store.chunks.values() if c["theme"] == theme]
        fig.add_scatter(
            x=[xy[c["id"]][0] for c in chunks], y=[xy[c["id"]][1] for c in chunks], mode="markers",
            marker=dict(color=colour, size=8, line=dict(color=INK, width=0.4)),
            text=[f"{c['title']}, page {c['page']}" for c in chunks], hoverinfo="text",
            customdata=[c["id"] for c in chunks],
        )
    if top:
        spots = np.array([xy[c["id"]] for c in top])
        x, y = np.median(spots, axis=0)
        for sx, sy in spots:
            fig.add_scatter(x=[x, sx], y=[y, sy], mode="lines", line=dict(color=INK, width=2), hoverinfo="skip")
        fig.add_scatter(
            x=spots[:, 0], y=spots[:, 1], mode="markers", hoverinfo="text",
            marker=dict(color=[MARKER[c["theme"]] for c in top], size=17, line=dict(color=INK, width=2.5)),
            text=[f"{c['title']}, page {c['page']}" for c in top], customdata=[c["id"] for c in top],
        )
        fig.add_scatter(x=[x], y=[y], mode="markers", hoverinfo="text", text=["Your question"],
                        marker=dict(color="#8C1D2F", size=20, symbol="star"))
    fig.update_traces(unselected_marker_opacity=1, selector=dict(mode="markers"))  # don't fade the rest on a click
    plain(fig, 460)
    if close_up:
        reach = 1.3 * max(np.abs(spots - [x, y]).max(), 1)
        fig.update_xaxes(range=[x - reach, x + reach])
        fig.update_yaxes(range=[y - reach, y + reach])
    if not on_phone():
        fig.update_layout(
            dragmode="pan", margin_t=36,  # room for the zoom buttons
            modebar=dict(color=INK, activecolor=INK, bgcolor="rgba(0,0,0,0)"),
        )
    return fig


def on_phone():
    """On a phone, dragging the map would stop the page from scrolling, so phones get a switch instead."""
    return "Mobi" in st.context.headers.get("User-Agent", "")


def passage_popup(chunk):
    """The start of the passage, with a link that opens the paper at the same page."""
    @st.dialog(f"{chunk['title']}, page {chunk['page']}")
    def popup():
        start = html.escape(textwrap.shorten(chunk["text"], 350, placeholder="...")).replace("$", "&#36;")
        st.markdown(f'<div class="passage">{start}</div>', unsafe_allow_html=True)
        arxiv = next(p["arxiv"] for p in PAPERS if p["id"] == chunk["paper"])
        st.link_button(f"Read page {chunk['page']} on arXiv", f"https://arxiv.org/pdf/{arxiv}#page={chunk['page']}")
    popup()


@st.fragment  # a click redraws only the map, not the whole page
def show_map(store, fig, key):
    """Show the map, and open a passage when its dot is clicked."""
    def remember_click():
        points = st.session_state[key].selection.points
        if points:
            st.session_state["last_dot"] = points[0].get("customdata")  # the star has none
        # Clicking the same dot again arrives as "nothing selected", so open the last one again
        st.session_state["clicked"] = st.session_state.get("last_dot")

    # Streamlit turns dragging back on when dots can be clicked, so phones do without clicks
    on_select = "ignore" if on_phone() else remember_click
    with st.container(key=key.replace(" ", "-") + "-box"):
        st.plotly_chart(fig, key=key, on_select=on_select, selection_mode="points", config={
            "displayModeBar": not on_phone(), "scrollZoom": not on_phone(), "displaylogo": False,
            "modeBarButtons": [["zoomIn2d", "zoomOut2d", "resetScale2d"]],
        })
    clicked = st.session_state.pop("clicked", None)
    if clicked:
        passage_popup(store.chunks[clicked])


def title_with_info(show_title):
    """A title on the left, and an info button at the top right of the map below it."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        show_title()
        with st.popover("", icon=":material/info:", type="tertiary", help="How this map is made", width="content"):
            st.markdown(
                "**How 384 numbers become a flat map**\n\n"
                "The app turns each passage into 384 numbers that describe its meaning. "
                "Nobody can draw 384 directions, so a method called [t-SNE](https://lvdmaaten.github.io/tsne/) gives each passage a spot on a flat page "
                "and keeps passages with similar meanings close together.\n\n"
                "Dots that sit close together are usually about similar things. "
                "The gaps between far-apart groups don't mean much, and neither does up, down, left or right.\n\n"
                "The map is only a picture. The search itself uses all 384 numbers."
            )


@st.fragment  # the switch redraws only this part, not the whole page
def show_answer_map(store, top, question):
    title_with_info(lambda: st.header("Where it looked"))
    close_up = on_phone() and st.toggle("Zoom in on my question")
    show_map(store, paper_map(store, top, close_up), key=f"map {question}")
    st.caption("The star is your question, placed between the five passages it used.")


def order_chart(before, top):
    """Lines from where search placed each passage to where the reranker moved it."""
    start = {c["id"]: n for n, c in enumerate(before, 1)}
    fig = go.Figure()
    for n in range(1, len(before) + 1):
        fig.add_annotation(x=0, y=n, text=str(n), showarrow=False, xanchor="right", xshift=-14)
    for end, c in enumerate(top, 1):
        y = 1 + (end - 1) * (len(before) - 1) / max(len(top) - 1, 1)
        fig.add_scatter(x=[0, 1], y=[start[c["id"]], y], mode="lines+markers", hoverinfo="skip",
                        line=dict(color=MARKER[c["theme"]], width=9), marker=dict(color=INK, size=9))
        fig.add_annotation(x=1, y=y, text=f"<b>{end}</b>  {c['title']}, page {c['page']}",
                           showarrow=False, xanchor="left", xshift=14)
    plain(fig, 430)
    fig.update_xaxes(range=[-0.12, 1.9])
    fig.update_yaxes(range=[len(before) + 0.7, 0.3])
    return fig


store = load_store()

left, right = st.columns([3, 1], vertical_alignment="bottom")
with right:
    choice = st.selectbox("Search in", ["All papers", *MARKER])
for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    if column.button(example, width="stretch"):
        st.session_state["question"] = example
with left:
    # Inside a form, pressing Enter and clicking Ask do the same thing
    with st.form("ask", border=False):
        box_side, button_side = st.columns([6, 1], vertical_alignment="bottom")
        question = box_side.text_input("Your question", key="question", placeholder="What would you like to know?")
        button_side.form_submit_button("Ask", type="primary", width="stretch")

if not question.strip():
    st.header("Every dot is a passage")
    title_with_info(lambda: st.write(
        "Passages about similar things sit close together. "
        + ("Ask" if on_phone() else "Click one to read it, or ask")
        + " something to see where your question lands."))
    show_map(store, paper_map(store), key="map")
    with st.expander("The 12 papers"):
        for paper in PAPERS:
            st.markdown(f"[{paper['title']}](https://arxiv.org/abs/{paper['arxiv']})")
    st.stop()

theme = None if choice == "All papers" else choice
top, before = store.search(question, BEST["mode"], BEST["rerank"], theme=theme)

answer_side, map_side = st.columns([3, 2], gap="large")
with map_side:
    show_answer_map(store, top, question)

with answer_side:
    st.header("Answer")
    box = st.empty()
    key = (question, choice)
    answers = st.session_state.setdefault("answers", {})
    text = answers.get(key, "")
    saved = EXAMPLES.get(question)
    if saved and saved["passages"] == [c["id"] for c in top]:
        text = saved["answer"]
    try:
        if not text:
            box.markdown('<div class="answer">Reading the passages...</div>', unsafe_allow_html=True)
            for piece in stream_answer(question, top, retries=0):
                text += piece
                show_answer(box, text, top)
            answers[key] = text
        show_answer(box, text, top)
    except RateLimitError as error:
        text = ""
        box.warning(limit_message(error))
    except (APIError, RuntimeError) as error:
        box.error(f"No answer from Groq. Check your connection and the key in .env. Details: {error}")

    used = [n for n in cited(text) if n <= len(top)]
    if text and not refused(text) and used:
        st.header("The passages behind it")
        for n in used:
            c = top[n - 1]
            with st.expander(f"{c['title']}, page {c['page']}", expanded=n == used[0]):
                show_passage(c, text)
    elif not text or refused(text):
        st.header("The closest passages")
        for c in top:
            with st.expander(f"{c['title']}, page {c['page']}"):
                show_passage(c, question)

if BEST["rerank"]:
    st.header("How the five passages were chosen")
    st.write(f"Search picked {len(before)} passages, shown on the left in order. "
             "The reranker then read each one with your question and kept its best five, on the right.")
    st.plotly_chart(order_chart(before, top), config={"displayModeBar": False})
