"""The first page. Ask the papers a question."""

import html
import json
import re
import textwrap
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.title("Research Paper Q&A with RAG")
st.markdown(
    'Hybrid search and a reranker find the right chunks of text in 12 papers on <mark class="rag">RAG</mark> and '
    '<mark class="vision">computer vision</mark>. An LLM then writes the answer and cites the pages it used.',
    unsafe_allow_html=True,
)

# These are slow to load, so they come after the title is on the page
with st.spinner("Getting ready..."):
    from groq import APIError, RateLimitError
    from sklearn.manifold import TSNE

    from download_papers import main as download_papers
    from rag.answer import DAY_USED_UP, cited, limit_message, refused, stream_answer
    from rag.limits import PER_VISITOR, DailyLimit
    from rag.load import DATA, PAPERS, ROOT
    from rag.questions import MOST_PARTS
    from rag.store import BEST, Store, embedder

INK, PAPER, BLUE = "#14191C", "#E3E7E8", "#1F3FD1"  # the same colours as in app.py
MARKER = {"RAG": "#F2C14E", "Computer vision": "#8FB8E8"}
# Saved answers, so the examples work even when Groq's free limit is used up
EXAMPLES = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Opening the papers. The first time takes a few minutes...")
def load_store():
    download_papers()  # skips the ones it already has
    store = Store(BEST["chunk_size"], BEST["titles"])
    store.search("warm up", BEST["mode"], BEST["rerank"])  # so loading the models isn't timed
    return store


@st.cache_resource
def daily_limit():
    """One counter shared by every visitor."""
    return DailyLimit()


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
    safe = re.sub(r"\s*\n\s*", "<br><br>", safe.strip())  # a blank line would end the box early
    safe = re.sub(r"(<mark[^>]*>[^<]*</mark>)(\s*\1)+", r"\1", safe)  # same page cited twice in a row
    box.markdown(f'<div class="answer">{safe}</div>', unsafe_allow_html=True)


def time_line(times, writing=None):
    """One sentence on how long each step took. writing is None if nothing was written just now."""
    def seconds(t):
        return "**under 0.01 s**" if t < 0.01 else f"**{t:.2f} s**" if t < 1 else f"**{t:.1f} s**"

    steps = [f"{seconds(times['meaning'])} to search by meaning", f"{seconds(times['words'])} to search by words",
             f"{seconds(times['rerank'])} to rerank"]
    if writing is not None:
        steps.append(f"{seconds(writing)} to write the answer")
    return f"It took {', '.join(steps[:-1])} and {steps[-1]}."


def page_link(chunk):
    arxiv = next(p["arxiv"] for p in PAPERS if p["id"] == chunk["paper"])
    return f"https://arxiv.org/pdf/{arxiv}#page={chunk['page']}"


def show_chunk(chunk, answer_text):
    """Highlight the sentence closest to the answer, and show it with the sentences on either side.

    Most of the papers don't allow copying them in full, so the rest is a link away.
    """
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", chunk["text"])
    vectors = embedder().encode(sentences + [answer_text], normalize_embeddings=True)
    best = int(np.argmax(vectors[:-1] @ vectors[-1]))
    parts = []
    for n in range(max(best - 1, 0), min(best + 2, len(sentences))):
        part = html.escape(textwrap.shorten(sentences[n], 300, placeholder="...")).replace("$", "&#36;")
        parts.append(f'<mark class="{css_class(chunk)}">{part}</mark>' if n == best else part)
    st.markdown(f'<div class="chunk">{" ".join(parts)}</div>', unsafe_allow_html=True)
    st.markdown(f"[Read page {chunk['page']} on arXiv]({page_link(chunk)})")


def plain(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, dragmode=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'JetBrains Mono', Consolas, monospace", color=INK, size=12),
        hoverlabel=dict(bgcolor=PAPER, font_color=INK),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def paper_map(store, top=None, close_up=False):
    """Every chunk is a square. The chunks used for the answer are joined to the question."""
    xy = map_positions(BEST["chunk_size"])
    fig = go.Figure()
    for theme, colour in MARKER.items():
        chunks = [c for c in store.chunks.values() if c["theme"] == theme]
        fig.add_scatter(
            x=[xy[c["id"]][0] for c in chunks], y=[xy[c["id"]][1] for c in chunks], mode="markers",
            marker=dict(color=colour, size=8, symbol="square", line=dict(color=INK, width=0.4)),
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
            marker=dict(color=[MARKER[c["theme"]] for c in top], size=16, symbol="square", line=dict(color=INK, width=2.5)),
            text=[f"{c['title']}, page {c['page']}" for c in top], customdata=[c["id"] for c in top],
        )
        fig.add_scatter(x=[x], y=[y], mode="markers", hoverinfo="text", text=["Your question"],
                        marker=dict(color=BLUE, size=22, symbol="star", line=dict(color=PAPER, width=1.5)))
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


def chunk_popup(chunk):
    """The start of the chunk, with a link that opens the paper at the same page."""
    @st.dialog(f"{chunk['title']}, page {chunk['page']}")
    def popup():
        start = html.escape(textwrap.shorten(chunk["text"], 350, placeholder="...")).replace("$", "&#36;")
        st.markdown(f'<div class="chunk">{start}</div>', unsafe_allow_html=True)
        st.link_button(f"Read page {chunk['page']} on arXiv", page_link(chunk))
    popup()


# Plotly has no setting for this, so a little JavaScript lights up the square under the mouse
GLOW = """<script>
if (!window.dotGlow) {
  window.dotGlow = true;
  document.addEventListener("mousemove", (event) => {
    const chart = event.target.closest?.('[class*="st-key-map"] .js-plotly-plot');
    setTimeout(() => {  // Plotly needs a moment to work out which square it is
      document.querySelectorAll(".points path.lit").forEach((dot) => dot.classList.remove("lit"));
      document.querySelectorAll(".over-dot").forEach((map) => map.classList.remove("over-dot"));
      const point = chart?.querySelector(".hovertext") && chart._hoverdata?.[0];
      if (!point?.customdata) return;  // the star can't be clicked
      chart.classList.add("over-dot");
      chart.querySelectorAll(".scatterlayer .trace")[point.curveNumber]
        ?.querySelectorAll(".points path")[point.pointNumber]?.classList.add("lit");
    }, 60);
  });
}
</script>"""


@st.fragment  # a click redraws only the map, not the whole page
def show_map(store, fig, key):
    """Show the map, and open a chunk when its square is clicked."""
    def remember_click():
        points = st.session_state[key].selection.points
        if points:
            st.session_state["last_dot"] = points[0].get("customdata")  # the star has none
        # Clicking the same square again arrives as "nothing selected", so open the last one again
        st.session_state["clicked"] = st.session_state.get("last_dot")

    # Streamlit turns dragging back on when squares can be clicked, so phones do without clicks
    on_select = "ignore" if on_phone() else remember_click
    with st.container(key=key.replace(" ", "-") + "-box"):
        st.plotly_chart(fig, key=key, on_select=on_select, selection_mode="points", config={
            "displayModeBar": not on_phone(), "scrollZoom": not on_phone(), "displaylogo": False,
            "modeBarButtons": [["zoomIn2d", "zoomOut2d", "resetScale2d"]],
        })
    if not on_phone():
        st.html(GLOW, unsafe_allow_javascript=True)
    clicked = st.session_state.pop("clicked", None)
    if clicked:
        chunk_popup(store.chunks[clicked])


def title_with_info(show_title):
    """A title on the left, and an info button at the top right of the map below it."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        show_title()
        with st.popover("", icon=":material/info:", type="tertiary", help="How this map is made", width="content"):
            st.markdown(
                "**How 384 numbers become a flat map**\n\n"
                "The app turns each chunk into 384 numbers that describe its meaning. "
                "Nobody can draw 384 directions, so a method called [t-SNE](https://lvdmaaten.github.io/tsne/) gives each chunk a spot on a flat page "
                "and keeps chunks with similar meanings close together.\n\n"
                "Squares that sit close together are usually about similar things. "
                "The gaps between far-apart groups don't mean much, and neither does up, down, left or right.\n\n"
                "The map is only a picture. The search itself uses all 384 numbers."
            )


@st.fragment  # the switch redraws only this part, not the whole page
def show_answer_map(store, top, question):
    title_with_info(lambda: st.header("Where it looked"))
    close_up = on_phone() and st.toggle("Zoom in on my question")
    show_map(store, paper_map(store, top, close_up), key=f"map {question}")
    st.caption("The star is your question, placed between the chunks it used.")


def two_lines(title):
    """Long paper titles don't fit beside a chart on a phone."""
    return textwrap.fill(title, 20, break_on_hyphens=False).replace("\n", "<br>")


def page_map(store, parts, top, theme):
    """One row per paper and one square per page. Darker pages are closer in meaning to the question."""
    closeness = {}
    for part in parts:
        for chunk_id, score in store.by_meaning(part, n=len(store.ids), theme=theme).items():
            c = store.chunks[chunk_id]
            page = (c["title"], c["page"])
            closeness[page] = max(score, closeness.get(page, 0))  # a page counts as much as its best chunk

    papers = [p["title"] for p in PAPERS if theme in (None, p["theme"])]
    last = max(page for _, page in closeness)
    pages = range(1, last + 1)
    fig = go.Figure(go.Heatmap(
        x=list(pages), y=list(range(len(papers))),
        z=[[closeness.get((title, n)) for n in pages] for title in papers],
        text=[[f"{title}, page {n}" for n in pages] for title in papers],
        hovertemplate="%{text}<br>Similarity %{z:.2f}<extra></extra>", hoverongaps=False,
        # The scale is fixed, so a question the papers don't cover stays pale
        colorscale=[[0, "#F7F9F9"], [0.5, "#A3B1EC"], [1, BLUE]], zmin=0, zmax=0.6,
        showscale=False,
    ))
    # Every page gets a thin border so pale ones still show, and the pages that were used get a thick one
    thin = dict(color="#7C888E", width=0.5 if on_phone() else 1)
    thick = dict(color=INK, width=2 if on_phone() else 3)
    used = {(c["title"], c["page"]) for c in top}
    fig.update_layout(shapes=[
        dict(type="rect", x0=page - 0.5, x1=page + 0.5, y0=papers.index(title) - 0.5, y1=papers.index(title) + 0.5,
             line=thick if (title, page) in used else thin)
        for title, page in sorted(closeness, key=lambda p: p in used)  # the thick ones are drawn last, on top
    ])
    plain(fig, 28 * len(papers) + 30)
    names = [two_lines(t) for t in papers] if on_phone() else papers
    fig.update_xaxes(visible=True, showgrid=False, zeroline=False, tickvals=[1, *range(5, last + 1, 5)], ticks="")
    fig.update_yaxes(visible=True, showgrid=False, zeroline=False, range=[len(papers) - 0.4, -0.6], ticks="",
                     tickvals=list(range(len(papers))), ticktext=names, tickfont_size=10 if on_phone() else 13)
    return fig


def choice_chart(store, question, before, top, theme):
    """Follow each chunk from the two searches, through the combined list, to the ones that were kept."""
    size = len(before)
    lists = {  # name: (ids in order, x, the height where the list starts)
        "Semantic search": (list(store.by_meaning(question, theme=theme)), 0, 0),
        "Keyword search": (list(store.by_words(question, theme=theme)), 0, size + 4),
        "Combined": ([c["id"] for c in before], 1, size / 2 + 2),
    }
    fig = go.Figure()
    for name, (ids, x, start) in lists.items():
        heading = name.replace(" ", "<br>")  # one line gets cut off in a narrow window
        fig.add_annotation(x=x, y=start - 1, text=f"<b>{heading}</b>", showarrow=False, bgcolor=PAPER)
        fig.add_scatter(x=[x] * len(ids), y=[start + n for n in range(1, len(ids) + 1)], mode="markers",
                        marker=dict(color="#A5AFB4", size=5, symbol="square"), hoverinfo="skip")

    _, middle, start = lists["Combined"]
    fig.add_annotation(x=2, y=start - 1, text="<b>Reranked</b>", showarrow=False)
    for place, c in enumerate(top, 1):
        name = f"{c['title']}, page {c['page']}"
        end = start + 1 + (place - 1) * (size - 1) / max(len(top) - 1, 1)
        spots = {}
        for ids, x, offset in lists.values():
            if c["id"] in ids:
                rank = ids.index(c["id"]) + 1
                spots[offset] = (x, offset + rank, rank)
        x_mid, y_mid, _ = spots[start]
        routes = [spot for offset, spot in spots.items() if offset != start] + [(2, end, place)]
        for x, y, _ in routes:
            fig.add_scatter(x=[x, x_mid], y=[y, y_mid], mode="lines", hoverinfo="skip",
                            line=dict(color=MARKER[c["theme"]], width=5))
        for x, y, rank in [spots[start], *routes]:
            fig.add_scatter(x=[x], y=[y], mode="markers", marker=dict(color=INK, size=9, symbol="square"),
                            hovertemplate=f"{name}<br>Number {rank}<extra></extra>")
            if x < 2:
                fig.add_annotation(x=x, y=y, text=str(rank), showarrow=False, xanchor="right", xshift=-9,
                                   bgcolor=PAPER, borderpad=1)
        label = f"{two_lines(c['title'])},<br>page {c['page']}" if on_phone() else name
        fig.add_annotation(x=2, y=end, text=f"<b>{place}</b>  {label}", showarrow=False,
                           xanchor="left", xshift=12, align="left",
                           font_size=12 if on_phone() else 13)
    plain(fig, 620)
    fig.update_xaxes(range=[-0.55, 3.9] if on_phone() else [-0.3, 3])
    fig.update_yaxes(range=[2 * size + 5, -2.5])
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
        question = box_side.text_input("Your question", key="question", max_chars=300,
                                       placeholder="What would you like to know?")
        button_side.form_submit_button("Ask", type="primary", width="stretch")

if not question.strip():
    st.header("Every square is a chunk")
    title_with_info(lambda: st.write(
        "A chunk is a short piece of a paper. Chunks about similar things sit close together. "
        + ("Ask" if on_phone() else "Click one to read it, or ask")
        + " something to see where your question lands."))
    show_map(store, paper_map(store), key="map")
    # On a phone the menu is folded away, so link to the other page here too
    st.page_link("views/results.py", label="See how it does on test questions", icon=":material/bar_chart:")
    with st.expander("The 12 papers"):
        for paper in PAPERS:
            st.markdown(f"[{paper['title']}](https://arxiv.org/abs/{paper['arxiv']})")
    st.stop()

theme = None if choice == "All papers" else choice
times = {}
top, found = store.search_parts(question, BEST["mode"], BEST["rerank"], theme=theme, times=times)
parts = [part for part, _, _ in found]

answer_side, map_side = st.columns([3, 2], gap="large")
with map_side:
    show_answer_map(store, top, question)

with answer_side:
    st.header("Answer")
    box = st.empty()
    key = (question, choice)
    answers = st.session_state.setdefault("answers", {})
    text, writing = answers.get(key, ("", None))
    saved = EXAMPLES.get(question)
    was_saved = bool(saved) and saved["passages"] == [c["id"] for c in top]
    if was_saved:
        text, writing = saved["answer"], None
    try:
        if not text and len(answers) >= PER_VISITOR:
            box.warning(f"You've used your {PER_VISITOR} questions for this visit, so everyone gets a turn. You can still "
                        "see the chunks that match your question, or try one of the examples.")
        elif not text and not daily_limit().take():
            box.warning(DAY_USED_UP)
        elif not text:
            box.markdown('<div class="answer">Reading the chunks...</div>', unsafe_allow_html=True)
            start = time.perf_counter()
            for piece in stream_answer(question, top, retries=0):
                text += piece
                show_answer(box, text, top)
            writing = time.perf_counter() - start
            answers[key] = text, writing
        if text:
            show_answer(box, text, top)
    except RateLimitError as error:
        text = ""
        box.warning(limit_message(error))
    except (APIError, RuntimeError) as error:
        text = ""
        print(f"Groq error: {error}")  # the details are for me, not for visitors
        box.error("The answer couldn't be written just now. You can still see the chunks that match "
                  "your question, or try one of the examples.")

    st.caption(time_line(times, writing) + (" This example's answer was written earlier and saved." if was_saved else ""))

    if len(parts) > 1:
        st.caption(f"You asked {len(parts)} questions, so each one got its own search."
                   + (f" It answers up to {MOST_PARTS} at a time." if len(parts) == MOST_PARTS else ""))

    used = [n for n in cited(text) if n <= len(top)]
    if text and not refused(text) and used:
        st.header("The chunks behind it")
        for n in used:
            c = top[n - 1]
            with st.expander(f"{c['title']}, page {c['page']}", expanded=n == used[0]):
                # With several questions, compare the chunk with the paragraph that cites it
                show_chunk(c, next((p for p in text.split("\n") if n in cited(p)), text))
    elif not text or refused(text):
        st.header("The closest chunks")
        for c in top:
            with st.expander(f"{c['title']}, page {c['page']}"):
                show_chunk(c, question)

st.header("How close each page is to your question")
st.write("Each row is a paper and each square is a page. Darker squares are closer in meaning, "
         "and the ones with a thick border hold the chunks used for the answer.")
st.plotly_chart(page_map(store, parts, top, theme), config={"displayModeBar": False})
st.caption("This shows closeness in meaning only. A pale page can still be used if it shares exact words with the question.")

kept = "three" if len(parts) > 1 else "five"
st.header("How the chunks were chosen" if len(parts) > 1 else "How the five chunks were chosen")
st.write("Semantic search ranks chunks by meaning, using the cosine similarity between all-MiniLM-L6-v2 embeddings. "
         "Keyword search ranks them by shared words, using BM25. Reciprocal rank fusion then combines the two lists "
         f"into one list of {len(found[0][2])}. Finally, a cross-encoder (ms-marco-MiniLM-L-6-v2) reads each of those "
         f"together with your question and keeps the best {kept}{' for each question' if len(parts) > 1 else ''}.")
places = [st.container()]
if len(parts) > 1:  # one chart per question, in tabs
    st.markdown("**Click a question to see its chunks.**")
    places = st.tabs([f"{part[0].upper()}{part[1:]}?" for part in parts])
for n, (place, (part, part_top, before)) in enumerate(zip(places, found)):
    place.plotly_chart(choice_chart(store, part, before, part_top, theme), config={"displayModeBar": False}, key=f"choice {n}")
st.markdown('Each line is a chunk. The colour shows its topic, <mark class="rag">RAG</mark> or '
            '<mark class="vision">computer vision</mark>.', unsafe_allow_html=True)
st.caption("The numbers are positions in each list. If a chunk has no line from one of the searches, "
           "that search didn't have it in its first 20.")
