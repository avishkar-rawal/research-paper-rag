"""The app. Run with: uv run streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

# So "import rag" also works on a server that only installs the dependencies
sys.path.insert(0, str(Path(__file__).parent / "src"))

WEBSITE = "https://avishkar-rawal.vercel.app/projects/research-paper-qa-with-rag"

STYLE = """
<style>
:root { --ink: #14191C; --blue: #1F3FD1; --panel: #F7F9F9; --mono: 'JetBrains Mono', Consolas, monospace; }
.block-container { max-width: 1180px; padding-top: 4.5rem; }
h1 { color: var(--blue) !important; font-weight: 700 !important; letter-spacing: -0.04em; font-size: clamp(1.9rem, 4.6vw, 3.2rem) !important; line-height: 1.1 !important; }
h2 { font-weight: 700 !important; letter-spacing: -0.02em; font-size: 1.3rem !important; }

/* the terminal font is for labels and controls, and longer text stays in the body font */
button p, label p, input, summary p, th, td, .bar p, [data-testid="stCaptionContainer"] p, [data-testid="stTopNavLink"] *, [data-baseweb="select"] * { font-family: var(--mono) !important; }
button p, summary p, th, td { font-size: 0.9rem !important; }
/* the examples just fit on one line, and wrap in a narrow window */
[data-testid="stBaseButton-secondary"] { padding-left: 4px; padding-right: 4px; }
[data-testid="stBaseButton-secondary"] p { font-size: 0.92rem !important; letter-spacing: -0.06em; white-space: normal !important; }
[data-testid="stTable"] th, [data-testid="stTable"] th * { color: var(--ink) !important; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; color: #46525A !important; }
[data-testid="stCaptionContainer"] p { font-size: 0.8rem !important; }

/* boxes */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stExpander"] details, [data-testid="stAlertContainer"] { border: 2px solid var(--ink) !important; }
[data-testid="stBaseButton-secondary"], [data-testid="stExpander"] details { background: var(--panel); }
[data-testid="stBaseButton-secondary"]:hover { background: var(--ink); color: var(--panel); }
div:has(> [role="dialog"]) { border: 2px solid var(--ink) !important; background: var(--panel) !important; box-shadow: none !important; }
[data-testid="stTextInput"] input { font-size: 1.05rem; padding: 0.8rem; }
[data-testid="stTable"] table { background: var(--panel); border: 2px solid var(--ink); }
.answer { background: var(--panel); border: 2px solid var(--ink); padding: 1.5rem 1.7rem; margin-bottom: 1rem; font-size: 1.08rem; line-height: 1.7; }
.chunk { line-height: 1.7; padding-bottom: 1rem; }
mark { color: var(--ink); -webkit-box-decoration-break: clone; box-decoration-break: clone; padding: 0.05em 0.3em; }
mark.rag { background: #F2C14E; }
mark.vision { background: #8FB8E8; }

/* the map */
[class*="st-key-map"] [data-testid="stPlotlyChart"] { background: var(--panel); border: 2px solid var(--ink); overflow: hidden; }
.over-dot .nsewdrag { cursor: pointer !important; }
.points path.lit { stroke: var(--blue) !important; stroke-width: 3px !important; filter: drop-shadow(0 0 5px var(--blue)); }
[data-testid="stPopoverButton"] [data-testid="stIconMaterial"] { font-size: 1.5rem; }
[data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }
[data-testid="stHorizontalBlock"]:has(> [data-testid="stElementContainer"] h2) { padding-top: 0.65rem; }

/* tabs that look like buttons, one for each question in a message */
[role="tablist"] { flex-wrap: wrap; gap: 0.6rem !important; padding-bottom: 0.6rem; overflow: visible !important; }
[data-testid="stTabs"] :is([role="tablist"], :has(> [role="tablist"])) { border: 0 !important; box-shadow: none !important; }
[data-testid="stTabs"] :is([role="tablist"], :has(> [role="tablist"]))::after, .react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTab"] { height: auto !important; padding: 0.5rem 0.9rem !important; background: var(--panel); border: 2px solid var(--ink) !important; cursor: pointer; }
[data-testid="stTab"] p { font-family: var(--mono); font-size: 0.85rem !important; color: var(--ink); white-space: normal; }
[data-testid="stTab"]:hover { background: #C9D2F6; }
[data-testid="stTab"][aria-selected="true"] { background: var(--ink); }
[data-testid="stTab"][aria-selected="true"] p { color: var(--panel); }
[data-testid="stTab"]:focus-visible { outline: 3px solid var(--blue) !important; outline-offset: 2px; }

/* bars on the results page */
.bar { margin: 0 0 1.1rem; max-width: 760px; }
.bar p { display: flex; justify-content: space-between; gap: 1rem; margin: 0 0 0.3rem; font-size: 0.9rem; }
.bar b { white-space: nowrap; }
.track { background: var(--panel); border: 2px solid var(--ink); height: 18px; }
.track div { background: #8A969C; height: 100%; }
.bar.key .track div { background: var(--blue); }

/* the line at the bottom of both pages */
.footer { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.8rem 1.5rem; margin-top: 2.5rem; padding-top: 1.2rem; border-top: 2px solid var(--ink); font-family: var(--mono); font-size: 0.9rem; }
.footer a { padding: 0.5rem 0.9rem; background: var(--panel); border: 2px solid var(--ink); color: var(--ink) !important; text-decoration: none !important; }
.footer a:hover { background: var(--ink); color: var(--panel) !important; }
.footer a:focus-visible { outline: 3px solid var(--blue); outline-offset: 2px; }
</style>
"""

st.set_page_config(page_title="Research Paper Q&A with RAG", page_icon="docs/icon.svg", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

page = st.navigation([
    st.Page("views/ask.py", title="Ask a question", default=True),
    st.Page("views/results.py", title="Test results"),
], position="top")

# The line at the bottom is written first, so visitors can click it while the app is still loading
content, footer = st.container(), st.container()
footer.markdown(f'<div class="footer"><span>Built by Avishkar Rawal</span>'
                f'<a href="{WEBSITE}" target="_blank">Read how it works</a></div>', unsafe_allow_html=True)
with content:
    page.run()
