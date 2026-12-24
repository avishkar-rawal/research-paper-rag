"""The app. Run with: uv run streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

# So "import rag" also works on a server that only installs the dependencies
sys.path.insert(0, str(Path(__file__).parent / "src"))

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
.over-dot .nsewdrag { cursor: pointer !important; }
.points path.lit { stroke: #8C1D2F !important; stroke-width: 3px !important; filter: drop-shadow(0 0 5px #8C1D2F); }
[data-testid="stCaptionContainer"] { opacity: 0.8 !important; }
[data-testid="stTextInput"] input { font-size: 1.15rem; padding: 0.8rem; }
.bar { margin: 0 0 1.1rem; max-width: 760px; }
.bar p { display: flex; justify-content: space-between; gap: 1rem; margin: 0 0 0.3rem; }
.bar b { white-space: nowrap; }
.track { background: #EDEDF0; border-radius: 3px; height: 14px; }
.track div { background: #A3A3AD; border-radius: 3px; height: 14px; }
.bar.key .track div { background: #8C1D2F; }
</style>
"""

st.set_page_config(page_title="Research Paper Q&A with RAG", page_icon="🖍️", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

page = st.navigation([
    st.Page("views/ask.py", title="Ask a question", default=True),
    st.Page("views/results.py", title="Test results"),
], position="top")
page.run()
