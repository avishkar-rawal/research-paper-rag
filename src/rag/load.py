"""Step 1: read the PDFs and split them into chunks."""

import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PAPERS = json.loads((ROOT / "papers.json").read_text(encoding="utf-8"))


def clean(text):
    # Turn special PDF letters like "ﬁ" back into normal ones, or word search misses them
    text = unicodedata.normalize("NFKC", text)
    # PDFs break words at line ends ("retrie-\nval"), so join them again
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def load_pages():
    """One dictionary per page, so every answer can point to a page number."""
    pages = []
    for paper in PAPERS:
        path = DATA / "pdf" / f"{paper['id']}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} is missing. Run: python download_papers.py")

        with pymupdf.open(path) as pdf:
            for number, page in enumerate(pdf, start=1):
                pages.append({
                    "text": clean(page.get_text()),
                    "paper": paper["id"],
                    "title": paper["title"],
                    "theme": paper["theme"],
                    "page": number,
                })
    return pages


def split_pages(pages, chunk_size=1000):
    """Cut pages into chunks. Neighbours share 20% so a sentence is rarely lost at a cut."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_size // 5,
        separators=[". ", " ", ""],
        keep_separator="end",
    )
    chunks = []
    for page in pages:
        for i, text in enumerate(splitter.split_text(page["text"])):
            chunks.append({**page, "text": text, "id": f"{page['paper']}-p{page['page']}-{i}"})
    return chunks
