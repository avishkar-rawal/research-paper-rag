"""Save answers for the app's example questions. Run it again if you change the examples or the search."""

import json
from pathlib import Path

from rag.answer import answer
from rag.store import BEST, Store

QUESTIONS = [
    "What does Ragas measure?",
    "How does U-Net work with so few images?",
    "Why isn't plain BERT used for search?",
]

store = Store(BEST["chunk_size"], BEST["titles"])
examples = {}
for question in QUESTIONS:
    top, _ = store.search(question, BEST["mode"], BEST["rerank"])
    examples[question] = {"passages": [c["id"] for c in top], "answer": answer(question, top)}
    print(question, "\n", examples[question]["answer"], "\n")

Path("examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
