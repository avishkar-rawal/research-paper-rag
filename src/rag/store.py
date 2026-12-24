"""Step 2: embed the chunks, store them in Chroma, and search them."""

import re
import time
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .load import DATA, load_pages, split_pages
from .questions import split_question

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# The setup that did best in eval/results/search.csv
BEST = {"chunk_size": 1500, "titles": False, "mode": "hybrid", "rerank": True}


@lru_cache
def embedder():
    return SentenceTransformer(EMBEDDER, device="cpu")


@lru_cache
def reranker():
    return CrossEncoder(RERANKER, device="cpu")


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def merge_rankings(rankings, k=60):
    """Reciprocal rank fusion: a chunk scores higher the nearer it is to the top of each list.

    We merge by position because the two searches use scores that can't be compared.
    """
    scores = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + position)
    return sorted(scores, key=scores.get, reverse=True)


class Store:
    def __init__(self, chunk_size=1500, titles=False):
        """titles adds the paper's title to each chunk when searching.

        The idea was that a chunk saying "our network" doesn't say whose network it is.
        It didn't help in our tests, so it's off.
        """
        self.titles = titles
        client = chromadb.PersistentClient(path=str(DATA / "chroma"))
        # Chroma measures squared L2 distance unless we ask for cosine
        self.collection = client.get_or_create_collection(
            f"papers_{chunk_size}" + ("_titles" if titles else ""),
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        chunks = split_pages(load_pages(), chunk_size)
        if self.collection.count() != len(chunks):
            self._build(chunks)

        self.chunks = {chunk["id"]: chunk for chunk in chunks}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([words(self.searchable(chunk)) for chunk in chunks])

    def searchable(self, chunk):
        return f"{chunk['title']}. {chunk['text']}" if self.titles else chunk["text"]

    def _build(self, chunks):
        print(f"Embedding {len(chunks)} chunks, this only happens once...")
        old = self.collection.get(include=[])["ids"]
        if old:
            self.collection.delete(ids=old)

        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            self.collection.add(
                ids=[c["id"] for c in batch],
                embeddings=embedder().encode([self.searchable(c) for c in batch], batch_size=16),
                documents=[c["text"] for c in batch],
                metadatas=[{"theme": c["theme"], "paper": c["paper"]} for c in batch],
            )

    def by_meaning(self, question, n=20, theme=None):
        """Chunks whose embeddings point the same way as the question's."""
        found = self.collection.query(
            query_embeddings=embedder().encode([question]),
            n_results=n,
            where={"theme": theme} if theme else None,
            include=["distances"],
        )
        return {i: 1 - d for i, d in zip(found["ids"][0], found["distances"][0])}

    def by_words(self, question, n=20, theme=None):
        """Chunks that share exact words with the question (BM25)."""
        scores = zip(self.ids, self.bm25.get_scores(words(question)))
        scores = [(i, s) for i, s in scores
                  if s > 0 and (theme is None or self.chunks[i]["theme"] == theme)]
        return dict(sorted(scores, key=lambda pair: pair[1], reverse=True)[:n])

    def rerank(self, question, ids):
        """Read the question and each chunk together, then sort by how well they match."""
        pairs = [(question, self.searchable(self.chunks[i])) for i in ids]
        scores = reranker().predict(pairs, batch_size=8)
        return sorted(ids, key=dict(zip(ids, scores)).get, reverse=True)

    def search(self, question, mode="hybrid", rerank=False, k=5, shortlist=20, theme=None, times=None):
        """mode is "meaning", "words" or "hybrid". Returns the top k chunks and the shortlist.

        Pass a dict as times to get the seconds each step took.
        """
        times = {} if times is None else times
        rankings = []
        start = time.perf_counter()
        if mode in ("meaning", "hybrid"):
            rankings.append(list(self.by_meaning(question, shortlist, theme)))
            times["meaning"] = time.perf_counter() - start
        start = time.perf_counter()
        if mode in ("words", "hybrid"):
            rankings.append(list(self.by_words(question, shortlist, theme)))
            times["words"] = time.perf_counter() - start

        before = merge_rankings(rankings)[:shortlist]
        start = time.perf_counter()
        after = self.rerank(question, before) if rerank else before
        if rerank:
            times["rerank"] = time.perf_counter() - start
        return [self.chunks[i] for i in after[:k]], [self.chunks[i] for i in before]

    def search_parts(self, question, mode="hybrid", rerank=False, k=5, k_each=3, theme=None, times=None):
        """Search for each part of the message on its own, so one part can't push out the others.

        Returns the chunks for the answer, and a (part, top, shortlist) for each part.
        """
        times = {} if times is None else times
        parts = split_question(question)
        found = []
        for part in parts:
            took = {}
            top, shortlist = self.search(part, mode, rerank, k if len(parts) == 1 else k_each, theme=theme, times=took)
            found.append((part, top, shortlist))
            for step, seconds in took.items():
                times[step] = times.get(step, 0) + seconds
        chunks = {c["id"]: c for _, top, _ in found for c in top}  # two parts can find the same chunk
        return list(chunks.values()), found
