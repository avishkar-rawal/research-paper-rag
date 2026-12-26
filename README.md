# Research Paper Q&A with RAG

Ask a question and get an answer from 12 research papers, with the page it came from. Eight papers are about RAG (retrieval-augmented generation) and four are about computer vision.

The main goal was to find out what actually makes the answers better, by changing one thing at a time and measuring it (an ablation study).

**[Try it live](https://ask-research-papers.streamlit.app/)** If the app is asleep, wake it with the button and give it a few minutes.

**[Read the illustrated version](https://avishkar-rawal.vercel.app/projects/research-paper-qa-with-rag)** on my website.

[![The app answering a question](docs/app.jpg)](https://ask-research-papers.streamlit.app/)

## What I found

The first setup, my baseline, had the right chunk in its top 5 for 17 of 25 questions (a hit rate@5 of 68%). The final one does for 24 (96%).

| Chunk size | Search | Right chunk in top 5 | MRR | Seconds per question |
|---|---|---|---|---|
| 500 | Semantic | 16 of 25 | 0.38 | 0.02 |
| 1,000 | Semantic (first setup) | 17 of 25 | 0.45 | 0.02 |
| 1,500 | Semantic | 20 of 25 | 0.57 | 0.02 |
| 1,500 | Semantic, with titles | 20 of 25 | 0.51 | 0.02 |
| 1,500 | Keyword (BM25) | 21 of 25 | 0.62 | under 0.01 |
| 1,500 | Hybrid | 23 of 25 | 0.65 | 0.02 |
| 1,500 | Semantic + reranking | 22 of 25 | 0.64 | 1.25 |
| 1,500 | **Hybrid + reranking (final)** | 24 of 25 | 0.69 | 1.27 |

- **Bigger chunks helped.**
- **Adding each paper's title to its chunks didn't.** It sounded sensible, but it found no more chunks and placed the right ones lower.
- **Combining the two kinds of search helped.** Hybrid search found more than semantic or keyword search alone.
- **Reranking added one more question**, at the cost of about a second each time. It didn't help on the new questions below.

*MRR* is 1 when the right chunk always comes first, and lower the further down it is.

Then I tested the written answers on all 30 questions, including 5 that the papers can't answer.

| | First setup | Final |
|---|---|---|
| Correct answers | 21 of 25 | **24 of 25** |
| Gave up when the answer was there | 3 of 25 | 1 of 25 |
| Every claim backed by the chunks (faithfulness) | 17 of 22 | 21 of 24 |
| Said it doesn't know when it should | 5 of 5 | 5 of 5 |

An answer can be correct and still include a detail that the chunks don't back up. That's why the third row is lower than the first.

**How the answers were marked.** I used LLM-as-a-judge. A different LLM checked each answer for correctness (does it match the reference answer?) and faithfulness (is every claim backed by the retrieved chunks?). An AI assistant then went through all 114 checks again and found that the judge got 10 wrong. The tables include those corrections. The 10 changes, with reasons, are in `eval/second_check.json`.

I reviewed all 30 questions myself, after an AI agent had checked each one against the papers.

**Keep in mind** that this is a small test. One question is 4 percentage points, and I chose the setup using the same questions, so the final score is probably too generous. That's why I tested it again.

### A second test, on new questions

I froze the setup and then tested it once on 15 new questions that had played no part in building it (a held-out test set).

| | Questions used while building | New questions |
|---|---|---|
| Right chunk in top 5 | 24 of 25 | **9 of 12** |
| Correct answers | 24 of 25 | **9 of 12** |
| Gave up when the answer was there | 1 of 25 | 1 of 12 |
| Every claim backed by the chunks (faithfulness) | 21 of 24 | 8 of 11 |
| Said it doesn't know when it should | 5 of 5 | 3 of 3 |

The new score is lower, and I trust it more. All three misses began in the search. The right chunk wasn't in the top 5, so the model gave up once and answered wrongly twice.

- **Reranking didn't help here.** Without it, the search finds the right chunk for 10 of the 12 new questions, and with it 9. It gained one question on the first set and lost one on this set, so I'd need a bigger test to know if it's worth the extra second. For "How does Ragas work out the answer relevance score?", the right chunk was 3rd before reranking and 7th after, just outside the five the model sees.
- **Even correct answers can add things.** About a quarter of the new answers included a claim the chunks don't back up. One reached the right conclusion, but compared an average over seven tests with a score from just one.

I haven't tuned the search since, because these questions would then no longer be a fair test. I later added a fix for misspelled paper names, but it doesn't change any of the test questions.

### Several questions in one message

I asked "Why isn't plain BERT used for search? And what is YOLO?" and got a good answer. When I added "And do you know what is YOLOv8?", the app said it couldn't find *anything*. There were two causes.

- **Search.** The whole message was searched as one question. The YOLO parts pushed out every BERT chunk.
- **Prompt.** The model was told to give up if the answer wasn't there, so one missing part made it give up on all of them.

Now each question gets its own search, and the model answers the parts it can. To test the search, I asked 24 of my 25 test questions in groups. I left one out because it already asks two things (how long BERT takes, and how long SBERT takes). The app splits it into two, so a pair with it in would really hold three questions. Both rows use the same 24, once in pairs and once in threes.

| Right chunk found | One search | One search, with as many chunks | A search for each question |
|---|---|---|---|
| Two questions in a message | 11 of 24 | 14 of 24 | **19 of 24** |
| Three questions in a message | 9 of 24 | 12 of 24 | **17 of 24** |

This reuses the questions I built the app with, and I only checked a few of the written answers by hand. The splitting follows simple rules (a question mark, or "and" before a question word), so it can miss questions that are worded differently.

**A weakness I noticed while using it.** Wording matters. "Which part of a long prompt do language models tend to overlook?" gets the right answer, but the vaguer "What do LLMs miss in long prompts?" finds chunks from the wrong paper.

### What I'd do next

1. Let an LLM rewrite vague questions before the search (query rewriting).
2. Give the model more than five chunks.

I'd test each change on its own, then write a new held-out set for the final setup.

## How it works

1. **Load and split.** Read the PDFs and cut each page into chunks. Neighbouring chunks can share up to 300 characters (chunk overlap), so a sentence cut at the edge isn't lost. Their embeddings go into Chroma, a vector database.
2. **Search.** Split the message if it asks several things, and fix the spelling of paper names (query normalisation). For example, "unet" becomes "U-Net", because the paper always writes "U-Net". Then look for chunks by meaning (embeddings) and by exact words (BM25), and merge the two lists.
3. **Rerank.** A second model reads the best 20 chunks alongside the question and keeps 5, or 3 for each question if there are several.
4. **Answer.** A language model answers from those chunks, cites them, and says so when the answer isn't there.

| Model | What it does |
|---|---|
| `all-MiniLM-L6-v2` | Makes the embeddings |
| `ms-marco-MiniLM-L-6-v2` | Reranks the chunks (a cross-encoder) |
| `openai/gpt-oss-20b` on Groq | Writes the answers |
| `qwen/qwen3.8-27b` on Groq | Marks the answers in the tests (LLM-as-a-judge) |

Everything except writing and marking the answers runs on an ordinary laptop with no graphics card.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Groq](https://console.groq.com) key.

```bash
git clone https://github.com/avishkar-rawal/research-paper-rag.git
cd research-paper-rag
uv sync
uv run python download_papers.py
```

Create a file called `.env` with your key:

```
GROQ_API_KEY=your-key
```

Then start the app. The first start takes a few minutes, because it reads all the papers.

```bash
uv run streamlit run app.py --server.address localhost
```

## What's in here

| | |
|---|---|
| `rag_walkthrough.ipynb` | The whole project from top to bottom. Start here |
| [`HOW-IT-WORKS.md`](HOW-IT-WORKS.md) | The ideas behind each step, my choices and what didn't work |
| `app.py`, `views/` | The app and its two pages, for asking questions and for the test results |
| `save_examples.py` | Saves the example answers, so they work without using Groq |
| `src/rag/` | The code that both of them use |
| `eval/` | The test questions and all results |
| `tests/` | Small checks. Run them with `uv run pytest` |

To repeat the tests:

```bash
uv run python -m rag.evaluate search
uv run python -m rag.evaluate log
uv run python -m rag.evaluate multi
uv run python -m rag.evaluate final --batch 5
uv run python -m rag.evaluate new --batch 5
```

The last two use Groq's free limits, so they do a few questions at a time and carry on from where they stopped.

Built with sentence-transformers, Chroma, Groq and Streamlit. I built this with help from an AI assistant.
