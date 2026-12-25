# How it works, and why

The ideas behind each step, what I chose, and what didn't work. The results are in the [README](README.md).

## 1. Why RAG

A language model only knows what it saw in training. Ask it about your own documents and it may guess. RAG (retrieval-augmented generation) looks up the relevant text first and hands it to the model with the question, like an open-book exam.

Pasting all 12 papers into the prompt would cost more and run into free limits. Models also tend to miss things in the middle of long prompts, which is the finding of *Lost in the Middle*, one of the papers in this project.

## 2. Chunks

Each page is cut into pieces, so that one piece covers roughly one idea.

- Too small, and a chunk loses the context that makes it useful.
- Too big, and the useful sentence gets buried among others.

I tested 500, 1,000 and 1,500 characters on the same questions and changed nothing else. The biggest did best here.

**Chunk overlap.** Neighbouring chunks can share some text, up to a fifth of the chunk size (300 characters here). Without it, an idea that falls on the cut would be split in two, and neither chunk would hold all of it.

**Two catches.** A bigger chunk holds more text, so it is more likely to contain the evidence by chance. And the embedding model reads only about the first 256 tokens (roughly 1,000 characters), so it never sees the end of a 1,500-character chunk. Keyword search and the reranker do see it.

## 3. Embeddings and cosine similarity

An embedding is a list of numbers that stands for the meaning of a text. The model used here gives 384 of them. Cosine similarity checks whether two lists point in the same direction, where 1 means the same direction and 0 means unrelated.

The embeddings are kept in Chroma, a *vector database*. Its job is to store them and quickly find the ones closest to the question's.

**A bug in the first version.** The code worked out similarity as `1 - distance`, which is right for cosine distance. But Chroma uses squared L2 distance unless you tell it otherwise. The scores came out too low, and good chunks were thrown away. Asking for five results returned three. The fix is one setting, in `store.py`.

## 4. Hybrid search

- **Semantic search** (by meaning) finds text that says the same thing in other words.
- **Keyword search** (by words, using BM25) finds exact terms. Rare words count for more, so names like "WikiEval" stand out.

Hybrid search uses both. Their scores can't be compared, so the two lists are merged by position instead, and a chunk near the top of both wins. This is called *reciprocal rank fusion*.

Each search misses things that the other finds. Keyword search had the right chunk in its top 5 for 21 of 25 questions, semantic search for 20, and both together for 23. Many of the questions name a paper or a method, which suits keyword search.

## 5. Reranking

Search compares embeddings that were made separately, so it is fast but rough. A reranker (a *cross-encoder*) reads the question and one chunk together and scores the pair. That is more careful and much slower, so it only reads the 20 chunks that the search shortlisted. It adds about 1.25 seconds to each question on a laptop.

A reranker can't rescue a chunk that never made the shortlist. That is why `eval/results/search.csv` also has a `found_in_shortlist` column.

**Is it worth it?** I can't say yet. It gained one question on the first set (23 to 24 of 25) and lost one on the new set (10 to 9 of 12). A difference of one question could be luck, so it needs a bigger test.

## 6. Writing the answer

The model gets numbered chunks and three rules. Use only these chunks, cite them, and say so if the answer isn't there. The last rule matters because a confident wrong answer is worse than no answer.

These rules reduce made-up answers (*hallucination*), but they don't remove them. That is why faithfulness is measured below.

### Several questions in one message

One message becomes one embedding. If it asks about BERT and YOLO, that embedding sits somewhere between the two, and the topic mentioned most wins. Adding a question about YOLOv8 pushed out every BERT chunk, and the model then refused to answer anything.

So `questions.py` splits the message, and each question gets its own search. This is called *query decomposition*. When a part says "it", the question before is added to it, because "how fast is it" means nothing in a search.

An LLM could split the message and would handle odd wording better, but it would cost an extra request every time, and the free limit is small. With simple rules, the right chunk was found for 36 of 48 questions, up from 20.

### When the spelling doesn't match

"What is U-Net?" worked and "what is unet?" didn't. The paper always writes "U-Net", which is searched as two words, `u` and `net`. "unet" is one word that appears nowhere in the papers, so keyword search had nothing to match, and the embedding model didn't recognise it either.

`fix_names` in `questions.py` puts the hyphen back before searching. It also fixes small typing mistakes in the paper names, like "resnt". This is called *query normalisation*. A general spellchecker could "correct" technical words, so it only looks for the names of the papers, and it has a short list of real words and model names to leave alone, like "reset" and "ResNeXt".

## 7. Testing

**Search**, tested on 25 questions that have an answer:

- *Hit rate@5* counts how often a right chunk was in the top 5. It isn't the same as recall@5, which counts how many of the right chunks were found.
- *MRR* (mean reciprocal rank) also rewards being near the top. First place scores 1, second 1/2, third 1/3.

**How the rank is known.** Each question lists the right paper and a phrase that holds the answer. The first chunk in the results that has both gives the rank. The paper alone isn't enough, because each one is cut into about 50 chunks and most of them don't hold the answer.

**Baseline and ablation study.** The first setup is the *baseline*, the simple version that everything else is compared with. Changing one part at a time to see what it adds is called an *ablation study*. That is how the 8 setups were compared.

**Answers**, tested on all 30 questions:

- *Correctness* means the answer agrees with the reference answer.
- *Faithfulness* means every claim in it is backed by the chunks.
- *Refusals* are good for the 5 questions the papers can't answer, and bad for the other 25. Those 5 are close to the topic, because an unrelated question would be too easy to refuse.

**LLM-as-a-judge.** A second model does the marking. A model can be generous to its own writing, so the writer and the judge are different models. The judge can still be wrong, so an AI assistant read every answer a second time next to its chunks. That changed 10 marks out of 57 answers, nearly all because the judge had missed a claim the chunks don't back up. So the judge was mostly fine for correctness and much weaker for faithfulness. The changes and reasons are in `eval/second_check.json`.

**Checking the test itself.** All 30 questions were checked against the papers, first by an AI agent and then by me. No answer was wrong, but the check found two other problems.

- *Unclear questions.* One asked "by how much", which had more than one right answer.
- *Unfair marking.* Good chunks were marked wrong because they used different words, and a few were marked right for only mentioning the topic.

Fixing this moved the first and final search scores from 13 and 21 to 17 and 24. The best setup stayed the same, but one conclusion didn't. Before the fixes, plain keyword search seemed as good as the final setup. Afterwards it was three questions behind.

**A held-out test set.** Choosing the setup and scoring it on the same questions is like reporting your score on a practice exam. So 15 new questions (12 with an answer) were written after the setup was final, and run once. The right chunk was in the top 5 for 9 of 12, down from 24 of 25. The first score was partly the setup fitting its own test questions, and with only 12 questions, luck matters too. The second score is closer to what a new user would see.

All three misses began in the search. In one, the reranker itself moved the right chunk from 3rd to 7th.

## 8. What didn't work

- **Adding the paper's title to every chunk.** Some chunks say "our network" without naming the paper, so this sounded sensible. It found no more chunks (20 of 25 either way) and placed the right ones lower (MRR fell from 0.57 to 0.51). Chunks from the same paper may have started to look more alike, but I didn't test that.
- **Ignoring filler words** ("what", "is") **and matching word endings** ("image" and "images"). Both changed the keyword search, but the final setup stayed at 24 of 25 with the same MRR.
- **Letting an LLM rewrite the question when the search looks bad.** The reranker's top score seemed like a good signal. It was very low for 6 of the 8 questions the papers can't answer, and for only 1 of the 37 they can. But it was not low for the 4 questions where the search missed the right chunk, so it wouldn't have caught the real failures.

## 9. What the numbers can't tell you

- With 25 questions, one question is 4 percentage points. Small gaps could be luck.
- The setup was chosen using the same questions it is scored on, so 24 of 25 is generous. The new questions gave 9 of 12, but with so few, one question is 8 percentage points.
- A chunk only counts as right if it contains a set phrase. A useful chunk with different wording is marked wrong.
- The test questions are quite specific. Vaguer ones do worse. "What do LLMs miss in long prompts?" finds the wrong paper, although the answer is there.

**What I'd try next.** Let an LLM rewrite vague questions before the search (*query rewriting*), and give the model more than five chunks. The reranker's score can't tell me which questions need rewriting, so I'd rewrite every one and measure if it's worth the extra request. I'd test each change on its own, then write a new held-out set for the final setup. The 15 can't be a fair test of a change they inspired.

## The terms in one place

| Term | In one line |
|---|---|
| Chunk overlap | Text shared by neighbouring chunks, so an idea on the edge isn't lost |
| Embedding | A list of numbers that stands for the meaning of a text |
| Vector database | Stores embeddings and quickly finds the closest ones |
| Hybrid search | Semantic and keyword search together (also called dense and sparse retrieval) |
| Cross-encoder | The reranker's kind of model. It reads the question and a chunk together |
| Bi-encoder | The embedding model's kind. It reads each text on its own, so it is faster and rougher |
| Query decomposition | Splitting one message into several searches |
| Query normalisation | Putting different spellings into one form before searching |
| Query rewriting | Letting an LLM reword a vague question before searching (not built yet) |
| Baseline | The first simple version that others are compared with |
| Ablation study | Changing one part at a time to see what each adds |
| Hit rate@5 | How often a right chunk is in the top 5 |
| MRR | Like hit rate, but it also rewards being near the top |
| Held-out test set | Questions kept aside and not used while building |
| Faithfulness | Every claim in the answer is backed by the chunks |
| LLM-as-a-judge | A second LLM marks the answers |

## Read next

The papers behind each step are in `papers.json`. Start with *Sentence-BERT* for embeddings, *Passage Re-ranking with BERT* for reranking, and *Judging LLM-as-a-Judge* for testing.
