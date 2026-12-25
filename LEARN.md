# How this project works, and why

One short section per step. Each ends with a question an interviewer might ask, and a way to answer it.

## 1. Why RAG at all

A language model only knows what it saw in training. Ask it about your own documents and it may guess. RAG looks up the relevant text first and hands it to the model with the question, like an open-book exam.

**Why not just paste all the papers in?** It costs more, it runs into free limits, and models tend to miss things in the middle of long prompts. That last point is the finding of *Lost in the Middle*, one of the papers in this project.

## 2. Chunks

We cut pages into pieces so that each one covers roughly one idea.

- Too small, and a chunk loses the context that makes it useful.
- Too big, and the useful sentence gets buried among others.

We tried 500, 1,000 and 1,500 characters. The biggest did best here.

Two catches are worth knowing. A bigger chunk holds more text, so it is more likely to contain the evidence by chance. And our embedding model reads only about the first 256 tokens (roughly 1,000 characters), so it never sees the end of a 1,500-character chunk. Word search and the reranker do see it.

**Chunk overlap.** Neighbouring chunks can share some text, up to a fifth of the chunk size (300 characters for ours). Without it, an idea that falls on the cut would be split in two, and neither chunk would hold all of it.

**"How did you pick the chunk size?"** By testing three sizes on the same questions and changing nothing else.

## 3. Embeddings and cosine similarity

An embedding is a list of numbers that stands for the meaning of a text. Ours has 384. Cosine similarity checks whether two lists point in the same direction, where 1 means the same direction and 0 means unrelated.

The embeddings are kept in Chroma, a *vector database*. Its job is to store them and quickly find the ones closest to the question's.

**The bug in the first version.** The code worked out similarity as `1 - distance`, which is right for cosine distance. But Chroma uses squared L2 distance unless you tell it otherwise. The scores came out too low, and good chunks were thrown away. Asking for five results returned three. The fix is one setting, in `store.py`.

**"Tell me about a bug you found."** This is a good one to use.

## 4. Two ways to search, and merging them

- **Semantic search** (by meaning) finds text that says the same thing in other words.
- **Keyword search** (by words, using BM25) finds exact terms. Rare words count for more, so names like "WikiEval" stand out.

Hybrid search uses both. Their scores can't be compared, so we merge by position instead. A chunk near the top of both lists wins. This is called reciprocal rank fusion.

**"Why not just use embeddings?"** They miss things. On our questions, word search found the right chunk 21 times out of 25, search by meaning 20 times, and both together 23. Many of the questions name a paper or a method, which suits word search.

## 5. Reranking

Search compares embeddings that were made separately, so it is fast but rough. A reranker reads the question and one chunk *together* and scores the pair. That is more careful and much slower, so we only use it on the 20 chunks that search shortlisted.

A reranker can't rescue a chunk that never made the shortlist. That is why the results table also has `found_in_shortlist`.

**"What does reranking cost you?"** Time. Look at `seconds_per_question` in the results.

## 6. Writing the answer

The model gets five numbered chunks and three rules. Use only these chunks, cite them, and say so if the answer isn't there. The last rule matters because a confident wrong answer is worse than no answer.

**"How do you reduce hallucination?"** Give it better chunks, let it refuse, and then measure how often it still goes wrong.

### Several questions in one message

One message becomes one embedding. If it asks about BERT and YOLO, that embedding sits somewhere between the two, and the topic mentioned most wins. Adding a question about YOLOv8 pushed out every BERT chunk, and the model then refused to answer anything.

So `questions.py` splits the message, and each question gets its own search. This is called *query decomposition*. When a part says "it", the question before is added to it, because "how fast is it" means nothing in a search.

**"Why not let an LLM split the question?"** It would handle odd wording better, but it costs an extra request every time, and the free limit is small. Simple rules took the right chunks from 20 to 36 out of 48.

### When the spelling doesn't match

"What is U-Net?" worked and "what is unet?" didn't. The paper always writes "U-Net", which is searched as two words, `u` and `net`. "unet" is one word that appears nowhere in the papers, so keyword search had nothing to match, and the embedding model didn't recognise it either.

`fix_names` in `questions.py` puts the hyphen back before searching. It also fixes small typing mistakes in the paper names, like "resnt". This is called *query normalisation*. A general spellchecker could "correct" technical words, so it only looks for the names of the papers, and leaves real names like ResNeXt alone.

**What I tried and left out.** Ignoring filler words ("what", "is") and matching word endings ("image" and "images") both changed the keyword search, but the final setup stayed at 24 of 25 with the same MRR.

**"When would you let an LLM rewrite the question?"** Only when the search looks bad, because each rewrite costs a request. The reranker's top score is one sign. It was very low for 6 of the 8 questions the papers can't answer, and for only 1 of the 37 they can. But it was *not* low for the 4 questions where the search missed the right chunk. So a low score shows that nothing related was found. It doesn't show that the search picked the wrong chunk.

## 7. Testing

**Search**, tested on 25 questions that have an answer:

- *Found in top 5*, also called *hit rate@5*, counts how often a right chunk was there at all. It isn't the same as recall@5, which counts how many of the right chunks were found.
- *MRR* rewards being near the top. First place scores 1, second 1/2, third 1/3.

**How we know the rank.** Each question lists the right paper and a phrase that holds the answer. We go down the results until a chunk has both. The paper alone isn't enough, because each one is cut into about 50 chunks and most of them don't hold the answer.

**Baseline and ablation study.** The first setup is the *baseline*, the simple version that everything else is compared with. Changing one part at a time to see what it adds is called an *ablation study*. That is how the 8 setups in `eval/results/search.csv` were compared.

**Answers**, tested on all 30 questions:

- *Correct*, also called answer correctness, means it agrees with the reference answer.
- *Backed by the chunks*, also called faithfulness, means it didn't add things of its own.
- *Refusals* are good for the 5 questions the papers can't answer, and bad for the other 25.

A second model does the marking. A model can be generous to its own writing, so the writer and the judge are different models. The judge can still be wrong, so every answer was read a second time next to its chunks. That changed 10 marks out of 57 answers, nearly all because the judge had missed a claim the chunks don't back up. The final counts are 17 of 22 for the first setup, 21 of 24 for the final one and 8 of 11 for the new questions. The reasons are in `eval/second_check.json`.

**"Can you trust an LLM as a judge?"** For whether an answer is correct, mostly. It was much weaker at spotting small claims the chunks don't support, so check those yourself.

**Check the test itself.** All 30 questions were checked against the papers, first by an AI agent and then by hand. No answer was wrong, but the check found two other problems:

- *Unclear questions.* One asked "by how much", which had more than one right answer.
- *Unfair marking.* Good chunks were marked wrong because they used different words, and a few were marked right for only mentioning the topic.

Fixing this moved the search scores from 13 → 21 to 17 → 24. The best setup stayed the same, but one conclusion didn't. Before the fixes, plain word search seemed as good as the final setup. Afterwards it was three questions behind.

**"How do you know your test is any good?"** Tell this story.

**Questions with no answer.** The five trick questions are close to the topic but missing from the papers. An unrelated question would be too easy to refuse.

**Free limits.** Groq allows a set number of requests per minute and per day. Each result is saved as soon as it's ready, so a stopped run carries on from the next question.

**A second test on new questions.** Choosing the setup and scoring it on the same questions is like reporting your score on a practice exam. So 15 new questions (12 with an answer) were written after the setup was final, and run once. Search found the right chunk for 9 of 12, down from 24 of 25. This is called a *held-out* test set.

All three misses began in the search. In one, the reranker itself moved the right chunk from 3rd to 7th.

**"Is reranking worth it?"** We can't say yet. It gained one question on the first set (23 to 24 of 25) and lost one on the new set (10 to 9 of 12). A difference of one question could be luck, so it needs a bigger test.

**"Why did your score drop?"** The first score was partly the setup fitting its own test questions, and 12 questions is few enough for luck to matter too. The second one is closer to what a new user would see.

## 8. What didn't work

Some chunks say "our network" without naming the paper. Adding the paper's title to every chunk sounded sensible, but it found no more chunks (20 of 25 either way) and placed the right ones lower (MRR fell from 0.57 to 0.51). One possible reason is that chunks from the same paper started to look more alike. We didn't test that.

**"What did you try that failed?"** This one. It also shows why it's worth measuring ideas that sound obviously right.

## 9. What the numbers can't tell you

- With 25 questions, one question is 4 percentage points. Small gaps could be luck.
- The setup was chosen using the same questions it is scored on, so 24 of 25 is generous. The new questions gave 9 of 12, but with so few, one question is 8 percentage points.
- A chunk only counts as right if it contains a set phrase. A useful chunk with different wording is marked wrong.
- My test questions are quite specific. Vaguer ones do worse. "What do LLMs miss in long prompts?" finds the wrong paper, although the answer is there.

**"What would you do next?"** Fix the search misses, for example by giving the model more than five chunks, and then write another new set of questions. The 15 can't be a fair test of a change they inspired.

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
| Baseline | The first simple version that others are compared with |
| Ablation study | Changing one part at a time to see what each adds |
| Hit rate@5 | How often a right chunk is in the top 5 |
| MRR | Like hit rate, but it also rewards being near the top |
| Held-out test set | Questions kept aside and not used while building |
| Faithfulness | Every claim in the answer is backed by the chunks |
| LLM-as-a-judge | A second LLM marks the answers |

## Read next

The papers behind each step are in `papers.json`. Start with *Sentence-BERT* for embeddings, *Passage Re-ranking with BERT* for reranking, and *Judging LLM-as-a-Judge* for testing.
