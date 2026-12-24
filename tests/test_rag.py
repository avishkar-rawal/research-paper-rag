"""Small checks for the parts that are easy to get wrong. Run with: uv run pytest"""

import json

from rag.answer import build_prompt, cited, limit_message, refused
from rag.evaluate import pending, reciprocal_rank
from rag.limits import DailyLimit
from rag.load import clean, split_pages
from rag.questions import fix_names, split_question
from rag.store import merge_rankings


def test_clean_joins_words_and_letters_broken_by_the_pdf():
    assert clean("dense retrie-\nval  works\nwell") == "dense retrieval works well"
    assert clean("ﬁne-tuning") == "fine-tuning"


def test_chunks_stay_small_and_keep_their_page():
    page = {"text": "A short sentence. " * 100, "paper": "rag", "title": "RAG", "theme": "RAG", "page": 7}
    chunks = split_pages([page], chunk_size=500)
    assert all(len(c["text"]) <= 500 and c["page"] == 7 for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_merging_favours_chunks_found_by_both_searches():
    assert merge_rankings([["a", "b"], ["b", "c"]])[0] == "b"


def test_reciprocal_rank_counts_from_the_top():
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False, False]) == 0


def test_citations_and_refusals_are_recognised():
    assert cited("It uses a retriever [2][1]. Also 【3】.") == [1, 2, 3]
    assert refused("I couldn’t find this in the papers.")
    assert not refused("Yes, it does [1].")
    assert not refused("YOLO finds objects [1].\n\nI couldn't find this in the papers.")


def test_a_message_is_split_into_its_questions():
    assert split_question("Why isn't BERT used for search? and what is yolo?") == [
        "Why isn't BERT used for search", "what is YOLO"]
    assert split_question("What is YOLO? How fast is it?")[1] == "What is YOLO How fast is it"
    assert split_question("What does Ragas measure?") == ["What does Ragas measure?"]
    assert split_question("What are precision and recall?") == ["What are precision and recall?"]


def test_paper_names_get_their_hyphen_back():
    assert fix_names("what is unet?") == "what is U-Net?"
    assert fix_names("Is SelfRAG better than sentencebert?") == "Is Self-RAG better than Sentence-BERT?"
    assert fix_names("What is U-Net, and what is a subnet?") == "What is U-Net, and what is a subnet?"


def test_small_typing_mistakes_in_paper_names_are_fixed():
    assert fix_names("what is resnt, raggas and yollo?") == "what is ResNet, Ragas and YOLO?"
    for other in ("What is ResNeXt?", "What is YOLOX?", "What is YOLOv8?", "How do I reset it?", "Is BERT in RAG?"):
        assert fix_names(other) == other


def test_only_messages_with_several_questions_get_the_longer_prompt():
    chunks = [{"title": "YOLO", "page": 1, "text": "You only look once."}]
    assert "still answer the others" not in build_prompt("What is YOLO?", chunks)
    assert "still answer the others" in build_prompt("What is Ragas? And what is YOLO?", chunks)


def test_daily_and_minute_limits_get_different_messages():
    daily = "Rate limit reached on requests per day (RPD): Limit 100, Used 100"
    minute = "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7900"
    assert "Today's free answers are used up" in limit_message(daily)
    assert "Try again in a minute" in limit_message(minute)


def test_the_daily_limit_stops_and_starts_again_the_next_day():
    daily = DailyLimit(limit=2)
    assert [daily.take("Monday") for _ in range(3)] == [True, True, False]
    assert daily.take("Tuesday")


def test_a_stopped_run_continues_where_it_left_off(tmp_path):
    saved = tmp_path / "run.jsonl"
    saved.write_text(json.dumps({"id": 1}) + "\n")
    questions = [{"id": 1}, {"id": 2}, {"id": 3}]
    assert [q["id"] for q in pending(questions, saved)] == [2, 3]
