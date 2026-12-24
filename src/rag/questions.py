"""Get a message ready to search. Fix the paper names and split it if it asks several things."""

import re

from .load import PAPERS

MOST_PARTS = 3  # more would make the prompt too long for Groq's free limit

STARTERS = "what|why|how|who|which|when|where|do|does|did|is|are|can"
# A new question starts after a question mark, or after "and" when a question word follows
BREAK = re.compile(rf"\?+\s*(?:and\s+|also\s+)*|,?\s+and\s+(?=(?:also\s+)?(?:{STARTERS})\b)", re.IGNORECASE)
POINTS_BACK = re.compile(r"\b(it|its|they|them|their|this|that|these|those)\b", re.IGNORECASE)

# {"unet": "U-Net", "sentencebert": "Sentence-BERT", "selfrag": "Self-RAG"}
HYPHENATED = {p["title"].replace("-", "").lower(): p["title"]
              for p in PAPERS if "-" in p["title"] and " " not in p["title"]}


def fix_names(message):
    """The papers never write "unet", so searching for it finds nothing. Put the hyphen back."""
    return re.sub(r"\w+", lambda word: HYPHENATED.get(word[0].lower(), word[0]), message)


def split_question(message):
    """["What is YOLO", "What is YOLO how fast is it"] for "What is YOLO? And how fast is it?" """
    message = fix_names(message)
    parts = []
    for part in BREAK.split(message):
        part = part.strip(" ,.")
        if len(part.split()) < 3:  # too short to be a question, like "thanks"
            continue
        if parts and POINTS_BACK.search(part):
            part = f"{parts[-1]} {part}"  # "it" means nothing in a search on its own
        parts.append(part)
    return parts[:MOST_PARTS] if len(parts) > 1 else [message]
