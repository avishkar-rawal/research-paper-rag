"""Get a message ready to search. Fix the paper names and split it if it asks several things."""

import re
from difflib import get_close_matches

from .load import PAPERS

MOST_PARTS = 3  # more would make the prompt too long for Groq's free limit

STARTERS = "what|why|how|who|which|when|where|do|does|did|is|are|can"
# A new question starts after a question mark, or after "and" when a question word follows
BREAK = re.compile(rf"\?+\s*(?:and\s+|also\s+)*|,?\s+and\s+(?=(?:also\s+)?(?:{STARTERS})\b)", re.IGNORECASE)
POINTS_BACK = re.compile(r"\b(it|its|they|them|their|this|that|these|those)\b", re.IGNORECASE)

# {"unet": "U-Net", "sentencebert": "Sentence-BERT", "yolo": "YOLO", ...}
NAMES = {p["title"].replace("-", "").lower(): p["title"] for p in PAPERS if " " not in p["title"]}
# One letter away from a name, but these are real words or other models
NOT_TYPOS = {"resnext", "yolox", "unetr", "reset", "unset", "unmet", "raga", "rags"}


def fix_names(message):
    """Turn "unet" and "unett" into "U-Net". The papers never write either, so a search would find nothing."""
    def fix(match):
        word = match[0].lower()
        # Short words are left alone, or the "Net" in "U-Net" would be changed too. So are names like yolo9
        if len(word) < 4 or word in NOT_TYPOS or not word.isalpha():
            return match[0]
        close = get_close_matches(word, NAMES, n=1, cutoff=0.85)  # about one wrong letter
        return NAMES[close[0]] if close else match[0]

    return re.sub(r"\w+", fix, message)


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
