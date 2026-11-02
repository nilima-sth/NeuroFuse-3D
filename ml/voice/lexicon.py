import json
from pathlib import Path

with open(Path(__file__).resolve().parent / "lexicon.json", encoding="utf-8") as _lex_file:
    _LEX = json.load(_lex_file)

FUNCTION_WORDS = set(_LEX["function_words"])
ARTICLES = set(_LEX["articles"])
PREPOSITIONS = set(_LEX["prepositions"])
PRONOUNS = set(_LEX["pronouns"])
CONJUNCTIONS = set(_LEX["conjunctions"])
INTERJECTIONS = set(_LEX["interjections"])
FILLER_WORDS = set(_LEX["filler_words"])
COMMON_VERBS = set(_LEX["common_verbs"])
COMMON_ADJECTIVES = set(_LEX["common_adjectives"])
COMMON_ADVERBS = set(_LEX["common_adverbs"])
COOKIE_THEFT_KEYWORDS = set(_LEX["cookie_theft_keywords"])


def guess_pos(token):
    if token.isdigit():
        return "num"
    if token in PRONOUNS:
        return "pron"
    if token in ARTICLES:
        return "article"
    if token in PREPOSITIONS:
        return "prep"
    if token in CONJUNCTIONS:
        return "conj"
    if token in INTERJECTIONS:
        return "interj"
    if token in COMMON_ADVERBS or token.endswith("ly"):
        return "adv"
    if token in COMMON_VERBS or token.endswith(("ed", "ing", "en", "ize", "ise", "fy")):
        return "verb"
    if token in COMMON_ADJECTIVES or token.endswith(("ous", "ful", "ive", "al", "able", "ible", "less")):
        return "adj"
    return "noun"


def _map_xf_wp_to_pos(wp_tag, token):
    if not wp_tag:
        return guess_pos(token)
    wp = str(wp_tag).lower()
    mapping = {"n": "noun", "v": "verb", "a": "adj", "d": "adv", "r": "pron", "p": "prep", "c": "conj", "m": "num"}
    for prefix, pos in mapping.items():
        if wp.startswith(prefix):
            return pos
    if wp.startswith("i") or wp.startswith("e"):
        return "interj"
    return guess_pos(token)
