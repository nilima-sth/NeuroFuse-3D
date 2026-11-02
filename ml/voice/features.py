from collections import Counter
from math import log

from .lexicon import COOKIE_THEFT_KEYWORDS, guess_pos
from .utils import normalize_text, safe_ratio, split_sentences, tokenize_text


def extract_transcript_features(transcript, duration_seconds, ai_tokens=None, ai_pos_tags=None):
    text = normalize_text(transcript)
    tokens = [str(t).lower() for t in (ai_tokens or [])] if ai_tokens else tokenize_text(text)
    if not tokens:
        tokens = tokenize_text(text)

    pos_tags = [str(t).lower() for t in (ai_pos_tags or [])]
    if len(pos_tags) != len(tokens):
        pos_tags = [guess_pos(t) for t in tokens]

    counts = Counter(pos_tags)
    word_count = max(len(tokens), 1)
    sentences = split_sentences(text)
    sent_count = max(len([s for s in sentences if s]), 1)
    duration = max(duration_seconds, 1e-6)

    unique_words = len(set(tokens))
    hapax_count = sum(1 for _, freq in Counter(tokens).items() if freq == 1)
    if unique_words > 0 and unique_words != hapax_count and word_count > 1:
        hs = float(100 * log(word_count) / max(1e-8, 1 - (hapax_count / unique_words)))
    else:
        hs = 0.0

    content_words = [t for t, tag in zip(tokens, pos_tags, strict=False) if tag in {"noun", "verb", "adj", "adv"}]
    unique_content_words = len(set(content_words))
    total_content_count = len(content_words)

    keyword_tokens = [t for t in tokens if t in COOKIE_THEFT_KEYWORDS]
    unique_keywords = len(set(keyword_tokens))
    total_keywords = len(keyword_tokens)

    return {
        "CTP_adv_ratio": safe_ratio(counts["adv"], word_count),
        "CTP_noun_ratio": safe_ratio(counts["noun"], word_count),
        "CTP_Pronouns_ratio": safe_ratio(counts["pron"], word_count),
        "CTP_verb_num": float(counts["verb"]),
        "CTP_HS": hs,
        "CTP_Word Rate(-/s)": safe_ratio(word_count, duration),
        "CTP_Noun No Phrase Rate": safe_ratio(counts["noun"], sent_count),
        "CTP_unique_IU_efficiency": safe_ratio(unique_content_words, duration),
        "CTP_num_unique_IU": float(unique_content_words),
        "CTP_total_IU_density": safe_ratio(total_content_count, duration),
        "CTP_keyword_to_non_keyword_ratio": safe_ratio(total_keywords, max(word_count - total_keywords, 1)),
        "CTP_num_unique_keywords": float(unique_keywords),
    }
