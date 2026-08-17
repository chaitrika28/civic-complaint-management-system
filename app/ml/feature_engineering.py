"""
Hand-engineered signals that sit alongside the TF-IDF text representation.
Pure text classifiers miss urgency cues that live in phrasing, punctuation
intensity, and domain keywords -- this module extracts those explicitly so
the Random Forest priority model can combine them with the SVM's text-based
department signal.
"""
import re
import numpy as np

URGENCY_KEYWORDS = [
    "emergency", "urgent", "immediately", "danger", "dangerous", "fire",
    "flood", "flooding", "accident", "collapse", "collapsed", "leak",
    "leaking", "explosion", "gas leak", "electrocut", "sparking",
    "sewage overflow", "contaminated", "contamination", "outbreak",
    "life threatening", "life-threatening", "injured", "injury", "trapped",
    "no water", "no power", "blackout", "burst pipe", "open manhole",
    "exposed wire", "stray animal attack", "road collapse",
]

CRITICAL_LOCATION_KEYWORDS = [
    "school", "hospital", "clinic", "orphanage", "old age home",
    "nursing home", "daycare", "playground", "bus stop", "market",
]

NEGATIVE_SENTIMENT_WORDS = [
    "worst", "terrible", "horrible", "disgusting", "unbearable", "furious",
    "angry", "disappointed", "useless", "negligence", "ignored", "months",
    "weeks", "repeatedly", "again and again", "no action", "no response",
    "fed up", "unacceptable", "pathetic", "filthy", "hazard", "hazardous",
]


def count_keyword_hits(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def punctuation_intensity(text: str) -> float:
    """Ratio of '!' / repeated caps as a crude urgency-tone proxy."""
    exclaim = text.count("!")
    caps_words = len(re.findall(r"\b[A-Z]{3,}\b", text))
    length = max(len(text.split()), 1)
    return (exclaim + caps_words) / length


def negativity_score(text: str) -> float:
    """Simple lexicon-based negativity score, normalized by text length."""
    hits = count_keyword_hits(text, NEGATIVE_SENTIMENT_WORDS)
    length = max(len(text.split()), 1)
    return round(hits / length * 20, 4)  # scaled to a friendlier range


def extract_engineered_features(text: str, recurrence_count: int = 0) -> dict:
    """
    Returns the full engineered-feature dict used both at training time
    and at inference time. Keeping this as a single function guarantees
    train/serve consistency.
    """
    urgency_hits = count_keyword_hits(text, URGENCY_KEYWORDS)
    critical_location_hits = count_keyword_hits(text, CRITICAL_LOCATION_KEYWORDS)
    neg_score = negativity_score(text)
    punct_intensity = punctuation_intensity(text)
    word_count = len(text.split())

    return {
        "urgency_keyword_count": urgency_hits,
        "critical_location_hits": critical_location_hits,
        "negativity_score": neg_score,
        "punctuation_intensity": punct_intensity,
        "word_count": word_count,
        "recurrence_count": recurrence_count,
    }


def engineered_feature_vector(text: str, recurrence_count: int = 0) -> np.ndarray:
    """Same as above but returns a plain numeric vector (fixed column order)
    for feeding into sklearn pipelines."""
    feats = extract_engineered_features(text, recurrence_count)
    order = [
        "urgency_keyword_count", "critical_location_hits", "negativity_score",
        "punctuation_intensity", "word_count", "recurrence_count",
    ]
    return np.array([feats[k] for k in order], dtype=float)


ENGINEERED_FEATURE_NAMES = [
    "urgency_keyword_count", "critical_location_hits", "negativity_score",
    "punctuation_intensity", "word_count", "recurrence_count",
]
