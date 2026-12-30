import math
import re
from collections import Counter
from typing import Dict
from urllib.parse import urlparse

SUSPICIOUS_TOKENS = (
    "login", "verify", "update", "secure", "account", "bank",
    "signin", "cmd", "exec", "wp-content", "admin", "free", "bonus"
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_lexical_features(url: str) -> Dict[str, float]:
    raw = (url or "").strip()
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = parsed.netloc or ""
    path = parsed.path or ""
    query = parsed.query or ""

    url_len = len(raw)
    host_len = len(host)
    path_len = len(path)
    digits = sum(ch.isdigit() for ch in raw)
    letters = sum(ch.isalpha() for ch in raw)
    dots = raw.count(".")
    hyphens = raw.count("-")
    slashes = raw.count("/")
    qmarks = raw.count("?")
    equals = raw.count("=")
    ats = raw.count("@")
    percents = raw.count("%")

    lower_raw = raw.lower()
    has_ip = 1.0 if re.search(r"(?:\d{1,3}\.){3}\d{1,3}", host) else 0.0
    token_hits = sum(tok in lower_raw for tok in SUSPICIOUS_TOKENS)

    return {
        "url_len": float(url_len),
        "host_len": float(host_len),
        "path_len": float(path_len),
        "query_len": float(len(query)),
        "digit_count": float(digits),
        "letter_count": float(letters),
        "digit_ratio": digits / url_len if url_len else 0.0,
        "dot_count": float(dots),
        "hyphen_count": float(hyphens),
        "slash_count": float(slashes),
        "question_count": float(qmarks),
        "equal_count": float(equals),
        "at_count": float(ats),
        "percent_count": float(percents),
        "has_ip": has_ip,
        "suspicious_token_count": float(token_hits),
        "url_entropy": _shannon_entropy(raw),
        "host_entropy": _shannon_entropy(host),
    }
