import json
import re
from pathlib import Path
from collections import Counter

from ingestion.pipeline import load_ingested

# Legacy fallback path, used only if the persona layer is unavailable.
STYLE_FILE = Path("memories/style_profile.json")


def _style_path(style_path=None) -> Path:
    """Resolve the active persona's style_profile.json (explicit path wins)."""
    if style_path:
        return Path(style_path)
    try:
        from persona_manager import get_persona_paths
        return get_persona_paths()["style"]
    except Exception:
        return STYLE_FILE

_STOPWORDS = {
    "i", "a", "the", "and", "or", "but", "in", "on",
    "at", "to", "for", "of", "with", "is", "it", "this",
    "that", "my", "me", "we", "so", "just", "like", "have",
    "been", "was", "are", "be", "as", "an", "its", "by",
}

_INFORMAL_MARKERS = [
    "tbh", "ngl", "lol", "lmao", "fr", "imo", "idk",
    "yep", "yoo", "yooo", "bruh", "bro", "lowkey",
    "highkey", "literally", "actually", "basically",
]

_EMOJI_RE = re.compile("[\U00010000-\U0010ffff]", flags=re.UNICODE)


def extract_style(posts: list[dict] = None, posts_path=None) -> dict:
    """Analyze writing patterns from ingested posts and return a style profile dict."""
    if posts is None:
        posts = load_ingested(posts_path)

    if not posts:
        return {}

    texts = [p["text"] for p in posts if p.get("text")]
    if not texts:
        return {}

    # 1. Average message length
    lengths = [len(t.split()) for t in texts]
    avg_length = sum(lengths) / len(lengths)

    # 2. Capitalization — ratio starting with lowercase
    starts_lower = sum(1 for t in texts if t and t[0].islower())
    lowercase_ratio = starts_lower / len(texts)

    # 3. Emoji usage
    messages_with_emoji = sum(1 for t in texts if _EMOJI_RE.search(t))
    emoji_ratio = messages_with_emoji / len(texts)

    # 4. Signature words (top 20 non-stopword tokens)
    all_words = []
    for t in texts:
        all_words.extend(re.findall(r"\b\w+\b", t.lower()))

    word_counts = Counter(
        w for w in all_words if w not in _STOPWORDS and len(w) > 2
    )
    signature_words = [w for w, _ in word_counts.most_common(20)]

    # 5. Common sentence starters (first word of each post)
    starters = []
    for t in texts:
        words = t.strip().split()
        if words:
            starters.append(words[0].lower())
    common_starters = [s for s, _ in Counter(starters).most_common(10)]

    # 6. Punctuation patterns
    uses_ellipsis = sum(1 for t in texts if "..." in t) / len(texts)
    uses_exclaim  = sum(1 for t in texts if "!" in t)   / len(texts)
    uses_question = sum(1 for t in texts if "?" in t)   / len(texts)

    # 7. Informal markers present in corpus
    found_informal = [
        m for m in _INFORMAL_MARKERS
        if any(m in t.lower() for t in texts)
    ]

    # 8. Source breakdown
    source_counts = Counter(p.get("source", "unknown") for p in posts)

    # 9. Human-readable descriptors
    descriptors = []

    if avg_length < 15:
        descriptors.append("writes in short punchy messages")
    elif avg_length < 30:
        descriptors.append("writes in medium-length messages")
    else:
        descriptors.append("writes in longer detailed messages")

    if lowercase_ratio > 0.6:
        descriptors.append("rarely capitalizes — very casual")
    elif lowercase_ratio > 0.3:
        descriptors.append("sometimes skips capitalization")
    else:
        descriptors.append("generally capitalizes properly")

    if emoji_ratio > 0.4:
        descriptors.append("uses emojis frequently")
    elif emoji_ratio > 0.15:
        descriptors.append("uses emojis occasionally")
    else:
        descriptors.append("rarely uses emojis")

    if found_informal:
        descriptors.append(
            f"uses informal language: {', '.join(found_informal[:6])}"
        )

    if uses_ellipsis > 0.2:
        descriptors.append("often uses ellipsis (...)")
    if uses_exclaim > 0.3:
        descriptors.append("uses exclamation marks often")

    return {
        "metrics": {
            "avg_message_length_words": round(avg_length, 1),
            "lowercase_start_ratio":    round(lowercase_ratio, 2),
            "emoji_usage_ratio":        round(emoji_ratio, 2),
            "exclamation_ratio":        round(uses_exclaim, 2),
            "ellipsis_ratio":           round(uses_ellipsis, 2),
        },
        "signature_words":  signature_words,
        "common_starters":  common_starters,
        "informal_markers": found_informal,
        "descriptors":      descriptors,
        "source_counts":    dict(source_counts),
        "total_posts":      len(posts),
    }


def save_style_profile(profile: dict, style_path=None):
    path = _style_path(style_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"  [style] profile saved to {path}")


def load_style_profile(style_path=None) -> dict:
    path = _style_path(style_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def refresh_style_profile(posts_path=None, style_path=None) -> dict:
    """Re-extract from all ingested posts and persist. Call after new data is ingested."""
    profile = extract_style(posts_path=posts_path)
    if profile:
        save_style_profile(profile, style_path)
    return profile
