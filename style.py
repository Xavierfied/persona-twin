"""
Style extraction + prompt-block builder.

extract() computes metrics from a list of post strings; build_block() turns
those metrics (plus real examples) into a system-prompt injection.
"""
import json
import re
from pathlib import Path
from collections import Counter

_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]", re.UNICODE)

_STOPWORDS = {
    "i", "a", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "is", "it", "this", "that", "my", "me",
    "we", "so", "just", "like", "have", "been", "was", "are", "be",
}

_INFORMAL = [
    "tbh", "ngl", "lol", "fr", "imo", "idk", "yep", "yooo", "bruh",
    "lowkey", "literally", "actually", "basically", "honestly", "pretty much",
]


def extract(posts: list[str]) -> dict:
    """Compute style metrics from a list of post strings."""
    if not posts:
        return {}

    lengths = [len(t.split()) for t in posts]
    avg_len = round(sum(lengths) / len(lengths), 1)

    emoji_ratio = round(
        sum(1 for t in posts if _EMOJI_RE.search(t)) / len(posts), 2
    )
    lower_ratio = round(
        sum(1 for t in posts if t and t[0].islower()) / len(posts), 2
    )

    all_words = []
    for t in posts:
        all_words.extend(
            w for w in re.findall(r"\b\w+\b", t.lower())
            if w not in _STOPWORDS and len(w) > 2
        )
    top_words = [w for w, _ in Counter(all_words).most_common(15)]

    informal = [m for m in _INFORMAL if any(m in t.lower() for t in posts)]

    descriptors = []
    if avg_len < 15:
        descriptors.append("writes in short punchy messages")
    elif avg_len < 35:
        descriptors.append("writes in medium-length messages")
    else:
        descriptors.append("writes detailed longer messages")

    if lower_ratio > 0.5:
        descriptors.append("rarely capitalizes — very casual")
    if emoji_ratio > 0.3:
        descriptors.append("uses emojis often")
    elif emoji_ratio > 0.1:
        descriptors.append("uses emojis occasionally")
    if informal:
        descriptors.append(f"uses informal language: {', '.join(informal[:5])}")

    return {
        "avg_length":  avg_len,
        "emoji_ratio": emoji_ratio,
        "lower_ratio": lower_ratio,
        "top_words":   top_words,
        "informal":    informal,
        "descriptors": descriptors,
        "total_posts": len(posts),
    }


def save_style(profile: dict, style_path: Path):
    Path(style_path).write_text(json.dumps(profile, indent=2), "utf-8")


def load_style(style_path: Path) -> dict:
    style_path = Path(style_path)
    if style_path.exists():
        try:
            return json.loads(style_path.read_text("utf-8"))
        except Exception:
            pass
    return {}


def build_block(style_profile: dict, posts: list[str]) -> str:
    """Build the style injection for the system prompt. Empty if nothing to add."""
    if not style_profile and not posts:
        return ""

    lines = ["\n\n[Your writing style — match this voice exactly]"]

    for d in style_profile.get("descriptors", []):
        lines.append(f"  - {d}")

    if style_profile.get("top_words"):
        lines.append(f"Words you use: {', '.join(style_profile['top_words'][:8])}")

    examples = [
        p for p in posts
        if 5 <= len(p.split()) <= 40
        and not p.startswith("RT ")
        and "http" not in p
    ][:4]

    if examples:
        lines.append("\nReal examples of how you write:")
        for ex in examples:
            lines.append(f'  → "{ex}"')

    lines.append(
        "\nIMPORTANT: Match this voice exactly. "
        "Not more formal or polished. Exactly like the examples."
    )
    return "\n".join(lines)


def get_summary(style_profile: dict) -> str:
    """One-line summary for the sidebar."""
    if not style_profile:
        return "No style data — upload a .txt file"
    n = style_profile.get("total_posts", 0)
    return f"{n} posts analyzed"
