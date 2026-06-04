from ingestion.pipeline import load_ingested
from style.extractor import load_style_profile

MAX_EXAMPLES = 5
MIN_LENGTH   = 5
MAX_LENGTH   = 60


def pick_style_examples(posts: list[dict] = None, posts_path=None) -> list[str]:
    """
    Pick a diverse spread of real posts that best show the writing voice.
    Skips retweets, replies, posts with links, and outlier lengths.
    """
    if posts is None:
        posts = load_ingested(posts_path)

    candidates = []
    for p in posts:
        text  = p.get("text", "").strip()
        words = text.split()
        if len(words) < MIN_LENGTH:   continue
        if len(words) > MAX_LENGTH:   continue
        if text.startswith("RT "):    continue
        if text.startswith("@"):      continue
        if "http" in text:            continue
        candidates.append(text)

    if not candidates:
        return []

    if len(candidates) <= MAX_EXAMPLES:
        return candidates

    step = len(candidates) // MAX_EXAMPLES
    return [candidates[i * step] for i in range(MAX_EXAMPLES)]


def build_style_block(posts_path=None, style_path=None) -> str:
    """
    Build the style injection block appended to the system prompt.
    Returns empty string when no ingested data exists yet.
    """
    profile  = load_style_profile(style_path)
    examples = pick_style_examples(posts_path=posts_path)

    if not profile and not examples:
        return ""

    lines = ["\n\n[Your real writing style — stay true to this]"]

    if profile.get("descriptors"):
        lines.append("\nHow you write:")
        for d in profile["descriptors"]:
            lines.append(f"  - {d}")

    if profile.get("signature_words"):
        top_words = profile["signature_words"][:10]
        lines.append(f"\nWords you use often: {', '.join(top_words)}")

    if examples:
        lines.append(
            f"\nReal examples of how you write"
            f" (from your actual posts — match this voice):"
        )
        for i, ex in enumerate(examples, 1):
            lines.append(f'  {i}. "{ex}"')

    lines.append(
        "\nIMPORTANT: Respond in this exact voice. "
        "Not more formal, not more polished. Exactly like the examples above."
    )

    return "\n".join(lines)


def get_style_summary(style_path=None) -> str:
    """Short one-liner for sidebar display."""
    profile = load_style_profile(style_path)
    if not profile:
        return "No style data yet — drop your data files to build it"
    n    = profile.get("total_posts", 0)
    srcs = profile.get("source_counts", {})
    parts = [f"{v} {k}" for k, v in srcs.items()]
    return f"{n} posts analyzed ({', '.join(parts)})"
