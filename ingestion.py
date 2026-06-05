"""
Simple ingestion — .txt only.

Split text by double newline, each paragraph is one post, dedupe by exact
text match before saving. No zip, no CSV, no Twitter/LinkedIn parsers.
"""
import json
from pathlib import Path


def parse_txt(text: str) -> list[str]:
    """Split text by double newline, return paragraphs with >= 3 words."""
    paragraphs = [p.strip() for p in text.split("\n\n")]
    return [p for p in paragraphs if len(p.split()) >= 3]


def save_posts(posts: list[str], posts_path: Path) -> int:
    """
    Merge new posts into posts.json, deduped by exact text.
    Returns the count of NEW posts added.
    """
    posts_path = Path(posts_path)
    existing = []
    if posts_path.exists():
        try:
            existing = json.loads(posts_path.read_text("utf-8"))
        except Exception:
            existing = []

    existing_set = {p["text"] for p in existing if isinstance(p, dict)}
    new_count = 0

    for text in posts:
        if text not in existing_set:
            existing.append({"text": text, "source": "txt"})
            existing_set.add(text)
            new_count += 1

    posts_path.parent.mkdir(parents=True, exist_ok=True)
    posts_path.write_text(json.dumps(existing, indent=2), "utf-8")
    return new_count


def load_posts(posts_path: Path) -> list[str]:
    """Load post texts from posts.json."""
    posts_path = Path(posts_path)
    if not posts_path.exists():
        return []
    try:
        data = json.loads(posts_path.read_text("utf-8"))
        return [p["text"] for p in data if isinstance(p, dict) and p.get("text")]
    except Exception:
        return []
