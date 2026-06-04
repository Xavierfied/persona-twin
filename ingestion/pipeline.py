import json
import re
import zipfile
from pathlib import Path

from ingestion.models import RawPost
from ingestion.twitter import parse_twitter_archive, parse_twitter_json
from ingestion.linkedin import parse_linkedin_export, parse_linkedin_csv
from ingestion.text import parse_text_file, parse_whatsapp_export

# Legacy fallback path, used only if the persona layer is unavailable.
INGESTED_FILE = Path("memories/ingested_posts.json")


def _posts_path(posts_path=None) -> Path:
    """Resolve the active persona's ingested_posts.json (explicit path wins)."""
    if posts_path:
        return Path(posts_path)
    try:
        from persona_manager import get_persona_paths
        return get_persona_paths()["posts"]
    except Exception:
        return INGESTED_FILE


def detect_and_parse(file_path: str, owner_name: str = "Abdul Momin") -> list[RawPost]:
    """Auto-detect file type from extension and content, route to correct parser."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".zip":
        with zipfile.ZipFile(file_path) as z:
            names = z.namelist()
        if any("tweets" in n for n in names):
            return parse_twitter_archive(file_path)
        elif any("shares" in n.lower() or "posts" in n.lower() for n in names):
            return parse_linkedin_export(file_path)
        else:
            raise ValueError(f"Unknown zip format. Files inside: {names}")

    elif ext in (".js", ".json"):
        return parse_twitter_json(file_path)

    elif ext == ".csv":
        return parse_linkedin_csv(file_path)

    elif ext == ".txt":
        with open(file_path, encoding="utf-8", errors="replace") as f:
            first = f.readline()
        if re.match(r"\d+/\d+/\d+", first):
            return parse_whatsapp_export(file_path, owner_name)
        else:
            return parse_text_file(file_path)

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def save_ingested(posts: list[RawPost], posts_path=None) -> int:
    """Append new posts to the active persona's ingested_posts.json, deduplicating by text."""
    path = _posts_path(posts_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_ingested(path)
    existing_texts = {p["text"] for p in existing}
    new_posts = [p.__dict__ for p in posts if p.text not in existing_texts]
    all_posts = existing + new_posts
    path.write_text(
        json.dumps(all_posts, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"  [ingest] saved {len(new_posts)} new posts ({len(all_posts)} total)")
    return len(new_posts)


def load_ingested(posts_path=None) -> list[dict]:
    """Load all previously ingested posts from disk."""
    path = _posts_path(posts_path)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def get_ingestion_stats(posts_path=None) -> dict:
    """Return post counts by source — used in sidebar."""
    posts = load_ingested(posts_path)
    stats: dict = {}
    for p in posts:
        src = p.get("source", "unknown")
        stats[src] = stats.get(src, 0) + 1
    stats["total"] = len(posts)
    return stats
