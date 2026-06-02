"""
User feedback / preference store.

When the user edits one of the twin's replies in the UI, we (1) log the
correction to history/preferences.json and (2) teach the corrected answer to
long-term vector memory so future recall prefers the user's wording.

No new dependencies — stdlib + the existing vector_memory helper.
"""
import json
from datetime import datetime
from pathlib import Path

from utils.vector_memory import add_to_memory

BASE_DIR = Path(__file__).resolve().parent.parent
PREF_FILE = BASE_DIR / "history" / "preferences.json"


def _load() -> list:
    if PREF_FILE.exists():
        try:
            return json.loads(PREF_FILE.read_text(encoding="utf-8") or "[]")
        except json.JSONDecodeError:
            return []
    return []


def save_preference(question: str, original: str, edited: str) -> None:
    """Record a user correction and feed the preferred answer back into memory."""
    PREF_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = _load()
    records.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question":  question,
        "original":  original,
        "edited":    edited,
    })
    PREF_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Teach the corrected version so the twin answers this way next time.
    if question.strip():
        add_to_memory(f"User: {question}")
    add_to_memory(f"Assistant (preferred): {edited}")
