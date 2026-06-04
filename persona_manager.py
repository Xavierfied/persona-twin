"""
Multi-persona manager.

Each persona is a folder under personas/<Name>/ holding its own isolated
profile, system prompt, ingested posts, style profile, FAISS memory, paired
texts, and feedback preferences. Switching persona swaps every data path so no
persona's memory can leak into another.

Paths are anchored to this file's location (project root) rather than the
process CWD, so the manager behaves the same no matter where it's launched from.

No new dependencies — stdlib only.
"""
import json
import shutil
from pathlib import Path

ROOT            = Path(__file__).resolve().parent
PERSONAS_DIR    = ROOT / "personas"
ACTIVE_FILE     = PERSONAS_DIR / "active.txt"
DEFAULT_PERSONA = "Default"

PERSONA_TEMPLATE = {
    "identity": {"name": "", "age": "", "location": ""},
    "work":     {"role": "", "company": "", "skills": [], "stack": []},
    "personal": {"interests": [], "pets": {}, "goals": []},
    "context":  {"current_projects": [], "notes": ""},
}

DEFAULT_PROMPT = (
    "You are {name}, an AI digital twin. "
    "Respond in first person as {name}. "
    "Be helpful, direct, and stay in character."
)


def list_personas() -> list[str]:
    """Return all persona names (sub-folders of personas/)."""
    PERSONAS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        p.name for p in PERSONAS_DIR.iterdir()
        if p.is_dir() and p.name != "__pycache__"
    ]


def get_active_persona() -> str:
    """Return the currently active persona, creating a default if none exist."""
    if ACTIVE_FILE.exists():
        name = ACTIVE_FILE.read_text(encoding="utf-8").strip()
        if name and (PERSONAS_DIR / name).is_dir():
            return name

    # No valid active persona recorded — pick the first available, or bootstrap one.
    personas = list_personas()
    if personas:
        set_active_persona(personas[0])
        return personas[0]

    create_persona(DEFAULT_PERSONA)
    set_active_persona(DEFAULT_PERSONA)
    return DEFAULT_PERSONA


def set_active_persona(name: str) -> None:
    """Record the active persona. Caller must reload the agent afterwards."""
    ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_FILE.write_text(name, encoding="utf-8")


def get_persona_dir(name: str = None) -> Path:
    """Folder for a persona (active persona when name is None)."""
    if name is None:
        name = get_active_persona()
    return PERSONAS_DIR / name


def create_persona(name: str, prompt_text: str = None) -> Path:
    """Create a persona folder with default files. Idempotent per-file."""
    persona_dir = PERSONAS_DIR / name
    persona_dir.mkdir(parents=True, exist_ok=True)

    # profile.json
    profile_file = persona_dir / "profile.json"
    if not profile_file.exists():
        profile = json.loads(json.dumps(PERSONA_TEMPLATE))  # deep copy
        profile["identity"]["name"] = name
        profile_file.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    # personainfo.txt
    prompt_file = persona_dir / "personainfo.txt"
    if not prompt_file.exists():
        text = (prompt_text or DEFAULT_PROMPT).replace("{name}", name)
        prompt_file.write_text(text, encoding="utf-8")

    # empty placeholders
    for fname in ["ingested_posts.json", "style_profile.json", "preferences.json"]:
        f = persona_dir / fname
        if not f.exists():
            f.write_text("{}" if fname == "style_profile.json" else "[]", encoding="utf-8")

    return persona_dir


def delete_persona(name: str) -> bool:
    """Delete a persona and all its data. Returns False if it doesn't exist."""
    persona_dir = PERSONAS_DIR / name
    if not persona_dir.exists():
        return False

    was_active = (
        ACTIVE_FILE.exists()
        and ACTIVE_FILE.read_text(encoding="utf-8").strip() == name
    )
    shutil.rmtree(persona_dir)

    if was_active:
        remaining = list_personas()
        if remaining:
            set_active_persona(remaining[0])
        elif ACTIVE_FILE.exists():
            ACTIVE_FILE.unlink()
    return True


def get_persona_paths(name: str = None) -> dict:
    """All file paths for a persona, used by agent.py and the storage helpers."""
    d = get_persona_dir(name)
    return {
        "profile": d / "profile.json",
        "prompt":  d / "personainfo.txt",
        "posts":   d / "ingested_posts.json",
        "style":   d / "style_profile.json",
        "prefs":   d / "preferences.json",
        "faiss":   d / "vector_memory.index",
        "texts":   d / "vector_texts.json",
    }


def clear_persona_memory(name: str = None) -> None:
    """Delete FAISS index + paired texts for a persona. Leaves identity/posts/style/prefs."""
    paths = get_persona_paths(name)
    for key in ["faiss", "texts"]:
        p = paths[key]
        if p.exists():
            p.unlink()
    print(f"  [persona] memory cleared for '{name or get_active_persona()}'")


def clear_all_persona_data(name: str = None) -> None:
    """Wipe memory, posts, style and prefs for a persona. Keeps profile + prompt."""
    paths = get_persona_paths(name)
    for key in ["faiss", "texts"]:
        p = paths[key]
        if p.exists():
            p.unlink()
    paths["posts"].write_text("[]", encoding="utf-8")
    paths["prefs"].write_text("[]", encoding="utf-8")
    paths["style"].write_text("{}", encoding="utf-8")
    print(f"  [persona] all data cleared for '{name or get_active_persona()}'")


def migrate_legacy_data() -> bool:
    """
    One-time migration of pre-persona data into personas/Momin/.

    Idempotent: returns immediately if Momin already exists, or if there is no
    legacy prompt/profile to migrate. Originals are left untouched.
    Returns True only when a migration is actually performed.
    """
    momin_dir = PERSONAS_DIR / "Momin"
    if momin_dir.exists():
        return False

    legacy = {
        "prompt":  ROOT / "memories" / "personainfo.txt",
        "profile": ROOT / "memories" / "twin_profile.json",
        "faiss":   ROOT / "memories" / "vector_memory.index",
        "posts":   ROOT / "memories" / "ingested_posts.json",
        "style":   ROOT / "memories" / "style_profile.json",
        "texts":   ROOT / "history"  / "vector_texts.json",
        "prefs":   ROOT / "history"  / "preferences.json",
    }
    if not (legacy["prompt"].exists() or legacy["profile"].exists()):
        return False

    create_persona("Momin")          # scaffold defaults first
    dest = get_persona_paths("Momin")

    for key in ["prompt", "profile", "faiss", "posts", "style", "texts", "prefs"]:
        src = legacy[key]
        try:
            if src.exists():
                shutil.copy2(src, dest[key])
        except Exception as e:                      # never let migration crash startup
            print(f"  [migrate] could not copy {src.name}: {e}")

    set_active_persona("Momin")
    print("  [persona] migrated legacy data -> personas/Momin (now active)")
    return True
