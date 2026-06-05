"""
Flat persona manager.

Each persona is a folder under personas/<Name>/ holding its own profile,
prompt, posts, style, FAISS memory, paired texts, and preferences. Switching
persona just changes which folder every helper reads from.
"""
import json
import shutil
from pathlib import Path

PERSONAS_DIR = Path("personas")
ACTIVE_FILE = Path("personas/.active")

DEFAULT_PROFILE = {
    "identity": {"name": "", "age": "", "location": ""},
    "work":     {"role": "", "company": "", "skills": [], "stack": []},
    "personal": {"interests": [], "goals": []},
    "context":  {"current_projects": [], "notes": ""},
}

DEFAULT_PROMPT = (
    "You are {name}. Respond in first person as {name}. "
    "Be direct and natural. Never say you are an AI."
)


def list_personas() -> list[str]:
    PERSONAS_DIR.mkdir(exist_ok=True)
    return sorted(
        p.name for p in PERSONAS_DIR.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    )


def get_active() -> str:
    if ACTIVE_FILE.exists():
        name = ACTIVE_FILE.read_text("utf-8").strip()
        if name and (PERSONAS_DIR / name).exists():
            return name
    personas = list_personas()
    if personas:
        set_active(personas[0])
        return personas[0]
    create("Default")
    set_active("Default")
    return "Default"


def set_active(name: str):
    ACTIVE_FILE.parent.mkdir(exist_ok=True)
    ACTIVE_FILE.write_text(name, "utf-8")


def get_paths(name: str) -> dict:
    d = PERSONAS_DIR / name
    return {
        "dir":     d,
        "profile": d / "profile.json",
        "prompt":  d / "prompt.txt",
        "posts":   d / "posts.json",
        "style":   d / "style.json",
        "index":   d / "memory.index",
        "texts":   d / "memory_texts.json",
        "prefs":   d / "preferences.json",
    }


def create(name: str, prompt_text: str = None):
    p = get_paths(name)
    p["dir"].mkdir(parents=True, exist_ok=True)
    if not p["profile"].exists():
        prof = json.loads(json.dumps(DEFAULT_PROFILE))  # deep copy
        prof["identity"]["name"] = name
        p["profile"].write_text(json.dumps(prof, indent=2), "utf-8")
    if not p["prompt"].exists():
        text = (prompt_text or DEFAULT_PROMPT).replace("{name}", name)
        p["prompt"].write_text(text, "utf-8")
    for key, default in [("posts", "[]"), ("style", "{}"), ("prefs", "[]")]:
        if not p[key].exists():
            p[key].write_text(default, "utf-8")


def delete(name: str) -> bool:
    d = PERSONAS_DIR / name
    if not d.exists():
        return False
    shutil.rmtree(d)
    if ACTIVE_FILE.exists() and ACTIVE_FILE.read_text("utf-8").strip() == name:
        remaining = list_personas()
        if remaining:
            set_active(remaining[0])
    return True


def load_profile(name: str) -> dict:
    p = get_paths(name)
    if p["profile"].exists():
        try:
            return json.loads(p["profile"].read_text("utf-8"))
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_PROFILE))


def save_profile(name: str, profile: dict):
    p = get_paths(name)
    p["dir"].mkdir(parents=True, exist_ok=True)
    p["profile"].write_text(json.dumps(profile, indent=2), "utf-8")


def load_prompt(name: str) -> str:
    p = get_paths(name)
    if p["prompt"].exists():
        return p["prompt"].read_text("utf-8")
    return DEFAULT_PROMPT.replace("{name}", name)


def save_prompt(name: str, text: str):
    p = get_paths(name)
    p["prompt"].write_text(text, "utf-8")


def load_prefs(name: str) -> list:
    p = get_paths(name)
    if p["prefs"].exists():
        try:
            return json.loads(p["prefs"].read_text("utf-8"))
        except Exception:
            pass
    return []


def save_prefs(name: str, prefs: list):
    p = get_paths(name)
    p["prefs"].write_text(json.dumps(prefs, indent=2), "utf-8")
