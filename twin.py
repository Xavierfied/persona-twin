import json
from pathlib import Path

TWIN_FILE = Path(__file__).resolve().parent / "memories" / "twin_profile.json"

DEFAULT_PROFILE = {
    "identity": {
        "name"     : "",
        "age"      : "",
        "location" : ""
    },

    "work": {
        "role"   : "",
        "company": "",
        "skills" : [],
        "stack"  : []
    },

    "personal": {
        "interests": [],
        "pets"     : {},
        "goals"    : []
    },

    "context": {
        "current_projects": [],
        "notes"           : ""
    }
}


"""_____________________________________________________________________________________________
"""


def _twin_path(profile_path=None) -> Path:
    """
    Resolve the profile.json path. Explicit path wins; otherwise use the ACTIVE
    persona's profile so every twin read/write stays isolated per persona.
    Falls back to the legacy single-file path if the persona layer is unavailable.
    """
    if profile_path:
        return Path(profile_path)
    try:
        from persona_manager import get_persona_paths
        return get_persona_paths()["profile"]
    except Exception:
        return TWIN_FILE


def load_twin(profile_path=None) -> dict:
    path = _twin_path(profile_path)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    raise ValueError("Empty File")
                return json.loads(content)
        except (json.JSONDecodeError, ValueError):
            # File exists but is empty/corrupted -> reset to default
            save_twin(DEFAULT_PROFILE, path)
            return DEFAULT_PROFILE

    save_twin(DEFAULT_PROFILE, path)
    return DEFAULT_PROFILE


def save_twin(profile: dict, profile_path=None):
    path = _twin_path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def get_field(dotted_key: str) -> str:
    # Reads nested field using dot notation. e.g, get_field("work.company") -> "Webevis"

    profile = load_twin()
    keys = dotted_key.strip().strip("'\"").split(".")
    value = profile

    try:
        for k in keys:
            value = value[k]
        return str(value) if value else f"'{dotted_key}' is not set yet."
    except KeyError:
        return f"Field '{dotted_key}' does not exist in the twin profile."
    

def set_field(dotted_key: str, new_value: str) -> str:
    """
    Update a nested field using dot notation.
    e.g. set_field("work.company", "Google")

    Handles:
    - string fields  → direct replace
    - list fields    → append if not already present
    - dict fields    → not directly settable (returns error)
    """
    profile = load_twin()
    keys = dotted_key.strip().strip("'\"").split(".")
    target = profile

    try:
        # walk to the parent of the target key
        for k in keys[:-1]:
            target = target[k]

        final_key = keys[-1]
        current = target[final_key]

        if isinstance(current, list):
            # avoid duplicates
            if new_value not in current:
                current.append(new_value)
                target[final_key] = current
            else:
                return f"'{new_value}' is already in {dotted_key}."

        elif isinstance(current, dict):
            return f"'{dotted_key}' is a nested object — set a specific subfield instead."

        else:
            target[final_key] = new_value

        save_twin(profile)
        return f"Updated {dotted_key} → {new_value}"

    except KeyError:
        return f"Field '{dotted_key}' does not exist in the twin profile."


def twin_as_text() -> str:
    """
    Converts the full twin profile into a readable text block
    injected into the agent's system prompt.
    """
    profile = load_twin()

    # skip empty fields so prompt stays clean
    def _render(obj, indent=0) -> str:
        lines = []
        pad = "  " * indent
        for k, v in obj.items():
            if isinstance(v, dict):
                if any(v.values()):  # only render if has content
                    lines.append(f"{pad}{k}:")
                    lines.append(_render(v, indent + 1))
            elif isinstance(v, list):
                if v:
                    lines.append(f"{pad}{k}: {', '.join(str(i) for i in v)}")
            else:
                if v:
                    lines.append(f"{pad}{k}: {v}")
        return "\n".join(lines)

    rendered = _render(profile)
    if not rendered.strip():
        return ""
    return f"\n[User Twin Profile]\n{rendered}"