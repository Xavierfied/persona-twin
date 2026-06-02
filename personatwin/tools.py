"""
All @tool definitions and the TOOLS lists for the PersonaTwin agent.

Centralised here so personatwin/agent.py stays clean (prompt, executor, chat
loop) and tools can be updated without touching the agent plumbing.

Three tool sets are exported:
    TOOLS        — everything (memory mode 'all')
    TOOLS_FAISS  — FAISS recall only; the knowledge-graph tool is removed
    TOOLS_GRAPH  — knowledge-graph only; the FAISS search tools are removed
"""
from datetime import datetime

from langchain_core.tools import tool

from personatwin import config
from personatwin.profile import set_field, twin_as_text, get_field, load_twin
from personatwin.memory.vector import retrieve_relevant


# ── helpers ────────────────────────────────────────────────────────────────────
# All graph access is lazy-imported + try/except so a dead Neo4j never crashes a
# tool — it degrades to a clear "graph offline" message instead.

def _query_graph_safe(question: str) -> str:
    """Lazy-import query so a dead Neo4j won't crash startup."""
    try:
        from personatwin.memory.graph import query_graph
        return query_graph(question)
    except Exception as e:
        return f"Knowledge graph unavailable: {e}"


def _sync_scalars_safe(role: str | None = None, company: str | None = None) -> None:
    """Write a profile scalar through to the graph; silent no-op if Neo4j is down."""
    try:
        from personatwin.memory.graph import sync_scalars
        sync_scalars(role=role, company=company)
    except Exception:
        pass  # profile is still updated; --rebuild-graph / next edit reconciles


def _parse_kv(spec: str) -> dict:
    """
    Parse a "key=value; key=value" payload into a dict (keys lowercased).
    Pairs are split on ';' so a value may itself contain commas
    (e.g. skills=LangChain, FAISS). Stray pairs without '=' are ignored.
    """
    out = {}
    for part in spec.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip().lower().strip("'\"")] = v.strip().strip("'\"")
    return out


# ── tools ──────────────────────────────────────────────────────────────────────

@tool
def get_current_time() -> str:
    """Get the current date and time. Use when the user asks what time or date it is."""
    return datetime.now().strftime("Date: %A, %B %d %Y | Time: %I:%M %p")


@tool
def get_twin_field(dotted_key: str) -> str:
    """
    Look up a specific field from the user's twin profile.
    Use when the user asks what you know about them.
    Examples of valid keys: 'identity.name', 'work.company', 'personal.pets'
    """
    return get_field(dotted_key)


@tool
def update_twin_field(update: str) -> str:
    """
    Update a field in the user's twin profile when they share new info about themselves.
    Use when the user mentions their name, job, company, skills, interests, pets, or goals.
    Format: dotted.key=value  (single string, equals sign separates key and value)
    Examples:
        identity.name=Momin
        work.company=Webevis
        work.skills=Computer Vision
    """
    if "=" not in update:
        return "Invalid format. Use: dotted.key=value"
    raw_key, raw_value = update.split("=", 1)
    key = raw_key.strip().strip("'\"")
    value = raw_value.strip().strip("'\"")
    result = set_field(key, value)

    # Write-through: role and company also live in the graph (Person.role,
    # WORKS_AT -> Company). Keep the graph in sync so it can't disagree.
    if key == "work.role":
        _sync_scalars_safe(role=value)
    elif key == "work.company":
        _sync_scalars_safe(company=value)

    return result


@tool
def get_all_twin_data() -> str:
    """
    Return the user's complete profile — all fields at once.
    Use when the user asks for all their details, everything you know about them, or a full summary.
    """
    return twin_as_text()


@tool
def search_memory(query: str) -> str:
    """
    Search past conversation history for context relevant to the current question.
    Use when the user references something from earlier that isn't in the recent chat.
    """
    results = retrieve_relevant(query, k=3)
    if not results:
        return "No relevant past context found."
    return "\n".join(f"- {r}" for r in results)


@tool
def search_knowledge(query: str) -> str:
    """
    Search long-term memory for factual context about Momin — skills, projects, experience.
    Use for broad 'what do you know about X' queries when the twin profile doesn't have
    a direct answer. Searches a wider window than search_memory.
    Do NOT use for structured relationship queries — use query_knowledge_graph for those.
    """
    results = retrieve_relevant(query, k=5)
    if not results:
        return "No relevant knowledge found."
    return "\n".join(f"- {r}" for r in results)


@tool
def get_project_links(project_name: str = "") -> str:
    """
    Return GitHub repository links for Momin's projects (read live from the
    knowledge graph — the graph is the source of truth for projects).
    Pass a project name to get a specific link, or leave blank for all projects.
    Examples:
        get_project_links("F1 Livery Detection")
        get_project_links("")
    """
    try:
        from personatwin.memory.graph import project_links
        rows = project_links()
    except Exception as e:
        return f"Project links unavailable (knowledge graph offline): {e}"

    if not rows:
        return "No projects found in the knowledge graph."

    def _link(row: dict) -> str:
        return row.get("github") or "(no public repo yet)"

    if project_name.strip():
        key = project_name.strip().lower()
        for row in rows:
            name = row["name"]
            if key in name.lower() or name.lower() in key:
                return f"{name}: {_link(row)}"
        return f"No project matching '{project_name}'."

    return "\n".join(f"- {row['name']}: {_link(row)}" for row in rows)


@tool
def get_profile_links() -> str:
    """
    Return Momin's public profile link plus current role/company/education.
    GitHub comes from config; role/company from the twin profile; university from
    the knowledge graph — no hardcoded copies, so nothing drifts out of sync.
    """
    work = load_twin().get("work", {})
    role = work.get("role") or "—"
    company = work.get("company") or "—"

    university = "—"
    try:
        from personatwin.memory.graph import university_name
        university = university_name() or "—"
    except Exception:
        pass  # graph offline — leave as placeholder

    return (
        f"GitHub profile: {config.GITHUB_PROFILE_URL}\n"
        f"Role:           {role} at {company}\n"
        f"University:     {university}"
    )


@tool
def query_knowledge_graph(question: str) -> str:
    """
    Query Abdul Momin's knowledge graph for relationship-based questions.
    Use for questions about connections between skills, projects, tools,
    companies, or education. Examples:
    - "what tools does Momin use?"
    - "which projects use YOLOv8?"
    - "where does Momin study or work?"
    - "what skills does Momin have?"
    - "what is Momin's FYP about?"
    Do NOT use for document content — use search_knowledge for that.
    """
    return _query_graph_safe(question)


# ── graph WRITE tools (chat can edit structural data; all MERGE, no deletes) ────

@tool
def add_or_update_project(spec: str) -> str:
    """
    Add or update one of Momin's projects in the knowledge graph.
    Use when Momin starts/builds/finishes a project or changes its details.
    Format — one string, ';'-separated key=value pairs (only 'name' is required):
        name=<project>; relation=built|building; status=<text>; type=<text>;
        github=<url>; skills=<comma-separated skills>
    Examples:
        name=PersonaTwin; relation=building; skills=LangChain, FAISS
        name=F1 Livery Detection; github=https://github.com/Xavierfied/f1-livery-id
    """
    fields = _parse_kv(spec)
    name = fields.get("name", "").strip()
    if not name:
        return "Need at least 'name='. e.g. name=PersonaTwin; relation=building; skills=LangChain"

    skills = [s.strip() for s in fields.get("skills", "").split(",") if s.strip()]
    try:
        from personatwin.memory.graph import add_project
        rel = add_project(
            name=name,
            relation=fields.get("relation", "built"),
            github=fields.get("github") or None,
            ptype=fields.get("type") or None,
            status=fields.get("status") or None,
            skills=skills,
        )
    except Exception as e:
        return f"Couldn't update the graph (Neo4j offline?): {e}"

    verb = "working on" if rel == "WORKING_ON" else "built"
    extra = f", using {', '.join(skills)}" if skills else ""
    return f"Saved project '{name}' (marked as {verb}){extra}."


@tool
def add_skill(spec: str) -> str:
    """
    Add a skill to Momin's knowledge graph, optionally linking it to a project.
    Format: name=<skill>   or   name=<skill>; project=<project name>
    Examples:
        name=Rust
        name=Whisper; project=BPO Call QA Pipeline
    """
    fields = _parse_kv(spec)
    name = fields.get("name", "").strip()
    if not name:
        return "Need 'name='. e.g. name=Rust; project=PersonaTwin"

    project = fields.get("project") or None
    try:
        from personatwin.memory.graph import add_skill as _add_skill
        linked = _add_skill(name, project=project)
    except Exception as e:
        return f"Couldn't update the graph (Neo4j offline?): {e}"

    if project and linked:
        return f"Added skill '{name}' and linked it to project '{project}'."
    if project and not linked:
        return f"Added skill '{name}', but found no project named '{project}' to link it to."
    return f"Added skill '{name}'."


@tool
def set_education(spec: str) -> str:
    """
    Update Momin's education in the knowledge graph.
    Format (all optional — set what changed):
        university=<name>; degree=<name>; semester=<text>; grad_year=<year>
    Example:
        university=UMT; degree=BSAI; semester=7th; grad_year=2027
    """
    fields = _parse_kv(spec)
    if not fields:
        return "Need at least one of: university=, degree=, semester=, grad_year="
    try:
        from personatwin.memory.graph import set_education as _set_edu
        _set_edu(
            university=fields.get("university") or None,
            degree=fields.get("degree") or None,
            semester=fields.get("semester") or None,
            grad_year=fields.get("grad_year") or None,
        )
    except Exception as e:
        return f"Couldn't update the graph (Neo4j offline?): {e}"
    return "Education updated: " + ", ".join(f"{k}={v}" for k, v in fields.items())


# ── tools lists (imported by personatwin/agent.py) ─────────────────────────────
TOOLS = [
    get_current_time,
    get_all_twin_data,
    get_twin_field,
    update_twin_field,
    search_memory,
    search_knowledge,
    get_project_links,
    get_profile_links,
    query_knowledge_graph,
    add_or_update_project,
    add_skill,
    set_education,
]

# Names excluded from each single-backend mode.
_EXCLUDE_IN_GRAPH = {"search_memory", "search_knowledge"}                       # FAISS-only tools
_EXCLUDE_IN_FAISS = {"query_knowledge_graph",                                   # graph read
                     "add_or_update_project", "add_skill", "set_education"}     # graph writes

TOOLS_FAISS = [t for t in TOOLS if t.name not in _EXCLUDE_IN_FAISS]
TOOLS_GRAPH = [t for t in TOOLS if t.name not in _EXCLUDE_IN_GRAPH]
