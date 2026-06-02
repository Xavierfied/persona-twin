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

from personatwin.profile import set_field, twin_as_text, get_field
from personatwin.memory.vector import retrieve_relevant


# ── project links table (mirrors the data in personatwin/memory/graph.build_graph) ──
_PROJECT_LINKS = {
    "f1 livery detection":    "https://github.com/Xavierfied/f1-livery-id",
    "ppe safety detection":   "https://github.com/Xavierfied/PPE_Saftey_Detection_Yolo",
    "activity detection":     "https://github.com/Xavierfied/object-activity-detection-inference",
    "bpo call qa pipeline":   "(private / in progress — no public repo yet)",
}


# ── helpers ────────────────────────────────────────────────────────────────────

def _query_graph_safe(question: str) -> str:
    """Lazy-import query so a dead Neo4j won't crash startup."""
    try:
        from personatwin.memory.graph import query_graph
        return query_graph(question)
    except Exception as e:
        return f"Knowledge graph unavailable: {e}"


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
    dotted_key, value = update.split("=", 1)
    return set_field(dotted_key.strip().strip("'\""), value.strip().strip("'\""))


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
    Return GitHub repository links for Momin's projects.
    Pass a project name to get a specific link, or leave blank for all projects.
    Examples:
        get_project_links("F1 Livery Detection")
        get_project_links("")
    """
    if project_name.strip():
        key = project_name.strip().lower()
        for name, link in _PROJECT_LINKS.items():
            if key in name or name in key:
                return f"{project_name}: {link}"
        return f"No link found for '{project_name}'."
    # return all
    return "\n".join(f"- {name.title()}: {link}" for name, link in _PROJECT_LINKS.items())


@tool
def get_profile_links() -> str:
    """
    Return Momin's public profile links (GitHub, etc.).
    Use when the user asks for Momin's GitHub or portfolio.
    """
    return (
        "GitHub profile: https://github.com/Xavierfied\n"
        "University:     UMT (Bachelor of Science in AI, 6th semester, graduating 2027)\n"
        "Company:        Webevis Technologies (AI/ML Engineer Intern, ~5 months)"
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
]

_GRAPH_ONLY_NAMES = {"search_memory", "search_knowledge"}
_FAISS_ONLY_NAMES = {"query_knowledge_graph"}

TOOLS_FAISS = [t for t in TOOLS if t.name not in _FAISS_ONLY_NAMES]
TOOLS_GRAPH = [t for t in TOOLS if t.name not in _GRAPH_ONLY_NAMES]
