"""
Neo4j knowledge graph — structured facts and relationships about the user.

Builds the graph (idempotent, MERGE-based), and answers natural-language
questions by generating Cypher via GraphCypherQAChain. Connection details and
the LLM model name come from personatwin.config.
"""
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_groq import ChatGroq

from personatwin import config

# ── Known schema ───────────────────────────────────────────────────────────────
# We set this manually so GraphCypherQAChain has schema context without needing
# the APOC plugin (apoc.meta.data) which is not installed in this Neo4j instance.
_SCHEMA = """
Node properties are the following:
Person     {name: STRING, role: STRING, semester: STRING, degree: STRING, grad_year: STRING}
Company    {name: STRING}
University {name: STRING}
Project    {name: STRING, github: STRING, type: STRING, status: STRING}
Skill      {name: STRING}

Relationship properties are the following:
WORKS_AT   {duration: STRING}

The relationships are the following:
(:Person)-[:WORKS_AT]->(:Company)
(:Person)-[:STUDIES_AT]->(:University)
(:Person)-[:BUILT]->(:Project)
(:Person)-[:WORKING_ON]->(:Project)
(:Person)-[:HAS_SKILL]->(:Skill)
(:Project)-[:USES]->(:Skill)

IMPORTANT — exact data values stored in the graph:
- The only Person node has name='Abdul Momin' (always use the full name, never just 'Momin')
- Company node: name='Webevis Technologies'
- University node: name='UMT'
- Project names: 'F1 Livery Detection', 'PPE Safety Detection', 'Activity Detection', 'BPO Call QA Pipeline'
- Skill names (label is always :Skill, never :Tool): 'YOLOv8', 'MediaPipe', 'CLIP', 'DeepFace', 'RetinaFace', 'LoRA', 'Whisper', 'LangChain', 'FAISS', 'Few-shot CV'
"""

# ── Connection ─────────────────────────────────────────────────────────────────
# refresh_schema=False skips the apoc.meta.data() call that requires the APOC
# plugin; we inject the schema string ourselves after construction.
graph = Neo4jGraph(
    url=config.NEO4J_URI,
    username=config.NEO4J_USERNAME,
    password=config.NEO4J_PASSWORD,
    refresh_schema=False,
)
# Inject the known schema — bypasses APOC.
# Neo4jGraph 0.9 stores it as the instance attribute `schema` (not `_schema`).
graph.schema = _SCHEMA

# ── LLM for Cypher generation ──────────────────────────────────────────────────
# GraphCypherQAChain uses this LLM to:
#   1. Read the graph schema (set above)
#   2. Convert natural language → Cypher query
#   3. Run query on Neo4j
#   4. Convert result → natural language answer
llm = ChatGroq(
    model=config.LLM_MODEL,
    temperature=config.LLM_TEMPERATURE_QUERY,  # 0 = deterministic — better for query generation
    streaming=False,
)

# ── Cypher QA Chain ────────────────────────────────────────────────────────────
cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,  # required flag in newer LangChain versions
    return_direct=True,             # skip the QA step; format results ourselves
)
# from_llm captures graph.schema at init time into graph_schema; patch it too
# so both the graph object and the chain prompt reflect the known schema.
cypher_chain.graph_schema = _SCHEMA


# ── Build queries (MERGE = idempotent: create if missing, match if present) ─────
_BUILD_QUERIES = [
    # ── Person ──────────────────────────────────────────────────────────
    "MERGE (m:Person {name: 'Abdul Momin'})"
    " SET m.role='AI/ML Engineer Intern', m.semester='6th',"
    "     m.degree='BSAI', m.grad_year='2027'",

    # ── Organizations ────────────────────────────────────────────────────
    "MERGE (w:Company    {name: 'Webevis Technologies'})",
    "MERGE (u:University {name: 'UMT'})",

    # ── Projects ─────────────────────────────────────────────────────────
    "MERGE (p1:Project {name: 'F1 Livery Detection'})"
    " SET p1.github='https://github.com/Xavierfied/f1-livery-id'",

    "MERGE (p2:Project {name: 'PPE Safety Detection'})"
    " SET p2.github='https://github.com/Xavierfied/PPE_Saftey_Detection_Yolo'",

    "MERGE (p3:Project {name: 'Activity Detection'})"
    " SET p3.github='https://github.com/Xavierfied/object-activity-detection-inference'",

    "MERGE (p4:Project {name: 'BPO Call QA Pipeline'})"
    " SET p4.type='FYP', p4.status='In Progress'",

    # ── Skills ────────────────────────────────────────────────────────────
    "MERGE (:Skill {name: 'YOLOv8'})",
    "MERGE (:Skill {name: 'MediaPipe'})",
    "MERGE (:Skill {name: 'CLIP'})",
    "MERGE (:Skill {name: 'DeepFace'})",
    "MERGE (:Skill {name: 'RetinaFace'})",
    "MERGE (:Skill {name: 'LoRA'})",
    "MERGE (:Skill {name: 'Whisper'})",
    "MERGE (:Skill {name: 'LangChain'})",
    "MERGE (:Skill {name: 'FAISS'})",
    "MERGE (:Skill {name: 'Few-shot CV'})",

    # ── Person → Organizations ────────────────────────────────────────────
    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (w:Company {name: 'Webevis Technologies'})
    MERGE (m)-[:WORKS_AT {duration: '5 months'}]->(w)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (u:University {name: 'UMT'})
    MERGE (m)-[:STUDIES_AT]->(u)
    """,

    # ── Person → Projects ─────────────────────────────────────────────────
    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (p:Project {name: 'F1 Livery Detection'})
    MERGE (m)-[:BUILT]->(p)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (p:Project {name: 'PPE Safety Detection'})
    MERGE (m)-[:BUILT]->(p)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (p:Project {name: 'Activity Detection'})
    MERGE (m)-[:BUILT]->(p)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (p:Project {name: 'BPO Call QA Pipeline'})
    MERGE (m)-[:WORKING_ON]->(p)
    """,

    # ── Projects → Skills ─────────────────────────────────────────────────
    """
    MATCH (p:Project {name: 'F1 Livery Detection'})
    MATCH (s:Skill   {name: 'YOLOv8'})
    MERGE (p)-[:USES]->(s)
    """,

    """
    MATCH (p:Project {name: 'PPE Safety Detection'})
    MATCH (s:Skill   {name: 'YOLOv8'})
    MERGE (p)-[:USES]->(s)
    """,

    """
    MATCH (p:Project {name: 'Activity Detection'})
    MATCH (s:Skill   {name: 'MediaPipe'})
    MERGE (p)-[:USES]->(s)
    """,

    """
    MATCH (p:Project {name: 'BPO Call QA Pipeline'})
    MATCH (s:Skill   {name: 'Whisper'})
    MERGE (p)-[:USES]->(s)
    """,

    """
    MATCH (p:Project {name: 'BPO Call QA Pipeline'})
    MATCH (s:Skill   {name: 'LoRA'})
    MERGE (p)-[:USES]->(s)
    """,

    # ── Person → Skills ───────────────────────────────────────────────────
    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'YOLOv8'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'CLIP'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'DeepFace'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'LangChain'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'Whisper'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'RetinaFace'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,

    """
    MATCH (m:Person {name: 'Abdul Momin'})
    MATCH (s:Skill  {name: 'LoRA'})
    MERGE (m)-[:HAS_SKILL]->(s)
    """,
]


def build_graph():
    """
    Populate Neo4j with Momin's knowledge graph.
    Safe to call multiple times — uses MERGE so no duplicates.
    """
    print("  [graph] building knowledge graph...")
    for q in _BUILD_QUERIES:
        graph.query(q.strip())
    print("  [graph] done.")


def rebuild_graph():
    """
    Wipe every node/relationship, then repopulate from scratch.
    Destructive — only invoked explicitly via `main.py --rebuild-graph`.
    """
    print("  [graph] wiping existing graph (DETACH DELETE all nodes)...")
    graph.query("MATCH (n) DETACH DELETE n")
    build_graph()


def _format_result(raw) -> str:
    """Convert raw Neo4j result (list of dicts) to a readable string."""
    if not raw:
        return "No data found."
    if isinstance(raw, list):
        lines = []
        for row in raw:
            if isinstance(row, dict):
                lines.append(", ".join(f"{k}: {v}" for k, v in row.items()))
            else:
                lines.append(str(row))
        return "\n".join(lines)
    return str(raw)


def query_graph(question: str) -> str:
    """
    Convert natural language question -> Cypher -> Neo4j result.
    return_direct=True means the chain returns raw query rows, which we
    format into a readable string ourselves — more reliable than the QA step.
    """
    try:
        result = cypher_chain.invoke({"query": question})
        return _format_result(result.get("result"))
    except Exception as e:
        return f"Graph query failed: {str(e)}"


def graph_is_populated() -> bool:
    """Check if graph already has data, avoids rebuilding every startup."""
    result = graph.query("MATCH (n) RETURN count(n) as count")
    return result[0]["count"] > 0


# ── Graph-owned reads (single source of truth for structural data) ──────────────
# These let tools derive project links / education from the graph instead of
# hardcoding a second copy that would drift out of sync.

def project_links() -> list[dict]:
    """All projects + their GitHub URLs (github may be None). Graph is the owner."""
    return graph.query(
        "MATCH (p:Project) RETURN p.name AS name, p.github AS github ORDER BY p.name"
    )


def university_name() -> str | None:
    """The university the person studies at, or None."""
    rows = graph.query(
        "MATCH (:Person)-[:STUDIES_AT]->(u:University) RETURN u.name AS name LIMIT 1"
    )
    return rows[0]["name"] if rows else None


# ── Write-through for scalars that live in BOTH the profile and the graph ───────
# role and company are profile-owned for conversation, but the graph also stores
# them (Person.role, WORKS_AT -> Company) for relationship queries. Keep them in
# sync so a profile edit can never disagree with a graph answer.

def sync_scalars(role: str | None = None, company: str | None = None) -> None:
    """Patch the graph's Person.role / Company name to match the profile."""
    if role:
        graph.query("MATCH (m:Person) SET m.role = $role", {"role": role})
    if company:
        # Rename the single linked Company node in place (preserves WORKS_AT);
        # if none is linked yet, create + link it.
        renamed = graph.query(
            "MATCH (:Person)-[:WORKS_AT]->(c:Company) SET c.name = $company RETURN c.name AS name",
            {"company": company},
        )
        if not renamed:
            graph.query(
                "MATCH (m:Person) MERGE (c:Company {name: $company}) MERGE (m)-[:WORKS_AT]->(c)",
                {"company": company},
            )


# ── Graph-owned writes (chat can edit structural data via these) ────────────────
# All MERGE/SET, all parameterized, never DELETE. The relationship type in
# add_project is chosen from a fixed allow-list (BUILT / WORKING_ON), never from
# raw user text, so the f-string interpolation is safe.

_WORKING_WORDS = {"building", "working", "working_on", "working on", "wip", "in progress", "ongoing"}


def add_project(name, relation="built", github=None, ptype=None, status=None, skills=None):
    """
    MERGE a Project, link it to the person (BUILT or WORKING_ON), and attach skills
    (each MERGEd as a Skill with HAS_SKILL on the person and USES on the project).
    Idempotent. Returns the relationship type used.
    """
    rel = "WORKING_ON" if str(relation).strip().lower() in _WORKING_WORDS else "BUILT"

    graph.query(
        "MERGE (p:Project {name:$name}) "
        "SET p.github = coalesce($github, p.github), "
        "    p.type   = coalesce($type,   p.type), "
        "    p.status = coalesce($status, p.status)",
        {"name": name, "github": github, "type": ptype, "status": status},
    )
    graph.query(
        f"MATCH (m:Person) MATCH (p:Project {{name:$name}}) MERGE (m)-[:{rel}]->(p)",
        {"name": name},
    )
    for s in (skills or []):
        s = s.strip()
        if not s:
            continue
        graph.query("MERGE (s:Skill {name:$s})", {"s": s})
        graph.query("MATCH (m:Person) MATCH (s:Skill {name:$s}) MERGE (m)-[:HAS_SKILL]->(s)", {"s": s})
        graph.query(
            "MATCH (p:Project {name:$name}) MATCH (s:Skill {name:$s}) MERGE (p)-[:USES]->(s)",
            {"name": name, "s": s},
        )
    return rel


def add_skill(name, project=None) -> bool:
    """
    MERGE a Skill + HAS_SKILL on the person. If `project` is given AND exists, also
    MERGE a USES edge. Returns True iff the project link was made.
    """
    graph.query("MERGE (s:Skill {name:$name})", {"name": name})
    graph.query("MATCH (m:Person) MATCH (s:Skill {name:$name}) MERGE (m)-[:HAS_SKILL]->(s)", {"name": name})
    if not project:
        return False
    rows = graph.query(
        "MATCH (p:Project {name:$project}) MATCH (s:Skill {name:$name}) "
        "MERGE (p)-[u:USES]->(s) RETURN count(u) AS n",
        {"project": project, "name": name},
    )
    return bool(rows and rows[0]["n"])


def set_education(university=None, degree=None, semester=None, grad_year=None) -> None:
    """Update the University (rename-in-place / create) and Person education props."""
    if university:
        renamed = graph.query(
            "MATCH (:Person)-[:STUDIES_AT]->(u:University) SET u.name=$u RETURN u.name AS name",
            {"u": university},
        )
        if not renamed:
            graph.query(
                "MATCH (m:Person) MERGE (u:University {name:$u}) MERGE (m)-[:STUDIES_AT]->(u)",
                {"u": university},
            )

    sets, params = [], {}
    if degree:
        sets.append("m.degree=$degree");       params["degree"] = degree
    if semester:
        sets.append("m.semester=$semester");   params["semester"] = semester
    if grad_year:
        sets.append("m.grad_year=$grad_year"); params["grad_year"] = grad_year
    if sets:
        graph.query("MATCH (m:Person) SET " + ", ".join(sets), params)
