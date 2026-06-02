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
