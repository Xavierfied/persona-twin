"""
Smoke test for the Neo4j knowledge graph.

Run from the project root:
    python tests/test_graph.py
"""
import sys
from pathlib import Path

# Allow running as a plain script: put the project root on sys.path so that
# `import personatwin` resolves (otherwise sys.path[0] is the tests/ folder).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from personatwin.memory.graph import build_graph, query_graph, graph_is_populated

if not graph_is_populated():
    build_graph()
else:
    print("Graph already populated.")

questions = [
    "what projects has Momin built?",
    "which projects use YOLOv8?",
    "where does Momin work and study?",
    "what skills does Momin have?",
    "what is Momin working on for his FYP?",
]

for q in questions:
    print(f"\nQ: {q}")
    print(f"A: {query_graph(q)}")
