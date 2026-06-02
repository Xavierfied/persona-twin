"""
Central configuration for PersonaTwin.

Every path, model name, and tunable lives here so the rest of the package never
has to compute `Path(__file__).parent.parent...` or read os.environ directly.
Import what you need:  `from personatwin import config`  then `config.TWIN_FILE`.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, here, at package-config import time.
load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
# This file lives at  <root>/personatwin/config.py  → parent.parent == <root>.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
MEMORIES_DIR = DATA_DIR / "memories"
HISTORY_DIR  = DATA_DIR / "history"

# memories/ — persona, profile, and the FAISS index
PERSONA_FILE = MEMORIES_DIR / "personainfo.txt"
TWIN_FILE    = MEMORIES_DIR / "twin_profile.json"
INDEX_FILE   = MEMORIES_DIR / "vector_memory.index"

# history/ — conversational artifacts
TEXTS_FILE = HISTORY_DIR / "vector_texts.json"
PREF_FILE  = HISTORY_DIR / "preferences.json"

# Make sure the data dirs exist before anything tries to read/write them.
MEMORIES_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

# ── LLM (Groq) ───────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL    = "qwen/qwen3-32b"   # do not change — agent + Cypher both rely on it
LLM_TEMPERATURE_CHAT  = 0.7                 # conversational agent
LLM_TEMPERATURE_QUERY = 0.0                 # deterministic Cypher generation

# ── Memory mode ──────────────────────────────────────────────────────────────
# 'all'   → FAISS recall + knowledge-graph tool both available
# 'faiss' → FAISS recall only (graph tool removed)
# 'graph' → knowledge-graph only (FAISS search tools removed)
VALID_MODES  = ("all", "faiss", "graph")
DEFAULT_MODE = "all"

# ── Embeddings (FAISS) ───────────────────────────────────────────────────────
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIMENSIONS = 384

# ── Neo4j ────────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# ── Static personal links ────────────────────────────────────────────────────
# A genuinely static personal URL with no home in the profile schema or the
# relationship graph — kept here as the single source so it can't drift.
GITHUB_PROFILE_URL = "https://github.com/Xavierfied"
