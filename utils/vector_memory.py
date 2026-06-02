import os
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer

# Small, fast model - 684 DIM vector
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
DIMENSIONS  = 384

BASE_DIR = Path(__file__).resolve().parent.parent
MEMORIES_DIR = BASE_DIR / "memories"
HISTORY_DIR = BASE_DIR / "history"
INDEX_FILE = MEMORIES_DIR / "vector_memory.index"
TEXTS_FILE = HISTORY_DIR / "vector_texts.json"

MEMORIES_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------

def _embed(texts):
    """Encode + L2-normalize so inner product equals cosine similarity."""
    vectors = EMBED_MODEL.encode(list(texts), normalize_embeddings=True)
    return np.array(vectors, dtype="float32")


def _load_index():
    """Load FAISS index + paired texts from disk, or create fresh ones."""
    if os.path.exists(INDEX_FILE) and os.path.exists(TEXTS_FILE) and TEXTS_FILE.stat().st_size > 0:
        index = faiss.read_index(str(INDEX_FILE))
        with TEXTS_FILE.open("r", encoding="utf-8") as f:
            try:
                texts = json.load(f)
            except json.JSONDecodeError:
                texts = []

        # Migrate legacy L2 index → cosine (IP) index by re-embedding texts.
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            index = faiss.IndexFlatIP(DIMENSIONS)
            if texts:
                index.add(_embed(texts))
            _save_index(index, texts)
    else:
        index = faiss.IndexFlatIP(DIMENSIONS)  # cosine similarity (vectors are normalized)
        texts = []

    return index, texts

def _save_index(index, texts):
    MEMORIES_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with TEXTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(texts, f, indent=2)


def add_to_memory(text: str):
    """Embed a message and store it in the FAISS index."""
    index, texts = _load_index()

    index.add(_embed([text]))
    texts.append(text)

    _save_index(index, texts)


def retrieve_relevant(query: str, k: int = 5) -> list[str]:
    """Find the k most semantically similar past messages to the query."""
    index, texts = _load_index()

    if index.ntotal == 0:        # nothing stored yet
        return []

    k_actual = min(k, index.ntotal)   # can't retrieve more than what's stored
    _, I = index.search(_embed([query]), k_actual)

    return [texts[i] for i in I[0] if i < len(texts)]


def clear_vector_memory():
    for f in [INDEX_FILE, TEXTS_FILE]:
        if f.exists():
            f.unlink()
    print("Vector memory cleared.")