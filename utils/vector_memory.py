import os
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer

# Small, fast model — 384-dim vectors. Loaded once and shared across all personas.
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
DIMENSIONS  = 384

# ------------------------

def _get_paths(index_file=None, texts_file=None):
    """
    Resolve the FAISS index + paired-texts paths for the ACTIVE persona.
    Explicit overrides win, so callers (and tests) can target a specific persona.
    """
    if index_file and texts_file:
        return Path(index_file), Path(texts_file)
    from persona_manager import get_persona_paths
    paths = get_persona_paths()
    return (
        Path(index_file) if index_file else paths["faiss"],
        Path(texts_file) if texts_file else paths["texts"],
    )


def _embed(texts):
    """Encode + L2-normalize so inner product equals cosine similarity."""
    vectors = EMBED_MODEL.encode(list(texts), normalize_embeddings=True)
    return np.array(vectors, dtype="float32")


def _load_index(index_file=None, texts_file=None):
    """Load FAISS index + paired texts from disk, or create fresh ones."""
    index_file, texts_file = _get_paths(index_file, texts_file)

    if index_file.exists() and texts_file.exists() and texts_file.stat().st_size > 0:
        index = faiss.read_index(str(index_file))
        with texts_file.open("r", encoding="utf-8") as f:
            try:
                texts = json.load(f)
            except json.JSONDecodeError:
                texts = []

        # Migrate legacy L2 index → cosine (IP) index by re-embedding texts.
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            index = faiss.IndexFlatIP(DIMENSIONS)
            if texts:
                index.add(_embed(texts))
            _save_index(index, texts, index_file, texts_file)
    else:
        index = faiss.IndexFlatIP(DIMENSIONS)  # cosine similarity (vectors are normalized)
        texts = []

    return index, texts


def _save_index(index, texts, index_file=None, texts_file=None):
    index_file, texts_file = _get_paths(index_file, texts_file)
    index_file.parent.mkdir(parents=True, exist_ok=True)
    texts_file.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_file))
    with texts_file.open("w", encoding="utf-8") as f:
        json.dump(texts, f, indent=2)


def add_to_memory(text: str, index_file=None, texts_file=None):
    """Embed a message and store it in the active persona's FAISS index."""
    index, texts = _load_index(index_file, texts_file)

    index.add(_embed([text]))
    texts.append(text)

    _save_index(index, texts, index_file, texts_file)


def retrieve_relevant(query: str, k: int = 5, index_file=None, texts_file=None) -> list[str]:
    """Find the k most semantically similar past messages to the query."""
    index, texts = _load_index(index_file, texts_file)

    if index.ntotal == 0:        # nothing stored yet
        return []

    k_actual = min(k, index.ntotal)   # can't retrieve more than what's stored
    _, I = index.search(_embed([query]), k_actual)

    return [texts[i] for i in I[0] if i < len(texts)]


def clear_vector_memory(index_file=None, texts_file=None):
    """Delete the active persona's FAISS index + paired texts."""
    index_file, texts_file = _get_paths(index_file, texts_file)
    for f in [index_file, texts_file]:
        if f.exists():
            f.unlink()
    print("Vector memory cleared.")
