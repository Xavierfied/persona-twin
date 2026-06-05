"""
Flat FAISS memory — one index + one texts file per persona.

Four public functions: add, search, clear, exists.
No class, no global state, paths derived from persona_name.
"""
import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
DIM = 384


def _paths(persona_name: str):
    base = Path("personas") / persona_name
    return base / "memory.index", base / "memory_texts.json"


def _load(persona_name: str):
    idx_path, txt_path = _paths(persona_name)
    if idx_path.exists() and txt_path.exists():
        try:
            return (
                faiss.read_index(str(idx_path)),
                json.loads(txt_path.read_text("utf-8")),
            )
        except Exception:
            pass
    return faiss.IndexFlatL2(DIM), []


def _save(persona_name: str, index, texts):
    idx_path, txt_path = _paths(persona_name)
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(idx_path))
    txt_path.write_text(json.dumps(texts, indent=2), "utf-8")


def add(text: str, persona_name: str):
    index, texts = _load(persona_name)
    vec = np.array(_MODEL.encode([text]), dtype="float32")
    index.add(vec)
    texts.append(text)
    _save(persona_name, index, texts)


def search(query: str, persona_name: str, k: int = 3) -> list[str]:
    index, texts = _load(persona_name)
    if index.ntotal == 0:
        return []
    vec = np.array(_MODEL.encode([query]), dtype="float32")
    k = min(k, index.ntotal)
    D, I = index.search(vec, k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if dist < 1.5 and idx < len(texts):
            results.append(texts[idx])
    return results


def clear(persona_name: str):
    idx_path, txt_path = _paths(persona_name)
    for p in (idx_path, txt_path):
        if p.exists():
            p.unlink()


def exists(persona_name: str) -> bool:
    idx_path, _ = _paths(persona_name)
    return idx_path.exists()
