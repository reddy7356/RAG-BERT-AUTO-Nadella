"""
Clinical Insight Bot — Flask RAG Server
Port 5557 | ClinicalBERT embeddings | In-memory vector index
"""

import os
import re
import time
import json
import logging
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# Import the AutoResearchClaw-generated embedder
import sys
sys.path.insert(0, str(Path(__file__).parent /
    "artifacts/rc-20260505-164603-58d2ad/stage-10/experiment"))
from embeddings import ClinicalBERTEmbedder

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("clinical-rag")

# Disk cache for embeddings — avoids re-embedding on every restart
EMBED_CACHE_DIR = Path(__file__).parent / ".embed_cache"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "local_data"
CACHE_DB = Path(__file__).parent / "processing_cache.sqlite"
TOP_K = 5
CHUNK_SIZE = 2000      # characters
CHUNK_OVERLAP = 0

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _init_cache():
    conn = sqlite3.connect(CACHE_DB, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS cache
                    (key TEXT PRIMARY KEY, value TEXT, ts TEXT)""")
    conn.commit()
    conn.close()

def _cache_get(key: str) -> Optional[dict]:
    conn = sqlite3.connect(CACHE_DB, check_same_thread=False)
    try:
        row = conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        conn.close()

def _cache_set(key: str, value: dict):
    conn = sqlite3.connect(CACHE_DB, check_same_thread=False)
    try:
        conn.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)",
                     (key, json.dumps(value), datetime.utcnow().isoformat()))
        conn.commit()
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------
def _chunk_text(text: str, case_id: str) -> List[Dict]:
    chunks = []
    i, idx = 0, 0
    while i < len(text):
        chunk = text[i:i + CHUNK_SIZE]
        chunks.append({"chunk_id": f"{case_id}_chunk_{idx}",
                        "case_id": case_id, "content": chunk})
        i += CHUNK_SIZE - CHUNK_OVERLAP
        idx += 1
    return chunks

# ---------------------------------------------------------------------------
# Clinical section parser
# ---------------------------------------------------------------------------
_SECTION_PATTERNS = {
    "diagnoses":   r"(?:diagnos\w*|assessment|impression)[:\n](.*?)(?:\n\n|\Z)",
    "medications": r"(?:medication\w*|drug\w*)[:\n](.*?)(?:\n\n|\Z)",
    "chief_complaint": r"(?:chief complaint)[:\n](.*?)(?:\n\n|\Z)",
    "vital_signs": r"(?:vital sign\w*|vitals)[:\n](.*?)(?:\n\n|\Z)",
    "allergies":   r"(?:allergi\w*)[:\n](.*?)(?:\n\n|\Z)",
    "history":     r"(?:past medical history|pmh|hpi)[:\n](.*?)(?:\n\n|\Z)",
}

def _parse_sections(text: str) -> Dict[str, str]:
    sections = {}
    lower = text.lower()
    for key, pattern in _SECTION_PATTERNS.items():
        m = re.search(pattern, lower, re.IGNORECASE | re.DOTALL)
        if m:
            raw = text[m.start(1):m.end(1)].strip()
            sections[key] = " ".join(raw.split())[:400]
    return sections

# ---------------------------------------------------------------------------
# Index build
# ---------------------------------------------------------------------------
def _embed_cache_key(chunks: List[Dict], embedder: ClinicalBERTEmbedder) -> str:
    """Hash of chunk IDs + embedder backend to detect stale cache."""
    ids = "".join(c["chunk_id"] for c in chunks)
    backend = embedder.get_model_info().get("backend", "unknown")
    return hashlib.md5(f"{ids}{backend}".encode()).hexdigest()


def _load_embed_cache(key: str):
    matrix_f = EMBED_CACHE_DIR / f"{key}.npy"
    chunks_f = EMBED_CACHE_DIR / f"{key}.json"
    if matrix_f.exists() and chunks_f.exists():
        logger.info("Loading embeddings from disk cache …")
        matrix = np.load(str(matrix_f))
        chunks = json.loads(chunks_f.read_text())
        return matrix, chunks
    return None, None


def _save_embed_cache(key: str, matrix: np.ndarray, chunks: List[Dict]):
    EMBED_CACHE_DIR.mkdir(exist_ok=True)
    np.save(str(EMBED_CACHE_DIR / f"{key}.npy"), matrix)
    (EMBED_CACHE_DIR / f"{key}.json").write_text(json.dumps(chunks))
    logger.info(f"Embeddings cached to {EMBED_CACHE_DIR}/{key}.*")


class VectorIndex:
    def __init__(self):
        self.chunks: List[Dict] = []
        self.matrix: Optional[np.ndarray] = None  # (N, 768)

    def build(self, chunks: List[Dict], embedder: ClinicalBERTEmbedder):
        cache_key = _embed_cache_key(chunks, embedder)
        cached_matrix, cached_chunks = _load_embed_cache(cache_key)

        if cached_matrix is not None:
            self.matrix = cached_matrix
            self.chunks = cached_chunks
            logger.info(f"Index loaded from cache — {len(self.chunks)} chunks")
            return

        logger.info(f"Embedding {len(chunks)} chunks (first run — will cache) …")
        texts = [c["content"] for c in chunks]
        self.matrix = embedder.embed_batch(texts, batch_size=32)
        self.chunks = chunks
        _save_embed_cache(cache_key, self.matrix, self.chunks)
        logger.info("Index built and cached.")

    def search(self, query_vec: np.ndarray, k: int = TOP_K) -> List[Dict]:
        if self.matrix is None or len(self.chunks) == 0:
            return []
        scores = self.matrix @ query_vec          # cosine (already L2-normed)
        top_idx = np.argsort(scores)[::-1][:k]
        results = []
        for i in top_idx:
            results.append({**self.chunks[i], "score": float(scores[i])})
        return results

# ---------------------------------------------------------------------------
# App globals
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

embedder: Optional[ClinicalBERTEmbedder] = None
index: Optional[VectorIndex] = None
startup_time: float = 0.0
query_count: int = 0
query_errors: int = 0

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
def _startup():
    global embedder, index, cache_conn, startup_time

    t0 = time.time()
    _init_cache()

    # Load embedder
    embedder = ClinicalBERTEmbedder(
        model_name="emilyalsentzer/Bio_ClinicalBERT",
        max_length=512,
        device="mps",
    )
    embedder.load()

    # Chunk all case files
    case_files = sorted(DATA_DIR.glob("*.txt"))
    logger.info(f"Loading {len(case_files)} case files from {DATA_DIR}")

    all_chunks: List[Dict] = []
    all_texts_for_fallback: List[str] = []

    for fpath in case_files:
        case_id = fpath.stem
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text, case_id)
        all_chunks.extend(chunks)
        all_texts_for_fallback.append(text)

    # Fit fallback if ClinicalBERT not available
    if embedder.use_fallback:
        embedder.fit_fallback(all_texts_for_fallback)

    # Build vector index
    index = VectorIndex()
    index.build(all_chunks, embedder)

    startup_time = time.time() - t0
    logger.info(f"Server ready in {startup_time:.1f}s — "
                f"{len(all_chunks)} chunks from {len(case_files)} cases")

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/api/medical_query", methods=["POST"])
def medical_query():
    global query_count, query_errors
    query_count += 1
    t0 = time.time()

    data = request.get_json(force=True)
    query_text = (data.get("query") or "").strip()
    expected_case = data.get("expected_case") or data.get("case_id")

    if not query_text:
        query_errors += 1
        return jsonify({"success": False, "error": "query is required"}), 400

    # Cache check
    cache_key = hashlib.md5(query_text.encode()).hexdigest()
    cached = _cache_get(cache_key)
    if cached:
        cached["from_cache"] = True
        cached["processing_time"] = round(time.time() - t0, 4)
        return jsonify(cached)

    try:
        qvec = embedder.embed_text(query_text)
        hits = index.search(qvec, k=TOP_K)

        sources = [h["chunk_id"] for h in hits]
        confidence = float(hits[0]["score"]) if hits else 0.0

        # Build structured clinical context
        case_contexts = []
        seen_cases = set()
        for hit in hits:
            cid = hit["case_id"]
            if cid in seen_cases:
                continue
            seen_cases.add(cid)
            sections = _parse_sections(hit["content"])
            case_contexts.append({
                "case_id": cid,
                "chunk_id": hit["chunk_id"],
                "similarity": round(hit["score"], 4),
                "excerpt": hit["content"][:300],
                **sections,
            })

        relevant_cases = len(seen_cases)
        processing_time = round(time.time() - t0, 4)

        result = {
            "success": True,
            "query": query_text,
            "sources": sources,
            "expected_case": expected_case,
            "confidence": round(confidence, 4),
            "relevant_cases": relevant_cases,
            "processing_time": processing_time,
            "cases": case_contexts,
            "model_info": embedder.get_model_info(),
            "from_cache": False,
        }
        _cache_set(cache_key, result)
        return jsonify(result)

    except Exception as e:
        query_errors += 1
        logger.exception("Query failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    ready = index is not None and index.matrix is not None
    return jsonify({
        "status": "ok" if ready else "initializing",
        "ready": ready,
        "chunks_indexed": len(index.chunks) if index else 0,
        "embedder_backend": embedder.get_model_info().get("backend") if embedder else None,
        "uptime_seconds": round(time.time() - startup_time, 1) if startup_time else 0,
    }), 200 if ready else 503


@app.route("/api/system_stats", methods=["GET"])
def system_stats():
    return jsonify({
        "total_chunks": len(index.chunks) if index else 0,
        "total_cases": len({c["case_id"] for c in index.chunks}) if index else 0,
        "query_count": query_count,
        "query_errors": query_errors,
        "cache_hits": sqlite3.connect(CACHE_DB).execute(
            "SELECT COUNT(*) FROM cache").fetchone()[0],
        "startup_time_seconds": round(startup_time, 2),
        "embedder": embedder.get_model_info() if embedder else {},
        "top_k": TOP_K,
    })


@app.route("/", methods=["GET"])
def ui():
    return """<!DOCTYPE html><html><head><title>Clinical Insight Bot</title></head>
<body><h2>Clinical Insight Bot</h2>
<input id="q" style="width:60%" placeholder="e.g. hypertension, diabetes, difficult airway">
<button onclick="query()">Search</button>
<pre id="out"></pre>
<script>
async function query(){
  const r=await fetch('/api/medical_query',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query:document.getElementById('q').value})});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}
</script></body></html>"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _startup()
    app.run(host="0.0.0.0", port=5557, debug=False)
