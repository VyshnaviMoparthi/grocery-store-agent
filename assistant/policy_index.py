"""
Policy RAG index (ChromaDB + Gemini embeddings).

sync_policies()  -- the "ingestion job". Production: runs hourly on Microsoft Graph delta from SharePoint.
                    For each document only the HIGHEST version is indexed. When a new version arrives,
                    the old version's chunks are DELETED FIRST, then the new chunks are added.
search()         -- used by the search_policies tool. Always filters by audience + is_current.

Embeddings: Gemini `gemini-embedding-001`, with task types RETRIEVAL_DOCUMENT for chunks and
RETRIEVAL_QUERY for questions (Gemini tunes the vectors for each side of search).
Chroma only stores the vectors; we compute them ourselves so every call is traced in Langfuse.

Run the sync on its own:  python -m assistant.policy_index
"""
import re
import sys
from pathlib import Path

try:  # Linux servers (Streamlit Cloud) may ship an old sqlite; Chroma needs >= 3.35
    import pysqlite3  # type: ignore
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

import chromadb  # noqa: E402
from google.genai import types

from .config import (CHROMA_DIR, EMBEDDING_DIM, GEMINI_EMBEDDING_MODEL, MIN_SIMILARITY,
                     POLICY_COLLECTION, POLICY_DIR)
from .gemini import client as _genai
from .tracing import langfuse

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.S)
_BATCH = 100  # Gemini embed_content accepts up to 100 texts per request


def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Collection name includes the embedding model + size: switching models builds a fresh index
    # instead of mixing incompatible vectors.
    name = f"{POLICY_COLLECTION}__{GEMINI_EMBEDDING_MODEL}__{EMBEDDING_DIM}".replace(".", "-")
    return client.get_or_create_collection(
        name, embedding_function=None,
        metadata={"hnsw:space": "cosine", "embedding_model": GEMINI_EMBEDDING_MODEL})


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    if _genai is None:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    vectors = []
    with langfuse.start_as_current_observation(
        as_type="embedding", name=f"embed-{task_type.lower()}", model=GEMINI_EMBEDDING_MODEL,
        input={"count": len(texts), "first": texts[0][:200] if texts else None},
    ) as obs:
        for i in range(0, len(texts), _BATCH):
            res = _genai.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=texts[i:i + _BATCH],
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM),
            )
            vectors += [e.values for e in res.embeddings]
        obs.update(output={"vectors": len(vectors), "dim": EMBEDDING_DIM})
    return vectors


def parse_policy(path: Path) -> tuple[dict, str]:
    m = _FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"{path.name}: missing front matter")
    meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    meta["version"] = int(meta["version"])
    meta["source_file"] = path.name
    return meta, m.group(2)


def chunk_by_section(title: str, body: str) -> list[tuple[str, str]]:
    """One chunk per '## ' section. Each chunk starts with the doc title so it makes sense on its own."""
    chunks = []
    for part in re.split(r"\n(?=## )", body.strip()):
        lines = part.strip().splitlines()
        if not lines or lines[0].startswith("# "):  # skip the H1 title line
            lines = lines[1:]
        if not lines:
            continue
        section = lines[0].lstrip("# ").strip()
        text = "\n".join(lines[1:]).strip()
        if text:
            chunks.append((section, f"{title} - {section}\n{text}"))
    return chunks


def sync_policies(policy_dir: Path = POLICY_DIR) -> dict:
    col = _collection()

    # 1. Find the current (highest) version of each document in the source folder.
    latest: dict[str, tuple[dict, str]] = {}
    for path in sorted(policy_dir.glob("*.md")):
        meta, body = parse_policy(path)
        if meta["doc_id"] not in latest or meta["version"] > latest[meta["doc_id"]][0]["version"]:
            latest[meta["doc_id"]] = (meta, body)

    # 2. What is in the index right now?
    indexed = {md["doc_id"]: md["version"] for md in col.get(include=["metadatas"])["metadatas"]}

    stats = {"added": [], "replaced": [], "removed": [], "unchanged": []}

    # 3. Remove documents that no longer exist in the source.
    for doc_id in set(indexed) - set(latest):
        col.delete(where={"doc_id": doc_id})
        stats["removed"].append(doc_id)

    # 4. Add new docs / replace changed versions (delete old chunks FIRST).
    for doc_id, (meta, body) in latest.items():
        if indexed.get(doc_id) == meta["version"]:
            stats["unchanged"].append(doc_id)
            continue
        chunks = chunk_by_section(meta["title"], body)
        vectors = embed([text for _, text in chunks], "RETRIEVAL_DOCUMENT")  # embed before deleting

        if doc_id in indexed:
            col.delete(where={"doc_id": doc_id})
            stats["replaced"].append(f"{doc_id} v{indexed[doc_id]} -> v{meta['version']}")
        else:
            stats["added"].append(f"{doc_id} v{meta['version']}")

        col.add(
            ids=[f"{doc_id}-v{meta['version']}-{i}" for i in range(len(chunks))],
            embeddings=vectors,
            documents=[text for _, text in chunks],
            metadatas=[{
                "doc_id": doc_id, "title": meta["title"], "version": meta["version"],
                "effective_date": meta["effective_date"], "audience": meta["audience"],
                "section": section, "source_file": meta["source_file"], "is_current": True,
            } for section, _ in chunks],
        )
    stats["total_chunks"] = col.count()
    return stats


# --------------------------------------------------------------------------
# Hybrid search = vector search (meaning) + BM25 keyword search (exact words / codes),
# merged with Reciprocal Rank Fusion (RRF).
# Why: vectors understand "my truck is late", but can miss exact identifiers like
# "form DG-3", "reason code DON-01" or "POL-004". Keywords catch those.
# Production: Elasticsearch / Azure AI Search do BM25 + vectors + RRF natively.
# --------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")  # keeps codes like dg-3, don-01, pol-004 whole
_STOPWORDS = set("a an and are at be by can do does for from how i in is it my of on or our "
                 "the to we what when where which who why with you your this that policy".split())
RRF_K = 60  # standard RRF constant


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _is_code(token: str) -> bool:
    """Identifier-like tokens: contain a digit (dg-3, don-01, pol-004)."""
    return any(ch.isdigit() for ch in token)


def _bm25(query_tokens: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    import math
    n = len(docs)
    avgdl = sum(map(len, docs)) / n if n else 0
    df = {t: sum(1 for d in docs if t in d) for t in set(query_tokens)}
    scores = []
    for d in docs:
        s = 0.0
        for t in query_tokens:
            if df.get(t):
                tf = d.count(t)
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores


def search(query: str, audiences: list[str], k: int = 4, min_similarity: float = MIN_SIMILARITY) -> list[dict]:
    col = _collection()
    where = {"$and": [{"audience": {"$in": audiences}}, {"is_current": True}]}  # security trimming
    with langfuse.start_as_current_observation(as_type="retriever", name="policy-search",
                                               input={"query": query, "audiences": audiences}) as obs:
        # 1. Vector search (top 10 candidates)
        vec = col.query(query_embeddings=embed([query], "RETRIEVAL_QUERY"), n_results=10, where=where)
        vec_rank = {cid: r for r, cid in enumerate(vec["ids"][0])}
        similarity = {cid: round(1 - d, 3) for cid, d in zip(vec["ids"][0], vec["distances"][0])}

        # 2. Keyword search (BM25) over the same allowed chunks.
        #    Doc id + title are included so "POL-004" or "cold chain" match directly.
        allowed = col.get(where=where, include=["documents", "metadatas"])
        q_tokens = _tokens(query)
        doc_tokens = [_tokens(f"{md['doc_id']} {md['title']} {text}")
                      for text, md in zip(allowed["documents"], allowed["metadatas"])]
        bm25 = _bm25(q_tokens, doc_tokens)
        kw_order = sorted((i for i, s in enumerate(bm25) if s > 0), key=lambda i: -bm25[i])[:10]
        kw_rank = {allowed["ids"][i]: r for r, i in enumerate(kw_order)}
        codes = {t for t in q_tokens if _is_code(t)}
        code_hit = {allowed["ids"][i] for i, toks in enumerate(doc_tokens) if codes & set(toks)}

        # 3. Merge with RRF: score = sum over lists of 1 / (60 + rank)
        rrf = {}
        for ranks in (vec_rank, kw_rank):
            for cid, r in ranks.items():
                rrf[cid] = rrf.get(cid, 0) + 1 / (RRF_K + r + 1)

        # 4. Keep a chunk if its meaning is close enough OR it contains an exact code from the query.
        by_id = {cid: (text, md) for cid, text, md in zip(allowed["ids"], allowed["documents"], allowed["metadatas"])}
        out, dropped = [], 0
        for cid in sorted(rrf, key=lambda c: -rrf[c]):
            sim = similarity.get(cid)
            if not ((sim is not None and sim >= min_similarity) or cid in code_hit):
                dropped += 1
                continue
            text, md = by_id[cid]
            out.append({
                "doc_id": md["doc_id"], "title": md["title"], "version": md["version"],
                "effective_date": md["effective_date"], "section": md["section"], "text": text,
                "similarity": sim,
                "matched_by": "both" if cid in vec_rank and cid in kw_rank else
                              ("keyword" if cid in kw_rank else "vector"),
            })
            if len(out) == k:
                break
        obs.update(output={"returned": [(r["doc_id"], r["section"], r["similarity"], r["matched_by"])
                                        for r in out],
                           "dropped_below_threshold": dropped, "query_codes": sorted(codes)})
    return out


if __name__ == "__main__":
    print(sync_policies())
