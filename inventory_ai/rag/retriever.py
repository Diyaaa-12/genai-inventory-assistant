"""Policy retrieval (the R in RAG): find the policy sections that answer a question.

Primary: ChromaDB vector store with its default embedding model (all-MiniLM-L6-v2,
run locally via ONNX). Each chunk is turned into a 384-number vector that captures
its meaning; a question is embedded the same way and the closest chunks
(cosine distance) are returned, so "who signs off big orders?" finds the approval
policy even without the word "approval".

Fallback: TF-IDF + cosine similarity (scikit-learn). Used if Chroma or the
embedding model cannot load (e.g. no internet for the first model download), or
when RAG_BACKEND=tfidf. It matches words, not meaning, but needs nothing extra.

Both filter by department: a Food Court question only searches Food Court
policies plus the ones that apply to everyone ("all"). Every hit carries its
doc_id, section, version and effective date, so the answer can cite its source.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from inventory_ai import config
from inventory_ai.rag.documents import Chunk, corpus_fingerprint, load_chunks

log = logging.getLogger(__name__)


@dataclass
class PolicyHit:
    doc_id: str
    title: str
    section: str
    department: str
    version: str
    effective_date: str
    text: str
    score: float          # similarity, higher = more relevant

    def to_dict(self) -> dict:
        return asdict(self)


def _allowed(chunk_department: str, department: str | None) -> bool:
    return department is None or chunk_department in (department, "all")


class TfidfRetriever:
    backend = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, department: str | None = None, k: int = 3) -> list[PolicyHit]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        order = [i for i in np.argsort(-scores) if _allowed(self.chunks[i].department, department)]
        return [_hit(self.chunks[i], float(scores[i])) for i in order[:k]]


class ChromaRetriever:
    backend = "chroma"

    def __init__(self, chunks: list[Chunk]):
        import chromadb   # imported here so a broken install only disables this class
        from chromadb.utils import embedding_functions

        self.chunks = {c.chunk_id: c for c in chunks}
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        name = f"policies_{corpus_fingerprint()}"   # new name whenever any policy file changes
        existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        for old in existing:
            if old.startswith("policies_") and old != name:
                client.delete_collection(old)        # drop indexes of older policy versions
        self.collection = client.get_or_create_collection(
            name, embedding_function=embedding_functions.DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"})
        if self.collection.count() != len(chunks):
            self.collection.upsert(
                ids=[c.chunk_id for c in chunks], documents=[c.text for c in chunks],
                metadatas=[{"department": c.department, "doc_id": c.doc_id, "version": c.version} for c in chunks])

    def search(self, query: str, department: str | None = None, k: int = 3) -> list[PolicyHit]:
        where = None if department is None else {"department": {"$in": [department, "all"]}}
        res = self.collection.query(query_texts=[query], n_results=k, where=where)
        # Chroma returns cosine DISTANCE (0 = identical); similarity = 1 - distance.
        return [_hit(self.chunks[cid], 1 - float(dist)) for cid, dist in zip(res["ids"][0], res["distances"][0])]


def _hit(c: Chunk, score: float) -> PolicyHit:
    return PolicyHit(c.doc_id, c.title, c.section, c.department, c.version, c.effective_date, c.text,
                     round(score, 4))


_retriever = None


def get_retriever(backend: str | None = None):
    """Build once and reuse. backend: 'chroma' | 'tfidf' | None (env RAG_BACKEND, default chroma)."""
    global _retriever
    backend = backend or os.getenv("RAG_BACKEND", "chroma")
    if _retriever is not None and _retriever.backend == backend:
        return _retriever
    chunks = load_chunks()
    if backend == "chroma":
        try:
            _retriever = ChromaRetriever(chunks)
            return _retriever
        except Exception as exc:   # any failure: missing model download, sqlite version, ...
            log.warning("Chroma unavailable (%s); using TF-IDF fallback", exc)
    _retriever = TfidfRetriever(chunks)
    return _retriever


def retrieve(query: str, department: str | None = None, k: int = 3) -> list[PolicyHit]:
    return get_retriever().search(query, department, k)
