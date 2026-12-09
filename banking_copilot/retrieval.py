from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .documents import Passage


class PassageIndex:
    def __init__(self, persist_dir: Path, collection_name: str = "approved_bank_documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.passages: list[Passage] = []
        self.embeddings = None
        self.encoder = None
        self.backend = "not indexed"
        self.collection = None

    def build(self, passages: list[Passage]) -> None:
        self.passages = passages
        if not passages:
            self.backend = "empty"
            return
        try:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            self.embeddings = np.asarray(self.encoder.encode(
                [p.text for p in passages], normalize_embeddings=True,
                show_progress_bar=False, batch_size=32,
            ), dtype=np.float32)
            try:
                import chromadb

                client = chromadb.PersistentClient(path=str(self.persist_dir))
                try:
                    client.delete_collection(self.collection_name)
                except Exception:
                    pass
                self.collection = client.create_collection(self.collection_name, metadata={"hnsw:space": "cosine"})
                self.collection.add(
                    ids=[p.id for p in passages],
                    documents=[p.text for p in passages],
                    metadatas=[p.metadata() for p in passages],
                    embeddings=self.embeddings.tolist(),
                )
                self.backend = "ChromaDB + sentence-transformers"
            except Exception:
                self.backend = "in-memory sentence-transformers"
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self.embeddings = self.vectorizer.fit_transform([p.text for p in passages])
            self._cosine_similarity = cosine_similarity
            self.backend = "in-memory TF-IDF fallback (install embedding dependencies for ChromaDB)"

    def search(self, query: str, top_k: int = 4) -> list[tuple[Passage, float]]:
        if not self.passages or self.embeddings is None:
            return []
        if self.encoder is not None:
            query_vector = np.asarray(self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0], dtype=np.float32)
            if self.collection is not None:
                result = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=min(top_k, len(self.passages)))
                by_id = {p.id: p for p in self.passages}
                ids, distances = result["ids"][0], result["distances"][0]
                return [(by_id[pid], max(0.0, 1.0 - float(distance))) for pid, distance in zip(ids, distances) if pid in by_id]
            scores = self.embeddings @ query_vector
        else:
            scores = self._cosine_similarity(self.vectorizer.transform([query]), self.embeddings)[0]
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.passages[int(i)], float(scores[i])) for i in order]


def retrieval_query(query: str) -> str:
    """Expand a broad depositor-rights question toward the policy's named right headings."""
    if re.search(r"\bdepositors?\b", query, re.I) and re.search(r"\bright(s)?\b", query, re.I):
        return (
            "SBI Policy on Depositors' Rights: right to fair treatment; transparency, fair and honest dealing; "
            "suitability; privacy; grievance redressal, complaints and compensation."
        )
    return query


def filter_issuer_results(query: str, results: list[tuple[Passage, float]]) -> list[tuple[Passage, float]]:
    """Keep SBI Bank debit-card and SBI Card credit-card procedures separate."""
    text = query.casefold()
    sections = lambda item: (item[0].section or "").casefold()
    asks_debit = bool(re.search(r"\b(debit|atm)\s*(?:/|-)?\s*card\b", text))
    asks_sbi_credit = bool(re.search(r"\bsbi\s+card\b", text) and re.search(r"\bcredit\s+card\b", text))
    if asks_debit and not asks_sbi_credit:
        filtered = [item for item in results if "sbi card" not in sections(item)]
        return filtered or results
    if asks_sbi_credit:
        filtered = [item for item in results if "sbi bank debit" not in sections(item)]
        return filtered or results
    return results
