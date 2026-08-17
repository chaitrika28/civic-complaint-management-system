"""
Retrieval-Augmented context module.

Pipeline:
  1. Every complaint is embedded with a Sentence-Transformers bi-encoder.
  2. Embeddings are L2-normalized and stored in a FAISS IndexFlatIP
     (inner product on normalized vectors == cosine similarity).
  3. At submission time we retrieve the top-k most similar historical
     complaints. Their department/priority act as a cross-check signal,
     and their resolution notes are threaded into a template-based
     "drafted response" so staff get a context-aware starting point
     instead of writing every reply from scratch.

FAISS index and a parallel metadata store (joblib) are kept in sync by
row position: FAISS row i <-> metadata[i].
"""
from __future__ import annotations
import faiss
import joblib
import numpy as np
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer

from app.config import settings


@dataclass
class RetrievedCase:
    complaint_id: int
    text: str
    department: str
    priority: str
    status: str
    resolution_notes: str | None
    similarity: float


class ComplaintRAG:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.embedder = SentenceTransformer(self.model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata: list[dict] = []  # row-aligned with self.index

    # ---------------------------------------------------------------- #
    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(vecs)
        return vecs.astype("float32")

    def build_index(self, complaint_records: list[dict]):
        """
        complaint_records: list of dicts with keys
          id, text, department, priority, status, resolution_notes
        """
        texts = [r["text"] for r in complaint_records]
        vecs = self._encode(texts)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)
        self.metadata = [
            {
                "complaint_id": r["id"],
                "text": r["text"],
                "department": r["department"],
                "priority": r["priority"],
                "status": r.get("status", "Resolved"),
                "resolution_notes": r.get("resolution_notes"),
            }
            for r in complaint_records
        ]

    def add(self, complaint_id: int, text: str, department: str, priority: str,
            status: str, resolution_notes: str | None = None) -> int:
        """Add a single new complaint to the live index. Returns its faiss row id."""
        vec = self._encode([text])
        self.index.add(vec)
        self.metadata.append({
            "complaint_id": complaint_id, "text": text, "department": department,
            "priority": priority, "status": status, "resolution_notes": resolution_notes,
        })
        return self.index.ntotal - 1

    def search(self, text: str, top_k: int = None, exclude_id: int = None) -> list[RetrievedCase]:
        if self.index.ntotal == 0:
            return []
        top_k = top_k or settings.RAG_TOP_K
        query_vec = self._encode([text])
        k = min(top_k + 1, self.index.ntotal)  # +1 buffer in case we exclude self
        scores, idxs = self.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if exclude_id is not None and meta["complaint_id"] == exclude_id:
                continue
            results.append(RetrievedCase(
                complaint_id=meta["complaint_id"], text=meta["text"],
                department=meta["department"], priority=meta["priority"],
                status=meta["status"], resolution_notes=meta["resolution_notes"],
                similarity=round(float(score), 4),
            ))
            if len(results) == top_k:
                break
        return results

    def recurrence_count(self, text: str, location_hint: str = None,
                          similarity_threshold: float = 0.72, top_k: int = 15) -> int:
        """Approximate 'how many similar complaints already exist' -- used as
        an engineered feature for the priority model (repeat issues escalate)."""
        cases = self.search(text, top_k=top_k)
        return sum(1 for c in cases if c.similarity >= similarity_threshold)

    # ---------------------------------------------------------------- #
    def draft_response(self, text: str, department: str, priority: str,
                        similar_cases: list[RetrievedCase]) -> str:
        """
        Template-based, context-aware draft reply for staff to edit/send.
        Grounds the draft in real resolution notes from similar past cases
        rather than generating free-form (and potentially unreliable) text.
        """
        resolved_precedents = [c for c in similar_cases if c.resolution_notes]

        opening = (
            f"Thank you for reporting this issue. It has been classified under "
            f"**{department}** with **{priority}** priority and assigned for review."
        )

        if resolved_precedents:
            best = resolved_precedents[0]
            body = (
                f"\n\nWe found {len(resolved_precedents)} similar case(s) handled previously. "
                f"The most similar one (similarity {best.similarity:.0%}) was resolved as follows: "
                f"\"{best.resolution_notes.strip()}\" "
                f"A similar resolution approach is being evaluated for your complaint."
            )
        elif similar_cases:
            body = (
                f"\n\nThis appears related to {len(similar_cases)} other report(s) currently "
                f"in our system for the same area/issue type, which will be reviewed together "
                f"to identify a common root cause."
            )
        else:
            body = "\n\nThis has been logged as a new issue type for this area and will be reviewed by the department team."

        closing = "\n\nYou can track the status of your complaint using your complaint ID on the dashboard."
        return opening + body + closing

    # ---------------------------------------------------------------- #
    def save(self, index_path=None, meta_path=None):
        index_path = index_path or settings.FAISS_INDEX_PATH
        meta_path = meta_path or settings.FAISS_METADATA_PATH
        faiss.write_index(self.index, str(index_path))
        joblib.dump({"metadata": self.metadata, "model_name": self.model_name}, meta_path)

    @classmethod
    def load(cls, index_path=None, meta_path=None) -> "ComplaintRAG":
        index_path = index_path or settings.FAISS_INDEX_PATH
        meta_path = meta_path or settings.FAISS_METADATA_PATH
        obj = joblib.load(meta_path)
        rag = cls(model_name=obj["model_name"])
        rag.index = faiss.read_index(str(index_path))
        rag.metadata = obj["metadata"]
        return rag
