"""
Loads all three trained artifacts (department SVM, priority Random Forest,
FAISS/RAG index) exactly once as a module-level singleton, and exposes the
single entry point the API routes call: classify_complaint(text).

Keeping this as one service avoids re-loading multi-hundred-MB sentence
embedding models per-request, which would make the API unusably slow.
"""
from dataclasses import dataclass

from app.ml.department_classifier import DepartmentClassifier
from app.ml.priority_predictor import PriorityPredictor
from app.ml.rag import ComplaintRAG
from app.ml.feature_engineering import extract_engineered_features
from app.config import settings


@dataclass
class ClassificationResult:
    department: str
    department_confidence: float
    department_alternatives: list
    priority: str
    priority_score: float
    priority_probabilities: dict
    urgency_keyword_count: int
    negativity_score: float
    recurrence_count: int
    similar_cases: list
    drafted_response: str


class MLService:
    def __init__(self):
        self.department_model: DepartmentClassifier | None = None
        self.priority_model: PriorityPredictor | None = None
        self.rag: ComplaintRAG | None = None
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        missing = [
            p for p in [
                settings.DEPARTMENT_MODEL_PATH, settings.PRIORITY_MODEL_PATH,
                settings.FAISS_INDEX_PATH, settings.FAISS_METADATA_PATH,
            ] if not p.exists()
        ]
        if missing:
            raise RuntimeError(
                "Trained model artifacts not found: "
                f"{[str(p) for p in missing]}. Run `python -m app.ml.train` first."
            )
        self.department_model = DepartmentClassifier.load()
        self.priority_model = PriorityPredictor.load()
        self.rag = ComplaintRAG.load()
        self.loaded = True

    def classify_complaint(self, text: str) -> ClassificationResult:
        if not self.loaded:
            self.load()

        # 1. Department classification (TF-IDF + SVM)
        dept_pred = self.department_model.predict(text, top_k=3)

        # 2. Retrieve similar historical cases (RAG) -- used both for the
        #    recurrence_count feature and for the drafted response.
        similar_cases = self.rag.search(text)
        recurrence_count = sum(1 for c in similar_cases if c.similarity >= 0.72)

        # 3. Priority prediction (Random Forest on fused text + engineered features)
        priority_pred = self.priority_model.predict(text, recurrence_count=recurrence_count)

        # 4. Engineered signals (also persisted on the Complaint row for transparency)
        eng = extract_engineered_features(text, recurrence_count=recurrence_count)

        # 5. RAG-grounded draft response for staff
        drafted_response = self.rag.draft_response(
            text, dept_pred.department, priority_pred.priority, similar_cases
        )

        return ClassificationResult(
            department=dept_pred.department,
            department_confidence=dept_pred.confidence,
            department_alternatives=dept_pred.alternatives,
            priority=priority_pred.priority,
            priority_score=priority_pred.score,
            priority_probabilities=priority_pred.probabilities,
            urgency_keyword_count=eng["urgency_keyword_count"],
            negativity_score=eng["negativity_score"],
            recurrence_count=recurrence_count,
            similar_cases=similar_cases,
            drafted_response=drafted_response,
        )

    def index_new_complaint(self, complaint_id: int, text: str, department: str,
                              priority: str, status: str = "Open"):
        """Add a freshly submitted complaint into the live FAISS index so it
        becomes part of the retrieval pool for future complaints, and persist
        the updated index to disk."""
        self.rag.add(complaint_id, text, department, priority, status)
        self.rag.save()


# Module-level singleton reused across all requests.
ml_service = MLService()
