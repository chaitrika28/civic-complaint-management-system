"""
Department classifier: TF-IDF text features -> calibrated linear SVM.

We use a LinearSVC wrapped in CalibratedClassifierCV so the model gives
well-formed probability estimates (LinearSVC's decision_function scores
aren't probabilities) -- this matters because the API surfaces a
confidence score and a ranked list of alternative departments.
"""
from __future__ import annotations
import joblib
from dataclasses import dataclass
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

from app.config import settings


@dataclass
class DepartmentPrediction:
    department: str
    confidence: float
    alternatives: list[dict]  # [{department, confidence}, ...] sorted desc


class DepartmentClassifier:
    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.classes_: list[str] = []

    def build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                stop_words="english",
            )),
            ("svm", CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", max_iter=5000),
                method="sigmoid",
                cv=5,
            )),
        ])

    def train(self, texts: list[str], labels: list[str], test_size: float = 0.15,
               random_state: int = 42, verbose: bool = True) -> dict:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state,
            stratify=labels,
        )
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X_train, y_train)
        self.classes_ = list(self.pipeline.named_steps["svm"].classes_)

        y_pred = self.pipeline.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        if verbose:
            print(f"[DepartmentClassifier] accuracy={acc:.4f} macro_f1={f1:.4f}")
            print(classification_report(y_test, y_pred, zero_division=0))

        return {"accuracy": acc, "macro_f1": f1, "report": report}

    def predict(self, text: str, top_k: int = 3) -> DepartmentPrediction:
        if self.pipeline is None:
            raise RuntimeError("Model not loaded/trained.")
        proba = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps["svm"].classes_
        ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
        top_dept, top_conf = ranked[0]
        alternatives = [
            {"department": d, "confidence": round(float(c), 4)}
            for d, c in ranked[1:top_k]
        ]
        return DepartmentPrediction(
            department=top_dept,
            confidence=round(float(top_conf), 4),
            alternatives=alternatives,
        )

    def save(self, path=None):
        path = path or settings.DEPARTMENT_MODEL_PATH
        joblib.dump({"pipeline": self.pipeline, "classes": self.classes_}, path)

    @classmethod
    def load(cls, path=None) -> "DepartmentClassifier":
        path = path or settings.DEPARTMENT_MODEL_PATH
        obj = joblib.load(path)
        clf = cls()
        clf.pipeline = obj["pipeline"]
        clf.classes_ = obj["classes"]
        return clf
