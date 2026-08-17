"""
Priority predictor: Random Forest trained on a fused feature space of

  1. Dense semantic text features  -- TF-IDF reduced with TruncatedSVD
     (topic-level meaning: what is this complaint about)
  2. Hand-engineered signals        -- urgency keywords, negativity,
     critical-location mentions, punctuation intensity, recurrence count
     (surface-level severity cues that word frequency alone misses)

Random Forest was chosen over the SVM used for department classification
because priority depends on interacting, non-linear combinations of these
heterogeneous signals (e.g. "no water" + "hospital" nearby + high
recurrence is Critical even though none of those alone is), which tree
ensembles capture more naturally than a linear/kernel boundary.
"""
from __future__ import annotations
import joblib
import numpy as np
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

from app.config import settings
from app.ml.feature_engineering import engineered_feature_vector, ENGINEERED_FEATURE_NAMES


@dataclass
class PriorityPrediction:
    priority: str
    score: float  # 0-1 "severity" score derived from weighted class probabilities
    probabilities: dict


class PriorityPredictor:
    def __init__(self, svd_components: int = 100):
        self.svd_components = svd_components
        self.tfidf: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.scaler: StandardScaler | None = None
        self.model: RandomForestClassifier | None = None
        self.classes_: list[str] = []
        # ordinal weights used to turn class probabilities into one 0-1 score
        self.priority_weights = {"Low": 0.15, "Medium": 0.45, "High": 0.75, "Critical": 1.0}

    def _build_text_features(self, texts: list[str], fit: bool):
        if fit:
            self.tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True, stop_words="english")
            tfidf_matrix = self.tfidf.fit_transform(texts)
            n_comp = min(self.svd_components, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
            self.svd = TruncatedSVD(n_components=max(n_comp, 2), random_state=42)
            dense = self.svd.fit_transform(tfidf_matrix)
        else:
            tfidf_matrix = self.tfidf.transform(texts)
            dense = self.svd.transform(tfidf_matrix)
        return dense

    def _build_engineered_matrix(self, texts: list[str], recurrence_counts: list[int]) -> np.ndarray:
        rows = [engineered_feature_vector(t, r) for t, r in zip(texts, recurrence_counts)]
        return np.vstack(rows)

    def _fuse(self, texts, recurrence_counts, fit: bool) -> np.ndarray:
        text_feats = self._build_text_features(texts, fit=fit)
        eng_feats = self._build_engineered_matrix(texts, recurrence_counts)
        if fit:
            self.scaler = StandardScaler()
            eng_feats = self.scaler.fit_transform(eng_feats)
        else:
            eng_feats = self.scaler.transform(eng_feats)
        return np.hstack([text_feats, eng_feats])

    def train(self, texts: list[str], labels: list[str], recurrence_counts: list[int],
              test_size: float = 0.15, random_state: int = 42, verbose: bool = True) -> dict:
        idx = np.arange(len(texts))
        idx_train, idx_test = train_test_split(
            idx, test_size=test_size, random_state=random_state, stratify=labels
        )
        texts_train = [texts[i] for i in idx_train]
        texts_test = [texts[i] for i in idx_test]
        y_train = [labels[i] for i in idx_train]
        y_test = [labels[i] for i in idx_test]
        rec_train = [recurrence_counts[i] for i in idx_train]
        rec_test = [recurrence_counts[i] for i in idx_test]

        X_train = self._fuse(texts_train, rec_train, fit=True)
        X_test = self._fuse(texts_test, rec_test, fit=False)

        self.model = RandomForestClassifier(
            n_estimators=400,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)
        self.classes_ = list(self.model.classes_)

        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        if verbose:
            print(f"[PriorityPredictor] accuracy={acc:.4f} macro_f1={f1:.4f}")
            print(classification_report(y_test, y_pred, zero_division=0))
            importances = self._top_feature_importances(top_n=10)
            print("Top engineered-feature importances:", importances)

        return {"accuracy": acc, "macro_f1": f1, "report": report}

    def _top_feature_importances(self, top_n=10):
        if self.model is None:
            return []
        n_text = self.svd.n_components
        names = [f"svd_{i}" for i in range(n_text)] + ENGINEERED_FEATURE_NAMES
        importances = self.model.feature_importances_
        ranked = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]

    def predict(self, text: str, recurrence_count: int = 0) -> PriorityPrediction:
        if self.model is None:
            raise RuntimeError("Model not loaded/trained.")
        X = self._fuse([text], [recurrence_count], fit=False)
        proba = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        proba_dict = {c: round(float(p), 4) for c, p in zip(classes, proba)}
        top_priority = max(proba_dict, key=proba_dict.get)

        # weighted severity score gives a smooth 0-1 number for sorting/SLA logic,
        # not just a hard label
        score = sum(self.priority_weights.get(c, 0.5) * p for c, p in proba_dict.items())

        return PriorityPrediction(
            priority=top_priority,
            score=round(float(score), 4),
            probabilities=proba_dict,
        )

    def save(self, path=None):
        path = path or settings.PRIORITY_MODEL_PATH
        joblib.dump({
            "tfidf": self.tfidf, "svd": self.svd, "scaler": self.scaler,
            "model": self.model, "classes": self.classes_,
            "svd_components": self.svd_components,
        }, path)

    @classmethod
    def load(cls, path=None) -> "PriorityPredictor":
        path = path or settings.PRIORITY_MODEL_PATH
        obj = joblib.load(path)
        pred = cls(svd_components=obj["svd_components"])
        pred.tfidf = obj["tfidf"]
        pred.svd = obj["svd"]
        pred.scaler = obj["scaler"]
        pred.model = obj["model"]
        pred.classes_ = obj["classes"]
        return pred
