"""
End-to-end training pipeline. Run with:

    python -m app.ml.train

Produces:
  models/department_classifier.joblib
  models/priority_model.joblib
  models/complaint_index.faiss
  models/complaint_index_meta.joblib
  data/complaints_seed.csv   (used to seed the MySQL/SQLite DB on first run)
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from app.ml.data_generator import generate_dataset
from app.ml.department_classifier import DepartmentClassifier
from app.ml.priority_predictor import PriorityPredictor
from app.ml.rag import ComplaintRAG
from app.config import settings


def main():
    t0 = time.time()
    print("=" * 70)
    print("STEP 1/4 -- Generating training dataset")
    print("=" * 70)
    df = generate_dataset(n_per_bucket=15)
    print(f"Generated {len(df)} labeled complaints across {df['department'].nunique()} "
          f"departments and {df['priority'].nunique()} priority levels.")

    seed_path = Path(settings.MODELS_DIR).parent / "data" / "complaints_seed.csv"
    df.to_csv(seed_path, index=False)
    print(f"Saved seed dataset -> {seed_path}")

    print("\n" + "=" * 70)
    print("STEP 2/4 -- Training department classifier (TF-IDF + SVM)")
    print("=" * 70)
    dept_clf = DepartmentClassifier()
    dept_metrics = dept_clf.train(df["text"].tolist(), df["department"].tolist())
    dept_clf.save()
    print(f"Saved -> {settings.DEPARTMENT_MODEL_PATH}")

    print("\n" + "=" * 70)
    print("STEP 3/4 -- Building RAG index (Sentence-Transformers + FAISS)")
    print("=" * 70)
    rag = ComplaintRAG()
    records = df.to_dict(orient="records")
    rag.build_index(records)
    print(f"Indexed {rag.index.ntotal} complaints into FAISS "
          f"(embedding dim={rag.dim}, model={rag.model_name})")

    # Derive a real recurrence_count feature from the RAG index itself:
    # complaints that closely resemble many others in the corpus are
    # legitimately more "recurring" issues -> higher expected priority.
    print("Computing recurrence counts from RAG index for priority training...")
    recurrence_counts = []
    for i, row in df.iterrows():
        count = rag.recurrence_count(row["text"], top_k=15)
        recurrence_counts.append(max(count - 1, 0))  # subtract self-match
    rag.save()
    print(f"Saved -> {settings.FAISS_INDEX_PATH}, {settings.FAISS_METADATA_PATH}")

    print("\n" + "=" * 70)
    print("STEP 4/4 -- Training priority predictor (Random Forest, fused features)")
    print("=" * 70)
    priority_model = PriorityPredictor(svd_components=100)
    priority_metrics = priority_model.train(
        df["text"].tolist(), df["priority"].tolist(), recurrence_counts
    )
    priority_model.save()
    print(f"Saved -> {settings.PRIORITY_MODEL_PATH}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Department classifier -- accuracy: {dept_metrics['accuracy']:.4f}, "
          f"macro-F1: {dept_metrics['macro_f1']:.4f}")
    print(f"Priority predictor     -- accuracy: {priority_metrics['accuracy']:.4f}, "
          f"macro-F1: {priority_metrics['macro_f1']:.4f}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
