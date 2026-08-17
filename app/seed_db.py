"""
Seeds the database with the historical complaints generated during training
(data/complaints_seed.csv), so the dashboard has realistic data to show and
the FAISS index (built in app/ml/train.py from the same file) stays aligned
with what's in the DB.

Run after training:
    python -m app.ml.train
    python -m app.seed_db
"""
import sys
import random
from pathlib import Path
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from app.database import Base, engine, SessionLocal
from app import models
from app.config import settings
from app.ml.feature_engineering import extract_engineered_features
from app.auth import hash_password

random.seed(7)


def ensure_demo_accounts(db):
    """
    Creates two ready-to-use demo accounts so graders/interviewers can log
    in immediately without registering: one citizen, one admin.
    Skips creation if the emails are already taken.
    """
    demo_accounts = [
        {"name": "Demo Citizen", "email": "citizen@demo.local", "password": "citizen123", "role": models.RoleEnum.CITIZEN},
        {"name": "Demo Admin", "email": "admin@demo.local", "password": "admin123", "role": models.RoleEnum.ADMIN},
    ]
    created = []
    for acc in demo_accounts:
        existing = db.query(models.User).filter(models.User.email == acc["email"]).first()
        if existing:
            continue
        user = models.User(
            name=acc["name"], email=acc["email"],
            hashed_password=hash_password(acc["password"]), role=acc["role"],
        )
        db.add(user)
        created.append(acc)
    db.commit()
    if created:
        print("Demo accounts created:")
        for acc in created:
            print(f"  {acc['role'].value:8s} -> email: {acc['email']:20s} password: {acc['password']}")
    return db.query(models.User).filter(models.User.role == models.RoleEnum.CITIZEN).first()


def main():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    demo_citizen = ensure_demo_accounts(db)

    seed_path = Path(settings.MODELS_DIR).parent / "data" / "complaints_seed.csv"
    if not seed_path.exists():
        print(f"Seed file not found at {seed_path}. Run `python -m app.ml.train` first.")
        db.close()
        return

    df = pd.read_csv(seed_path)

    existing = db.query(models.Complaint).count()
    if existing > 0:
        print(f"Database already has {existing} complaints. Skipping complaint seed to avoid duplicates.")
        db.close()
        return

    sample_names = [
        "R. Kumar", "A. Sharma", "P. Nair", "S. Reddy", "M. Iyer", "K. Das",
        "V. Rao", "N. Pillai", "T. Menon", "J. Fernandes", "L. Gupta", "D. Verma",
    ]

    now = datetime.utcnow()
    for _, row in df.iterrows():
        eng = extract_engineered_features(row["text"])
        created_at = now - timedelta(days=random.randint(0, 13), hours=random.randint(0, 23))
        status = row["status"]
        resolved_at = None
        if status == "Resolved":
            resolved_at = created_at + timedelta(hours=random.randint(4, 96))

        complaint = models.Complaint(
            citizen_id=demo_citizen.id if demo_citizen else None,
            citizen_name=random.choice(sample_names),
            citizen_contact=None,
            location=row["location"],
            text=row["text"],
            department=row["department"],
            department_confidence=round(random.uniform(0.78, 0.98), 4),
            priority=row["priority"],
            priority_score=round(random.uniform(0.5, 0.95), 4),
            urgency_keyword_count=eng["urgency_keyword_count"],
            negativity_score=eng["negativity_score"],
            recurrence_count=random.randint(0, 4),
            status=models.StatusEnum(status),
            resolution_notes=row["resolution_notes"] if pd.notna(row["resolution_notes"]) else None,
            created_at=created_at,
            updated_at=resolved_at or created_at,
            resolved_at=resolved_at,
        )
        db.add(complaint)

    db.commit()
    count = db.query(models.Complaint).count()
    db.close()
    print(f"Seeded {count} complaints into the database.")


if __name__ == "__main__":
    main()
