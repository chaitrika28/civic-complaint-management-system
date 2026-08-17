"""
Creates a government admin account. Admins cannot self-register through the
public API (that endpoint only creates citizen accounts) -- provisioning
them is an intentional, separate step, run by whoever administers the system.

Usage:
    python -m app.create_admin
"""
import sys
import getpass
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.database import Base, engine, SessionLocal
from app import models
from app.auth import hash_password


def main():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    print("=== Create Government Admin Account ===")
    name = input("Full name: ").strip()
    email = input("Email: ").strip().lower()
    password = getpass.getpass("Password (min 6 chars, hidden while typing): ")

    if len(password) < 6:
        print("Password must be at least 6 characters.")
        db.close()
        return

    existing = db.query(models.User).filter(models.User.email == email).first()
    if existing:
        print(f"An account with email '{email}' already exists (role={existing.role}).")
        db.close()
        return

    admin = models.User(
        name=name,
        email=email,
        hashed_password=hash_password(password),
        role=models.RoleEnum.ADMIN,
    )
    db.add(admin)
    db.commit()
    print(f"\nAdmin account created: {email}. You can now log in via /api/auth/login.")
    db.close()


if __name__ == "__main__":
    main()
