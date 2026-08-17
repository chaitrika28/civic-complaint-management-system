import enum
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Float, Enum, ForeignKey, Boolean
)
from sqlalchemy.orm import relationship
from app.database import Base


class RoleEnum(str, enum.Enum):
    CITIZEN = "citizen"
    ADMIN = "admin"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    role = Column(Enum(RoleEnum), nullable=False, default=RoleEnum.CITIZEN)
    created_at = Column(DateTime, default=datetime.utcnow)

    complaints = relationship("Complaint", back_populates="citizen")


class StatusEnum(str, enum.Enum):
    OPEN = "Open"
    IN_PROGRESS = "In Progress"
    RESOLVED = "Resolved"
    CLOSED = "Closed"


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)

    # --- Owner (nullable so historical/seed data without an account still loads) ---
    citizen_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    citizen = relationship("User", back_populates="complaints")

    # --- Citizen-submitted fields ---
    citizen_name = Column(String(120), nullable=False)
    citizen_contact = Column(String(120), nullable=True)
    location = Column(String(255), nullable=False)
    text = Column(Text, nullable=False)

    # --- Model outputs ---
    department = Column(String(120), nullable=False, index=True)
    department_confidence = Column(Float, nullable=False, default=0.0)

    priority = Column(String(20), nullable=False, index=True)
    priority_score = Column(Float, nullable=False, default=0.0)

    # --- Engineered / derived signals (kept for auditability & retraining) ---
    urgency_keyword_count = Column(Integer, default=0)
    negativity_score = Column(Float, default=0.0)
    recurrence_count = Column(Integer, default=0)  # similar complaints nearby recently

    # --- Workflow ---
    status = Column(Enum(StatusEnum), default=StatusEnum.OPEN, nullable=False)
    resolution_notes = Column(Text, nullable=True)
    is_department_overridden = Column(Boolean, default=False)

    # --- RAG bookkeeping ---
    faiss_id = Column(Integer, nullable=True, index=True)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)

    feedback = relationship("ComplaintFeedback", back_populates="complaint", uselist=False)


class ComplaintFeedback(Base):
    """Citizen or staff corrections -- valuable for periodic model retraining."""
    __tablename__ = "complaint_feedback"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id"), nullable=False)
    correct_department = Column(String(120), nullable=True)
    correct_priority = Column(String(20), nullable=True)
    citizen_satisfaction = Column(Integer, nullable=True)  # 1-5
    comments = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    complaint = relationship("Complaint", back_populates="feedback")
