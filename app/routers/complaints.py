from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.database import get_db
from app import models, schemas
from app.ml_service import ml_service
from app.config import settings
from app.auth import require_citizen, require_admin, require_any

router = APIRouter(prefix="/api/complaints", tags=["complaints"])


@router.post("", response_model=schemas.ComplaintSubmitResponse, status_code=201)
def submit_complaint(
    payload: schemas.ComplaintCreate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_citizen),
):
    """
    The core 'AI-driven' endpoint -- citizens only:
      1. Runs the TF-IDF+SVM department classifier
      2. Retrieves similar historical cases via the RAG/FAISS index
      3. Runs the Random Forest priority predictor (text + engineered features)
      4. Persists the complaint, owned by the logged-in citizen
      5. Adds the new complaint into the live FAISS index for future retrieval
    """
    result = ml_service.classify_complaint(payload.text)

    complaint = models.Complaint(
        citizen_id=current_user.id,
        citizen_name=payload.citizen_name,
        citizen_contact=payload.citizen_contact,
        location=payload.location,
        text=payload.text,
        department=result.department,
        department_confidence=result.department_confidence,
        priority=result.priority,
        priority_score=result.priority_score,
        urgency_keyword_count=result.urgency_keyword_count,
        negativity_score=result.negativity_score,
        recurrence_count=result.recurrence_count,
        status=models.StatusEnum.OPEN,
    )
    db.add(complaint)
    db.commit()
    db.refresh(complaint)

    # Register in the live retrieval index so subsequent complaints can match against it
    ml_service.index_new_complaint(
        complaint.id, complaint.text, complaint.department, complaint.priority, complaint.status.value
    )

    classification = schemas.ComplaintClassificationPreview(
        department=result.department,
        department_confidence=result.department_confidence,
        department_alternatives=result.department_alternatives,
        priority=result.priority,
        priority_score=result.priority_score,
        priority_probabilities=result.priority_probabilities,
        similar_cases=[
            schemas.SimilarCaseOut(
                complaint_id=c.complaint_id, text=c.text, department=c.department,
                priority=c.priority, status=c.status, resolution_notes=c.resolution_notes,
                similarity=c.similarity,
            ) for c in result.similar_cases
        ],
        drafted_response=result.drafted_response,
    )

    return schemas.ComplaintSubmitResponse(
        complaint=_to_out(complaint),
        classification=classification,
    )


def _to_out(c: models.Complaint) -> schemas.ComplaintOut:
    return schemas.ComplaintOut(
        id=c.id, citizen_id=c.citizen_id, citizen_name=c.citizen_name,
        citizen_contact=c.citizen_contact,
        location=c.location, text=c.text, department=c.department,
        department_confidence=c.department_confidence, priority=c.priority,
        priority_score=c.priority_score, urgency_keyword_count=c.urgency_keyword_count,
        negativity_score=c.negativity_score, recurrence_count=c.recurrence_count,
        status=c.status.value if hasattr(c.status, "value") else c.status,
        resolution_notes=c.resolution_notes, created_at=c.created_at,
        updated_at=c.updated_at, resolved_at=c.resolved_at,
    )


@router.get("", response_model=list[schemas.ComplaintOut])
def list_complaints(
    department: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(50, le=200),
    offset: int = 0,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_any),
):
    """
    Citizens: only ever see their own complaints, regardless of filters passed.
    Admins: see everything, with full filtering.
    """
    q = db.query(models.Complaint)

    if current_user.role == models.RoleEnum.CITIZEN.value or current_user.role == models.RoleEnum.CITIZEN:
        q = q.filter(models.Complaint.citizen_id == current_user.id)

    if department:
        q = q.filter(models.Complaint.department == department)
    if priority:
        q = q.filter(models.Complaint.priority == priority)
    if status:
        q = q.filter(models.Complaint.status == status)
    if search:
        q = q.filter(models.Complaint.text.ilike(f"%{search}%"))
    q = q.order_by(desc(models.Complaint.created_at)).offset(offset).limit(limit)
    return [_to_out(c) for c in q.all()]


def _get_owned_or_admin(complaint_id: int, db: Session, current_user: models.User) -> models.Complaint:
    """Shared guard: admins can access any complaint; citizens only their own."""
    c = db.query(models.Complaint).filter(models.Complaint.id == complaint_id).first()
    if not c:
        raise HTTPException(404, "Complaint not found")
    is_admin = current_user.role == models.RoleEnum.ADMIN or current_user.role == models.RoleEnum.ADMIN.value
    if not is_admin and c.citizen_id != current_user.id:
        raise HTTPException(403, "You do not have access to this complaint")
    return c


@router.get("/{complaint_id}", response_model=schemas.ComplaintOut)
def get_complaint(
    complaint_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_any),
):
    c = _get_owned_or_admin(complaint_id, db, current_user)
    return _to_out(c)


@router.get("/{complaint_id}/similar", response_model=list[schemas.SimilarCaseOut])
def get_similar_cases(
    complaint_id: int,
    top_k: int = 5,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_any),
):
    c = _get_owned_or_admin(complaint_id, db, current_user)
    if not ml_service.loaded:
        ml_service.load()
    cases = ml_service.rag.search(c.text, top_k=top_k, exclude_id=complaint_id)
    return [
        schemas.SimilarCaseOut(
            complaint_id=x.complaint_id, text=x.text, department=x.department,
            priority=x.priority, status=x.status, resolution_notes=x.resolution_notes,
            similarity=x.similarity,
        ) for x in cases
    ]


@router.patch("/{complaint_id}/status", response_model=schemas.ComplaintOut)
def update_status(
    complaint_id: int,
    payload: schemas.StatusUpdate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_admin),
):
    """Admin-only: citizens cannot change complaint status."""
    c = db.query(models.Complaint).filter(models.Complaint.id == complaint_id).first()
    if not c:
        raise HTTPException(404, "Complaint not found")
    if payload.status not in [s.value for s in models.StatusEnum]:
        raise HTTPException(400, f"Invalid status. Must be one of {[s.value for s in models.StatusEnum]}")

    c.status = models.StatusEnum(payload.status)
    if payload.resolution_notes:
        c.resolution_notes = payload.resolution_notes
    if payload.status == models.StatusEnum.RESOLVED.value:
        c.resolved_at = datetime.utcnow()
    c.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(c)
    return _to_out(c)


@router.post("/{complaint_id}/feedback", status_code=201)
def submit_feedback(
    complaint_id: int,
    payload: schemas.FeedbackCreate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(require_admin),
):
    """
    Admin-only: captures staff corrections, feeding periodic retraining
    (active-learning style) in a production deployment. Kept as a
    first-class table rather than silently overwriting model predictions.
    """
    c = db.query(models.Complaint).filter(models.Complaint.id == complaint_id).first()
    if not c:
        raise HTTPException(404, "Complaint not found")

    fb = models.ComplaintFeedback(
        complaint_id=complaint_id,
        correct_department=payload.correct_department,
        correct_priority=payload.correct_priority,
        citizen_satisfaction=payload.citizen_satisfaction,
        comments=payload.comments,
    )
    db.add(fb)

    if payload.correct_department and payload.correct_department != c.department:
        c.department = payload.correct_department
        c.is_department_overridden = True
    if payload.correct_priority and payload.correct_priority != c.priority:
        c.priority = payload.correct_priority

    db.commit()
    return {"message": "Feedback recorded", "complaint_id": complaint_id}


@router.get("/meta/options")
def get_meta_options():
    """Departments/priorities/statuses for populating dashboard filter dropdowns. Public."""
    return {
        "departments": settings.DEPARTMENTS,
        "priorities": settings.PRIORITY_LEVELS,
        "statuses": [s.value for s in models.StatusEnum],
    }
