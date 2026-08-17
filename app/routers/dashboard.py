from datetime import datetime, timedelta
from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database import get_db
from app import models, schemas
from app.auth import require_admin

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/stats", response_model=schemas.DashboardStats)
def get_stats(db: Session = Depends(get_db), current_user: models.User = Depends(require_admin)):
    total = db.query(func.count(models.Complaint.id)).scalar() or 0
    open_count = db.query(func.count(models.Complaint.id)).filter(
        models.Complaint.status == models.StatusEnum.OPEN
    ).scalar() or 0
    resolved_count = db.query(func.count(models.Complaint.id)).filter(
        models.Complaint.status == models.StatusEnum.RESOLVED
    ).scalar() or 0

    by_department = dict(
        db.query(models.Complaint.department, func.count(models.Complaint.id))
        .group_by(models.Complaint.department).all()
    )
    by_priority = dict(
        db.query(models.Complaint.priority, func.count(models.Complaint.id))
        .group_by(models.Complaint.priority).all()
    )
    by_status = dict(
        db.query(models.Complaint.status, func.count(models.Complaint.id))
        .group_by(models.Complaint.status).all()
    )
    by_status = {k.value if hasattr(k, "value") else k: v for k, v in by_status.items()}

    resolved_rows = db.query(models.Complaint.created_at, models.Complaint.resolved_at).filter(
        models.Complaint.resolved_at.isnot(None)
    ).all()
    if resolved_rows:
        hours = [
            (r.resolved_at - r.created_at).total_seconds() / 3600.0
            for r in resolved_rows if r.resolved_at and r.created_at
        ]
        avg_resolution_hours = round(sum(hours) / len(hours), 2) if hours else None
    else:
        avg_resolution_hours = None

    since = datetime.utcnow() - timedelta(days=14)
    trend_rows = (
        db.query(func.date(models.Complaint.created_at), func.count(models.Complaint.id))
        .filter(models.Complaint.created_at >= since)
        .group_by(func.date(models.Complaint.created_at))
        .order_by(func.date(models.Complaint.created_at))
        .all()
    )
    daily_trend = [{"date": str(d), "count": c} for d, c in trend_rows]

    return schemas.DashboardStats(
        total_complaints=total,
        open_complaints=open_count,
        resolved_complaints=resolved_count,
        by_department=by_department,
        by_priority=by_priority,
        by_status=by_status,
        avg_resolution_hours=avg_resolution_hours,
        daily_trend=daily_trend,
    )


@router.get("/high-priority-queue", response_model=list[schemas.ComplaintOut])
def high_priority_queue(db: Session = Depends(get_db), current_user: models.User = Depends(require_admin)):
    """Sorted worklist for staff -- Critical/High first, then by recency."""
    from app.routers.complaints import _to_out
    priority_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    rows = db.query(models.Complaint).filter(
        models.Complaint.status.in_([models.StatusEnum.OPEN, models.StatusEnum.IN_PROGRESS])
    ).all()
    rows.sort(key=lambda c: (priority_order.get(c.priority, 4), -c.created_at.timestamp()))
    return [_to_out(c) for c in rows[:50]]
