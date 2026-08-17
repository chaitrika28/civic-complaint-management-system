from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict, EmailStr


class UserRegister(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    email: str
    role: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class ComplaintCreate(BaseModel):
    citizen_name: str = Field(..., min_length=1, max_length=120)
    citizen_contact: Optional[str] = Field(None, max_length=120)
    location: str = Field(..., min_length=1, max_length=255)
    text: str = Field(..., min_length=10, description="Free-text complaint description")


class SimilarCaseOut(BaseModel):
    complaint_id: int
    text: str
    department: str
    priority: str
    status: str
    resolution_notes: Optional[str] = None
    similarity: float


class ComplaintOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    citizen_id: Optional[int] = None
    citizen_name: str
    citizen_contact: Optional[str]
    location: str
    text: str
    department: str
    department_confidence: float
    priority: str
    priority_score: float
    urgency_keyword_count: int
    negativity_score: float
    recurrence_count: int
    status: str
    resolution_notes: Optional[str]
    created_at: datetime
    updated_at: datetime
    resolved_at: Optional[datetime]


class ComplaintClassificationPreview(BaseModel):
    """Returned immediately at submission time -- the 'AI-driven' response."""
    department: str
    department_confidence: float
    department_alternatives: list[dict]
    priority: str
    priority_score: float
    priority_probabilities: dict
    similar_cases: list[SimilarCaseOut]
    drafted_response: str


class ComplaintSubmitResponse(BaseModel):
    complaint: ComplaintOut
    classification: ComplaintClassificationPreview


class StatusUpdate(BaseModel):
    status: str
    resolution_notes: Optional[str] = None


class FeedbackCreate(BaseModel):
    correct_department: Optional[str] = None
    correct_priority: Optional[str] = None
    citizen_satisfaction: Optional[int] = Field(None, ge=1, le=5)
    comments: Optional[str] = None


class DashboardStats(BaseModel):
    total_complaints: int
    open_complaints: int
    resolved_complaints: int
    by_department: dict
    by_priority: dict
    by_status: dict
    avg_resolution_hours: Optional[float]
    daily_trend: list[dict]
