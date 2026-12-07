from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field

Difficulty = Literal["easy", "medium", "hard", "mixed"]


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")   # a client cannot send "role"
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    full_name: Optional[str] = Field(default=None, max_length=100)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    email: EmailStr
    role: str
    full_name: Optional[str] = None


class Token(BaseModel):
    access_token: str
    token_type: str
    user: Optional[UserResponse] = None


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    filename: Optional[str] = None
    char_count: int = 0
    created_at: Optional[datetime] = None
    analysis: Optional[dict] = None       # only in the upload and single-project responses


class SessionCreate(BaseModel):
    difficulty: Difficulty = "mixed"
    num_questions: int = Field(default=5, ge=3, le=15)


class QuestionOut(BaseModel):
    id: int
    order_no: int
    text: str
    difficulty: str
    answered: bool
    asked_by: str = ""
    section: str = ""
    is_followup: bool = False


class SessionOut(BaseModel):
    id: int
    project_id: int
    project_title: Optional[str] = None
    difficulty: str
    status: str
    ai_mode: str
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    questions: List[QuestionOut] = []      # only the questions asked so far
    num_questions: int = 0
    current_question_id: Optional[int] = None


class SessionListItem(BaseModel):
    id: int
    project_id: int
    project_title: Optional[str] = None
    difficulty: str
    status: str
    overall_score: Optional[float] = None
    created_at: Optional[datetime] = None


class AnswerOut(BaseModel):
    question_id: int
    input_type: str
    transcript: str
    accuracy: float
    relevance: float
    completeness: float
    overall: float
    feedback: str
    ai_mode: str
    next_question: Optional[QuestionOut] = None
    finished: bool = False


class ReportItem(BaseModel):
    question: str
    difficulty: str
    transcript: str
    overall: float
    feedback: str
    accuracy: float = 0
    relevance: float = 0
    completeness: float = 0
    asked_by: str = ""
    is_followup: bool = False


class ReportOut(BaseModel):
    session_id: int
    overall_score: float
    level: str
    answered_count: int
    total_questions: int
    summary: str
    strengths: List[str] = []
    weaknesses: List[str] = []
    recommendations: List[str] = []
    details: List[ReportItem] = []
    stats: dict = {}
    ai_mode: str
    note: str


class AdminUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    email: EmailStr
    role: str
    is_active: bool


class RoleUpdate(BaseModel):
    role: Literal["student", "admin"]


class ActiveUpdate(BaseModel):
    is_active: bool


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: Optional[int] = None
    action: str
    detail: Optional[str] = None
    ip: Optional[str] = None
    created_at: Optional[datetime] = None