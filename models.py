from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Text, Boolean
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.sql import func
from database import Base

# Long project documents do not fit in MySQL's TEXT (64 KB)
BigText = Text().with_variant(LONGTEXT(), "mysql")


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="student")   # student / admin
    is_active = Column(Boolean, nullable=False, default=True, server_default="1")
    full_name = Column(String(100))
    created_at = Column(DateTime, server_default=func.now())


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    filename = Column(String(255))
    text_content = Column(BigText, nullable=False)
    char_count = Column(Integer, default=0)
    created_at = Column(DateTime, server_default=func.now())


class ExamSession(Base):
    __tablename__ = "exam_sessions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    difficulty = Column(String(10), nullable=False)                 # easy / medium / hard / mixed
    status = Column(String(20), nullable=False, default="in_progress")  # in_progress / completed
    ai_mode = Column(String(10), default="mock")                  # local / claude / mock
    num_questions = Column(Integer, nullable=False, default=5)      # planned main questions
    created_at = Column(DateTime, server_default=func.now())
    completed_at = Column(DateTime, nullable=True)


class Question(Base):
    __tablename__ = "questions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("exam_sessions.id"), nullable=False, index=True)
    order_no = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    difficulty = Column(String(10), nullable=False)
    expected_points = Column(Text)      # JSON list, never sent to the student before answering
    reference = Column(Text)            # short snippet from the document supporting the answer
    section = Column(String(200))       # document section the question came from
    chunk_uid = Column(String(100))
    asked_by = Column(String(50))       # committee member
    asked_order = Column(Integer)       # NULL = still in the pool, not shown to the student
    parent_id = Column(Integer)         # set for follow-up questions


class Answer(Base):
    __tablename__ = "answers"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    question_id = Column(Integer, ForeignKey("questions.id"), nullable=False, unique=True)
    session_id = Column(Integer, ForeignKey("exam_sessions.id"), nullable=False, index=True)
    input_type = Column(String(10), nullable=False)   # audio / text
    transcript = Column(Text, nullable=False)
    accuracy = Column(Float)
    relevance = Column(Float)
    completeness = Column(Float)
    overall = Column(Float)
    feedback = Column(Text)
    missing_terms = Column(Text)        # JSON list
    speech = Column(Text)               # JSON object (audio answers, local mode)
    ai_mode = Column(String(10), default="mock")
    created_at = Column(DateTime, server_default=func.now())


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("exam_sessions.id"), nullable=False, unique=True)
    overall_score = Column(Float)
    level = Column(String(20))
    answered_count = Column(Integer)
    total_questions = Column(Integer)
    summary = Column(Text)
    strengths = Column(Text)            # JSON list
    weaknesses = Column(Text)           # JSON list
    recommendations = Column(Text)      # JSON list
    stats = Column(Text)                # JSON: dimensions, by_level, by_section, speech
    ai_mode = Column(String(10), default="mock")
    created_at = Column(DateTime, server_default=func.now())


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(50), nullable=False, index=True)
    detail = Column(String(255))
    ip = Column(String(45))
    created_at = Column(DateTime, server_default=func.now())