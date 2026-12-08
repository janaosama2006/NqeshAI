import json
import os
import re
from typing import List, Optional
#from download_models import download_all
#download_all()

from fastapi import (FastAPI, Depends, HTTPException, status, Request, Query,
                     UploadFile, File, Form, Response)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer
from sqlalchemy import func
from sqlalchemy.orm import Session
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import jwt

import ai_service
import documents
import exam_logic
import models
import schemas
from database import engine, Base, SessionLocal
from security import (get_password_hash, verify_password, create_access_token,
                      SECRET_KEY, ALGORITHM)

Base.metadata.create_all(bind=engine)
ai_service.warmup()          # loads the local models once (no-op in other modes)

app = FastAPI(title="Nqesh Backend")

origins = [o.strip() for o in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

REPORT_NOTE = ("Scores are an AI-assisted estimate to help you practise. "
               "They are not an official grade.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def log_event(db: Session, action: str, user_id=None, detail=None, ip=None):
    db.add(models.AuditLog(action=action, user_id=user_id, detail=(detail or "")[:255], ip=ip))
    db.commit()


def client_ip(request: Request):
    return request.client.host if request.client else None


# ------------------------------------------------------------------ auth
#@app.get("/")
#def read_root():
  #  return {"message": "Welcome to Nqesh Backend API!"}


@app.get("/ai/status")
def ai_status():
    return {"mode": ai_service.MODE, "claude": ai_service.USES_CLAUDE, "llm": ai_service.USES_CLAUDE or ai_service.MODE == "gemini"}


@app.post("/register", response_model=schemas.UserResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def register_user(request: Request, user: schemas.UserCreate, db: Session = Depends(get_db)):
    email = user.email.lower()
    if db.query(models.User).filter(models.User.email == email).first():
        raise HTTPException(status_code=400, detail="Email is already registered")
    if db.query(models.User).filter(models.User.username == user.username).first():
        raise HTTPException(status_code=400, detail="Username is already taken")
    new_user = models.User(username=user.username, email=email,
                           hashed_password=get_password_hash(user.password),
                           role="student", full_name=user.full_name)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    log_event(db, "register", new_user.id, None, client_ip(request))
    return new_user


@app.post("/login", response_model=schemas.Token)
@limiter.limit("5/minute")
def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends(),
          db: Session = Depends(get_db)):
    ip = client_ip(request)
    user = db.query(models.User).filter(models.User.email == form_data.username.lower()).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        log_event(db, "login_failed", user.id if user else None, f"email={form_data.username}", ip)
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    if not user.is_active:
        log_event(db, "login_blocked", user.id, "account disabled", ip)
        raise HTTPException(status_code=403, detail="This account is disabled.")
    log_event(db, "login_success", user.id, None, ip)
    token = create_access_token({"sub": str(user.id)})
    return {"access_token": token, "token_type": "bearer", "user": user}


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    exc = HTTPException(status_code=401, detail="Could not validate credentials",
                        headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise exc
    except jwt.PyJWTError:
        raise exc
    user = db.query(models.User).filter(models.User.id == int(user_id)).first()
    if user is None or not user.is_active:
        raise exc
    return user


def require_role(*roles):
    def checker(current_user: models.User = Depends(get_current_user)):
        if current_user.role not in roles:
            raise HTTPException(status_code=403, detail="Not enough permissions")
        return current_user
    return checker


@app.get("/me", response_model=schemas.UserResponse)
def read_me(current_user: models.User = Depends(get_current_user)):
    return current_user


# -------------------------------------------------------------- projects
def own_project(db: Session, project_id: int, user: models.User) -> models.Project:
    p = db.query(models.Project).filter(models.Project.id == project_id,
                                        models.Project.user_id == user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


def own_session(db: Session, session_id: int, user: models.User) -> models.ExamSession:
    s = db.query(models.ExamSession).filter(models.ExamSession.id == session_id,
                                            models.ExamSession.user_id == user.id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")
    return s


def delete_session_rows(db: Session, session_id: int):
    db.query(models.Answer).filter(models.Answer.session_id == session_id).delete()
    db.query(models.Question).filter(models.Question.session_id == session_id).delete()
    db.query(models.Report).filter(models.Report.session_id == session_id).delete()
    db.query(models.ExamSession).filter(models.ExamSession.id == session_id).delete()


def project_out(p: models.Project, analysis: bool = True) -> dict:
    return {"id": p.id, "title": p.title, "filename": p.filename, "char_count": p.char_count,
            "created_at": p.created_at, "analysis": documents.analyze_text(p.text_content) if analysis else None}


@app.post("/projects", response_model=schemas.ProjectResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def upload_project(request: Request, files: List[UploadFile] = File(...), title: Optional[str] = Form(None),
                   user: models.User = Depends(require_role("student", "admin")),
                   db: Session = Depends(get_db)):
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 1 and 10 files.")
    parts, names = [], []
    for file in files:
        data = file.file.read(documents.MAX_DOC_BYTES + 1)
        if len(data) > documents.MAX_DOC_BYTES:
            raise HTTPException(status_code=413, detail="File is too large (max 10 MB).")
        try:
            text, kind = documents.extract_text(data, min_chars=0 if len(files) > 1 else documents.MIN_TEXT_CHARS)
        except documents.DocumentError as e:
            raise HTTPException(status_code=400, detail=str(e))
        name = os.path.basename(file.filename or f"project.{kind}")[:100]
        names.append(name)
        parts.append(text if len(files) == 1 else f"{name}\n{text}")
    text = "\n\n".join(parts)[:documents.MAX_TEXT_CHARS * 2]
    if len(text) < documents.MIN_TEXT_CHARS:
        raise HTTPException(status_code=400, detail="The documents have too little readable text.")
    filename = ", ".join(names)[:255]
    clean_title = (title or "").strip()[:200] or os.path.splitext(names[0])[0][:200] or "Untitled project"
    project = models.Project(user_id=user.id, title=clean_title, filename=filename,
                             text_content=text, char_count=len(text))
    db.add(project)
    db.commit()
    db.refresh(project)
    log_event(db, "project_uploaded", user.id, f"project_id={project.id}, files={len(files)}", client_ip(request))
    return project_out(project)


@app.get("/projects", response_model=List[schemas.ProjectResponse])
def list_projects(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (db.query(models.Project).filter(models.Project.user_id == user.id)
            .order_by(models.Project.id.desc()).all())
    return [project_out(p, analysis=False) for p in rows]


@app.get("/projects/{project_id}", response_model=schemas.ProjectResponse)
def get_project(project_id: int, user: models.User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    return project_out(own_project(db, project_id, user))


@app.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: int, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    project = own_project(db, project_id, user)
    for s in db.query(models.ExamSession).filter(models.ExamSession.project_id == project.id).all():
        delete_session_rows(db, s.id)
    db.delete(project)
    db.commit()
    log_event(db, "project_deleted", user.id, f"project_id={project_id}")


# -------------------------------------------------------------- sessions
def question_out(q: models.Question, answered: bool) -> dict:
    # expected_points and reference are never sent to the student
    return {"id": q.id, "order_no": q.asked_order, "text": q.text, "difficulty": q.difficulty,
            "answered": answered, "asked_by": q.asked_by or "", "section": q.section or "",
            "is_followup": q.parent_id is not None}


def asked_questions(db: Session, session_id: int):
    return (db.query(models.Question)
            .filter(models.Question.session_id == session_id, models.Question.asked_order.isnot(None))
            .order_by(models.Question.asked_order).all())


def pool_questions(db: Session, session_id: int):
    return (db.query(models.Question)
            .filter(models.Question.session_id == session_id, models.Question.asked_order.is_(None),
                    models.Question.parent_id.is_(None))
            .order_by(models.Question.order_no).all())


def session_out(db: Session, s: models.ExamSession) -> dict:
    project = db.query(models.Project).filter(models.Project.id == s.project_id).first()
    questions = asked_questions(db, s.id)
    answered = {a.question_id for a in db.query(models.Answer).filter(models.Answer.session_id == s.id).all()}
    current = next((q.id for q in questions if q.id not in answered), None)
    return {
        "id": s.id, "project_id": s.project_id,
        "project_title": project.title if project else None,
        "difficulty": s.difficulty, "status": s.status, "ai_mode": s.ai_mode or "mock",
        "created_at": s.created_at, "completed_at": s.completed_at,
        "num_questions": s.num_questions,
        "current_question_id": current if s.status == "in_progress" else None,
        "questions": [question_out(q, q.id in answered) for q in questions],
    }


@app.post("/projects/{project_id}/sessions", response_model=schemas.SessionOut,
          status_code=status.HTTP_201_CREATED)
@limiter.limit("5/minute")
def create_session(request: Request, project_id: int, data: schemas.SessionCreate,
                   user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = own_project(db, project_id, user)
    try:
        questions = ai_service.generate_questions(project.text_content, data.difficulty, data.num_questions)
    except ai_service.AIError:
        log_event(db, "questions_failed", user.id, f"project_id={project_id}", client_ip(request))
        raise HTTPException(status_code=503, detail="The question generator is unavailable right now. Please try again.")
    # "mixed" starts at medium and adapts; otherwise every question has the chosen level
    start = "medium" if data.difficulty == "mixed" else data.difficulty
    available = len(questions)
    session = models.ExamSession(user_id=user.id, project_id=project.id,
                                 difficulty=data.difficulty, ai_mode=ai_service.MODE,
                                 num_questions=min(data.num_questions, available))
    db.add(session)
    db.flush()
    rows = [models.Question(session_id=session.id, order_no=i, text=q["text"],
                            difficulty=q["difficulty"],
                            expected_points=json.dumps(q["expected_points"], ensure_ascii=False),
                            reference=q["reference"], section=q["section"], chunk_uid=q["uid"],
                            asked_by=exam_logic.COMMITTEE[q["difficulty"]])
            for i, q in enumerate(questions, 1)]
    db.add_all(rows)
    exam_logic.pick_question(rows, start).asked_order = 1
    db.commit()
    db.refresh(session)
    log_event(db, "session_created", user.id, f"session_id={session.id}", client_ip(request))
    return session_out(db, session)


@app.get("/sessions", response_model=List[schemas.SessionListItem])
def list_sessions(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (db.query(models.ExamSession, models.Project.title, models.Report.overall_score)
            .join(models.Project, models.Project.id == models.ExamSession.project_id)
            .outerjoin(models.Report, models.Report.session_id == models.ExamSession.id)
            .filter(models.ExamSession.user_id == user.id)
            .order_by(models.ExamSession.id.desc()).all())
    return [{"id": s.id, "project_id": s.project_id, "project_title": t, "difficulty": s.difficulty,
             "status": s.status, "overall_score": score, "created_at": s.created_at}
            for s, t, score in rows]


@app.get("/sessions/{session_id}", response_model=schemas.SessionOut)
def get_session(session_id: int, user: models.User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    return session_out(db, own_session(db, session_id, user))


@app.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: int, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    own_session(db, session_id, user)
    delete_session_rows(db, session_id)
    db.commit()


# --------------------------------------------------------------- answers
def answer_out(a: models.Answer) -> dict:
    return {"question_id": a.question_id, "input_type": a.input_type, "transcript": a.transcript,
            "accuracy": a.accuracy, "relevance": a.relevance, "completeness": a.completeness,
            "overall": a.overall, "feedback": a.feedback, "ai_mode": a.ai_mode or "mock"}


def advance(db: Session, session: models.ExamSession, question: models.Question, result: dict):
    """Choose what to ask next: a follow-up, a new question at the adapted level, or nothing."""
    asked = asked_questions(db, session.id)
    order = max(q.asked_order for q in asked) + 1
    if question.parent_id is None and exam_logic.needs_followup(
            result["accuracy"], result["completeness"], result["missing_terms"]):
        follow = models.Question(
            session_id=session.id, order_no=question.order_no, parent_id=question.id, asked_order=order,
            text=exam_logic.followup_text(result["missing_terms"], ai_service._is_arabic(question.text)), difficulty=question.difficulty,
            expected_points=json.dumps(result["missing_points"], ensure_ascii=False),
            reference=" ".join(result["missing_points"]) or question.reference,
            section=question.section, chunk_uid=question.chunk_uid, asked_by=question.asked_by)
        db.add(follow)
        db.flush()
        return follow
    mains = [q for q in asked if q.parent_id is None]
    if len(mains) >= session.num_questions:
        return None
    level = session.difficulty
    if level == "mixed":
        # adapt from the last MAIN answer (a follow-up does not change the level)
        last = mains[-1]
        score = db.query(models.Answer.overall).filter(models.Answer.question_id == last.id).scalar()
        level = exam_logic.next_level(last.difficulty, score or 0.0)
    chosen = exam_logic.pick_question(pool_questions(db, session.id), level)
    if chosen:
        chosen.asked_order = order
        db.flush()
    return chosen


SPEECH_KEYS = ("duration", "wpm", "words", "fillers", "filler_ratio", "confidence")


def parse_speech(raw: Optional[str]) -> Optional[dict]:
    """Only known numeric keys are kept, so a client cannot store arbitrary data."""
    try:
        d = json.loads(raw) if raw else None
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    out = {k: d[k] for k in SPEECH_KEYS if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)}
    return out if len(out) == len(SPEECH_KEYS) else None


@app.post("/sessions/{session_id}/transcribe")
@limiter.limit("20/minute")
def transcribe(request: Request, session_id: int, audio: UploadFile = File(...),
               user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Speech to text only. The student can edit the transcript before sending the answer."""
    session = own_session(db, session_id, user)
    if session.status != "in_progress":
        raise HTTPException(status_code=400, detail="This session is already completed.")
    data = audio.file.read(documents.MAX_AUDIO_BYTES + 1)
    if len(data) > documents.MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio is too large (max 10 MB).")
    mime = documents.detect_audio(data)
    if mime is None:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")
    try:
        transcript, speech = ai_service.transcribe_audio(data, mime)
    except ai_service.AIError:
        raise HTTPException(status_code=503, detail="Speech recognition is unavailable right now. Please try again.")
    if not transcript:
        raise HTTPException(status_code=400, detail="No speech was detected. Please record again.")
    return {"transcript": transcript, "speech": speech}


@app.get("/stats")
def my_stats(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Numbers for the student's dashboard and analytics pages."""
    projects = db.query(models.Project).filter(models.Project.user_id == user.id).count()
    rows = (db.query(models.ExamSession, models.Project.title, models.Report)
            .join(models.Project, models.Project.id == models.ExamSession.project_id)
            .outerjoin(models.Report, models.Report.session_id == models.ExamSession.id)
            .filter(models.ExamSession.user_id == user.id)
            .order_by(models.ExamSession.id).all())
    topics = {}
    for _, _, rep in rows:
        if rep:
            for k, v in (json.loads(rep.stats or "{}").get("by_section") or {}).items():
                topics.setdefault(k, []).append(v)
    return {"projects": projects,
            "topics": {k: round(sum(v) / len(v), 1) for k, v in topics.items()},
            "sessions": [{"id": s.id, "project_id": s.project_id, "title": title, "created_at": s.created_at,
                          "score": rep.overall_score if rep else None} for s, title, rep in rows]}


@app.post("/sessions/{session_id}/questions/{question_id}/answer", response_model=schemas.AnswerOut)
@limiter.limit("20/minute")
def answer_question(request: Request, session_id: int, question_id: int,
                    audio: Optional[UploadFile] = File(None), text: Optional[str] = Form(None),
                    skip: bool = Form(False), speech_json: Optional[str] = Form(None, alias="speech"),
                    user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    session = own_session(db, session_id, user)
    if session.status != "in_progress":
        raise HTTPException(status_code=400, detail="This session is already completed.")
    question = db.query(models.Question).filter(models.Question.id == question_id,
                                                models.Question.session_id == session.id).first()
    if not question or question.asked_order is None:
        raise HTTPException(status_code=404, detail="Question not found")
    if db.query(models.Answer).filter(models.Answer.question_id == question.id).first():
        raise HTTPException(status_code=400, detail="This question was already answered.")
    if not skip and (audio is None) == (not (text or "").strip()):
        raise HTTPException(status_code=400, detail="Send either an audio file or a text answer.")

    speech = None
    if audio is not None:
        data = audio.file.read(documents.MAX_AUDIO_BYTES + 1)
        if len(data) > documents.MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio is too large (max 10 MB).")
        mime = documents.detect_audio(data)
        if mime is None:
            raise HTTPException(status_code=400, detail="Unsupported audio format.")
        try:
            transcript, speech = ai_service.transcribe_audio(data, mime)
        except ai_service.AIError:
            raise HTTPException(status_code=503, detail="Speech recognition is unavailable right now. Please try again.")
        input_type = "audio"
        if not transcript:
            raise HTTPException(status_code=400, detail="No speech was detected. Please record again.")
    elif skip:
        transcript, input_type = "", "text"          # skipped question: scored as zero
    else:
        transcript, input_type = text.strip()[:3000], "text"
        speech = parse_speech(speech_json)           # metrics from /transcribe, sent back with the edited transcript
        if speech:
            input_type = "audio"

    project = db.query(models.Project).filter(models.Project.id == session.project_id).first()
    try:
        result = ai_service.evaluate_answer(
            {"text": question.text, "difficulty": question.difficulty,
             "expected_points": json.loads(question.expected_points or "[]"),
             "reference": question.reference or "", "uid": question.chunk_uid or ""},
            transcript, project.text_content)
    except ai_service.AIError:
        log_event(db, "evaluation_failed", user.id, f"question_id={question_id}", client_ip(request))
        raise HTTPException(status_code=503, detail="The evaluator is unavailable right now. Please try again.")

    answer = models.Answer(question_id=question.id, session_id=session.id, input_type=input_type,
                           transcript=transcript, accuracy=result["accuracy"],
                           relevance=result["relevance"], completeness=result["completeness"],
                           overall=result["overall"], feedback=result["feedback"],
                           missing_terms=json.dumps(result["missing_terms"], ensure_ascii=False),
                           speech=json.dumps(speech) if speech else None,
                           ai_mode=ai_service.MODE)
    db.add(answer)
    db.flush()
    following = advance(db, session, question, result)
    db.commit()
    db.refresh(answer)
    log_event(db, "answer_submitted", user.id, f"question_id={question_id}, {input_type}", client_ip(request))
    return {**answer_out(answer), "finished": following is None,
            "next_question": question_out(following, False) if following else None}


@app.get("/sessions/{session_id}/questions/{question_id}/audio")
@limiter.limit("30/minute")
def question_audio(request: Request, session_id: int, question_id: int,
                   user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    own_session(db, session_id, user)
    q = db.query(models.Question).filter(models.Question.id == question_id,
                                         models.Question.session_id == session_id).first()
    if not q or q.asked_order is None:
        raise HTTPException(status_code=404, detail="Question not found")
    try:
        return Response(content=ai_service.speak(q.text), media_type="audio/mpeg")
    except ai_service.AIError:
        raise HTTPException(status_code=503, detail="Question audio is unavailable right now.")


# ---------------------------------------------------------------- report
def report_out(db: Session, report: models.Report) -> dict:
    rows = (db.query(models.Question, models.Answer)
            .outerjoin(models.Answer, models.Answer.question_id == models.Question.id)
            .filter(models.Question.session_id == report.session_id)
            .order_by(models.Question.asked_order).all())
    details = [{"question": q.text, "difficulty": q.difficulty, "transcript": a.transcript,
                "overall": a.overall, "feedback": a.feedback, "accuracy": a.accuracy,
                "relevance": a.relevance, "completeness": a.completeness, "asked_by": q.asked_by or "",
                "is_followup": q.parent_id is not None} for q, a in rows if a]
    return {
        "session_id": report.session_id, "overall_score": report.overall_score,
        "level": report.level, "answered_count": report.answered_count,
        "total_questions": report.total_questions, "summary": report.summary or "",
        "strengths": json.loads(report.strengths or "[]"),
        "weaknesses": json.loads(report.weaknesses or "[]"),
        "recommendations": json.loads(report.recommendations or "[]"),
        "details": details, "stats": json.loads(report.stats or "{}"), "ai_mode": report.ai_mode or "mock", "note": REPORT_NOTE,
    }


@app.post("/sessions/{session_id}/finish", response_model=schemas.ReportOut)
@limiter.limit("5/minute")
def finish_session(request: Request, session_id: int, user: models.User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    session = own_session(db, session_id, user)
    existing = db.query(models.Report).filter(models.Report.session_id == session.id).first()
    if existing:
        return report_out(db, existing)
    rows = (db.query(models.Question, models.Answer)
            .join(models.Answer, models.Answer.question_id == models.Question.id)
            .filter(models.Question.session_id == session.id)
            .order_by(models.Question.asked_order).all())
    # follow-ups are shown in the details but do not change the final score
    items = [{"question": q.text, "difficulty": q.difficulty, "section": q.section or "",
              "transcript": a.transcript, "accuracy": a.accuracy, "relevance": a.relevance,
              "completeness": a.completeness, "overall": a.overall, "feedback": a.feedback,
              "missing_terms": json.loads(a.missing_terms or "[]"),
              "speech": json.loads(a.speech) if a.speech else None}
             for q, a in rows if q.parent_id is None]
    if not items:
        raise HTTPException(status_code=400, detail="Answer at least one question first.")
    try:
        extra = ai_service.build_report(items)
    except ai_service.AIError:
        raise HTTPException(status_code=503, detail="The report generator is unavailable right now. Please try again.")
    total = session.num_questions
    overall = exam_logic.overall_score(items, total)
    report = models.Report(session_id=session.id, overall_score=overall,
                           level=ai_service.level_of(overall), answered_count=len(items),
                           total_questions=total, summary=extra["summary"],
                           strengths=json.dumps(extra["strengths"], ensure_ascii=False),
                           weaknesses=json.dumps(extra["weaknesses"], ensure_ascii=False),
                           recommendations=json.dumps(extra["recommendations"], ensure_ascii=False),
                           stats=json.dumps(extra["stats"], ensure_ascii=False),
                           ai_mode=ai_service.MODE)
    db.add(report)
    session.status = "completed"
    session.completed_at = func.now()
    db.commit()
    db.refresh(report)
    log_event(db, "session_finished", user.id, f"session_id={session.id}", client_ip(request))
    return report_out(db, report)


@app.get("/sessions/{session_id}/report", response_model=schemas.ReportOut)
def get_report(session_id: int, user: models.User = Depends(get_current_user),
               db: Session = Depends(get_db)):
    own_session(db, session_id, user)
    report = db.query(models.Report).filter(models.Report.session_id == session_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="No report yet. Finish the session first.")
    return report_out(db, report)


# ----------------------------------------------------------------- admin
@app.get("/admin/users", response_model=List[schemas.AdminUserResponse])
def admin_users(admin: models.User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    return db.query(models.User).order_by(models.User.id).all()


@app.patch("/admin/users/{user_id}/role", response_model=schemas.AdminUserResponse)
def admin_set_role(user_id: int, data: schemas.RoleUpdate,
                   admin: models.User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="You cannot change your own role.")
    target = db.query(models.User).filter(models.User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")
    target.role = data.role
    db.commit()
    db.refresh(target)
    log_event(db, "role_changed", admin.id, f"user_id={user_id}, role={data.role}")
    return target


@app.patch("/admin/users/{user_id}/active", response_model=schemas.AdminUserResponse)
def admin_set_active(user_id: int, data: schemas.ActiveUpdate,
                     admin: models.User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="You cannot disable your own account.")
    target = db.query(models.User).filter(models.User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")
    target.is_active = data.is_active
    db.commit()
    db.refresh(target)
    log_event(db, "account_active_changed", admin.id, f"user_id={user_id}, active={data.is_active}")
    return target


@app.get("/admin/stats")
def admin_stats(admin: models.User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    return {
        "users": db.query(models.User).count(),
        "projects": db.query(models.Project).count(),
        "sessions": db.query(models.ExamSession).count(),
        "completed_sessions": db.query(models.ExamSession)
                                .filter(models.ExamSession.status == "completed").count(),
        "answers": db.query(models.Answer).count(),
    }


@app.get("/admin/audit-logs", response_model=List[schemas.AuditLogResponse])
def audit_logs(action: Optional[str] = None, limit: int = Query(50, ge=1, le=200),
               admin: models.User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    q = db.query(models.AuditLog)
    if action:
        q = q.filter(models.AuditLog.action == action)
    return q.order_by(models.AuditLog.id.desc()).limit(limit).all()

from fastapi.staticfiles import StaticFiles

# لازم يكون آخر سطر، بعد كل الـ endpoints
app.mount("/", StaticFiles(directory="static", html=True), name="static")