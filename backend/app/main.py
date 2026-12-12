from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import joblib
from anyio import to_thread
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.db.database import get_db
from app.db.models import Ticket, User
from app.logging_config import logger
from app.ml.predictor import predict_ticket
from app.routes.agent import router as agent_router
from app.routes.auth import router as auth_router
from app.routes.rag import close_rag, router as rag_router
from app.schemas import TicketIn, TicketOut


# Find the folder that contains this file: app/
APP_DIR = Path(__file__).resolve().parent

# The trained ML files are stored in app/ml/.
MODEL_PATH = APP_DIR / "ml" / "model.joblib"
VECTORIZER_PATH = APP_DIR / "ml" / "vectorizer.joblib"

# These variables hold the loaded model and vectorizer after startup.
model = None
vectorizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML files once when the server starts."""
    global model, vectorizer

    try:
        # Loading here avoids reading the model files again for every request.
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        logger.info("ML model and vectorizer loaded successfully.")
    except Exception:
        logger.exception("Failed to load ML model or vectorizer.")
        raise

    try:
        yield
    finally:
        app.state.agent = None
        await to_thread.run_sync(close_rag, app)


# Create the FastAPI application.
app = FastAPI(
    title="AgentProofAI API",
    description=(
        "Enterprise Agentic Customer Support & AI Reliability Platform. "
        "Resolve intelligently. Evaluate continuously. Deploy confidently."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(rag_router)
app.include_router(agent_router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status, duration, and authenticated user if present."""
    started_at = perf_counter()
    request.state.user_email = "anonymous"

    def logged_user():
        if request.url.path.startswith("/api/v1/agent/"):
            return "authenticated" if request.state.user_email != "anonymous" else "anonymous"
        return request.state.user_email

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (perf_counter() - started_at) * 1000
        logger.exception(
            "request_completed method=%s path=%s status_code=500 duration_ms=%.2f user=%s",
            request.method,
            request.url.path,
            duration_ms,
            logged_user(),
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    logger.info(
        "request_completed method=%s path=%s status_code=%s duration_ms=%.2f user=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        logged_user(),
    )
    return response


@app.get("/health")
def health_check():
    """Return a small response to confirm the API server is running."""
    return {"status": "ok"}


@app.post("/tickets", response_model=TicketOut)
def classify_ticket(
    ticket: TicketIn,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Predict the category for one support ticket and save it."""
    logger.info("Authenticated user %s requested ticket creation.", current_user.email)

    try:
        predicted_category, _ = predict_ticket(ticket.text, model, vectorizer)
    except Exception as exc:
        logger.exception("Prediction failed for user=%s.", current_user.email)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again later.",
        ) from exc

    # Create a database row with the original ticket text and prediction.
    db_ticket = Ticket(text=ticket.text, predicted_category=predicted_category)

    try:
        # Save the ticket permanently in PostgreSQL.
        db.add(db_ticket)
        db.commit()

        # Reload the row so generated values like id and created_at are present.
        db.refresh(db_ticket)
    except Exception as exc:
        db.rollback()
        logger.exception("Ticket save failed for user=%s.", current_user.email)
        raise HTTPException(
            status_code=500,
            detail="Ticket was predicted but could not be saved.",
        ) from exc

    logger.info(
        "Ticket created id=%s predicted_category=%s user=%s",
        db_ticket.id,
        db_ticket.predicted_category,
        current_user.email,
    )
    return db_ticket


@app.get("/tickets", response_model=list[TicketOut])
def list_tickets(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return saved tickets with simple pagination."""
    logger.info(
        "Authenticated user %s requested ticket list skip=%s limit=%s.",
        current_user.email,
        skip,
        limit,
    )
    return db.query(Ticket).order_by(Ticket.id).offset(skip).limit(limit).all()


@app.get("/tickets/{ticket_id}", response_model=TicketOut)
def get_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return one saved ticket by id, or 404 if it does not exist."""
    logger.info(
        "Authenticated user %s requested ticket id=%s.",
        current_user.email,
        ticket_id,
    )
    db_ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if db_ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return db_ticket
