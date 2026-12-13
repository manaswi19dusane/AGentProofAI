from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
from asyncpg import PostgresError
from anyio import to_thread
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.agents.models import AgentError
from app.db.database import close_database
from app.logging_config import logger
from app.routes.agent import router as agent_router
from app.routes.auth import router as auth_router, v1 as auth_v1
from app.routes.evaluation import close_evaluation, router as evaluation_router
from app.routes.rag import close_rag, router as rag_router
from app.routes.support import legacy, router as support_router
from app.routes.security import router as security_router
from app.security.audit import audit_http_denial
from app.security.schemas import request_id

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "ml" / "model.joblib"
VECTORIZER_PATH = APP_DIR / "ml" / "vectorizer.joblib"
model = None
vectorizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    try:
        yield
    finally:
        app.state.agent = None
        try:
            await to_thread.run_sync(close_rag, app)
        finally:
            await close_evaluation(app)
            await close_database()


app = FastAPI(
    title="AgentProofAI API",
    description="Enterprise Agentic Customer Support & AI Reliability Platform.",
    version="1.0.0",
    lifespan=lifespan,
)
for router in (auth_router, auth_v1, rag_router, support_router, security_router, evaluation_router, agent_router, legacy):
    app.include_router(router)


@app.exception_handler(AgentError)
async def domain_error(request: Request, exc: AgentError):
    request.state.security_error = exc.code
    return JSONResponse({"detail": {"code": exc.code, "message": str(exc)}}, status_code=exc.status)


@app.exception_handler(PostgresError)
@app.exception_handler(SQLAlchemyError)
@app.exception_handler(OSError)
@app.exception_handler(TimeoutError)
async def database_unavailable(request: Request, exc: Exception):
    return JSONResponse({"detail": "Database unavailable."}, status_code=503)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": [{"type": issue["type"]}
                                    for issue in exc.errors()]}, status_code=422)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started_at = perf_counter()
    status = 500
    correlation = uuid4()
    context = request_id.set(correlation)
    try:
        response = await call_next(request)
        status = response.status_code
        route = getattr(request.scope.get("route"), "path", "(unmatched)")
        await audit_http_denial(request, status, route)
        response.headers["X-Request-ID"] = str(correlation)
        return response
    except Exception as exc:
        status = 500
        logger.error("request_failed error_type=%s request_id=%s", type(exc).__name__, correlation)
        return JSONResponse({"detail": "The request could not be completed."}, status_code=status,
                            headers={"X-Request-ID": str(correlation)})
    finally:
        request_id.reset(context)
        route = getattr(request.scope.get("route"), "path", "(unmatched)")
        logger.info("request_completed method=%s route=%s status_code=%s duration_ms=%.2f authenticated=%s",
                    request.method, route, status, (perf_counter() - started_at) * 1000,
                    getattr(request.state, "authenticated", False))


@app.get("/health")
def health_check():
    return {"status": "ok"}
