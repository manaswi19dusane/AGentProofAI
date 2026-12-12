from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError

from app.auth import get_current_user
from app.rag.config import Settings
from app.rag.models import AskResponse, RagError, Retrieval, SearchRequest
from app.rag.service import RagService

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])
_startup_lock = Lock()


def get_rag(request: Request) -> RagService:
    with _startup_lock:
        if getattr(request.app.state, "rag", None) is None:
            try:
                request.app.state.rag = RagService(Settings.from_env())
            except ValidationError as exc:
                raise HTTPException(503, detail={"code": "rag_config_invalid",
                                                 "message": "Check the RAG environment settings."}) from exc
        return request.app.state.rag


def close_rag(app) -> None:
    service = getattr(app.state, "rag", None)
    if service is not None:
        service.close()
        app.state.rag = None


@router.get("/health")
def health(service: RagService = Depends(get_rag)):
    return service.health()


@router.post("/search", response_model=Retrieval)
def search(body: SearchRequest, service: RagService = Depends(get_rag)):
    try:
        return service.search(body)
    except RagError as exc:
        raise HTTPException(exc.status, detail={"code": exc.code, "message": str(exc)}) from exc


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(get_current_user)])
def ask(body: SearchRequest, service: RagService = Depends(get_rag)):
    try:
        return service.ask(body)
    except RagError as exc:
        raise HTTPException(exc.status, detail={"code": exc.code, "message": str(exc)}) from exc
