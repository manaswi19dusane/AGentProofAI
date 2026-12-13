from asyncio import get_running_loop
from ipaddress import ip_address
from threading import Lock
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.agents.config import AgentSettings
from app.agents.models import AgentError, AgentHealth, AgentResponse, ApprovalRequest, ChatRequest
from app.agents.security import Reviewer
from app.agents.service import AgentService
from app.agents.trajectory import Trajectory
from app.auth import get_current_user
from app.db.agent_store import PersistentAgentStore
from app.db.models import Role, User
from app.security.authorization import require_role, verify_review_proof
from app.routes.rag import get_rag


def http_error(exc: AgentError) -> HTTPException:
    return HTTPException(exc.status, detail={"code": exc.code, "message": str(exc)})


class AgentRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def scrub_validation_error(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(422, detail={"code": "invalid_request",
                                                "message": "Check the agent request fields and limits."}) from None
            except AgentError as exc:
                request.state.security_error = exc.code
                raise http_error(exc) from None

        return scrub_validation_error


router = APIRouter(prefix="/api/v1/agent", tags=["agent"], route_class=AgentRoute)
startup_lock = Lock()


def _local_client(request: Request) -> bool:
    try:
        return request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        return False


async def get_agent(request: Request) -> AgentService:
    if not _local_client(request):
        raise AgentError("agent_local_only", "The development agent is available only via loopback.", 403)
    with startup_lock:
        active = getattr(request.app.state, "agent", None)
        if active is None:
            try:
                settings = AgentSettings.from_env(database_identities=True)
            except ValueError as exc:
                raise AgentError("agent_config_invalid", "Check the agent development configuration.", 503) from exc
            if not settings.enabled:
                raise AgentError("agent_disabled", "The synthetic development agent is not enabled.", 503)
            from app import main
            from app.ml.predictor import predict_ticket

            try:
                storage = PersistentAgentStore(get_running_loop())
            except (ValueError, TypeError) as exc:
                raise AgentError("database_unavailable", "The database is unavailable.", 503) from exc
            active = AgentService(settings, get_rag(request), lambda text: predict_ticket(
                text, main.model, main.vectorizer, include_score=True), storage=storage)
            request.app.state.agent = active
        return active


@router.post("/chat", response_model=AgentResponse)
def chat(body: ChatRequest, user: User = Depends(get_current_user), service: AgentService = Depends(get_agent)):
    require_role(user, Role.CUSTOMER)
    return service.chat(body, service.principal(user.id))


@router.post("/approve", response_model=AgentResponse)
def approve(body: ApprovalRequest, user: User = Depends(get_current_user), service: AgentService = Depends(get_agent),
            proof: str | None = Header(default=None, alias="X-Agent-Reviewer")):
    require_role(user, Role.REVIEWER)
    verify_review_proof(proof)
    return service.approve(body, Reviewer(user.id))


@router.get("/traces/{trace_id}", response_model=Trajectory)
def trace(trace_id: UUID, user: User = Depends(get_current_user), service: AgentService = Depends(get_agent),
          proof: str | None = Header(default=None, alias="X-Agent-Reviewer")):
    reviewer = None
    if proof is not None:
        require_role(user, Role.REVIEWER)
        verify_review_proof(proof)
        reviewer = Reviewer(user.id)
    return service.traces.get(trace_id, user.id, reviewer)


@router.get("/health", response_model=AgentHealth)
def health(user: User = Depends(get_current_user), service: AgentService = Depends(get_agent)):
    return service.health()
