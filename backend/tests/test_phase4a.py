import asyncio
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import asyncpg
import bcrypt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import select, text

from app.auth import create_access_token
from app.db.database import database_url, make_engine, session_factory
from app.db.models import Approval, Customer, Order, OrderStatus, Refund, Role, User
from app.db.repository import Repository
from app.db.seed import ACCOUNTS, seed
from app.db.service import SupportService, now_utc
from app.main import app
from tests.test_agent import rag

ALEMBIC = Path(__file__).resolve().parents[1] / "alembic.ini"


@pytest.fixture(scope="module")
def postgres_server():
    raw = os.getenv("PHASE4A_TEST_DATABASE_URL")
    if not raw:
        pytest.skip("Set PHASE4A_TEST_DATABASE_URL to use a dedicated PostgreSQL test server.")
    url = database_url(raw)
    if (url.get_backend_name() != "postgresql" or url.host not in {"localhost", "127.0.0.1", "::1"}
            or not (url.database or "").endswith("_test")):
        pytest.fail("PHASE4A_TEST_DATABASE_URL must point to a loopback PostgreSQL database ending in _test.")
    return url


@pytest.fixture
def isolated_schema(postgres_server):
    name = f"agentproof_4a_{uuid4().hex}"
    url = postgres_server.update_query_dict({"search_path": name})

    async def execute(sql):
        connection = await asyncpg.connect(user=postgres_server.username, password=postgres_server.password,
                                           host=postgres_server.host, port=postgres_server.port,
                                           database=postgres_server.database, timeout=5)
        try:
            await connection.execute(sql)
        finally:
            await connection.close()

    asyncio.run(execute(f'CREATE SCHEMA "{name}"'))
    value = url.render_as_string(hide_password=False)
    yield value
    # Only remove the randomly named schema created by this fixture.
    asyncio.run(execute(f'DROP SCHEMA "{name}" CASCADE'))


def migration(database):
    config = Config(ALEMBIC)
    config.attributes["database_url"] = database
    return config


def db_run(database, operation):
    async def execute():
        engine = make_engine(database)
        try:
            return await operation(session_factory(engine))
        finally:
            await engine.dispose()

    return asyncio.run(execute())


def test_postgres_fresh_migration_and_safe_downgrade(isolated_schema):
    config = migration(isolated_schema)
    command.upgrade(config, "head")
    command.check(config)
    command.downgrade(config, "0001_legacy")
    command.upgrade(config, "head")
    command.check(config)


def test_postgres_legacy_adoption_preserves_rows_and_guards_downgrade(isolated_schema, monkeypatch):
    password = secrets.token_urlsafe(24)
    old_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    config = migration(isolated_schema)

    async def original_schema(sessions):
        async with sessions.begin() as db:
            await db.execute(text("""CREATE TABLE users (
                id serial PRIMARY KEY, email varchar(255) NOT NULL,
                hashed_password varchar(255) NOT NULL, created_at timestamptz NOT NULL DEFAULT now())"""))
            await db.execute(text("CREATE UNIQUE INDEX ix_users_email ON users (email)"))
            await db.execute(text("CREATE INDEX ix_users_id ON users (id)"))
            await db.execute(text("""CREATE TABLE tickets (
                id serial PRIMARY KEY, text text NOT NULL, predicted_category varchar(255) NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now())"""))
            await db.execute(text("CREATE INDEX ix_tickets_id ON tickets (id)"))
            await db.execute(text("INSERT INTO users (email, hashed_password) VALUES ('legacy@example.test', :hash)"),
                             {"hash": old_hash})
            await db.execute(text("INSERT INTO tickets (text, predicted_category) VALUES ('legacy text', 'billing')"))

    db_run(isolated_schema, original_schema)
    command.upgrade(config, "head")
    command.check(config)
    command.downgrade(config, "0001_legacy")
    command.upgrade(config, "head")
    monkeypatch.setenv("DATABASE_URL", isolated_schema)
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"email": "legacy@example.test", "password": password})
        assert login.status_code == 200, login.text
        client.headers.update(auth_headers(login))
        assert client.get("/tickets").json() == []
        assert client.get("/tickets/1").status_code == 404

    async def check(sessions):
        async with sessions() as db:
            user = await db.get(User, 1)
            assert user.role == Role.CUSTOMER and user.hashed_password.startswith("$argon2")
            assert (await db.get(Customer, "CUS-L1")).user_id == user.id
            assert (await db.execute(text("SELECT text FROM tickets WHERE id = 1"))).scalar() == "legacy text"

    db_run(isolated_schema, check)
    with pytest.raises(RuntimeError, match="discard Phase 4[AB] data"):
        command.downgrade(config, "0001_legacy")


def auth_headers(response):
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_postgres_support_workflow(isolated_schema, monkeypatch):
    command.upgrade(migration(isolated_schema), "head")
    passwords = {role: secrets.token_urlsafe(24) for role in Role}
    first = db_run(isolated_schema, lambda sessions: seed(sessions, passwords))
    second = db_run(isolated_schema, lambda sessions: seed(sessions, passwords))
    assert first == {"users": 9, "customers": 5, "orders": 15, "refunds": 5, "tickets": 10, "approvals": 2}
    assert not any(second.values())

    async def verify_rollback(sessions):
        with pytest.raises(RuntimeError, match="forced rollback"):
            async with sessions.begin() as db:
                repo = Repository(db)
                user = await repo.user_by_email(ACCOUNTS[Role.CUSTOMER][0])
                service = SupportService(repo)
                await service.request_refund(user, "ORD103")
                raise RuntimeError("forced rollback")
        async with sessions() as db:
            assert await db.get(Refund, "REF103") is None
            assert await db.scalar(select(Approval).where(Approval.refund_id == "REF103")) is None
        async with sessions.begin() as db:
            old_order = await db.get(Order, "ORD105")
            old_order.status = OrderStatus.CANCELLED
            old_order.cancelled_at = now_utc() - timedelta(days=31)

    db_run(isolated_schema, verify_rollback)
    monkeypatch.setenv("DATABASE_URL", isolated_schema)
    secret = secrets.token_urlsafe(32)
    reviewer_secret = secrets.token_urlsafe(32)
    monkeypatch.setenv("JWT_SECRET_KEY", secret)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("AGENT_REVIEWER_SECRET", reviewer_secret)
    monkeypatch.setenv("AGENT_ENABLE_HUMAN_APPROVAL", "true")

    with TestClient(app) as client:
        root = "/api/v1"
        assert client.get(root + "/health/database").json() == {"status": "ok", "database": "postgresql"}

        def login(email, role):
            result = client.post(root + "/auth/login", json={"email": email, "password": passwords[role]})
            assert result.status_code == 200, result.text
            return auth_headers(result)

        owner = login("customer1@example.test", Role.CUSTOMER)
        other = login("customer2@example.test", Role.CUSTOMER)
        third = login("customer3@example.test", Role.CUSTOMER)
        support = login("support1@example.test", Role.SUPPORT_AGENT)
        support2 = login("support2@example.test", Role.SUPPORT_AGENT)
        reviewer = login("reviewer@example.test", Role.REVIEWER)
        review = {**reviewer, "X-Agent-Reviewer": reviewer_secret}
        admin = login("admin@example.test", Role.ADMIN)
        me = client.get(root + "/auth/me", headers=owner).json()
        assert me["role"] == "customer" and me["is_active"]
        bad = client.post(root + "/auth/login", json={"email": "customer1@example.test",
                                                       "password": secrets.token_urlsafe(20)})
        assert bad.status_code == 401
        registration = {"email": "new-customer@example.test", "password": secrets.token_urlsafe(24)}
        result = client.post("/auth/register", json={**registration, "role": "admin"})
        assert result.status_code == 201
        token = client.post(root + "/auth/login", json=registration)
        assert client.get(root + "/auth/me", headers=auth_headers(token)).json()["role"] == "customer"
        subject = f"uid:{me['id']}"
        claims = {"sub": subject, "exp": now_utc() + timedelta(minutes=5), "role": "admin"}
        for token in (create_access_token(subject, timedelta(seconds=-30)),
                      jwt.encode(claims, secrets.token_urlsafe(32), algorithm="HS256"),
                      jwt.encode(claims, secret, algorithm="HS384"),
                      jwt.encode({"sub": subject}, secret, algorithm="HS256")):
            assert client.get(root + "/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
        forged = jwt.encode(claims, secret, algorithm="HS256")
        assert client.get(root + "/admin/audit-events", headers={"Authorization": f"Bearer {forged}"}).status_code == 403

        orders = client.get(root + "/orders?limit=2&skip=1", headers=owner)
        assert len(orders.json()) == 2
        order = client.get(root + "/orders/ORD101", headers=owner)
        assert order.json()["estimated_delivery"] and order.json()["amount"] == "150.90"
        assert client.get(root + "/orders/ORD101", headers=support).status_code == 403
        assert (client.get(root + "/orders/ORD101", headers=other).json()
                == client.get(root + "/orders/ORD999", headers=other).json())
        assert client.get(root + "/refunds/REF109", headers=owner).status_code == 404
        assert client.get(root + "/refunds/REF109", headers=third).json()["status"] == "ineligible"
        assert client.post(root + "/refunds/request", headers=third, json={"order_id": "ORD109"}).json()[
            "detail"]["code"] == "no_captured_payment"
        assert client.post(root + "/refunds/request", headers=other, json={"order_id": "ORD105"}).json()[
            "detail"]["code"] == "outside_refund_window"
        assert client.post(root + "/refunds/request", headers=owner, json={"order_id": "ORD101"}).status_code == 409

        with ThreadPoolExecutor(2) as workers:
            pending = list(workers.map(
                lambda _: client.post(root + "/refunds/request", headers=owner, json={"order_id": "ORD103"}),
                range(2),
            ))
        assert sorted(response.status_code for response in pending) == [202, 409]
        refund_result = next(response.json() for response in pending if response.status_code == 202)
        refund_id = refund_result["refund"]["id"]
        decision = root + f"/approvals/{refund_result['approval_id']}/decision"
        assert client.get(root + f"/refunds/{refund_id}", headers=owner).json()["status"] == "pending"
        for headers in (owner, reviewer, {**admin, "X-Agent-Reviewer": reviewer_secret}):
            assert client.post(decision, headers=headers, json={"decision": "approve"}).status_code == 403
        assert any(row["id"] == refund_result["approval_id"] for row in client.get(
            root + "/approvals", headers=review).json())
        approved = client.post(decision, headers=review, json={"decision": "approve"})
        assert approved.json()["status"] == "approved_simulated", approved.text
        assert client.post(decision, headers=review, json={"decision": "reject"}).status_code == 409

        body = {"text": "I need help resetting my password."}
        headers = {**owner, "Idempotency-Key": "test-same-ticket"}
        with ThreadPoolExecutor(2) as workers:
            tickets = list(workers.map(lambda _: client.post(root + "/tickets", headers=headers, json=body), range(2)))
        assert sorted(response.status_code for response in tickets) == [200, 201]
        assert tickets[0].json() == tickets[1].json()
        ticket = tickets[0].json()
        path = root + f"/tickets/{ticket['reference']}"
        assert client.get(path, headers=other).status_code == 404
        assert client.get(f"/tickets/{ticket['id']}", headers=other).status_code == 404
        assert client.get(path, headers=support).status_code == 404
        agent = client.get(root + "/auth/me", headers=support).json()
        assert client.patch(path, headers=owner, json={"assigned_to": agent["id"]}).status_code == 403
        assert client.patch(path, headers=admin, json={"assigned_to": agent["id"]}).status_code == 200
        assert client.patch(path, headers=support2, json={"status": "escalated"}).status_code == 404
        assert client.patch(path, headers=support, json={"status": "escalated"}).json()["status"] == "escalated"
        assert client.patch(path, headers=support, json={"status": "resolved"}).status_code == 200
        assert client.patch(path, headers=support, json={"status": "open"}).status_code == 409
        assert client.post(root + "/tickets", headers=headers, json={"text": "Different"}).status_code == 409
        assert any(row["action"] == "refund_reviewed" for row in client.get(
            root + "/admin/audit-events", headers=admin).json())
        assert client.get(root + "/admin/audit-events", headers=owner).status_code == 403

        async def disable(sessions):
            async with sessions.begin() as db:
                user = await db.get(User, me["id"])
                user.is_active = False

        db_run(isolated_schema, disable)
        assert client.get(root + "/auth/me", headers=owner).status_code == 401
        assert client.post(root + "/auth/login", json={"email": "customer1@example.test",
                                                        "password": passwords[Role.CUSTOMER]}).status_code == 401


def test_database_unavailable_is_graceful(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused@127.0.0.1:1/unavailable")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/api/v1/health/database")
        assert response.status_code == 503
        assert "127.0.0.1" not in response.text

def test_postgres_agent_persistence_and_restart(isolated_schema, monkeypatch, rag):
    command.upgrade(migration(isolated_schema), "head")
    passwords = {role: secrets.token_urlsafe(24) for role in Role}
    db_run(isolated_schema, lambda sessions: seed(sessions, passwords))
    monkeypatch.setenv("DATABASE_URL", isolated_schema)
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    monkeypatch.setenv("AGENT_ENABLED", "true")
    monkeypatch.setenv("AGENT_MODE", "mock")
    monkeypatch.setenv("AGENT_ENABLE_HUMAN_APPROVAL", "true")
    monkeypatch.setenv("AGENT_ENABLE_TRACING", "true")
    proof = secrets.token_urlsafe(32)
    monkeypatch.setenv("AGENT_REVIEWER_SECRET", proof)
    from app.routes import agent
    monkeypatch.setattr(agent, "get_rag", lambda request: rag)

    agent_url = "/api/v1/agent"
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        def login(account, role=Role.CUSTOMER):
            response = client.post("/api/v1/auth/login", json={"email": f"{account}@example.test",
                                                               "password": passwords[role]})
            assert response.status_code == 200, response.text
            return auth_headers(response)

        owner, other = login("customer1"), login("customer2")
        reviewer = {**login("reviewer", Role.REVIEWER), "X-Agent-Reviewer": proof}

        def chat(message, conversation_id=None):
            response = client.post(agent_url + "/chat", headers=owner, json={
                "message": message, "conversation_id": conversation_id,
            })
            assert response.status_code == 200, response.text
            return response.json()

        assert client.get(agent_url + "/health", headers=owner).json()["tools"] == "database"
        order = chat("Where is my order ORD101? My email is hidden@example.test")
        conversation_id = order["conversation_id"]
        assert "shipped" in order["answer"]
        assert "shipped" in chat("When will it arrive?", conversation_id)["answer"]
        assert chat("What is the refund status for ORD106?")["execution_status"] == "completed"
        assert chat("Where is my order ORD104?")["execution_status"] == "denied"
        ticket = chat("Please create a support ticket. My delivery notification did not arrive.")
        reference = next(item["reference"] for item in ticket["completed_actions"]
                         if item["name"] == "create_support_ticket")
        assert client.get(f"/api/v1/tickets/{reference}", headers=owner).status_code == 200
        assert chat(f"Check ticket status for {reference}")["execution_status"] == "completed"
        handoff = chat("I want to speak to a human support agent.")
        assert handoff["execution_status"] == "escalated"
        repeated = chat("I want to speak to a human support agent.", handoff["conversation_id"])
        assert repeated["completed_actions"] == handoff["completed_actions"]
        assert sum(bool(row["handoff"]) for row in client.get("/api/v1/tickets", headers=owner).json()) == 1

        refund = chat("I want a refund for order ORD102.")
        assert refund["execution_status"] == "pending_approval", refund
        assert client.get("/api/v1/refunds/REF102", headers=owner).json()["status"] == "pending"
        assert client.post(f"/api/v1/approvals/{refund['approval_id']}/decision", headers=reviewer, json={
            "decision": "approve",
        }).status_code == 404
        decision = {"conversation_id": refund["conversation_id"], "approval_id": refund["approval_id"],
                    "decision": "approve"}
        approved = client.post(agent_url + "/approve", headers=reviewer, json=decision)
        assert approved.json()["approval_status"] == "approved", approved.text
        assert client.get("/api/v1/refunds/REF102", headers=owner).json()["status"] == "approved_simulated"
        assert client.post(agent_url + "/approve", headers=reviewer, json=decision).status_code == 409
        denied = chat("I want a refund for order ORD103.")
        assert denied["execution_status"] == "pending_approval", denied
        rejected = client.post(agent_url + "/approve", headers=reviewer, json={
            "conversation_id": denied["conversation_id"], "approval_id": denied["approval_id"], "decision": "reject",
        })
        assert rejected.json()["approval_status"] == "rejected", rejected.text
        assert client.get("/api/v1/refunds/REF103", headers=owner).json()["status"] == "rejected"

    with TestClient(app, client=("127.0.0.1", 50000)) as restarted:
        conversation = f"/api/v1/conversations/{conversation_id}"
        trace = f"{agent_url}/traces/{order['trace_id']}"
        saved = restarted.get(conversation, headers=owner)
        assert saved.status_code == 200 and len(saved.json()["messages"]) == 4
        assert "hidden@example.test" not in saved.text and "[redacted email]" in saved.text
        assert restarted.get(conversation, headers=other).status_code == 404
        assert restarted.get(trace, headers=other).status_code == 404
        for headers in (owner, reviewer):
            event_response = restarted.get(trace, headers=headers)
            assert event_response.status_code == 200, event_response.text
            events = event_response.json()["events"]
            assert events[-1]["parent_event_id"] == events[-2]["event_id"]
            assert any(event["event_type"] == "tool_executed" for event in events)
            assert "hidden@example.test" not in event_response.text
        assert restarted.post(agent_url + "/chat", headers=owner, json={
            "message": "Continue the order check.", "conversation_id": conversation_id,
        }).status_code == 409
