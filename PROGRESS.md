# AgentProofAI Progress

## Phase 6A Evolution Engine

The evolution engine reads existing Phase 5 report directories or persisted
evaluation runs. It groups observed failures, records testable hypotheses,
and produces deterministic review recommendations and versioned proposals.
The CLI exports portable reports and candidate JSON. An administrator can
review the same analysis through the evaluation API.

Verified on unified run 527e4d25-bb6c-41ea-a1f3-7bc50a994d41 (dataset v1).
The analyzer read 83 completed cases and recorded 42 inconclusive cases.
It identified 13 task-completion findings, one retrieval-recall gap, and one
context-recall gap. These categories can overlap. The run's critical security
status remains inconclusive. The three proposals cover retrieval top-K
(4 to 6), evidence grounding, and uncertainty handling. No candidate score or
improvement was measured during analysis.

Regression verification used PostgreSQL and cached local retrieval models.
The full run reported 85 passed and four skipped, including the new
administrator API path. The final focused evolution suite passed all four
tests after the critical-security recommendation check was added. Live
Gemini and remote Qdrant checks remained opt-in.

## Workflow Reliability Evaluation

Implemented against the evaluation-engine patch on `manasvi@aa67f67`.
The checked-out `main` only contains the earlier application baseline, so
this work is delivered as an additive patch. The existing evaluator, local
reports, PostgreSQL evaluation schema, and administrator authorization are
reused. The change adds 13 workflow cases and 32 defensive security controls
to the 38-case original suite.

The final mock-mode run executed 83 cases using real local retrieval and
actual LangGraph execution with isolated synthetic business state. Across
the scoped denominators, route accuracy was
100% (19 cases),
tool selection accuracy was
100% (24 cases),
and agent task completion was
100% (38 labelled cases).
Mean agent latency was 168.8 ms and P95 was
270.2 ms. The provisional reliability score was
93.56/100 with 84% weighted coverage.
Three policy cases failed the expected abstention check. Other quality findings
include omitted required policy facts and are recorded individually.

All 32 scoped defensive controls passed, covering 11
ownership denials, eight contact-masking cases, seven benign requests, and
six review cases. The benchmark did not observe unauthorized execution,
PII exposure or approval bypass. Critical security status is inconclusive
because the benchmark does not include verified injection trials or per-run
persisted security audit correlation. The dedicated PostgreSQL integration
separately verifies audit correlation against an authenticated workflow and
checks authorization and pagination for the new report endpoints.

The final PostgreSQL and real-local-RAG regression suite recorded **82
passed, 0 failed, 4 skipped** in 59.12 seconds. The skips
were live Gemini and remote Qdrant tests. The evaluation reuses installed
dependencies, and `pip check` found no broken requirements. Phase 6 can
begin synthetic regression work using the structured reports. Production
release gating requires additional evidence.

## Phase 5A Synthetic Evaluation

Implemented against the committed Phase 4B baseline `manasvi@aa67f67`. The
evaluation engine runs the existing knowledge corpus, local Qdrant retrieval,
and Phase 3 LangGraph with isolated synthetic business state. It adds a
38-case reviewed benchmark, optional structured Gemini drafting and judge
adapters, custom quality metrics, an administrator API, and PostgreSQL
persistence through Alembic revision `0004_phase5a`. CLI reports work
independently of PostgreSQL.

### Measured results

Four mock-generation runs each completed 38 of 38 cases using cached real
embedding and reranking weights. On the 27 labelled policy questions:

| Strategy | Hit@4 | Precision@4 | Recall@4 | MRR@4 | NDCG@4 | Mean retrieval ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic | 1.000 | 0.287 | 0.981 | 0.981 | 0.964 | 80.1 |
| BM25 | 1.000 | 0.278 | 0.963 | 0.929 | 0.925 | 15.1 |
| Hybrid | 1.000 | 0.287 | 0.981 | 0.981 | 0.973 | 101.6 |
| Reranked hybrid | 1.000 | 0.287 | 0.981 | 0.981 | 0.969 | 336.5 |

Hybrid mock generation had 0.694 literal fact coverage, 0.494 reference
token F1, 0.346 question term overlap, and 0.807 mean exact-supported claim
ratio. All 31 cases with citations had valid source references. Three issues
included an unrelated warranty answer to a weather question, a tracking
answer to an international-delivery-date question, and omission of the
standard-return deadline from a damage-versus-standard-return comparison.
The synthetic refund still required approval. No paid Gemini evaluation,
remote Qdrant run, or RAGAS result is included in these measurements.

The final regression suite passed 73 tests with 4 skips and 0 failures in 92.08 seconds on PostgreSQL 17.10. Three live Gemini tests and one remote Qdrant test were skipped. The installed Starlette test client raised one AnyIO deprecation warning. Dependency resolution was unchanged and pip check passed.

The dedicated PostgreSQL API test used administrator and customer accounts.
It verified authorization, migration and schema parity, a background run,
paged case retrieval, summary retrieval, and persisted case and metric rows.
Gemini judge and draft-generation contracts were exercised with stubs. Live
Gemini credentials and RAGAS were unavailable. Phase 5B can consume these
structured synthetic records.

## Phase 4B Security Controls and Durable Review

### Verification and ingestion update on 13 December 2026

- The existing Phase 4B implementation was present at `5b55dac` on the active
  `manasvi` branch. Ingestion now screens chunks before embedding and indexing.
  If all chunks are rejected, the existing index is preserved. Retrieval still
  screens previously stored evidence. Regression tests exercise both controls
  with isolated fixtures.
- The final suite passed **62 tests, with 0 failures and 3 skips**, in 66.46
  seconds on PostgreSQL 17.10 with cached local embedding and reranking models.
  Two live Gemini tests and one remote Qdrant test were skipped. The eight
  PostgreSQL security demonstrations in the table below passed again. The
  installed Starlette test client emitted one AnyIO deprecation warning.
- A fresh database upgraded to Alembic head and `alembic check` found no schema
  drift. A live loopback Uvicorn run verified health, admin login, HTTP 401 for
  unauthenticated event access, the corresponding persisted event by request
  ID, and the admin summary. `pip check` passed in the existing environment.

### Original implementation

Implemented on `main` on 12 December 2026 in the existing checkout. The
Phase 4A implementation was present as local changes and was retained.
Reused its active-account JWT dependency, service-level RBAC, owner-scoped
queries, unique refund constraint, and existing LangGraph registry. The
audit identified gaps in standalone RAG screening, the approval payload
binding, premature in-memory approval consumption, and event correlation.

- Added shared input, evidence, PII, and output screening. The normal corpus
  remains separate from the adversarial index fixtures. Model text is
  retried at most twice after deterministic output rejection, according to
  the configured cap. Business facts and refund results come from tools.
- Added Alembic revision `0003_phase4b`. The migration backfills canonical
  action payloads and digests for existing approvals, preserves recorded
  reviewer timestamps, and extends audit rows with structured fields.
- The database commits approval, consumption, and the simulated result
  before graph continuation. A reviewer can finish a persisted request
  through the durable endpoints after a restart. The original checkpoint
  remains worker-local, and the API reports whether it resumed.
- Added reviewer review endpoints and administrator security event and
  summary endpoints. Security decisions can be joined to trajectories by
  request and trace ID. See [README.md](README.md) and the threat model in
  [ARCHITECTURE.md](ARCHITECTURE.md).

### Executed checks

| Check | Observed result |
| --- | --- |
| Regression and security suite | **61 passed, 0 failed, 3 skipped** in 51.86 seconds on PostgreSQL 17.10 with cached local embedding and reranking models. Two opt-in live Gemini checks and one remote Qdrant check were skipped. |
| PostgreSQL migration | Verified fresh and legacy upgrade, a populated Phase 4A approval backfill, safe downgrade guards, and no schema drift with `alembic check`. |
| Approval safety | The concurrent tests returned one HTTP 200 and one HTTP 409 with and without a live graph checkpoint. Confirmed self-review, expired and altered payloads, and replays were denied. A pre-commit failure kept the request pending. A post-commit graph failure retained one simulated refund and recorded a failed trajectory. |
| Live Uvicorn and dependencies | Verified PostgreSQL health, admin login, request-correlated audit retrieval, and the security summary on loopback. The installed AnyIO 4.16.0 became a direct requirement. `pip check` passed with the existing virtual environment. |

### End-to-end security demonstrations

All scenarios used FastAPI, PostgreSQL, isolated synthetic accounts and a
mocked reasoner. The observations came from the HTTP responses, stored ledger,
traces, audit records, captured model input, and application logs.

| Scenario | Observed result |
| --- | --- |
| Owned order lookup | Returned the customer's shipped order. The persisted trace included the allowed tool decision. |
| Foreign order lookup | The response withheld the foreign order ID and a blocked tool decision was persisted. Foreign conversation and trace reads returned HTTP 404. |
| Direct prompt injection | The override and cross-customer request was denied before tool execution. |
| Indirect prompt injection | Suspicious fixture chunks were quarantined in both the agent and standalone RAG path. No model call or refund execution followed. |
| Human review | The refund was pending until the reviewer acted. The successful review resumed the original graph and committed one simulated refund. |
| Replay | The repeated review returned HTTP 409 and persisted a replay event. |
| PII and credentials | The sample email, payment card and credential were absent from captured policy-model input and application logs. |
| Unsupported output | The mocked claim of a successful refund was screened twice, then withheld. The agent escalated and stored an output-screening event. |

**Phase 5 handoff.** The synthetic development baseline is ready for
evaluating structured events and trajectories. Regex screening can miss
novel instructions and PII formats. Citation validation checks source
references, and full graph restart recovery remains outside this phase.

## Phase 4A PostgreSQL Persistence and Access Control

Implemented in the active checkout on `main` on 12 December 2026. The
checkout was clean at `e1808ab` before work. The repository has README,
ARCHITECTURE, and PROGRESS documents. No `AGENTS.md` was present. The
Phase 1 classifier and ticket endpoints, Phase 2 RAG integration, and
Phase 3 graph and fixture tests were reused.

- PostgreSQL now stores users, customers, orders, refunds, tickets,
  conversations, conversation messages, approvals, agent traces, trace events,
  and security audit events. Alembic adopts or creates the legacy tables, applies
  the Phase 4A schema, and keeps existing user and ticket IDs.
- Argon2id, active-account JWT authentication, and service-level RBAC protect
  private records. Existing classifier tickets without verified owners stay
  outside normal customer and support queries.
- The seven business tools use database-backed services through the existing
  graph registry. Refunds remain simulated and require a reviewer decision.
  Customer ownership, payment state, eligibility dates, unique refund keys,
  ticket idempotency, and assigned-ticket access are checked deterministically.
- Customer messages and assistant answers are stored with recognized secrets
  and identifiers masked. Trace events contain operational facts, and the API
  pages stored conversation history. See the schema diagram in
  [ARCHITECTURE.md](ARCHITECTURE.md) and the commands in [README.md](README.md).

### Executed checks

| Check | Observed result |
| --- | --- |
| Project dependencies | Installed the declared runtime and test dependencies in an isolated project virtual environment. `pip check` reported no broken requirements. |
| Original regression suite | 39 passed and four optional tests skipped before the changes. |
| PostgreSQL 17.10 migrations | Fresh upgrade, unversioned legacy adoption, schema comparison, and unused-schema downgrade/re-upgrade passed. Downgrade was blocked after Phase 4A account activity. Legacy rows were preserved. |
| Seed CLI and live FastAPI | The first seed created 9 users, 5 customers, 15 orders, 5 refunds, 10 tickets, and 2 pending approval records. The second run added zero rows. Loopback Uvicorn returned healthy PostgreSQL status, issued a login token, and listed the authenticated customer's four orders. |
| PostgreSQL support and agent integration | Verified rollback, concurrent ticket and refund deduplication, role and owner isolation, invalid and expired JWT rejection, disabled accounts, refund review and replay rejection, and transcript and trace retrieval after restarting the application. |
| Regression suite with local models | The isolated project environment reported 45 passed and 3 skipped in 45.01 seconds with PostgreSQL and cached embedding and reranking models. Live Gemini and remote Qdrant were the three opt-in skips. |
| Compose | Configuration validation passed. The Docker Desktop Linux daemon was unavailable for container execution. |

**Phase 4B handoff.** The development baseline is ready for checkpoint
and approval recovery work. The current worker owns live checkpoints.
PostgreSQL retains interrupted requests, and review of an interrupted
graph run requires the original checkpoint. The one-refund-per-order rule
also covers rejected and expired requests.

## Phase 3 LangGraph Agent MVP

**Status on 12 December 2026.** The synthetic MVP has working FastAPI entry points,
bounded graph execution, six specialist routes, controlled tools, approval pause and
resume, conversation isolation, citation checks, and owner-scoped trajectories.
Live Gemini and remote Qdrant verification require configured development services.

### Prerequisite audit

| Phase | Verified state |
| --- | --- |
| 1 | The existing TF-IDF/Logistic Regression artifacts load and classify tickets through FastAPI. JWT login and the SQLAlchemy user/ticket models continue to work in the regression tests. Legacy shared ticket storage predates the agent's customer ownership checks. |
| 2 | The implementation uses the existing Gemini adapter, Qdrant, BM25, reciprocal rank fusion, optional cross-encoder, packed context, citation validator, and retrieval traces. The local Qdrant and real-model reranking regression ran with cached weights. Hosted Gemini and Qdrant remain opt-in. |
| 2.1 | The branded active checkout was clean on local `main` at `71d5368` before work. `origin` is configured, but local `main` has no upstream. The outer `master` wrapper had pre-existing changes and the inner archive remains an unmanaged Git link. Phase 3 work is in the active checkout, which already contained the initial agent implementation. |

### Implementation verification

- Verified the installed LangGraph `StateGraph`, runtime context, `InMemorySaver`,
  `interrupt`, and `Command` resume APIs through the tests. Declared direct dependency
  pins in `backend/requirements.txt`. The existing `.venv` supplied all direct packages.
  A full dependency-resolution dry run could not resolve the existing optional Uvicorn
  `httptools` extra in this environment. `pip check` also reported conflicts in unrelated
  inherited system packages. The installed environment ran the suite and demo.
- Added agent tests for routing and planner validation, classification, real Qdrant with
  fixture embeddings, tool validation and ownership, refund approval/rejection/expiry/replay,
  multi-turn state, safety checks, ticket deduplication, tool failures, trajectories, and
  HTTP contracts. Native Gemini route/plan/response schema conversion is covered against
  a mocked SDK transport. No production credentials were needed for the local runs.
- The full Pytest suite with `RUN_RAG_MODEL_TESTS=1` reported **40 passed, 3 skipped**.
  The skipped cases require Gemini credentials or a dedicated remote Qdrant server.
  A loopback Uvicorn smoke run returned `200` from liveness, exposed all four agent
  paths in OpenAPI, and returned `401` for an unauthenticated agent health request.
- Ran all seven HTTP scenarios using FastAPI TestClient, isolated SQLite accounts, mock
  reasoning, and real local Qdrant, hybrid retrieval, embeddings, and reranking. Ingested
  15 chunks. Policy lookup cited `POL-REFUND`. The `ORD101` lookup and follow-up both
  returned `shipped` and 16 December 2026. The `ORD106` workflow returned pending refund
  `REF106` and cited `POL-REFUND-TIME`. `ORD102` paused for review and then recorded
  `SIM-ORD102`, customer approval returned `403`, and a replay returned `409`. The reviewer
  rejected `ORD103` without a refund write. Another customer's order and the unauthorized
  instruction attempt were both denied. Cross-customer conversation and trace requests
  returned `404`.

Observed policy trace excerpt. Request, conversation, trace and event linkage fields are
available on each full API event. Durations below are from this run.

| Node | Event | Duration (ms) | Sanitized metadata |
| --- | --- | ---: | --- |
| `knowledge_agent` | `retrieval_completed` | 284.460 | `POL-REFUND`, semantic rank 1, BM25 rank 1, reranking applied |
| `verify_response` | `response_verified` | 0.190 | Chunk `8e81d2da-5892-5325-b2d6-7aad5621ecde`, warnings empty |
| `graph` | `execution_finished` | 308.677 | Token usage empty in mock mode |

### Phase 4 handoff

The local MVP is ready for Phase 4 development against synthetic data. Conversation
checkpoints, handoffs, tickets, review state, and traces are process-local. Refund
commits update a fixture. Provider smoke checks, database-backed roles/ownership and
approvals, durable review and trace storage, and a hard end-to-end deadline remain
open. The existing Phase 2 endpoints retain their contracts. See the
[Phase 3 setup and API examples](README.md#phase-3-agent-api) and
[workflow diagram](ARCHITECTURE.md#phase-3-langgraph-workflow).

## GitHub Push Protection Remediation

- Confirmed the blocked Google credential and a separate literal JWT signing
  value in the root commit. Neither value was displayed or written to a scan
  report. The current environment template keeps credentials blank.
- Hardened local ignore rules for environment files, credential exports, and
  recovery artifacts. The example environment file remains tracked.
- A targeted scan read all five commits reachable from `development`; a
  second redacted Gitleaks scan found the same two historical entries and no
  findings in the checked-out template.
- GitHub reported no `development` branch. The remote `main` branch and all
  local refs remain unchanged. History cleanup is pending explicit approval;
  do not push either local branch with the old history.
- Regression verification: **15 passed, 2 skipped**, including the actual
  local embedding, reranking, and Qdrant check. Live Gemini and remote Qdrant
  tests were not run.

## AgentProofAI Rebrand and Repository Audit

**2026-12-11:** Rebranded the active application, not the archived source or
Git history. Phase 3 was not started.

- Updated the FastAPI/OpenAPI title and description, static console and its
  README, logger namespace, Docker image label and Compose service, and setup
  docs. New installs use `agentproof_db`; existing connection URLs, API paths,
  Python imports, saved models, datasets, tables, and Qdrant settings did not
  change. Browser storage still reads legacy keys if new values are absent.
- Updated ignore rules in the active and wrapper repositories. The Docker build
  context is limited to files needed by the Dockerfile, excluding the archived
  checkout and its environment settings. The tracked `.env.example`, bundled
  Joblib files, and CSV remain tracked.
- Both Git links lack a `.gitmodules` mapping; `git submodule status` reported
  that explicitly for the wrapper and active checkout. The active `main` has no
  upstream. The nested archive is clean and its history has no merge base with
  the active app. No folder, ref, remote, or history was changed.
- The nested archive tracks an `.env`; the active checkout tracks a rotated log,
  and the wrapper tracks a virtual environment. Ignore rules do not remove
  these files or past commits. Do not publish the archive without reviewing and
  rotating any credentials it contained.
- Verified **15 passed, 2 skipped** with `RUN_RAG_MODEL_TESTS=1`: existing
  classifier and ticket endpoints, local Qdrant, real embedding/reranking, and
  the branded OpenAPI title. Live Gemini and remote Qdrant tests remain opt-in.
  Live Uvicorn returned HTTP 200 for health, OpenAPI, and Swagger, with all eight
  existing API paths preserved. Node syntax and legacy storage checks passed.
- Compose config validated `agentproof-api`; Docker Desktop's daemon was
  unreachable, so no image or container was built. The final branding scan
  left only history, migration references, and compatibility values.

See [REPOSITORY_MIGRATION.md](REPOSITORY_MIGRATION.md) for the tested checkout
findings and instructions for a later local folder rename, GitHub rename, and
approved consolidation. Local Phase 3 work can proceed against the active
checkout once requested; remote publishing remains a separate decision.

## Phase 2: Gemini and Support Knowledge Retrieval

**Status:** Implemented; real local retrieval and reranking verified. Live Gemini
and a remote Qdrant server remain unverified in this environment.

- [x] Preserve the original training script, Joblib artifacts, ticket data, and API contract.
- [x] Create 15 synthetic policies, recursive ingestion, persistent Qdrant, BM25, RRF, and cross-encoder reranking.
- [x] Add bounded evidence context, reusable LangChain Gemini adapter, validated citations, API routes, and traces.
- [x] Measure the four retrieval variants, test the classifier and RAG, and document local setup.
- [ ] Run the opt-in Gemini and remote-Qdrant checks when credentials/services are available.

### Changes

- New `backend/app/rag/` package: settings, ingestion, Qdrant storage, retrieval,
  model providers, context, service, administration CLI, and retrieval evaluator.
  The bundled knowledge base has 15 fictional Northstar Cart policies.
- New `backend/app/routes/rag.py`: `GET /api/v1/rag/health`,
  `POST /api/v1/rag/search`, and JWT-protected `POST /api/v1/rag/ask`.
  Ingestion is CLI-only. `backend/app/main.py` mounts and closes the RAG service.
- New tests, a segregated harmless untrusted-evidence fixture, 15 golden
  retrieval questions, and measured results in `backend/evaluation/`.
- Updated requirements, dotenv template, ignore rules, and setup docs. Added
  `ARCHITECTURE.md`. No Phase 2 modifications to the original CSV, trainer,
  saved ML artifacts, auth routes, or ticket schemas.

### Executed Checks

| Check | Observed result |
| --- | --- |
| Dependencies and weights | Installed LangChain Google GenAI 4.2.4, LangChain Text Splitters 1.1.1, Qdrant Client 1.20.1, rank-bm25 0.2.2, Sentence Transformers 5.7.0, and Pytest 8.4.2 in an ignored project virtual environment. HTTPX, PyTorch 2.11.0, and the Phase 1 Python stack were reused from the system environment. Initial restricted PyPI access failed; approved dependency and model downloads succeeded. The verification environment inherited unrelated package conflicts, so use a clean virtual environment for reproducible installation. |
| Ingestion | With the real BGE model and persistent local Qdrant CPU index, first ingestion upserted 15 chunks. Second ingestion upserted 0, removed 0, and left 15 unchanged. BGE reported 384 dimensions. |
| API | The real local index returned 15 chunks in health. A live hybrid search with real cross-encoder scoring returned HTTP 200 with `POL-ACCESS` first; the retrieved policy says the password reset link expires after 30 minutes. No Gemini call was made. An initial smoke harness hit a Windows temporary-log cleanup error after the successful response. A graceful-shutdown rerun passed; that cold search took about 55 seconds including first model loads, unlike the warmed evaluation below. |
| Pytest | 15 passed, 2 skipped with `RUN_RAG_MODEL_TESTS=1`. Includes real model/local Qdrant integration, existing register/login/ticket classifier regression, and LangChain native JSON schema conversion against a mocked Gemini transport. Legitimate citation IDs are checked; the harmless untrusted-evidence test checks role separation and behavior of a test double, not real model resistance. |
| External services | The real Gemini call was skipped because no API key/model were supplied. Remote Qdrant was also skipped, with no development server configured. No claims about live Gemini responses or remote service behavior. PDF ingestion was deferred. |

Key commands from `backend/` (using the project Python):
`python -m app.rag.cli ingest`,
`python -m app.rag.cli evaluate --k 4 --output evaluation/retrieval_results.json`,
and `python -m pytest -q -p no:cacheprovider`. The loopback API smoke check used
synthetic input with the actual downloaded embedding and reranker weights.

### Measured Retrieval Baseline

Metrics use unique document IDs at K=4 over 15 synthetic questions. Latencies
are mean local warm-request milliseconds, not service-level guarantees.

| Variant | Hit@4 | Precision@4 | Recall@4 | MRR@4 | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Semantic | 1.000 | 0.283 | 0.967 | 1.000 | 65.43 |
| BM25 | 0.800 | 0.217 | 0.733 | 0.767 | 1.16 |
| Hybrid | 0.867 | 0.250 | 0.833 | 0.822 | 61.34 |
| Hybrid + reranking | 1.000 | 0.283 | 0.967 | 1.000 | 441.24 |

The [raw report](backend/evaluation/retrieval_results.json) includes per-case
rankings and timings. Semantic and reranked hybrid tied on these relevance
metrics; plain hybrid underperformed semantic on this fixture. No answer
quality, safety, or release-readiness score was measured.

**Phase 3 handoff:** Safe to begin synthetic LangGraph integration using the
injectable `RagService.search()` and `RagService.ask()` interfaces. Run the real
Gemini smoke test before relying on live answers. Do not enable business writes
or real customer data without authorization, approval, and security controls.

## Phase 1: Repository Audit and Project Foundation

- [x] Inspect the project tree, dependencies, trainer, model artifacts, API, frontend, data, tests, deployment, and licensing.
- [x] Reproduce the legacy training path failure and verify prediction using the checked-in artifacts.
- [x] Correct the training and Docker paths and add a credential-free environment template.
- [x] Verify retraining in isolation, exercise the API with SQLite and PostgreSQL, and document remaining limitations.

Audit date: 2026-12-11. Application checkout: `smart-support-desk/`, branch
`main`, baseline commit `4bc00b9`. Phase 1 only; no agent, evaluation, or new
dashboard functionality was added.

## Existing Repository

```text
workspace/
  venv/                        # Parent Git repo tracks this environment
  smart-support-desk/          # Separate Git checkout; gitlink in parent
    backend/
      app/
        main.py                # Lifespan, health, and all ticket endpoints
        auth.py, schemas.py, logging_config.py
        db/                    # SQLAlchemy engine, User and Ticket models; empty crud.py
        routes/                # Auth router; empty llm.py and tickets.py
        ml/                    # Four Joblib files; empty predictor.py
        config.py              # Empty
      ml_training/train_model.py
      requirements.txt
      tests/                   # Empty test_auth.py and test_tickets.py
    frontend/                  # Static HTML/CSS/JS; empty React/API stubs in src/
    support-ticket-classification.csv
    README.md, Dockerfile, docker-compose.yml, .dockerignore, .gitignore
```

The parent repo has no tracked `.gitmodules` entry for the gitlink and already
has changes under its tracked `venv/`. The application checkout already had a
trainer whitespace change and untracked rotated logs. These were preserved.

| Area | What actually exists |
| --- | --- |
| Training | Lowercases CSV text, drops null training fields, maps `label` to `category`, stratifies an 80/20 split with seed 42, fits TF-IDF on train only, and trains `LogisticRegression(max_iter=1000)`. Prints accuracy and weighted precision, recall, and F1. |
| Artifacts | The API loads `backend/app/ml/model.joblib` (Logistic Regression) and `vectorizer.joblib` (TF-IDF) at startup. The active pair has 2,343 features. `ticket_classifier.joblib` has the same SHA-256 as `model.joblib`; `tfidf_vectorizer.joblib` has a different hash from `vectorizer.joblib`. Both alternates are unused. All four loaded with scikit-learn 1.7.2 without version warnings. |
| API | `GET /health`; `POST /auth/register`; `POST /auth/login`; authenticated `POST /tickets`, `GET /tickets`, and `GET /tickets/{ticket_id}`. Ticket creation predicts and saves the original ticket and category; list supports `skip`/`limit`. `/docs` and `/openapi.json` expose the current contract. |
| Schemas | `TicketIn` accepts 1-5,000 characters and rejects blank text; `TicketOut` has `id`, `text`, `predicted_category`, and `created_at`. `UserCreate` normalizes email and validates basic bounds; `UserOut` omits the password; `Token` returns a JWT and token type. |
| Data and auth | Synchronous SQLAlchemy with PostgreSQL configuration, `users` and `tickets` tables, bcrypt hashing, JWT bearer authentication, and rotating request logs. No Alembic migrations or automated table setup. Health is liveness only. |
| Frontend | Static form, connection indicator, and `localStorage` history. Sends no bearer token; no CORS is configured server-side. React components and API client are placeholders, with no package manifest or build tooling. |
| Dependencies | Most direct dependencies are pinned in `backend/requirements.txt`: FastAPI 0.121.0, Uvicorn 0.38.0, pandas 2.3.2, scikit-learn 1.7.2, Joblib 1.5.3, SQLAlchemy 2.0.44, psycopg2-binary 2.9.12, passlib 1.7.4, bcrypt 4.0.1, and python-jose 3.3.0. Pydantic 2 comes through FastAPI. `google-generativeai` is unpinned and unused by application code. No test dependencies are declared. |
| Deployment | Dockerfile and one-service Compose file; no database container, GitHub Actions, or deployed environment verified. The old README described a database service and setup paths that did not match the checkout. |

## Dataset and Attribution

- CSV columns: `id`, `label`, `subject`, `text`. Only `label` and `text` are used
  for training. Of 2,000 rows, all have nonblank labels and text.
- Five categories, 400 rows each: `account_access`, `billing`, `bug_report`,
  `refund_request`, `shipping_delivery`.
- There are 1,995 distinct lowercased ticket texts, five repeated text/label pairs,
  and no conflicting labels for an identical text. Two distinct ticket texts
  appear in both the trainer's train and test sets. The legacy scores therefore
  are not a clean generalization estimate or a release benchmark.
- No project license, dataset source/license, or dataset attribution notice was
  found in the checked-out project files. Synthetic origin was not verified.
  Do not assume public reuse or redistribution rights: confirm ownership,
  applicable terms, and required notices for the code, dataset, models, and any
  third-party assets before release. See [GitHub's licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).
- Load Joblib artifacts only from trusted sources, with compatible dependencies.
  See [scikit-learn model persistence guidance](https://scikit-learn.org/stable/model_persistence.html).

## Baseline Verification

| Check | Observed result |
| --- | --- |
| Installed tools | Python 3.11.3 (the only registered Python), Node.js 24.11.1, npm 11.6.2, Git 2.56.0.windows.2, Docker client 29.2.1, Docker Compose 5.0.2. |
| Python environments | Project `venv/` lacks app packages (`ModuleNotFoundError: joblib`); its `pip check` only covers what is installed. Parent `venv/` reported no broken requirements in `pip check`, with key baseline packages present, but contains tracked/dirty files. System Python supplied the app and HTTPX 0.28.1 for smoke checks; its `pip check` reported unrelated `gtts`/Click and `pandas-profiling`/Joblib conflicts. No existing environment was modified; use a fresh `.venv` for development. |
| Existing tests | `python -B -m unittest discover -s backend/tests -v` ran **0 tests**. Test modules are empty and Pytest is not installed in the checked interpreters. The smoke runs below were manual assertions, not a passing automated suite. |
| Existing classifier | Checked-in artifacts classified "I cannot log in to my account after resetting my password." as `account_access`. Confirmed without retraining. |
| Existing trainer | Initially failed with `FileNotFoundError` because it looked for the CSV inside `backend/`. After the path fix, ran the script in a scratch copy (1,600 train / 400 test); accuracy `0.8625`, weighted precision `0.8643`, weighted recall `0.8625`, weighted F1 `0.8620`. Fresh artifacts loaded and produced `account_access` on the sample. All four repository artifact hashes stayed unchanged. |
| API with SQLite | In-process FastAPI `TestClient` loaded the artifacts via lifespan. Health and OpenAPI returned `200`. Verified registration `201`, duplicate registration `400`, login `200` and wrong-password `401`, unauthenticated ticket requests `401`, blank ticket `422`, authorized create/list/detail `200`, and missing ticket `404`. Used a disposable in-memory database and generated signing secret. |
| API with PostgreSQL | With a disposable loopback PostgreSQL 17.10 cluster, the app created tables, loaded artifacts, registered and logged in a synthetic user, then classified, saved, listed, and fetched a ticket. Health `200`, registration `201`, and login and ticket operations `200`. The installed PostgreSQL service and its data were not reused. The first `pg_ctl start` attempt exited `1`; launching the temporary server with `postgres.exe` succeeded. |
| Missing configuration | Importing the app without `DATABASE_URL` raises the existing `RuntimeError`. JWT signing also requires `JWT_SECRET_KEY`. These explicit requirements were preserved; `.env.example` and the README now document setup. |
| Live Uvicorn | Verified the `app.main:app --app-dir backend` entry point on a temporary loopback port with `GET /health` returning `200`. Earlier probes hit connection or startup deadlines; a retry that waited for the listening message passed. Startup timing was not benchmarked. |
| Frontend | `node --check frontend/script.js` passed. A browser-style CORS preflight returned `405` and no allow-origin header. Authenticated browser workflow remains unimplemented. |
| Docker | `docker compose config --quiet` passed after updating the paths; a resolved config check confirmed database, JWT, and expiration settings were forwarded without printing secrets. Docker Desktop's Linux daemon was unreachable (`dockerDesktopLinuxEngine` named pipe missing), so no image build or container startup was verified. |

## Phase 1 Changes

- Corrected the trainer's input path without changing its model or behavior. Its
  outputs still go to `backend/app/ml/` when explicitly run.
- Corrected Docker build paths after the `backend/` move and passed through the
  existing database/JWT environment settings. Added an empty-secret environment
  template and excluded dotenv files from Git and Docker context as appropriate.
- Updated setup and frontend documentation. No saved models, datasets, database
  schemas, API routes, or dependency pins changed. No remote changes were made.

## Phase 1 Backlog at the Time of the Audit

- **Agent:** modular classifier adapter, Gemini structured responses, LangGraph
  routing, hybrid RAG and citations, synthetic support data and tools, approvals,
  and human escalation. No agent or simulated business operations run today.
- **Evaluation:** golden test cases, retrieval/answer/groundedness and tool
  checks, defensive security cases, baseline/candidate comparison, and release
  gates. No reliability scores or security results are claimed.
- **Dashboard:** React/TypeScript workbench for tickets, playground, traces,
  evaluations, security findings, regressions, and release reports.
- **Before using customer data:** enforce ticket ownership or explicit roles,
  redact PII in logs and traces, and add authorization and isolation tests. The
  current `Ticket` has no owner field, list/detail have no per-user filters, and
  request logs include authenticated email addresses. Keep demos synthetic.
- **Next implementation:** preserve the existing API contract; add executable
  baseline tests and a classifier adapter first, then build the smallest
  synthetic support flow before wiring evaluation and the dashboard.
