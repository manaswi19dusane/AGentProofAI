# AgentProofAI Progress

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
