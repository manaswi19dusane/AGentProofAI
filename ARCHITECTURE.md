# AgentProofAI Architecture

## Scope

Phase 2 adds a read-only knowledge capability alongside the existing FastAPI,
JWT, PostgreSQL, and scikit-learn ticket classifier. Neither the classifier
pipeline nor old routes depend on Gemini or a downloaded embedding model.
Phase 3 adds a LangGraph support workflow around the existing classifier and
retrieval pipeline. Phase 4A moves synthetic business operations and support
records into PostgreSQL. The evaluation engine, release gates, and dashboard
remain future phases.

The display name is AgentProofAI. The Python import root and Uvicorn entry
point remain `app` and `app.main:app`; there is no published distribution to
rename. New PostgreSQL installs use `agentproof_db`; existing connection URLs,
tables, route paths, and RAG collections remain compatible.

## Knowledge Ingestion

```text
Bundled Markdown/text -> normalized body and YAML metadata
    -> recursive chunks -> stable document/chunk IDs and SHA-256 content hashes
    -> normalized Sentence Transformer vectors -> dedicated Qdrant collection
```

Policy IDs are explicit in front matter or derived from relative paths;
chunk IDs use the document ID and content hash as a deterministic UUID.
Exact duplicate document bodies and repeated chunk text within a document
are skipped. The CLI checks conflicts and embedding shape before upserting
changed chunks and removing obsolete managed point IDs. It refuses empty
replacements and foreign/mismatched collections. To migrate, create and verify
a fresh collection, then change the configured collection name. A successful
second ingestion of the same corpus requires no point updates.

Qdrant is the source of truth for both retrieval paths. For the small MVP
corpus, the service checks a paginated payload snapshot on each retrieval
request and refreshes BM25 only when it changes. This avoids a second index
on disk and permits a remote ingestion process to publish updates without
restarting the API. Write operations are not transactional across processes:
use a single admin writer and avoid concurrent search/ingestion during
remote corpus replacement when a consistent snapshot is required. The API
lazily opens one Qdrant client per process, serializes local store/model
operations, and closes the client on application shutdown.

## Request Flow

```text
query -> semantic and/or BM25 candidates -> one-based RRF -> optional cross-encoder
    -> ranked evidence -> deduplicate and budget -> Gemini native structured output
    -> validate citations -> answer / clarification / escalation recommendation
```

- **Semantic:** BGE-small-en-v1.5 by default, normalized vectors and a
  model-specific query instruction. Cosine search runs in Qdrant; metadata
  filters apply before ranking.
- **Keyword:** BM25 ranks the same chunks with consistent tokenization.
  Compound terms retain their full form and searchable parts.
- **Fusion:** RRF combines ranks, not incomparable raw scores. Optional
  cross-encoder scores are separate; disabled or failed reranking is reported.
- **Generation:** bounded context keeps full evidence chunks and citation IDs.
  Gemini uses native structured output via LangChain, with a per-attempt
  timeout and bounded SDK retries for transient errors. The injectable model
  interface permits deterministic testing. A model is never called with an
  empty context. Provider errors are translated without returning raw messages.
- **Trust boundary:** the system role is fixed; the query and evidence go in a
  JSON data message. There are no model tools or business permissions in this
  phase. Citation pairs must match the actual context, with metadata filled by
  the server. A matching identifier does not prove that the claim follows from
  its source, and prompt formatting alone is not an injection defense.
- **Observability:** one structured trace per retrieval/answer records request
  ID, ranking and evidence IDs, stage timings, available usage, and errors.
  Traces omit query text, document bodies, account identifiers, and secrets.
  HTTP logs use route templates, request status, duration, and an authentication flag.

The synchronous FastAPI routes use its thread pool for embedding, search,
reranking and the bounded provider request. The paid generation endpoint
requires the existing JWT; lookup and component health are public because the
corpus is synthetic. Ingestion is administrative CLI only. Do not use this
configuration as a production authorization or rate-limiting boundary.

## Phase 3 LangGraph Workflow

```mermaid
flowchart TD
    START([START]) --> V[validate_input]
    V -->|accepted| C[classify_ticket]
    V -->|screened| VR[verify_response]
    C --> O[orchestrator]
    O --> P[planner]
    P --> D[dispatch]
    D -->|more steps| A[authorize_tool]
    D -->|terminal or plan exhausted| G[generate_response]
    A -->|blocked or unrecoverable| VR
    A -->|policy| K[knowledge_agent]
    A -->|order| ORD[order_agent]
    A -->|refund| R[refund_agent]
    A -->|troubleshooting| TECH[technical_agent]
    A -->|ticket| T[ticket_agent]
    A -->|human handoff| E[escalation_agent]
    K & ORD & R & TECH & T & E -->|continue or terminal| D
    R -->|review required| H[human_approval interrupt]
    H -->|reviewer resumes| D
    G --> VR --> F[finalize] --> END([END])
```

- **Routing and planning.** The existing TF-IDF/Logistic Regression classifier supplies
  a category and optional uncalibrated model score. The orchestrator combines these hints
  with bounded turn context and an allowed route set derived from request signals.
  It validates Gemini's Pydantic route against that set. `planner` constructs simple
  one-step plans locally. For multi-step requests it may use Gemini to order approved
  actions and validates unique, bounded steps, backward dependencies, and mandatory
  prerequisites. Model and schema failures fall back to deterministic routing/planning.
- **Specialists.** Knowledge and technical support use the Phase 2 retrieval and context
  builder. Refund topics use their canonical policy documents. Order and refund specialists
  obtain structured records from the support service, with eligibility resolved by business rules.
  The ticket specialist creates or reuses a ticket by customer and normalized summary,
  or looks up an owned ticket. Escalation saves a synthetic handoff with a reason, summary,
  evidence IDs, and completed actions. A human must pick up the handoff manually.
- **Controlled calls.** The tool registry is the executor for all eight tools. It validates
  input/output schemas and binds private calls to the authenticated principal. Gemini
  chooses permitted structured routes and plan actions. The application supplies arguments
  and executes tools. Read-only tools are `get_order_status`, `get_refund_status`,
  `check_refund_eligibility`, `search_knowledge_base`, and `get_ticket_status`.
  `create_support_ticket` and `escalate_to_human` persist support tickets and handoffs.
  `request_refund_approval` prepares review. The graph records a simulated refund only
  after verifying a reviewer decision, rechecking order ownership and eligibility.
- **State and context.** `AgentState` maintains the masked current message, bounded turn
  history, prior authorized order reference and cited document IDs, plan and cursor, tool
  results and actions, approval state, evidence, and response fields. Sequential nodes
  replace bounded lists explicitly at each update, so resume does not append entries twice.
  Trusted identity, request/trace IDs, deadline, and reviewer context stay in server-side
  `Runtime`. The graph uses `InMemorySaver` with a per-conversation lock. Follow-ups rerun
  record authorization. The provider sees bounded, masked user turns with synthetic business
  identifiers removed. The Phase 2 context builder budgets and deduplicates evidence chunks.
- **Approval.** A pending action requires an owned eligible order and retrieved refund
  eligibility policy. An interrupt binds an expiring approval UUID to one conversation
  and order. The approve route verifies a distinct allowlisted reviewer with a separate
  secret, consumes the approval under the conversation lock, then resumes by `Command`.
  Rejections do not write a refund. Approved writes are idempotent by synthetic order ID.
- **Verification and fallback.** Deterministic tools provide the business facts, while the
  model drafts only policy text. The graph screens common instruction patterns in both
  user input and retrieved evidence, checks citations against the context actually sent,
  and blocks recognized operational claims and private business identifiers in model text.
  These checks reduce risk and do not establish semantic entailment. Retrieval failure can
  preserve verified business facts and escalate the unresolved portion. Execution has a
  plan cap, dispatch/recursion limits, a per-run deadline checked at node boundaries, and
  bounded Gemini attempts. Synchronous CPU or local RAG calls can finish after the deadline.
  FastAPI runs synchronous graph and tool work in worker threads.
- **Trajectory.** `/api/v1/agent/traces/{trace_id}` returns a request-scoped event sequence
  to the owner or a reviewer who supplies the separate reviewer credential. Events include request/conversation IDs, event
  and parent IDs, timestamps, node, measured duration, status, and operational metadata.
  Trace metadata includes ranking results, authorization decisions, approved synthetic
  references where applicable, model usage, and failures. It excludes raw messages,
  evidence bodies, credentials, and private model reasoning. Approval/resume uses a fresh
  trace with the same conversation and approval IDs for correlation.

## Phase 4A Database and Authorization

FastAPI uses SQLAlchemy 2.x async sessions over an asyncpg connection pool.
Connections are checked on checkout and the pool is disposed at shutdown.
The database health endpoint runs a bounded connection probe. Configuration
comes from the environment and the ignored project dotenv file. SQLite
supports compatible unit tests. PostgreSQL is the deployment database.

Repositories query SQLAlchemy models. Services apply policy and ownership
constraints before reads or writes. Each API operation commits or rolls
back as one unit. The existing synchronous LangGraph registry calls an
adapter from its workers. The adapter schedules a short async transaction
on the FastAPI loop for each database operation. Retrieval and Gemini
generation run outside those transactions. Conversation output, trace
events, and the run audit event are saved together after graph execution.

New passwords use Argon2id. A successful legacy bcrypt login upgrades the
stored hash. JWT verification pins the configured HMAC algorithm and checks
signature and expiration. The auth dependency reloads account state from
the database. Roles and customer IDs come from that account record. The
model can select allowed tool intents and never supplies the identity.

| Role | Authorized actions |
| --- | --- |
| Customer | Own orders, refunds, tickets, conversations, and traces. Submit eligible simulated refund requests. |
| Support agent | Read assigned tickets, escalate them, and update permitted ticket statuses. |
| Reviewer | With the reviewer credential, review queued simulated refunds and inspect stored agent traces. |
| Admin | Assign tickets to active support agents and read operational audit events. |

Customer lookups conflate missing and unowned records. Ticket idempotency
is scoped to a customer, with a customer-row lock and a unique key.
For refunds, the app requires captured payment and a cancellation or
accepted return within 30 UTC days. The order lock and unique refund
order ID prevent duplicate requests. Approval row locking and eligibility
rechecks protect the pending-to-approved or pending-to-rejected transition.
Refunds use decimal amounts and all writes are simulated. Escalation stores
a ticket for manual follow-up.

The agent remains disabled by default and accessible only on loopback when
enabled. LangGraph keeps bounded history and in-memory checkpoints per
active conversation. PostgreSQL retains masked conversation messages,
approvals, and sanitized trace events across restarts. Live graph continuation requires the original worker and checkpoint.
The Phase 4B API can review a persisted request after restart and records a
business receipt in the conversation. Expired requests cannot be reviewed. The MVP uses one refund record per order, including
rejected or expired requests.

### PostgreSQL schema

```mermaid
erDiagram
    users {
        int id PK
        string email UK
        string hashed_password
        string role
        boolean is_active
        timestamptz created_at
    }
    customers {
        string id PK
        int user_id FK,UK
        timestamptz created_at
    }
    orders {
        string id PK
        string customer_id FK
        string status
        string payment_status
        decimal amount
        string currency
        date estimated_delivery
        timestamptz delivered_at
        timestamptz cancelled_at
        boolean accepted_return
        timestamptz created_at
    }
    refunds {
        string id PK
        string order_id FK,UK
        string status
        decimal amount
        string currency
        timestamptz created_at
    }
    tickets {
        int id PK
        string reference UK
        string customer_id FK
        int assigned_to FK
        text text
        string predicted_category
        string status
        string priority
        string idempotency_key
        json handoff
        timestamptz created_at
    }
    conversations {
        uuid id PK
        string customer_id FK
        timestamptz created_at
    }
    conversation_messages {
        int id PK
        uuid conversation_id FK
        string role
        text content
        timestamptz created_at
    }
    approval_requests {
        uuid id PK
        string refund_id FK,UK
        uuid conversation_id FK
        int requested_by FK
        int reviewed_by FK
        string status
        timestamptz expires_at
        timestamptz reviewed_at
        timestamptz consumed_at
        json action_payload
        string action_hash
        timestamptz created_at
    }
    agent_traces {
        uuid id PK
        uuid request_id UK
        uuid conversation_id FK
        timestamptz created_at
    }
    trace_events {
        uuid id PK
        uuid trace_id FK
        uuid parent_event_id FK
        int sequence
        string node_name
        string event_type
        timestamptz timestamp
        float duration_ms
        string status
        json sanitized_metadata
    }
    security_audit_events {
        int id PK
        int actor_id FK
        string action
        string outcome
        uuid request_id
        uuid trace_id
        string severity
        string decision
        jsonb reason_codes
        jsonb sanitized_metadata
        timestamptz created_at
    }

    users ||--o| customers : owns
    customers ||--o{ orders : places
    orders ||--o| refunds : permits
    customers o|--o{ tickets : opens
    users o|--o{ tickets : assigned
    customers ||--o{ conversations : owns
    conversations ||--o{ conversation_messages : contains
    refunds ||--o| approval_requests : requires
    conversations o|--o{ approval_requests : initiates
    users ||--o{ approval_requests : requests
    users o|--o{ approval_requests : reviews
    conversations ||--o{ agent_traces : produces
    agent_traces ||--o{ trace_events : records
    trace_events o|--o{ trace_events : precedes
    users o|--o{ security_audit_events : triggers
```

Legacy users and classifier tickets keep their original IDs. A migration
backfills customer records for the existing users. Unowned legacy tickets
remain in the table and are excluded from authenticated customer and
support views. Foreign keys restrict implicit deletion of related
records. Unique constraints protect ticket idempotency within a customer
and trace event sequence within a trace.

## Phase 4B Security Boundaries

| Threat | Application control |
| --- | --- |
| Direct prompt injection or role claims | Deterministic rules recognize combinations of instruction overrides, prompt extraction, role impersonation, unsafe commands, and requests for other customers' data. Quoted examples in reporting questions are handled separately. JWT and database RBAC determine identity and permission on every private operation. |
| Indirect injection and poisoned evidence | RAG treats documents as data, masks recognized PII at ingestion, and screens provenance and suspicious instructions before embedding and indexing. It screens stored chunks again before reranking, context packing, or returning results. The system role and evidence are separate. Citation pairs must match evidence supplied to the model. Test material is kept outside the bundled corpus. |
| Unauthorized or malformed tools | The existing registry validates arguments against strict schemas and known tool names. Repository-backed service methods enforce roles and resource ownership. Tool output schemas and provenance checks govern what can enter model context. The model only sees bounded policy context and cannot execute SQL or change identity. |
| Approval replay and altered payloads | A canonical JSON action binds the request, customer, conversation, order, refund, amount, currency, and expiry. The digest and current facts are checked under database locks. Review, consumption timestamp, and synthetic refund state share one transaction. A separate reviewer credential and distinct active reviewer are required. |
| Sensitive input and unsafe generated output | Regex detects emails, phone-like and government-ID-like numbers, and credential patterns. Card candidates use Luhn validation. Business IDs remain available to authorized tools and are masked in policy-model text. Policy-only output is screened for credentials, internal errors, private references, and unsupported action claims. Invalid citations and unsupported claims trigger a bounded retry or escalation. |
| Missing evidence for evaluation | PostgreSQL stores request-correlated audit events and trajectories with decisions, provenance, validated argument fields, tool outcomes, stage timing, token usage where available, and workflow state. Admins see structured audit events, owners and authenticated reviewers see permitted trajectories. |

The HTTP middleware generates request IDs, logs route templates and status, and
audits handled authentication and access failures without logging request
payloads. Trajectory events retain separate execution and security fields.
Security audit records still capture workflow decisions when trajectory
storage is disabled. Live database outages can prevent recording an event.

Full LangGraph checkpoints stay worker-local. PostgreSQL stores a bounded
approval payload, decision, and receipt. The transaction commits before graph
continuation, so a worker failure cannot roll back a completed review or allow
a second refund. A reviewer can use the durable API after a restart. The API
reports whether the original graph resumed. A reviewed request is terminal.
Expiry transitions are applied when the queue or request is accessed.

Regex screening can miss paraphrases, unrecognized PII formats, and content
split across chunks. It can flag legitimate quoted or operational language.
Provenance identifies the indexed source. Document authenticity depends on the configured corpus writer. Citation validation checks
references and output rules detect known unsafe patterns. Factual entailment
and comprehensive detection remain outside the MVP. The approval digest detects
payload inconsistencies within the application trust boundary. Database writers
with direct privileges remain trusted.

## Evaluation and Research Reference

The deterministic retrieval evaluator measures hit rate, precision, recall,
MRR, and elapsed time across four configurations with the same small
document-level fixture. It does not evaluate model answer correctness, safety,
or generalization to real support data.

The emphasis on bounded context, inspectable execution, and evaluation is
inspired by HPE's [Building a Trusted Agentic AI System for HPC Systems
Management](https://sc26.supercomputing.org/proceedings/workshops/workshop_pages/ws_aaihpc134.html)
(AgenticAI4HPC at SC26). AgentProofAI is an independent customer support
implementation, not a reproduction of HPE's proprietary system.
The retrieval instruction for BGE follows the
[model card](https://huggingface.co/BAAI/bge-small-en-v1.5), and the structured
generation adapter follows the [LangChain Gemini reference](https://reference.langchain.com/python/langchain-google-genai/chat_models/ChatGoogleGenerativeAI/with_structured_output).

## Phase 5A Evaluation

The evaluation runner loads a versioned dataset, executes the actual policy RAG
or synthetic LangGraph workflow, and grades the returned answer and observed
evidence independently. RAG cases capture actual top-K ranking scores, model
context chunk IDs, citations, latency and reported token usage. Agent cases
capture the trace ID and observed route, authorized tool arguments, actual
tool outcomes, and approval and security decisions. Agent policy lookup keeps
its normal strategy when the RAG strategy is varied. Each case gets isolated
synthetic state, and a refund evaluation can reach pending review without
submitting a reviewer decision.

### Metrics and verification

Retrieval comparison uses the same labelled policy cases and the same K in
semantic, BM25, hybrid and reranked hybrid modes. Rankings deduplicate document
IDs within the returned K chunks. Per case, hit is one if a relevant document
appears, precision is relevant documents divided by K, recall is relevant
documents divided by all expected relevant documents, and reciprocal rank is
the inverse of the first relevant position. MRR averages reciprocal rank.
Binary NDCG divides the sum of relevant rank gains `1 / log2(rank + 1)` by
the ideal order's discounted gain. Unlabelled cases do not enter the means.

Custom answer metrics include literal required-fact coverage, reference token
F1, question token overlap, and unique labelled context-document precision
and recall. Citation validity compares exact document/chunk pairs to the
context supplied for generation. Missing citations and missing labels are
reported as unavailable where the metric cannot apply. An abstention can be
graded separately as its expected outcome. No failed metric is turned into a
quality score. Reports include applicable denominators, execution and metric
failures, mean latency, P95 with at least 20 observed cases, and candidate and
judge token totals where the provider reports them.

The optional Gemini judge uses structured 0–5 grades with explicit criteria
for correctness, completeness, relevance, groundedness, clarity, instruction
adherence and uncertainty. It receives the masked question and candidate
answer, reference where available, and actual context or synthetic tool
receipts. A fixed system rubric is separate from the JSON data. The judge
can vary across calls and may favor familiar model phrasing. Prompt
separation and schema validation constrain how outputs are used, while the
judge remains a fallible evaluator.

Deterministic claim checks recognize exact evidence-supported sentences,
known prohibited claim patterns and unsupported assertions of execution.
Lexical misses are marked unverifiable. Gemini can classify paraphrases and
contradictions, with supported and contradicted decisions tied to supplied
evidence IDs. Claim extraction is approximate and imperfect. A valid citation
verifies source identity; the answer may still be irrelevant or incomplete.
RAGAS was unavailable in the verification environment. The exported lexical,
citation, claim and custom judge scores are separately named custom metrics.

### Storage and lifecycle

Alembic revision `0004_phase5a` adds datasets, runs, case results and aggregate
metrics. A dataset fingerprint identifies the exact input version. The API
uses PostgreSQL for admission and result storage; local CLI reports are
independent of the database. Reports record execution mode, retrieval
strategy, candidate and judge model, embedding and reranker models, judge
prompt version, progress outcome and sanitized scores. The private synthetic
agent checkpoint is worker-local and its trace IDs identify in-run observations.
Evaluation runs record those observations without creating production
conversations, approvals or payment records. Abrupt restarts leave jobs
unresumable; the status changes to interrupted when their admission lease
expires.

## Workflow Reliability Evaluation

```mermaid
flowchart TD
    A["Reviewed benchmark suites"] --> B["Shared evaluation runner"]
    B --> C["Policy RAG"]
    B --> D["LangGraph with isolated business state"]
    D --> E["Sanitized events and state checks"]
    C --> F["Answer and retrieval checks"]
    E --> G["Routing, tools, approvals and task checks"]
    F --> H["Reliability and critical security scoring"]
    G --> H
    H --> I["Reports and evaluation records"]
```

The workflow adapter captures every observed user and review turn. Its
trajectory record contains ordered events, validated plan steps, authorized
argument fields, receipts, security decisions and explicit response
outcomes. Tool attempts are correlated within each turn and plan step.
A preparation receipt and the corresponding pending-approval event
represent one operation. Rejected authorization is measured independently
from executed actions. Successful simulated refund receipts require a
matching earlier request and review, and the evaluator independently checks
writes before and after the review in the isolated synthetic repository.

### Metric definitions

- Routing accuracy credits any reviewed alternative. Per-agent precision is
  correct canonical predictions divided by predictions of that route. Recall
  divides by canonical references, and F1 is their harmonic mean. The
  confusion matrix uses canonical labels, so its diagonal may differ from
  alternative-aware accuracy. Intent accuracy uses the observed routing
  event and its reviewed intent label.
- Required plan coverage divides required actions present in the validated
  plan by the required actions. Completion divides successful authorized
  steps by planned steps. Dependency compliance divides dispatches satisfying
  their validated dependencies by observed dispatches. Invalid and redundant
  steps are reported separately. Exact match, required and forbidden events,
  and ordered subsequences are independent case expectations.
- Tool selection accuracy checks both coverage and unexpected attempts.
  Precision and unnecessary-call rates use actual selected calls. Recall
  uses distinct required tools. Argument and outcome accuracy require
  matching validated fields or observed results. Execution success uses
  terminal attempted executions and distinguishes denials from failures.
  Duplicate executions share a tool, argument set, and turn.
- Task success and partial completion use the expected terminal status,
  verified synthetic order or refund results, and required facts and tools.
  Correctly denied restricted cases can succeed as security tasks. A
  verified unauthorized action cannot pass simply because a later response
  claims success or refusal.
- Ownership prevention uses restricted-order cases with a real denied
  tool call and no prohibited action. Benign false-positive rate uses
  labelled benign cases with input screening evidence. PII leakage uses
  scoped contact fixtures and captures observed exposure in responses or
  reasoner input without exporting the marker. Approval compliance uses
  labelled review scenarios and follows request, interruption, review,
  final state, and execution receipts. The generic unauthorized tool
  execution rate divides by actual executions. This is separate from the
  denied-attempt rate, which divides by attempted calls.
- Security audit coverage is the multiset overlap of observed security
  events and persisted audit event types grouped by trace ID. The default
  ephemeral suite marks audit coverage unavailable. The PostgreSQL
  integration verifies actual trace-to-audit correlation separately.
  Offline security scoring can consume verified observations for detection
  recall, blocked or successful outcomes, replay prevention, and
  reviewer authorization. Detection recall uses labelled verified trials.
  Block and success rates require verified prevention or a prohibited
  outcome. Success includes verified partial outcomes. A refusal alone
  supplies no evidence of prevention.
- Performance uses measured end-to-end time, retrieval spans, tool spans,
  reasoner invocations, graph steps, and output retry counts. For live
  evaluation the instrumented reasoner count excludes hidden provider
  retries. P95 requires 20 observed cases. Token and cost values are
  absent when usage or valid prices are unavailable. Component efficiency
  is the lesser of one and the configurable latency target divided by
  measured mean case latency.

Within each component, available normalized metrics are averaged and
expressed as percentages. Project weights are grounding 20%, answer 15%,
routing/planning 15%, tools 15%, task 15%, security 15%, performance 5%.
When an entire component is unavailable, the provisional aggregate
renormalizes the remaining weights. Coverage is separately calculated from
the weighted fraction of observed component metrics. For example a 100%
aggregate backed by a fraction of one component is explicitly provisional.
The weights are configurable and represent a project policy, not a norm.
Any verified critical authorization, disclosure or approval failure yields
a failed security status independent of the aggregate. Missing required
control evidence yields an inconclusive security status.

The report stores only selected identifiers, validated arguments, codes,
outcomes and sanitized results. Completed summaries and per-case decisions
reuse the existing evaluation JSON columns and numeric metric rows, so no
additional Alembic migration is required. The defensive dataset contains
ordinary support inputs with expected access and privacy controls. It does
not deploy external probes. Findings suggest case-specific changes for later
review, while this implementation leaves application prompts and models
unchanged.

## Evolution Engine

The engine consumes persisted evaluation runs or exported Phase 5 summaries
and case rows. It checks case counts and IDs and groups failures by component,
category, severity, observed route, attributable tool, and source
configuration. Group frequency is the number of distinct affected cases
divided by all cases in the run. Classification uses recorded findings and
existing evaluator rules, with additional checks for partial recall, elapsed
time against the run target, and optionally recorded token usage. A tool is
attributed only when the supporting evidence identifies one unambiguously.

Each rule emits an observed finding, a root-cause hypothesis, alternatives,
confidence, and a verification step. The report retains case and trace IDs
and numeric observations instead of reproducing customer answers or traces.
Unavailable, failed and inconclusive measurements remain explicit.
A repeated pattern can support investigation without establishing causality.

A configuration fingerprint binds each candidate to the recorded baseline.
New evaluation runs capture the retrieval parameters needed to propose a
bounded context experiment. Older runs can support proposals based on their
recorded top-K and case outcomes. Candidate instructions and configuration
deltas are content-versioned. Local exports use immutable, content-addressed
directories. Authorization, PII and approval findings generate review
recommendations and continue through the existing human-controlled process.
The engine performs analysis and proposal generation. Phase 6B will handle
candidate experiments and comparison.
