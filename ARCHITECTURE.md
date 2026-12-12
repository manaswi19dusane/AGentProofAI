# AgentProofAI Architecture

## Scope

Phase 2 adds a read-only knowledge capability alongside the existing FastAPI,
JWT, PostgreSQL, and scikit-learn ticket classifier. Neither the classifier
pipeline nor old routes depend on Gemini or a downloaded embedding model.
Phase 3 adds a LangGraph support workflow around the existing classifier and
retrieval pipeline. Business operations use synthetic fixtures. The evaluation
engine, release gates, and dashboard are outside Phase 3.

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
  The current legacy request logger still logs authenticated email addresses;
  keep use limited to synthetic accounts and data.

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
  obtain structured records from fixtures, with eligibility resolved by business rules.
  The ticket specialist creates or reuses a ticket by customer and normalized summary,
  or looks up an owned ticket. Escalation saves a synthetic handoff with a reason, summary,
  evidence IDs, and completed actions. A human must pick up the handoff manually.
- **Controlled calls.** The tool registry is the executor for all eight tools. It validates
  input/output schemas and binds private calls to the authenticated principal. Gemini
  chooses permitted structured routes and plan actions. The application supplies arguments
  and executes tools. Read-only tools are `get_order_status`, `get_refund_status`,
  `check_refund_eligibility`, `search_knowledge_base`, and `get_ticket_status`.
  `create_support_ticket` and `escalate_to_human` write fixture records.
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
  to the owner or an authenticated reviewer. Events include request/conversation IDs, event
  and parent IDs, timestamps, node, measured duration, status, and operational metadata.
  Trace metadata includes ranking results, authorization decisions, approved synthetic
  references where applicable, model usage, and failures. It excludes raw messages,
  evidence bodies, credentials, and private model reasoning. Approval/resume uses a fresh
  trace with the same conversation and approval IDs for correlation.

### Development boundaries

The agent requires loopback access and configured authenticated account bindings.
It starts disabled and defaults to mock mode. The synthetic repository has five customer
identities, 15 orders, five seeded refunds, and five seeded tickets. Fixtures, deduplication,
review state, checkpoints, and bounded trajectories share one worker's memory and reset on
restart. The model may reorder known multi-step scenarios. Open-ended intent combinations
and long-term summarization remain outside the MVP. There is no live payment or support
notification integration. Legacy `/tickets` is a separate shared development endpoint
with no customer ownership column. Use only synthetic accounts and data.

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
