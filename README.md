# Resumable RAG Approval

A support assistant retrieves policy evidence, drafts a cited answer, and pauses for a human decision. A separate process can approve or reject the original tool call without retrieving or drafting again. This makes an approval meaningful: the person reviews the exact evidence and answer that will be published.

The project uses **Google ADK 2.12.0**: `LlmAgent`, `App`, `ResumabilityConfig(is_resumable=True)`, `Runner.run_async`, native `SqliteSessionService`, and `ToolContext.request_confirmation`. The default model is a deterministic `BaseLlm` implementation; real ADK executes and persists its tool calls. It needs no account, credentials, network calls, or paid model to run the demonstration and tests. An optional Gemini model can use the same tools.

The five Markdown policy documents contain **synthetic demonstration data**, not a company's actual commitments. They cover Frankfurt/Amsterdam hosting, 30-day application logs, 12-month audit logs, 35-day backups, no model training on customer data, security controls, and support escalation.

## Run

Use Python 3.11 or later. The verified environment was Windows PowerShell with Python 3.13.9.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rag_approval ask --session-id example
```

`ask` returns JSON containing `pending_approval`, the frozen answer, citations, `invocation_id`, and `confirmation_id`, then exits. Inspect it before deciding:

```powershell
.\.venv\Scripts\python.exe -m rag_approval status --session-id example
.\.venv\Scripts\python.exe -m rag_approval decide --session-id example --approve
.\.venv\Scripts\python.exe -m rag_approval decide --session-id example --approve
```

The first decision returns `published`; the next returns `already_published`. There is one row in the simulated outbox. Both retrieval and draft counters remain `1`. To try rejection, create a new session ID and use `--reject`; rejection is terminal.

```powershell
.\.venv\Scripts\python.exe -m rag_approval ask --session-id unsupported --question "Are you FedRAMP certified?"
```

This returns `supported: false` and `status: unsupported`, with no draft, confirmation, or publication. `--state-dir` and `--knowledge-dir` are global options and go **before** the subcommand. State defaults to `.state/` relative to the current directory. Preserve that directory between processes. Use a new session ID for every new question; reusing an existing ID fails rather than overwriting its history.

On macOS/Linux use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

## Data flow

```mermaid
flowchart TD
    Q[Customer question] --> A[ADK LlmAgent]
    K[Five Markdown policy files] --> R[retrieve_passages: TF-IDF top 4]
    A --> R
    R --> E[Frozen evidence in ADK SQLite session]
    E --> D[Extractive answer with citations]
    D --> V[submit_for_publication: validate evidence]
    V --> P[ADK confirmation: pause and exit]
    P --> H[Fresh process: human approve or reject]
    H --> I[Resume same invocation and confirmation IDs]
    I --> T[SQLite transaction: decision plus simulated outbox]
    T --> F[ADK completion event]
```

There are exactly two agent tools: `retrieve_passages` and `submit_for_publication`. `TfidfVectorizer` ranks Markdown paragraphs by cosine similarity, returning at most four passages with deterministic ID tie breaking. Passage IDs include a content hash. Retrieval results are stored in the ADK session before submission. Resuming uses the original invocation and the `adk_request_confirmation` function-call ID, not a new natural-language prompt. Changes to the source Markdown files cannot change the saved answer or evidence being approved.

Each answer line must be an exact complete sentence from its cited passage. The validator rejects fabricated claims, unknown citation IDs, incomplete citation sets, and duplicate IDs. The offline model extracts these sentences directly. The support gate uses a conservative closed-domain vocabulary: unknown requested fields such as certifications, phone numbers, cipher choices, key rotation schedules, or response guarantees are rejected even if they share policy keywords. This is a small policy demonstration, not a general semantic entailment classifier; questions using unfamiliar paraphrases may be rejected, and vocabulary coverage alone does not prove every implied relationship in an arbitrary question. Human review remains necessary.

Publication here means **one durable SQLite outbox entry**, not sending a message or writing to an external service. The SHA-256 idempotency key covers the exact answer and sorted citation IDs. One transaction records both the decision and the outbox insert. The unique key deduplicates across retries, concurrent processes, and identical answers in different sessions. CLI decisions serialize through an OS-managed SQLite lock. A crash before commit rolls back both changes; a crash after the sink commit but before ADK records the tool result is reconciled by resuming the same invocation on the next decision. Its committed decision wins over any contradictory retry. ADK records the terminal publication state while the repeated tool result reports `already_published`.

The resume/recovery guarantee starts once `ask` has returned `pending_approval`. A process failure during initial question creation, before the ADK confirmation event is durably saved, is not automatically repaired; inspect the interrupted session and use a new session ID after diagnosing it. The tests cover the decision/outbox boundaries described above, not arbitrary failures at every initial event write.

For a real external publisher, this local transaction cannot atomically commit a remote side effect. Use a durable dispatch worker and an external destination that enforces the same idempotency key. Local SQLite files also require persistent storage; a container's temporary disk is insufficient.

## Optional Gemini

Set `GOOGLE_API_KEY` in the process environment, then provide a model ID available to your account:

```powershell
.\.venv\Scripts\python.exe -m rag_approval --model YOUR_GEMINI_MODEL_ID ask --session-id gemini-example
.\.venv\Scripts\python.exe -m rag_approval --model YOUR_GEMINI_MODEL_ID decide --session-id gemini-example --approve
```

The same exact-sentence validator applies to model output. A model that fails the format or citation checks raises a validation error and cannot create a pending publication. Live Gemini calls were not tested; they require your credentials, model access, and may incur charges. Do not put keys in source files or commit `.env` files.

## Verification

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

The tests exercise real ADK calls with the offline model: separate-process resume and matching invocation IDs; one retrieval/draft/confirmation; concurrent approvals; repeated approval; terminal rejection; unsupported questions; changed knowledge after the pause; forged answer rejection inside ADK; missing/duplicate citation rejection; crash rollback; actual process death after the sink commit and before ADK's tool-result event; and a single publication across identical drafts. All test data and runtime databases are created in pytest's temporary directory.

Remote-client tests mock only the SDK transport. They use session/event snapshots generated by the actual local ADK workflow, verify the saved confirmation and invocation IDs in request payloads, inspect the installed SDK's signatures, and check repeated/terminal decisions and stream cleanup. They perform no cloud requests.

## Optional remote client

`rag_approval.remote` is a **client only**, for an existing compatible ADK service on Agent Runtime. It uses the official `google-cloud-aiplatform==2.6.0` SDK and its `async_create_session`, `async_get_session`, and `async_stream_query` methods. The SDK forwards the original `invocation_id` to the runner. The client reads persisted server events and sends an exact `adk_request_confirmation` function response with the saved ID; it does not fabricate IDs or send a new natural-language approval prompt. Once persisted server state says `published`, another decision returns `already_published` without another query invocation. Rejection is also terminal.

Configure Application Default Credentials separately, and substitute your existing resource and project values:

```powershell
$env:AGENT_RESOURCE = "projects/YOUR_PROJECT/locations/YOUR_REGION/reasoningEngines/YOUR_RESOURCE_ID"
$env:GOOGLE_CLOUD_PROJECT = "YOUR_PROJECT"
$env:GOOGLE_CLOUD_LOCATION = "YOUR_REGION"
$env:AGENT_USER_ID = "YOUR_USER_ID"
.\.venv\Scripts\python.exe -m rag_approval.remote ask
.\.venv\Scripts\python.exe -m rag_approval.remote status --session-id YOUR_SESSION_ID
.\.venv\Scripts\python.exe -m rag_approval.remote decide --session-id YOUR_SESSION_ID --approve
```

The four values can instead be passed as global `--resource`, `--project`, `--location`, and `--user-id` options before the subcommand. The server must expose those SDK session/query operations and persist the `evidence`, `draft`, `retrieval_run_count`, `draft_run_count`, and terminal `publication_status` state fields used by this application. Remote status reports those stored values; it cannot inspect a server's external outbox or prove its delivery count.

**A compatible durable server deployment is not supplied.** The local SQLite application must not be deployed blindly onto temporary or replicated container storage. The server needs a compatible persistent session backend plus a shared transactional publication ledger/sink and server-side concurrency control. Client-side replay checks cannot replace server idempotency for simultaneous requests or crashes. The managed session backend's confirmation/resume compatibility must be verified for the deployed versions; official confirmation documentation currently lists `VertexAiSessionService` as unsupported. The client was tested offline with real ADK session fixtures and a mocked SDK transport; no managed runtime, cloud IAM, network transport, or live remote approval was verified.

## Code map

| File | Responsibility and connections |
| --- | --- |
| `rag_approval/__init__.py` | Package marker for the module CLI. |
| `rag_approval/__main__.py` | Parses `ask`, `decide`, and `status`; prints JSON; constructs and closes the runtime. |
| `rag_approval/runtime.py` | Connects ADK `Runner` and `SqliteSessionService`; finds saved confirmation/invocation IDs; resumes decisions and reconciles crash recovery. |
| `rag_approval/remote.py` | Official SDK client and CLI for an existing compatible Agent Runtime service; reads saved sessions and binds human decisions to the original invocation. |
| `rag_approval/agent.py` | Builds the resumable ADK app and its two tools; includes the offline `BaseLlm`; freezes evidence/draft and requests human confirmation. |
| `rag_approval/retrieval.py` | Scikit-learn TF-IDF retrieval, conservative coverage gate, extractive drafting, and exact citation validation. |
| `rag_approval/store.py` | SHA-256 publication keys, serialized CLI decisions, transactional request ledger and simulated outbox. |
| `knowledge/regional-hosting.md` | Synthetic EU hosting policy retrieved as evidence. |
| `knowledge/retention.md` | Synthetic application/audit log and backup retention policy. |
| `knowledge/model-training.md` | Synthetic policy excluding customer data from model training. |
| `knowledge/security-controls.md` | Synthetic encryption, access-control, and audit policy. |
| `knowledge/support-escalation.md` | Synthetic support and security escalation policy. |
| `tests/test_workflow.py` | Deterministic ADK integration, subprocess/concurrency, grounding, persistence, and crash tests. |
| `tests/test_remote.py` | Mocked SDK transport, real ADK session fixtures, exact remote confirmation requests, replay suppression, failure cleanup, and SDK signature checks. |
| `requirements.txt` | Exact direct dependency and test-runner versions. |
| `.gitignore` | Excludes credentials, environments, bytecode, caches, and generated SQLite files. |
| `README.md` | Architecture, code map, run commands, validation, and scope. |

Generated state has three databases: `sessions.sqlite3` for ADK state/events, `publication.sqlite3` for drafts/decisions/outbox, and `decision-lock.sqlite3` for process locking. These are private local artifacts and are excluded from Git.

## Upstream references and remote scope

- [Google ADK Python](https://github.com/google/adk-python): runtime, models, tools, and persistence APIs.
- [ADK resumability](https://adk.dev/runtime/resume/): `App` configuration and continuing an invocation.
- [ADK confirmations](https://adk.dev/tools-custom/confirmation/): dynamic function-call IDs and human function responses. Confirmation is experimental; that page lists `DatabaseSessionService` and `VertexAiSessionService` as unsupported. This implementation specifically uses the native `SqliteSessionService` and verifies the pinned local combination through integration tests; it does not claim those other backends work.
- [Google Agents CLI v1.11.0 source](https://github.com/google/agents-cli/tree/bea5875e38afd84c5513ff14a9bc739286efe533): project scaffolding and deployment tooling.
- [Agent Runtime client guide](https://adk.dev/deploy/agent-runtime/test/) and [official SDK ADK template source](https://github.com/googleapis/python-aiplatform/blob/v2.6.0/vertexai/agent_engines/templates/adk.py): remote session/query methods and invocation forwarding.
- [Scikit-learn TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): deterministic local lexical retrieval.

Managed Agent Runtime deployment, identity/IAM configuration, and a shared durable remote server are **not supplied or verified** here. The remote client source is provided against verified SDK APIs; a live service resource and credentials are required for end-to-end validation. No cloud resources were created.
