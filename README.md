# Running the terminal

Start the interactive extraction and saving workflow with either command:

```powershell
uv run -m instant_memory.save_mem
```

After installing the project, the console script starts the same workflow:

```powershell
uv run instant-memory
```

Independent extracted memories are validated and saved independently. Claims
sharing an application-resolved event/procedure identity, or explicit
related-memory references, are prevalidated as one dependency group: if one
member is invalid, the entire connected group is withheld before persistence.
Independent groups continue. A database failure after writes begin is still
reported per memory; cross-memory atomic persistence is not claimed. The
service-level batch API also returns a `failed` list:

```python
from instant_memory.memory_service import save_memories

result = save_memories(memory_documents)
for failure in result["failed"]:
    print(failure["error"])
```

## Letting an agent save memories

For LangChain-compatible agents, bind the save tool to the authenticated
user's ID and include it in the agent's tool list:

```python
from instant_memory.agent_tools import create_agent_memory_tool

memory_tool = create_agent_memory_tool(authenticated_user_id)
agent_tools = [memory_tool]
# Pass agent_tools to your agent constructor.
```

The agent can call `save_agent_memory` with a grounded event, experience,
fact, or workflow description as ordinary natural language; it does not need
to label it as episodic, semantic, or procedural. The existing extractor
chooses the memory type and structure from meaning and context; the normal
validation, deduplication, and outbox synchronization pipeline saves it.
Saved source records identify the agent as the speaker.
Bind the tool to a trusted authenticated user ID rather than allowing the
agent to choose a user ID in its tool arguments.

# Conflict reviews

The terminal asks a short question only when deterministic rules and JEv cannot
resolve an uncertain conflict. It shows the earlier and newer facts, then lets
the user choose the newer fact, the earlier fact, enter another fact, or skip.
Internal IDs, confidence scores, and JEv details are not shown.

Newly queued reviews are eligible immediately and are shown one at a time; a
previous prompt does not delay a new conflict. Skipping defers that review for
24 hours, while a review involving a memory with importance greater than 0.8
is eligible again after one hour. Other pending reviews remain eligible.
An invalid or unrelated
“Other” answer is not saved or echoed; the first attempt is deferred for one
hour, and a second invalid attempt is deferred for 24 hours.

A high-importance review is prioritized ahead of ordinary due reviews when
either fact has importance greater than 0.8; retrieval counts are not required.
Call the service API when an application actually retrieves a memory:

```python
from instant_memory.memory_service import record_memory_use

record_memory_use(user_id, memory_id, event_id=request_id)
```

`event_id` is optional, but passing a stable ID for the retrieval request makes
retries idempotent. The API returns that memory's use count for the last 30
days.

The terminal review choice expires after 30 seconds. An expired review remains
pending and becomes eligible again after the one-hour queue delay. On Windows,
the terminal checks for due reviews while waiting for the next input, so it
can display a queued review after the cooldown even if the user hasn't typed
anything.

Review documents in MongoDB store `memory_id` and `existing_memory_id`, rather
than copying the full memory documents into `memory` and `existing_memory`.
Starting the terminal runs a selected-user migration for old review records.
Full snapshots in `mutation_journals` are retained because crash recovery and
rollback depend on those historical before/after documents; the sync outbox
already stores memory IDs only.

Operation records use a unique `(user_id, idempotency_key)` index so concurrent
retries cannot create duplicate saves. Startup upgrades the previous
non-unique index when the stored keys are already unique. If legacy duplicate
operation keys exist, startup stops with an explicit error rather than
discarding operation history; back up the database and resolve those duplicate
keys before restarting.

# Mutation and synchronization reliability

On MongoDB replica sets, sharded clusters (`mongos`), and load-balanced
deployments, each mutation uses a MongoDB transaction for its memory changes,
mutation journal, operation state, review resolution, and outbox writes.
Transaction capability is checked from the server topology. Standalone MongoDB
does not support transactions: writes then rely on the durable mutation
journal and recovery process, so this fallback is recoverable but is **not**
atomic. The outbox worker checks for stale operations at startup and replays
or rolls back only when the current memory revisions still match the
journaled state; newer or unrelated revisions are left untouched and reported
as recovery conflicts. A rollback restores the original memory evidence while
advancing its revision and recording the recovery operation, so secondary
indexes can accept the rollback as a newer authoritative change.

Batch extraction removes a memory only when its normalized content and
structured context match an earlier item. Fuzzy text similarity can screen
potential duplicates, but cannot independently discard a fact. Differences
in polarity, numbers, entities, relationships, time spans, or validity keep
both items for the durable deduplication engine to evaluate.

Candidate retrieval is independently bounded for MongoDB, Pinecone, and
Neo4j. Evidence for the same memory is combined across sources, exact
fingerprint matches are prioritized, and the final candidate limit is applied
after fusion and source balancing. Every source is scoped to the requested
user; MongoDB remains authoritative.

## Episodic, semantic, and procedural memories

The extractor emits structured details for episodic events, semantic
assertions, and procedures in addition to the shared memory fields. The
evidence-driven MemoryIntegrityEngine checks relationship endpoints, source
support, negation, orphan entities, and type-specific invariants across all
six memory types. It only repairs structures when the original input supports
the repair. New extracted memories are validated before saving: events retain ordered actions
and participants, semantic assertions retain their epistemic status and
supporting evidence, and procedures retain ordered steps, conditions, and
branches. Exact user input is stored as source evidence; the recording time,
user-mentioned event/fact time, and application-managed validity remain
separate fields.

Deduplication is conservative across these types. Different memory types do
not update one another. The application generates deterministic, user-scoped
event IDs from an event label plus a date; when no date exists, it requires a
location and multiple participants. It generates procedure IDs from the
normalized procedure name and purpose. Events without strong anchors remain
unlinked rather than being guessed. Same-event conflicts are retained as
separate source records and queued for review. Compatible event details are
merged in order, and procedure updates keep the previous typed version in
`metadata.memory_type_history`. Neo4j shares the parent event/procedure node
across observations, while event actions and procedure steps remain scoped to
their source memory so conflicting versions retain provenance. Legacy documents
without typed details remain readable. MongoDB remains authoritative; Pinecone
receives serialized typed details, while Neo4j projects typed events and
procedures into user-scoped graph nodes.

The outbox stores one row per user/memory with independent Pinecone and Neo4j
states. Workers claim target work with an expiring lease, a claim token, and a
row-version guard. Stale claims cannot complete or update MongoDB sync status;
retries use backoff and each target can fail or recover independently.
External synchronization is idempotent, reads MongoDB before writing, and
checks again afterward to reconcile a concurrent memory update. Neo4j also
rejects graph upserts older than its stored memory revision. The `GraphFactory`
module has one authoritative implementation for graph-document construction.

To reconcile existing MongoDB records into configured secondary databases,
run `uv run -m instant_memory.outbox_worker --backfill` (optionally with
`--user-id USER`). This queues active memories for upsert and non-active
memories for deletion. Start the regular outbox worker afterward to process
the queued changes.

No destructive database migration is required for these behaviors. Existing
mutation journals retain full before/after snapshots intentionally for
recovery; review and outbox documents continue to reference memories by ID.
Transaction guarantees require a MongoDB topology that supports transactions;
standalone deployments use the documented journal-recovery fallback instead.

# Durable fault recovery

Raw conversation input is first written to an independent SQLite recovery
spool before extraction or MongoDB access. The default file is
`~/.instant_memory/recovery.sqlite3`; set `INSTANT_MEMORY_RECOVERY_DB` to a
persistent local path or mounted durable volume. SQLite uses WAL mode and
`synchronous=FULL`. Keep this file on persistent storage and include it in
your backup plan: a spool on an ephemeral container filesystem is not durable
across host loss.

Failed extraction, judge verification, deduplication, and MongoDB/secondary
storage operations remain in the spool as `unverified` jobs. Jobs record the
failed stage/service, error details, retry count, last attempt, next retry,
and intermediate extraction/validated-document checkpoints. Retries use
exponential backoff with jitter, a bounded attempt count, expiring worker
leases, and stable per-job memory IDs. A completed memory can therefore be
submitted again after a worker crash without creating a second source record.

A healthy JEV decision that remains rejected after the existing two extractor
correction attempts is recorded as `rejected`, with the judge reason; it is
not put into the infrastructure retry loop. Provider outages remain
`unverified` and are retried.

Run the recovery worker independently:

```powershell
uv run -m instant_memory.recovery_worker
```

Run the operational status API (FastAPI is in the development dependency group):

```powershell
uv run uvicorn instant_memory.recovery_api:app --host 127.0.0.1 --port 8001
```

Endpoints:
- `GET /health`
- `GET /recovery/status` — per-service/stage backlog, oldest pending item,
  last retry, and queue totals.
- `GET /recovery/pending?limit=100` — pending job metadata and failure details.

The service status is currently inferred from unresolved recovery jobs
(`healthy` when none are queued, `degraded` when retries are pending, and
`down` when jobs reach the dead-letter limit). It is an operational backlog
signal, not an active network probe of every provider. The API should be
protected by your deployment's authentication/network controls before
exposing it outside localhost.
