# Running the terminal

Start the interactive extraction and saving workflow with either command:

```powershell
uv run -m instant_memory.save_mem
```

After installing the project, the console script starts the same workflow:

```powershell
uv run instant-memory
```

Extracted memories are validated and saved independently. A failed item is
returned with its original payload and error, while later valid items continue
through the batch. The service-level batch API also returns a `failed` list:

```python
from instant_memory.memory_service import save_memories

result = save_memories(memory_documents)
for failure in result["failed"]:
    print(failure["error"])
```

# Conflict reviews

The terminal asks a short question only when deterministic rules and JEv cannot
resolve an uncertain conflict. It shows the earlier and newer facts, then lets
the user choose the newer fact, the earlier fact, enter another fact, or skip.
Internal IDs, confidence scores, and JEv details are not shown.

Reviews are shown one at a time. Ordinary reviews wait one hour after the last
prompt; the terminal checks again at startup and after each new input. Skipping
defers that review for 24 hours. An invalid or unrelated
“Other” answer is not saved or echoed; the first attempt is deferred for one
hour, and a second invalid attempt is deferred for 24 hours.

A review is prioritized immediately after the current prompt when either fact
has importance greater than 0.8 and was retrieved at least three times in the
last 30 days. Call the service API when an application actually retrieves a
memory:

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

The outbox stores one row per user/memory with independent Pinecone and Neo4j
states. Workers claim target work with an expiring lease, a claim token, and a
row-version guard. Stale claims cannot complete or update MongoDB sync status;
retries use backoff and each target can fail or recover independently.
External synchronization is idempotent, reads MongoDB before writing, and
checks again afterward to reconcile a concurrent memory update. Neo4j also
rejects graph upserts older than its stored memory revision. The `GraphFactory`
module has one authoritative implementation for graph-document construction.

No destructive database migration is required for these behaviors. Existing
mutation journals retain full before/after snapshots intentionally for
recovery; review and outbox documents continue to reference memories by ID.
Transaction guarantees require a MongoDB topology that supports transactions;
standalone deployments use the documented journal-recovery fallback instead.