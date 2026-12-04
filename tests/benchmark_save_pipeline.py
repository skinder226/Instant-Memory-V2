"""Synthetic microbenchmark for pending-review correction lookup.

Run with: uv run python tests/benchmark_save_pipeline.py
"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter

from instant_memory.deduplication_engine import DeduplicationEngine


class _IndexedReviewCollection:
    """Small in-memory stand-in for the review indexes used by MongoDB."""

    def __init__(self, rows: list[dict]):
        self._by_user_status = defaultdict(list)
        self._by_target = defaultdict(list)
        for row in rows:
            self._by_user_status[(row["user_id"], row["status"])].append(row)
            self._by_target[
                (row["user_id"], row["status"], row.get("target_memory_id"))
            ].append(row)

    def find(self, query: dict, limit: int = 0):
        if "target_memory_id" in query:
            rows = self._by_target[(
                query["user_id"],
                query["status"],
                query["target_memory_id"],
            )]
        else:
            rows = self._by_user_status[(query["user_id"], query["status"])]
        return rows[:limit] if limit else rows


def _engine(rows: list[dict]) -> DeduplicationEngine:
    engine = object.__new__(DeduplicationEngine)
    engine.reviews = _IndexedReviewCollection(rows)
    engine.resolved_count = 0

    def resolve_review(*args, **kwargs):
        if args or kwargs:
            engine.resolved_count += 1

    engine.resolve_review = resolve_review
    return engine


def _before_correction_lookup(
    engine: DeduplicationEngine,
    user_id: str,
    superseded_memory_id: str,
) -> None:
    for review in engine.reviews.find(
        {"user_id": user_id, "status": "pending"},
        limit=500,
    ):
        if review.get("target_memory_id") == superseded_memory_id:
            engine.resolve_review(user_id, review["review_id"])


def _measure(callable_, iterations: int) -> float:
    start = perf_counter()
    for _ in range(iterations):
        callable_()
    return (perf_counter() - start) / iterations


def main() -> None:
    user_id = "benchmark-user"
    target_id = "target-memory"
    rows = [
        {
            "review_id": f"review-{index}",
            "user_id": user_id,
            "status": "pending",
            "target_memory_id": (
                target_id if index in {400, 450} else f"memory-{index}"
            ),
        }
        for index in range(10_000)
    ]
    before_engine = _engine(rows)
    after_engine = _engine(rows)
    iterations = 1_000

    before = _measure(
        lambda: _before_correction_lookup(
            before_engine,
            user_id,
            target_id,
        ),
        iterations,
    )
    after = _measure(
        lambda: after_engine._resolve_pending_after_correction(
            user_id,
            target_id,
        ),
        iterations,
    )

    print("Synthetic pending-review lookup benchmark (not production latency)")
    print(f"Pending reviews: {len(rows):,}")
    print(f"Iterations: {iterations:,}")
    print(f"Before: {before * 1000:.4f} ms/call")
    print(f"After:  {after * 1000:.4f} ms/call")
    if after > 0:
        print(f"Speedup: {before / after:.2f}x")
    print(
        "Resolved per call: "
        f"before={before_engine.resolved_count // iterations}, "
        f"after={after_engine.resolved_count // iterations}"
    )


if __name__ == "__main__":
    main()
