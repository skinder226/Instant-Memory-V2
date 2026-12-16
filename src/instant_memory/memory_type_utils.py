from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from typing import Any


_DETAIL_FIELDS = {
    "episodic": "episodic_details",
    "semantic": "semantic_details",
    "procedural": "procedural_details",
}


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(
            unicodedata.normalize("NFKC", value).casefold().split()
        )
    if isinstance(value, Mapping):
        return {
            str(key): _normalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def canonical_type_identity(memory: Mapping[str, Any]) -> dict[str, Any]:
    memory_type = memory.get("memory_type")
    field = _DETAIL_FIELDS.get(str(memory_type))
    details = memory.get(field) if field else None
    if not isinstance(details, Mapping):
        details = {}

    details = dict(details)
    if memory_type == "episodic":
        details.pop("related_memory_ids", None)
    elif memory_type == "semantic":
        details = {
            "assertion_status": details.get("assertion_status", "explicit"),
        }
    elif memory_type == "procedural":
        details.pop("related_memory_ids", None)
        details.pop("version", None)

    return {
        "memory_type": memory_type,
        "details": _normalize(details),
    }


def details_for(memory: Mapping[str, Any], memory_type: str) -> dict[str, Any]:
    field = _DETAIL_FIELDS.get(memory_type)
    value = memory.get(field) if field else None
    return dict(value) if isinstance(value, Mapping) else {}


def merge_unique_strings(*values: Any) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, (list, tuple)):
            continue
        for item in value:
            if not isinstance(item, str):
                continue
            key = unicodedata.normalize("NFKC", item).casefold().strip()
            if key and key not in seen:
                merged.append(item)
                seen.add(key)
    return merged


def compare_type_details(
    incoming: Mapping[str, Any],
    existing: Mapping[str, Any],
) -> str:
    incoming_type = incoming.get("memory_type")
    if incoming_type != existing.get("memory_type"):
        return "type_mismatch"
    if incoming_type == "semantic":
        left = details_for(incoming, "semantic")
        right = details_for(existing, "semantic")
        left_status = _normalize(left.get("assertion_status", "explicit"))
        right_status = _normalize(right.get("assertion_status", "explicit"))
        if left_status != right_status:
            return "semantic_update"
        return "generic"
    if incoming_type == "episodic":
        left = details_for(incoming, "episodic")
        right = details_for(existing, "episodic")
        left_id = _normalize(left.get("event_id") or "")
        right_id = _normalize(right.get("event_id") or "")
        if not left_id or not right_id or left_id != right_id:
            return "distinct"
        if canonical_type_identity(incoming) == canonical_type_identity(existing):
            return "duplicate"
        for field in ("location", "outcome", "context"):
            if (
                left.get(field)
                and right.get(field)
                and _normalize(left[field]) != _normalize(right[field])
            ):
                return "conflict"
        left_period = incoming.get("timespan") or {}
        right_period = existing.get("timespan") or {}
        if any(
            left_period.get(field)
            and right_period.get(field)
            and _normalize(left_period[field]) != _normalize(right_period[field])
            for field in ("start", "end")
        ):
            return "conflict"
        left_actions = {
            action.get("order"): action
            for action in left.get("actions", [])
            if isinstance(action, Mapping)
        }
        right_actions = {
            action.get("order"): action
            for action in right.get("actions", [])
            if isinstance(action, Mapping)
        }
        if any(
            order in right_actions
            and any(
                left_actions[order].get(field)
                and right_actions[order].get(field)
                and _normalize(left_actions[order][field])
                != _normalize(right_actions[order][field])
                for field in ("action", "actor", "event_time")
            )
            for order in left_actions
        ):
            return "conflict"
        return "event_extension"
    if incoming_type == "procedural":
        left = details_for(incoming, "procedural")
        right = details_for(existing, "procedural")
        left_id = _normalize(left.get("procedure_id") or "")
        right_id = _normalize(right.get("procedure_id") or "")
        if left_id and right_id:
            if left_id != right_id:
                return "distinct"
        elif not (
            left.get("name")
            and right.get("name")
            and left.get("purpose")
            and right.get("purpose")
            and _normalize(left["name"]) == _normalize(right["name"])
            and _normalize(left["purpose"]) == _normalize(right["purpose"])
        ):
            return "distinct"
        if canonical_type_identity(incoming) == canonical_type_identity(existing):
            return "duplicate"
        left_steps = {
            step.get("order"): step
            for step in left.get("steps", [])
            if isinstance(step, Mapping)
        }
        right_steps = {
            step.get("order"): step
            for step in right.get("steps", [])
            if isinstance(step, Mapping)
        }
        if any(
            order in right_steps
            and any(
                left_steps[order].get(field)
                and right_steps[order].get(field)
                and _normalize(left_steps[order][field])
                != _normalize(right_steps[order][field])
                for field in (
                    "action",
                    "condition",
                    "expected_output",
                    "failure_handling",
                    "alternatives",
                )
            )
            for order in left_steps
        ):
            return "conflict"
        if (
            left_steps
            and right_steps
            and set(left_steps) != set(right_steps)
            and (
                not (
                    set(left_steps).issubset(right_steps)
                    or set(right_steps).issubset(left_steps)
                )
                or set(left_steps) | set(right_steps)
                != set(range(1, max(*left_steps, *right_steps) + 1))
            )
        ):
            return "conflict"
        left_decisions = left.get("decision_points") or []
        right_decisions = right.get("decision_points") or []
        if (
            left_decisions
            and right_decisions
            and _normalize(left_decisions) != _normalize(right_decisions)
        ):
            return "conflict"
        return "procedure_update"
    return "generic"


def merge_type_details(
    memory_type: str,
    previous: Mapping[str, Any],
    incoming: Mapping[str, Any],
) -> dict[str, Any]:
    previous_details = details_for(previous, memory_type)
    incoming_details = details_for(incoming, memory_type)
    if memory_type == "episodic":
        merged = {**previous_details, **incoming_details}
        for field in ("event_id", "location", "outcome", "context"):
            if not incoming_details.get(field):
                merged[field] = previous_details.get(field)
        merged["participants"] = merge_unique_strings(
            previous_details.get("participants"),
            incoming_details.get("participants"),
        )
        by_order = {
            int(action["order"]): dict(action)
            for action in previous_details.get("actions", [])
        }
        for action in incoming_details.get("actions", []):
            order = int(action["order"])
            old_action = by_order.get(order)
            if old_action and _normalize(old_action["action"]) != _normalize(
                action["action"]
            ):
                raise ValueError(
                    "Cannot merge conflicting actions for the same event step."
                )
            combined = dict(old_action or {})
            combined.update({
                key: value
                for key, value in action.items()
                if value not in (None, "")
            })
            by_order[order] = combined
        merged["actions"] = [
            by_order[order] for order in sorted(by_order)
        ]
        merged["related_memory_ids"] = merge_unique_strings(
            previous_details.get("related_memory_ids"),
            incoming_details.get("related_memory_ids"),
        )
        return merged
    if memory_type == "semantic":
        merged = {**previous_details, **incoming_details}
        merged["supporting_evidence"] = merge_unique_strings(
            previous_details.get("supporting_evidence"),
            incoming_details.get("supporting_evidence"),
        )
        merged["related_memory_ids"] = merge_unique_strings(
            previous_details.get("related_memory_ids"),
            incoming_details.get("related_memory_ids"),
        )
        return merged
    if memory_type == "procedural":
        merged = {**previous_details, **incoming_details}
        old_steps = previous_details.get("steps", [])
        new_steps = incoming_details.get("steps", [])
        by_order = {
            int(step["order"]): dict(step)
            for step in old_steps
        }
        for step in new_steps:
            order = int(step["order"])
            combined = dict(by_order.get(order) or {})
            combined.update({
                key: value
                for key, value in step.items()
                if value not in (None, "", [])
            })
            by_order[order] = combined
        merged["steps"] = [by_order[order] for order in sorted(by_order)]
        for key in ("procedure_id", "name", "purpose"):
            if not incoming_details.get(key):
                merged[key] = previous_details.get(key)
        if (
            incoming_details.get("status", "unknown") == "unknown"
            and previous_details.get("status", "unknown") != "unknown"
        ):
            merged["status"] = previous_details["status"]
        merged["decision_points"] = (
            incoming_details.get("decision_points")
            or previous_details.get("decision_points", [])
        )
        merged["version"] = max(
            int(previous_details.get("version") or 1) + 1,
            int(incoming_details.get("version") or 1),
        )
        for key in (
            "prerequisites",
            "inputs",
            "expected_outputs",
            "failure_handling",
            "completion_criteria",
            "related_memory_ids",
        ):
            merged[key] = merge_unique_strings(
                previous_details.get(key),
                incoming_details.get(key),
            )
        return merged
    return dict(incoming_details)
