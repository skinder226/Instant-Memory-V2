"""Local OpenAI/NVIDIA and OpenRouter-compatible fault simulator.

Run only on localhost:
    uv run uvicorn instant_memory.fault_simulator:app --host 127.0.0.1 --port 8765

It returns deterministic mock responses and can inject one-shot provider or
pipeline-stage failures. It does not contact NVIDIA, OpenRouter, Google,
Pinecone, or MongoDB.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from . import recovery_queue

app = FastAPI(title="Instant-Memory Local Fault Simulator", version="1.0.0")
_lock = threading.Lock()
_faults: dict[str, dict[str, Any]] = {}
_ALLOWED = {"extractor", "judge_model", "dedup_engine", "storage"}
_TOKEN = os.getenv("FAULT_SIMULATOR_TOKEN", "local-test-token")


def _authorize(token: str | None) -> None:
    if token != _TOKEN:
        raise HTTPException(status_code=401, detail="Invalid local fault simulator token")


def _consume(service: str) -> dict[str, Any]:
    with _lock:
        fault = _faults.get(service)
        if not fault or int(fault.get("remaining", 0)) <= 0:
            return {"inject": False}
        fault["remaining"] = int(fault["remaining"]) - 1
        return {"inject": True, **fault}


def _provider_fault(service: str) -> dict[str, Any]:
    return _consume(service)


async def _apply_provider_fault(service: str) -> None:
    fault = _provider_fault(service)
    if not fault.get("inject"):
        return
    mode = fault.get("mode", "http_503")
    if mode == "timeout":
        delay = max(0.0, min(float(fault.get("delay_seconds", 15)), 120.0))
        await asyncio.sleep(delay)
        return
    status = int(fault.get("http_status", 503))
    raise HTTPException(status_code=status, detail=f"Injected {service} failure")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "local-fault-simulator"}


@app.get("/__admin/faults")
def get_faults(x_fault_token: str | None = Header(default=None)) -> dict[str, Any]:
    _authorize(x_fault_token)
    with _lock:
        return {"faults": {key: dict(value) for key, value in _faults.items()}}


@app.post("/__admin/faults/{service}")
def set_fault(
    service: str,
    body: dict[str, Any],
    x_fault_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize(x_fault_token)
    if service not in _ALLOWED:
        raise HTTPException(status_code=404, detail=f"Unknown service: {service}")
    mode = str(body.get("mode", "error"))
    if mode not in {"timeout", "http_503", "error", "crash"}:
        raise HTTPException(
            status_code=422,
            detail="mode must be timeout, http_503, error, or crash",
        )
    if mode == "crash" and service not in {"dedup_engine", "storage"}:
        raise HTTPException(
            status_code=422,
            detail="crash mode is only valid for dedup_engine or storage",
        )
    remaining = int(body.get("times", 1))
    delay = float(body.get("delay_seconds", 15.0))
    if remaining < 1 or delay < 0:
        raise HTTPException(status_code=422, detail="times must be >= 1 and delay_seconds >= 0")
    with _lock:
        _faults[service] = {
            "mode": mode,
            "remaining": remaining,
            "delay_seconds": delay,
            "http_status": int(body.get("http_status", 503)),
        }
    return {"service": service, "configured": True, **_faults[service]}


@app.post("/__admin/reset")
def reset_faults(x_fault_token: str | None = Header(default=None)) -> dict[str, bool]:
    _authorize(x_fault_token)
    with _lock:
        _faults.clear()
    return {"reset": True}


@app.post("/__admin/consume/{service}")
def consume_fault(
    service: str,
    x_fault_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize(x_fault_token)
    if service not in {"dedup_engine", "storage"}:
        raise HTTPException(status_code=404, detail=f"Unknown pipeline stage: {service}")
    return _consume(service)


@app.post("/__admin/recovery/retry-now")
def recovery_retry_now(
    x_fault_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize(x_fault_token)
    # Use only after the foreground process has stopped. This clears stale
    # leases left by a process crash and makes durable jobs immediately due.
    count = recovery_queue.retry_pending_now()
    return {"requeued": count}


def _message_text(body: dict[str, Any]) -> tuple[str, str]:
    messages = body.get("messages") or []
    system_text = ""
    user_text = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).casefold()
        content = message.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        content = str(content)
        if role == "system":
            system_text += "\n" + content
        elif role in {"user", "human"}:
            user_text = content
    return system_text.casefold(), user_text


def _mock_chat_content(system_text: str, user_text: str) -> str:
    if "you extract graph entities" in system_text:
        return json.dumps({"entities": []})
    if "relationship-completion extractor" in system_text:
        return json.dumps({"relationships": []})
    if "you correct one extracted memory" in system_text:
        try:
            payload = json.loads(user_text)
            return json.dumps(payload.get("rejected_extraction", {}))
        except (TypeError, ValueError):
            return json.dumps({})
    source = user_text.strip() or "The user supplied a test statement."
    source_entity = source[:160]
    memory = {
        "memory_type": "semantic",
        "content": f"The user stated: {source}",
        "summary": f"Test memory for: {source[:160]}",
        "category": "Conversation Statement",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": source_entity, "type": "Statement"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "STATES", "object": source_entity},
        ],
        "timespan": {"start": None, "end": None},
        "confidence": 0.99,
        "importance": 0.5,
        "stability": "stable",
        "reusability": "high",
        "source": {
            "speaker": "user",
            "timestamp": None,
            "timestamp_inferred": False,
            "reliability": None,
            "evidence": source,
            "source_type": "conversation",
        },
        "episodic_details": None,
        "semantic_details": {
            "assertion_status": "explicit",
            "supporting_evidence": [source],
            "related_memory_ids": [],
        },
        "procedural_details": None,
        "metadata": {
            "fact_key": "user|states",
            "tags": ["local-fault-test"],
            "aliases": [],
            "polarity": "positive",
        },
    }
    return json.dumps({"memories": [memory]}, ensure_ascii=False)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    await _apply_provider_fault("extractor")
    body = await request.json()
    system_text, user_text = _message_text(body)
    content = _mock_chat_content(system_text, user_text)
    return JSONResponse({
        "id": "chatcmpl-local-fault-simulator",
        "object": "chat.completion",
        "created": 1,
        "model": body.get("model", "local-mock-model"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def _mock_judge_answers(questions: dict[str, Any]) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for key in questions:
        if key.startswith("relationship_"):
            choice = "supported"
        elif key == "action":
            choice = "coexist"
        else:
            choice = "none"
        answers[key] = {"choice": choice, "confidence": 0.99}
    return answers


@app.post("/api/alpha/decisions")
async def openrouter_decisions(request: Request) -> JSONResponse:
    await _apply_provider_fault("judge_model")
    body = await request.json()
    answers = _mock_judge_answers(body.get("questions") or {})
    return JSONResponse({"answers": answers, "state": {"simulated": True}})
