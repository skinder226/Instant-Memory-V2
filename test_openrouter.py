import os

import requests
from dotenv import load_dotenv

from instant_memory.deduplication_engine import JevClient


def main() -> None:
    load_dotenv(override=True)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing")

    client = JevClient(
        api_key=api_key,
        model=os.getenv("JEV_MODEL", JevClient.DEFAULT_MODEL),
        url=os.getenv("JEV_URL", JevClient.DEFAULT_URL),
        timeout=60,
    )
    payload = client.build_request({
        "incoming": {
            "memory_id": "incoming-name",
            "user_id": "jev-smoke-test",
            "content": "The user's name is Skinder.",
            "summary": "User's name is Skinder.",
            "category": "Personal Information",
            "timespan": {"start": None, "end": None},
            "relationships": [
                {"subject": "User", "predicate": "HAS_NAME", "object": "Skinder"}
            ],
        },
        "candidates": [
            {
                "memory_id": "existing-name",
                "user_id": "jev-smoke-test",
                "content": "The user's name is Fasil.",
                "summary": "User's name is Fasil.",
                "category": "Personal Information",
                "timespan": {"start": None, "end": None},
                "validity": {
                    "valid_from": "2026-01-01T00:00:00+00:00",
                    "valid_until": None,
                    "is_current": True,
                },
                "relationships": [
                    {"subject": "User", "predicate": "HAS_NAME", "object": "Fasil"}
                ],
            }
        ],
    })

    response = requests.post(
        client.url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=client.timeout,
    )
    response.raise_for_status()
    result = response.json()
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict):
        raise RuntimeError("OpenRouter response did not contain decision answers")
    print("DECISION RESPONSE:", answers)


if __name__ == "__main__":
    main()
