import json

import pytest

from instant_memory.agent_tools import create_agent_memory_tool


def test_agent_tool_saves_extracted_memory_for_its_bound_user(monkeypatch):
    observed = {}
    extracted = [{
        "memory_type": "procedural",
        "content": "The agent deploys by running tests, then releasing.",
    }]

    def extract(text, *, speaker):
        observed["input"] = text
        observed["extractor_speaker"] = speaker
        return extracted

    monkeypatch.setattr("instant_memory.agent_tools.extract_memories", extract)

    def save_extracted(user_id, user_input, memories, speaker, *, quiet=False):
        observed.update({
            "user_id": user_id,
            "user_input": user_input,
            "memories": memories,
            "speaker": speaker,
            "quiet": quiet,
        })
        return [{
            "status": "processed",
            "result": {"action": "new"},
        }]

    monkeypatch.setattr(
        "instant_memory.agent_tools._save_extracted_memories",
        save_extracted,
    )

    memory_tool = create_agent_memory_tool("scoped-user")
    response = json.loads(memory_tool.invoke({
        "observation": "The agent deploys by running tests, then releasing."
    }))

    assert memory_tool.name == "save_agent_memory"
    assert observed["user_id"] == "scoped-user"
    assert observed["speaker"] == "assistant"
    assert observed["extractor_speaker"] == "assistant"
    assert observed["quiet"] is True
    assert set(memory_tool.args) == {"observation"}
    assert response == {
        "status": "processed",
        "memories": [{
            "status": "processed",
            "action": "new",
            "memory_type": "procedural",
            "content": "The agent deploys by running tests, then releasing.",
        }],
    }


def test_agent_tool_surfaces_partial_save_failures(monkeypatch):
    monkeypatch.setattr(
        "instant_memory.agent_tools.extract_memories",
        lambda _text, *, speaker: [
            {"memory_type": "episodic", "content": "An event."}
        ],
    )
    monkeypatch.setattr(
        "instant_memory.agent_tools._save_extracted_memories",
        lambda *_args, **_kwargs: [{
            "status": "failed",
            "error": "validation failed",
        }],
    )

    response = json.loads(
        create_agent_memory_tool("scoped-user").invoke({
            "observation": "The agent completed a task."
        })
    )

    assert response == {
        "status": "partial",
        "memories": [{
            "status": "failed",
            "error": "validation failed",
        }],
    }


@pytest.mark.parametrize("user_id", ["", "  ", None])
def test_agent_tool_requires_a_bound_user(user_id):
    with pytest.raises(ValueError, match="user_id"):
        create_agent_memory_tool(user_id)


def test_agent_tool_rejects_empty_observations():
    memory_tool = create_agent_memory_tool("scoped-user")

    with pytest.raises(ValueError, match="observation"):
        memory_tool.invoke({"observation": " "})
