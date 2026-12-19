import pytest

from instant_memory.llm import LazyExtractor


def test_lazy_extractor_uses_nvidia_nim_and_json_mode(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, messages, **kwargs):
            return {"messages": messages, "kwargs": kwargs}

    monkeypatch.setenv("Mem_llm_Api", "test-nvidia-key")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("MEM_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEM_LLM_BASE_URL", raising=False)
    monkeypatch.setattr("instant_memory.llm.ChatOpenAI", FakeChatOpenAI)

    extractor = LazyExtractor()
    extractor.invoke([("user", "Return JSON.")])

    assert captured["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert captured["api_key"] == "test-nvidia-key"
    assert captured["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert captured["temperature"] == 0.0
    assert captured["model_kwargs"]["response_format"] == {"type": "json_object"}
    assert captured["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_lazy_extractor_accepts_nvidia_api_key_fallback(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, messages, **kwargs):
            return object()

    monkeypatch.delenv("Mem_llm_Api", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "fallback-key")
    monkeypatch.setattr("instant_memory.llm.ChatOpenAI", FakeChatOpenAI)

    LazyExtractor().invoke([("user", "Return JSON.")])

    assert captured["api_key"] == "fallback-key"


def test_lazy_extractor_requires_nvidia_key(monkeypatch):
    monkeypatch.delenv("Mem_llm_Api", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Mem_llm_Api"):
        LazyExtractor().invoke([("user", "Return JSON.")])



def test_relationship_discovery_ignores_non_graph_metadata_fields(monkeypatch):
    from types import SimpleNamespace

    from instant_memory import llm

    class FakeExtractor:
        def invoke(self, messages):
            return SimpleNamespace(content='''{
                "relationships": [
                    {
                        "subject": "Dark Mode",
                        "predicate": "contrasts with",
                        "object": "Light Mode",
                        "evidence": "dark mode instead of light mode",
                        "confidence": 0.98,
                        "explanation": "The source explicitly contrasts the two modes."
                    }
                ]
            }''')

    monkeypatch.setattr(llm, "Extractor", FakeExtractor())

    relationships = llm.discover_missing_relationships(
        evidence="My preference has changed; I now prefer dark mode instead of light mode.",
        speaker="user",
        memory_type="personal",
        entities=[
            {"name": "User", "type": "Person"},
            {"name": "Dark Mode", "type": "Concept"},
            {"name": "Light Mode", "type": "Concept"},
        ],
        existing_relationships=[
            {"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"}
        ],
    )

    assert relationships == [
        {
            "subject": "Dark Mode",
            "predicate": "CONTRASTS_WITH",
            "object": "Light Mode",
        }
    ]


def test_relationship_discovery_returns_empty_list_when_no_additional_edges(monkeypatch):
    from types import SimpleNamespace

    from instant_memory import llm

    class FakeExtractor:
        def invoke(self, messages):
            return SimpleNamespace(content='{"relationships": []}')

    monkeypatch.setattr(llm, "Extractor", FakeExtractor())

    assert llm.discover_missing_relationships(
        evidence="I prefer dark mode.",
        speaker="user",
        memory_type="personal",
        entities=[
            {"name": "User", "type": "Person"},
            {"name": "Dark Mode", "type": "Concept"},
        ],
        existing_relationships=[
            {"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"}
        ],
    ) == []



def test_relationship_discovery_reprompts_after_malformed_triple(monkeypatch):
    from types import SimpleNamespace

    from instant_memory import llm

    class FakeExtractor:
        def __init__(self):
            self.calls = 0
            self.messages = []

        def invoke(self, messages):
            self.calls += 1
            self.messages.append(messages)
            if self.calls == 1:
                return SimpleNamespace(content='''{
                    "relationships": [
                        {"subject": "Dark Mode", "predicate": "CONTRASTS_WITH"}
                    ]
                }''')
            return SimpleNamespace(content='''{
                "relationships": [
                    {
                        "subject": "Dark Mode",
                        "predicate": "CONTRASTS_WITH",
                        "object": "Light Mode"
                    }
                ]
            }''')

    fake = FakeExtractor()
    monkeypatch.setattr(llm, "Extractor", fake)

    result = llm.discover_missing_relationships(
        evidence="I prefer dark mode instead of light mode.",
        speaker="user",
        memory_type="personal",
        entities=[
            {"name": "User", "type": "Person"},
            {"name": "Dark Mode", "type": "Concept"},
            {"name": "Light Mode", "type": "Concept"},
        ],
        existing_relationships=[],
    )

    assert fake.calls == 2
    assert "could not be parsed" in fake.messages[1][-1][1]
    assert result == [{
        "subject": "Dark Mode",
        "predicate": "CONTRASTS_WITH",
        "object": "Light Mode",
    }]
