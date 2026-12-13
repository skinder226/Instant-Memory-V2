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
