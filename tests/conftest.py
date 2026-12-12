import pytest


@pytest.fixture(autouse=True)
def prevent_live_jev_calls_in_unit_tests(monkeypatch):
    """Keep the unit suite offline; JEV's HTTP contract has dedicated mocks."""
    from instant_memory import save_mem
    from instant_memory.memory_integrity_engine import MemoryIntegrityEngine

    monkeypatch.setattr(
        save_mem,
        "_integrity_engine",
        MemoryIntegrityEngine(),
    )
