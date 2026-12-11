"""Lazy Groq model initialization.

Importing the save pipeline must not require a configured API key. The key is
validated only when extraction is actually invoked, which keeps tests,
maintenance commands, and non-extraction workflows importable.
"""
from __future__ import annotations

import os
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


class LazyExtractor:
    def __init__(self) -> None:
        self._model: ChatGroq | None = None
        self._lock = Lock()

    def _get_model(self) -> ChatGroq:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is required to extract memories. "
                    "Set it in your environment before calling extract_memories()."
                )
            self._model = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=api_key,
                temperature=0.0,
            )
        return self._model

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        return self._get_model().invoke(messages, **kwargs)


Extractor = LazyExtractor()
