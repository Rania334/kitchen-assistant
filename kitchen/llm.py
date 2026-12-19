"""The language model, behind one small method so tests can replace it."""
from __future__ import annotations

import os
from typing import Protocol

import anthropic

SYSTEM = """You help someone manage the food in their kitchen. Reply in the language they write in, Arabic or English.

Get every fact about their food and recipes from the tools. Never guess an amount or a date.
To change the pantry, call the tool straight away: the app asks the user to confirm before anything is saved.
If an amount or unit is missing, ask for it. Never tell the user to eat food that is past its date.
Keep answers short. Today is {today}."""


class Model(Protocol):
    def reply(self, messages: list[dict], tools: list[dict], today: str) -> list[dict]:
        """Return the assistant's content blocks."""


class ModelStopped(Exception):
    """The model gave no usable answer, for example it refused or ran out of room."""


class Claude:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("KITCHEN_MODEL", "claude-opus-5-5")
        self.client = anthropic.Anthropic()
        self.tokens = {"input": 0, "output": 0}

    def reply(self, messages: list[dict], tools: list[dict], today: str) -> list[dict]:
        r = self.client.messages.create(model=self.model, max_tokens=16000, system=SYSTEM.format(today=today),
                                        tools=tools, messages=messages, output_config={"effort": "low"})
        self.tokens["input"] += r.usage.input_tokens
        self.tokens["output"] += r.usage.output_tokens
        if r.stop_reason not in ("end_turn", "tool_use"):
            raise ModelStopped(r.stop_reason)
        # Keep every block, thinking included: the API expects them back unchanged.
        return r.to_dict()["content"]
