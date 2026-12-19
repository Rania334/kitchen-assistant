"""The assistant as a LangGraph graph.

    model --no tool calls--> END
      |--only reads---------------> tools --> model
      |--wants to change data--> approve (pauses for the user) --> tools --> model

The pause lives in its own step with no side effects, because LangGraph runs an
interrupted step again from the top when it resumes.
"""
from __future__ import annotations

import operator
import sqlite3
from collections.abc import Callable
from datetime import date
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .llm import Model
from .tools import TOOLS, check, run, tool_specs

MAX_STEPS = 8   # model calls per question


class State(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    steps: int
    approved: list[str]


def calls_in(message: dict) -> list[dict]:
    content = message["content"]
    return [b for b in content if b.get("type") == "tool_use"] if isinstance(content, list) else []


def text_of(message: dict) -> str:
    return "\n".join(b["text"] for b in message["content"] if b.get("type") == "text")


def build(model: Model, db: sqlite3.Connection, today: Callable[[], date] = date.today):
    def ask_model(s: State) -> State:
        if s["steps"] >= MAX_STEPS:
            stop = [{"type": "text", "text": "I could not finish this. Please try a simpler request."}]
            return {"messages": [{"role": "assistant", "content": stop}]}
        content = model.reply(s["messages"], tool_specs(), today().isoformat())
        return {"messages": [{"role": "assistant", "content": content}], "steps": s["steps"] + 1, "approved": []}

    def writes(s: State) -> list[dict]:
        """Valid calls that change data. Broken calls skip the question and go back to the model."""
        return [c for c in calls_in(s["messages"][-1])
                if c["name"] in TOOLS and TOOLS[c["name"]].writes and not check(c["name"], c["input"])]

    def route(s: State) -> str:
        if not calls_in(s["messages"][-1]):
            return END
        return "approve" if writes(s) else "tools"

    def approve(s: State) -> State:
        asked = [{"id": c["id"], "tool": c["name"], "input": c["input"]} for c in writes(s)]
        said_yes = interrupt(asked)
        return {"approved": [c["id"] for c in asked if c["id"] in said_yes]}

    def use_tools(s: State) -> State:
        needs_yes = {c["id"] for c in writes(s)}
        results = []
        for c in calls_in(s["messages"][-1]):
            if c["id"] in needs_yes and c["id"] not in s["approved"]:
                text, failed = "The user said no. Nothing was changed.", True
            else:
                text, failed = run(db, c["name"], c["input"], today())
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": text, "is_error": failed})
        return {"messages": [{"role": "user", "content": results}]}   # all results go back in one message

    g = StateGraph(State)
    g.add_node("model", ask_model)
    g.add_node("approve", approve)
    g.add_node("tools", use_tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, ["approve", "tools", END])
    g.add_edge("approve", "tools")
    g.add_edge("tools", "model")
    return g.compile(checkpointer=InMemorySaver())


class Chat:
    """One conversation. `send` returns an answer, or the changes waiting for a yes."""

    def __init__(self, model: Model, db: sqlite3.Connection, today: Callable[[], date] = date.today, thread: str = "main"):
        self.graph = build(model, db, today)
        self.config = {"configurable": {"thread_id": thread}}

    def send(self, text: str) -> dict:
        if self.graph.get_state(self.config).next:
            raise RuntimeError("answer the pending change first")
        return self._result({"messages": [{"role": "user", "content": text}], "steps": 0, "approved": []})

    def answer(self, approved_ids: list[str]) -> dict:
        return self._result(Command(resume=approved_ids))

    def _result(self, value) -> dict:
        out = self.graph.invoke(value, self.config)
        if out.get("__interrupt__"):
            return {"confirm": out["__interrupt__"][0].value}
        return {"answer": text_of(out["messages"][-1])}

    @property
    def messages(self) -> list[dict]:
        return self.graph.get_state(self.config).values.get("messages", [])
