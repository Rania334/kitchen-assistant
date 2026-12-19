"""Does the model pick the right tool, with the right input?

    python -m evals.run --model claude-haiku-5-5

Calls the real model, so it needs an API key and costs a little. Nothing is ever saved:
each case runs on a fresh in-memory kitchen and every change is refused.

For a change, a lookup first is fine: the first change the model asks for is what counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kitchen.agent import Chat, calls_in
from kitchen.db import connect
from kitchen.llm import Claude, Model, ModelStopped
from kitchen.tools import TOOLS


def same(expected: object, got: object) -> bool:
    if isinstance(expected, str) and isinstance(got, str):
        return expected.lower() in got.lower()
    return expected == got


def grade(case: dict, calls: list[dict]) -> bool:
    if case["tool"] is None:
        return not any(c["name"] in TOOLS and TOOLS[c["name"]].writes for c in calls)
    if TOOLS[case["tool"]].writes:
        calls = [c for c in calls if c["name"] in TOOLS and TOOLS[c["name"]].writes]
    if not calls or calls[0]["name"] != case["tool"]:
        return False
    got = calls[0]["input"]
    if case["tool"] == "find_recipes":
        got = {"only_ready": True, **got}
    return all(same(v, got.get(k)) for k, v in case["input"].items())


def run_case(model: Model, case: dict) -> tuple[bool, list[dict]]:
    chat = Chat(model, connect())
    try:
        out = chat.send(case["ask"])
        while "confirm" in out:
            out = chat.answer([])
    except ModelStopped:
        return False, []
    calls = [c for m in chat.messages if m["role"] == "assistant" for c in calls_in(m)]
    return grade(case, calls), calls


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5")
    model = Claude(ap.parse_args().model)
    cases = [json.loads(x) for x in Path("evals/cases.jsonl").read_text(encoding="utf-8").splitlines() if x]
    right = 0
    for case in cases:
        ok, calls = run_case(model, case)
        right += ok
        if not ok:
            print("WRONG", case["ask"], "| wanted", case["tool"], case["input"], "| got", [(c["name"], c["input"]) for c in calls])
    print(f"{model.model}: {right}/{len(cases)} right, tokens {model.tokens}")
