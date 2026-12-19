import json
from datetime import date

import pytest

from evals.run import grade
from kitchen.agent import MAX_STEPS, Chat
from kitchen.db import connect
from kitchen.tools import TOOLS, run, tool_specs

TODAY = date(2026, 3, 10)


def say(text):
    return [{"type": "text", "text": text}]


def call(name, n=1, /, **args):
    return {"type": "tool_use", "id": f"call_{n}", "name": name, "input": args}


class Scripted:
    """A stand-in for the language model that replays fixed replies."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def reply(self, messages, tools, today):
        self.seen.append(list(messages))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


@pytest.fixture
def db():
    return connect(today=TODAY)


def chat(db, *replies):
    model = Scripted(*replies)
    return Chat(model, db, lambda: TODAY), model


def amount(db, name):
    row = db.execute("SELECT quantity FROM items WHERE name = ?", (name,)).fetchone()
    return row and row[0]


def ask(db, name, /, **args):
    text, failed = run(db, name, args, TODAY)
    assert not failed, text
    return json.loads(text)


def test_reading_needs_no_permission(db):
    c, model = chat(db, [call("find_items", search="بيض")], say("You have 6 eggs."))
    assert c.send("how many eggs?") == {"answer": "You have 6 eggs."}
    result = model.seen[1][-1]["content"][0]
    assert result["tool_use_id"] == "call_1" and '"quantity": 6' in result["content"]


def test_a_change_waits_for_yes(db):
    c, _ = chat(db, [call("use_item", name="eggs", quantity=2)], say("Done."))
    assert c.send("I used 2 eggs")["confirm"][0]["input"] == {"name": "eggs", "quantity": 2}
    assert amount(db, "eggs") == 6
    assert c.answer(["call_1"]) == {"answer": "Done."}
    assert amount(db, "eggs") == 4


def test_no_means_no(db):
    c, model = chat(db, [call("use_item", name="eggs", quantity=2)], say("Okay."))
    c.send("I used 2 eggs")
    c.answer([])
    assert amount(db, "eggs") == 6
    assert model.seen[1][-1]["content"][0]["is_error"]


def test_yes_to_one_change_is_not_yes_to_both(db):
    both = [call("use_item", 1, name="eggs", quantity=1), call("use_item", 2, name="rice", quantity=100)]
    c, model = chat(db, both, say("Done."))
    assert len(c.send("used an egg and some rice")["confirm"]) == 2
    c.answer(["call_2", "made-up-id"])
    assert (amount(db, "eggs"), amount(db, "rice")) == (6, 800)
    assert [r["tool_use_id"] for r in model.seen[1][-1]["content"]] == ["call_1", "call_2"]


def test_yes_does_not_carry_over_to_the_next_change(db):
    c, _ = chat(db, [call("use_item", name="eggs", quantity=1)], [call("use_item", name="eggs", quantity=5)], say("Done."))
    c.send("used an egg")
    assert "confirm" in c.answer(["call_1"])   # same id, new change: asks again
    assert amount(db, "eggs") == 5


def test_a_new_message_cannot_skip_a_pending_change(db):
    c, _ = chat(db, [call("use_item", name="eggs", quantity=2)], say("Done."))
    c.send("I used 2 eggs")
    with pytest.raises(RuntimeError):
        c.send("what's for dinner?")


@pytest.mark.parametrize("bad", [
    call("use_item", name="eggs", quantity=-3), call("use_item", name="eggs"), call("drop_table"),
    call("find_items", search="x", limit=5), call("add_item", name="milk", name_ar="لبن", quantity=1, unit="bottle"),
])
def test_bad_calls_go_back_to_the_model_as_errors(db, bad):
    c, model = chat(db, [bad], say("Sorry."))
    assert c.send("hi") == {"answer": "Sorry."}
    assert model.seen[1][-1]["content"][0]["is_error"]


def test_the_loop_always_stops(db):
    c, model = chat(db, [call("find_items")])
    assert "could not finish" in c.send("loop forever")["answer"]
    assert len(model.seen) == MAX_STEPS


def test_the_step_limit_is_per_question(db):
    c, _ = chat(db, *[say(f"answer {i}") for i in range(MAX_STEPS + 2)])
    assert [c.send("hi")["answer"] for _ in range(MAX_STEPS + 1)][-1] == f"answer {MAX_STEPS}"


def test_search_text_is_never_run_as_sql(db):
    assert ask(db, "find_items", search="'; DROP TABLE items; --") == []
    assert ask(db, "find_items", search="%") == []
    assert len(ask(db, "find_items")) == 11


def test_expired_food_is_marked(db):
    got = {r["name"]: r["expired"] for r in ask(db, "expiring_soon", days=2)}
    assert got == {"yogurt": True, "spinach": False, "milk": False}


def test_recipes_compare_with_the_pantry(db):
    assert [r["name"] for r in ask(db, "find_recipes")] == ["spinach omelette", "pancakes", "lentil soup"]
    koshari = next(r for r in ask(db, "find_recipes", only_ready=False) if r["name"] == "koshari")
    assert koshari["missing"] == {"brown lentils": 200}


def test_recipes_do_not_count_expired_food(db):
    text, _ = run(db, "find_recipes", {}, date(2026, 3, 12))   # the spinach expired the day before
    assert "spinach omelette" not in [r["name"] for r in json.loads(text)]


def test_cannot_use_more_than_there_is(db):
    assert run(db, "use_item", {"name": "eggs", "quantity": 7}, TODAY) == ("only 6 piece of eggs left.", True)
    assert amount(db, "eggs") == 6


def test_adding_keeps_the_earlier_date_and_the_unit(db):
    new = {"name": "Milk", "name_ar": "لبن", "quantity": 500, "unit": "ml", "expires_on": "2026-04-01"}
    assert ask(db, "add_item", **new) == {"name": "milk", "quantity": 1250, "unit": "ml", "expires_on": "2026-03-12"}
    assert run(db, "add_item", {**new, "unit": "g"}, TODAY)[1]


def test_every_tool_is_described():
    specs = tool_specs()
    assert {s["name"] for s in specs} == set(TOOLS)
    assert all(s["description"] and s["input_schema"]["additionalProperties"] is False for s in specs)


def test_grading():
    case = {"tool": "use_item", "input": {"name": "eggs", "quantity": 2}}
    right = call("use_item", name="Eggs", quantity=2)
    assert grade(case, [call("find_items"), right])
    assert not grade(case, [call("use_item", name="eggs", quantity=3), right])
    assert not grade(case, [call("find_items")])
    nothing = {"tool": None, "input": {}}
    assert grade(nothing, []) and not grade(nothing, [right])
