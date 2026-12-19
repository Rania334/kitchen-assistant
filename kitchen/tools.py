"""What the assistant can do.

Each tool has a Pydantic model for its input. The same model describes the tool to the
language model and checks what comes back, so a bad call becomes a readable error the
model can fix, never a broken query.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class FindItems(Input):
    search: str = Field("", max_length=60, description="Part of a food name in English or Arabic. Empty lists everything.")


class ExpiringSoon(Input):
    days: int = Field(3, ge=0, le=60, description="Food that expires within this many days, or already has.")


class FindRecipes(Input):
    only_ready: bool = Field(True, description="True: only recipes we have everything for. False: all, with what is missing.")


class AddItem(Input):
    name: str = Field(min_length=1, max_length=60, description="English name, lower case, for example 'milk'.")
    name_ar: str = Field(min_length=1, max_length=60, description="Arabic name.")
    quantity: float = Field(gt=0, le=100_000)
    unit: Literal["g", "ml", "piece"]
    expires_on: date | None = Field(None, description="YYYY-MM-DD, only if the user said when it expires.")


class UseItem(Input):
    name: str = Field(min_length=1, max_length=60, description="Exact English name from find_items.")
    quantity: float = Field(gt=0, le=100_000, description="How much was used, in the item's own unit.")


class ToolError(Exception):
    """A problem the model should read and react to."""


def find_items(db: sqlite3.Connection, a: FindItems, today: date) -> list[dict]:
    like = "%" + a.search.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    rows = db.execute("SELECT name, name_ar, quantity, unit, expires_on FROM items WHERE quantity > 0 AND "
                      "(lower(name) LIKE ? ESCAPE '\\' OR name_ar LIKE ? ESCAPE '\\') ORDER BY name", (like, like))
    return [dict(r) for r in rows]


def expiring_soon(db: sqlite3.Connection, a: ExpiringSoon, today: date) -> list[dict]:
    rows = db.execute("SELECT name, name_ar, quantity, unit, expires_on FROM items WHERE quantity > 0 AND expires_on <= ? "
                      "ORDER BY expires_on", ((today + timedelta(days=a.days)).isoformat(),))
    return [{**dict(r), "expired": r["expires_on"] < today.isoformat()} for r in rows]


def find_recipes(db: sqlite3.Connection, a: FindRecipes, today: date) -> list[dict]:
    """Food past its date does not count as something we have."""
    rows = db.execute("""
        SELECT r.name, r.name_ar, r.minutes, g.item, g.quantity AS needed,
               COALESCE((SELECT i.quantity FROM items i WHERE i.name = g.item
                         AND (i.expires_on IS NULL OR i.expires_on >= ?)), 0) AS have
        FROM recipes r JOIN ingredients g ON g.recipe_id = r.id ORDER BY r.minutes, r.name, g.item""", (today.isoformat(),))
    recipes: dict[str, dict] = {}
    for r in rows:
        entry = recipes.setdefault(r["name"], {"name": r["name"], "name_ar": r["name_ar"], "minutes": r["minutes"],
                                               "ingredients": {}, "missing": {}})
        entry["ingredients"][r["item"]] = r["needed"]
        if r["have"] < r["needed"]:
            entry["missing"][r["item"]] = r["needed"] - r["have"]
    return [r for r in recipes.values() if not (a.only_ready and r["missing"])]


def add_item(db: sqlite3.Connection, a: AddItem, today: date) -> dict:
    old = db.execute("SELECT unit FROM items WHERE name = ?", (a.name.lower(),)).fetchone()
    if old and old["unit"] != a.unit:
        raise ToolError(f"{a.name} is already stored in {old['unit']}, not {a.unit}. Ask the user for the amount in {old['unit']}.")
    with db:
        # The earlier date wins, so old food is never hidden behind a new pack.
        db.execute("""
            INSERT INTO items (name, name_ar, quantity, unit, expires_on) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (name) DO UPDATE SET
                expires_on = CASE WHEN items.quantity = 0 OR items.expires_on IS NULL THEN excluded.expires_on
                                  ELSE MIN(items.expires_on, COALESCE(excluded.expires_on, items.expires_on)) END,
                quantity = items.quantity + excluded.quantity""",
                   (a.name.lower(), a.name_ar, a.quantity, a.unit, a.expires_on and a.expires_on.isoformat()))
    return dict(db.execute("SELECT name, quantity, unit, expires_on FROM items WHERE name = ?", (a.name.lower(),)).fetchone())


def use_item(db: sqlite3.Connection, a: UseItem, today: date) -> dict:
    with db:
        done = db.execute("UPDATE items SET quantity = quantity - ? WHERE name = ? AND quantity >= ?",
                          (a.quantity, a.name.lower(), a.quantity))
    row = db.execute("SELECT name, quantity, unit FROM items WHERE name = ?", (a.name.lower(),)).fetchone()
    if row is None:
        raise ToolError(f"no item called {a.name!r}. Use find_items to get the exact name.")
    if done.rowcount == 0:
        raise ToolError(f"only {row['quantity']:g} {row['unit']} of {row['name']} left.")
    return dict(row)


@dataclass(frozen=True)
class Tool:
    description: str
    input: type[Input]
    run: Callable
    writes: bool = False


TOOLS = {
    "find_items": Tool("Look up food in the pantry: amounts and expiry dates.", FindItems, find_items),
    "expiring_soon": Tool("List food that is about to expire or already has.", ExpiringSoon, expiring_soon),
    "find_recipes": Tool("Find recipes and compare them with what is in the pantry.", FindRecipes, find_recipes),
    "add_item": Tool("Add food the user bought. The user is asked to confirm.", AddItem, add_item, writes=True),
    "use_item": Tool("Take away food the user used or threw out. The user is asked to confirm.", UseItem, use_item, writes=True),
}


def tool_specs() -> list[dict]:
    return [{"name": n, "description": t.description, "input_schema": t.input.model_json_schema()} for n, t in TOOLS.items()]


def check(name: str, raw: object) -> str | None:
    """Return what is wrong with a tool call, or None if it can run."""
    if name not in TOOLS:
        return f"unknown tool {name!r}"
    try:
        TOOLS[name].input.model_validate(raw)
    except ValidationError as e:
        return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
    return None


def run(db: sqlite3.Connection, name: str, raw: object, today: date) -> tuple[str, bool]:
    """Run one tool call. Returns the text for the model, and whether it is an error."""
    if problem := check(name, raw):
        return problem, True
    tool = TOOLS[name]
    try:
        return json.dumps(tool.run(db, tool.input.model_validate(raw), today), ensure_ascii=False), False
    except ToolError as e:
        return str(e), True
