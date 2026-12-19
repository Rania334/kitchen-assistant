"""The kitchen database: what is in the pantry, and a few recipes."""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

SCHEMA = """
CREATE TABLE items (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    name_ar TEXT NOT NULL,
    quantity REAL NOT NULL CHECK (quantity >= 0),
    unit TEXT NOT NULL CHECK (unit IN ('g', 'ml', 'piece')),
    expires_on TEXT
);
CREATE TABLE recipes (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, name_ar TEXT NOT NULL, minutes INTEGER NOT NULL);
CREATE TABLE ingredients (
    recipe_id INTEGER NOT NULL REFERENCES recipes(id),
    item TEXT NOT NULL,
    quantity REAL NOT NULL,
    PRIMARY KEY (recipe_id, item)
);
"""

# name, Arabic name, quantity, unit, days until it expires
ITEMS = [
    ("eggs", "بيض", 6, "piece", 9), ("milk", "لبن", 750, "ml", 2), ("flour", "دقيق", 1000, "g", 120),
    ("red lentils", "عدس أصفر", 400, "g", 200), ("rice", "أرز", 900, "g", 300), ("pasta", "مكرونة", 250, "g", 250),
    ("tomatoes", "طماطم", 5, "piece", 3), ("onions", "بصل", 4, "piece", 20), ("butter", "زبدة", 120, "g", 30),
    ("spinach", "سبانخ", 150, "g", 1), ("yogurt", "زبادي", 2, "piece", -1),
]
RECIPES = [
    ("pancakes", "بان كيك", 20, {"eggs": 2, "milk": 300, "flour": 200}),
    ("lentil soup", "شوربة عدس", 35, {"red lentils": 250, "onions": 1, "tomatoes": 2}),
    ("spinach omelette", "أومليت بالسبانخ", 15, {"eggs": 3, "spinach": 100, "butter": 15}),
    ("koshari", "كشري", 60, {"rice": 300, "brown lentils": 200, "pasta": 200, "onions": 2, "tomatoes": 4}),
]


def connect(path: str = ":memory:", today: date | None = None) -> sqlite3.Connection:
    """Open the database, and fill it with sample food the first time."""
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    if db.execute("SELECT count(*) FROM sqlite_master WHERE name = 'items'").fetchone()[0] == 0:
        day = today or date.today()
        db.executescript(SCHEMA)
        with db:
            db.executemany("INSERT INTO items (name, name_ar, quantity, unit, expires_on) VALUES (?, ?, ?, ?, ?)",
                           [(n, ar, q, u, (day + timedelta(days=d)).isoformat()) for n, ar, q, u, d in ITEMS])
            for name, ar, minutes, parts in RECIPES:
                rid = db.execute("INSERT INTO recipes (name, name_ar, minutes) VALUES (?, ?, ?)",
                                 (name, ar, minutes)).lastrowid
                db.executemany("INSERT INTO ingredients VALUES (?, ?, ?)", [(rid, i, q) for i, q in parts.items()])
    return db
