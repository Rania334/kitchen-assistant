"""Chat in the terminal: python -m kitchen"""
import sys

from .agent import Chat
from .db import connect
from .llm import Claude, ModelStopped


def main() -> None:
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")   # Arabic on Windows
    chat = Chat(Claude(), connect("kitchen.db"))
    print("Ask about your kitchen in English or Arabic. Press Ctrl+C to quit.")
    while True:
        text = input("\nyou> ").strip()
        if not text:
            continue
        try:
            out = chat.send(text)
            while "confirm" in out:
                yes = [c["id"] for c in out["confirm"]
                       if input(f"  {c['tool']} {c['input']}  ok? [y/N] ").strip().lower() in ("y", "yes", "نعم")]
                out = chat.answer(yes)
            print(out["answer"])
        except ModelStopped as e:
            sys.exit(f"The model stopped early ({e}). Please start again.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
