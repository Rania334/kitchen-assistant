# Kitchen assistant

Ask about your food in Arabic or English. The assistant looks things up in a SQL database, suggests recipes, and asks before it changes anything.

```
you> I used 2 eggs
  use_item {'name': 'eggs', 'quantity': 2}  ok? [y/N] y
```

It is a small demo of an agent that calls tools safely, built with Claude and LangGraph. The pantry and recipes are sample data.

## How it works

```
model --no tool calls--> answer
  |--only reads---------> run the tools --> model
  |--wants a change-----> ask the user --> run the tools --> model
```

| Risk | What stops it |
|---|---|
| The model changes data by mistake | Every change waits for a yes, and a yes covers only that change |
| The model sends bad input | Pydantic checks every call, and the error goes back to the model to fix |
| The model writes harmful SQL | It never writes SQL. It can only fill in values for fixed queries |
| The model loops forever | Eight model calls per question, then it stops |
| More food is used than exists | The database update checks the amount in the same step |

There are five tools: `find_items`, `expiring_soon`, `find_recipes`, `add_item` and `use_item`.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q        # needs no API key
```

To chat, set `ANTHROPIC_API_KEY`, then:

```bash
python -m kitchen
```

Set `KITCHEN_MODEL` to use a different Claude model.

## Check the model's choices

`evals/cases.jsonl` has 18 requests in both languages, each with the tool and input the model should choose. Three of them should change nothing, such as "I bought some cheese", where the model should ask how much.

```bash
python -m evals.run --model claude-haiku-5-5
```

**Result:** Claude Haiku 5.5 got 18 of 18 right in one run, which cost less than one cent. The set is small and the requests are simple, so this shows the basics work, not that the agent never fails.

This calls the real model. The tests use a scripted stand-in instead, so they check the app and not the model.

MIT licence.

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
