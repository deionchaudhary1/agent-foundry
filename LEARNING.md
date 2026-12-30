# Agent Foundry study path

## 1. Learn the smallest rule (15 min)

Run these commands in the repository root with Python 3.11 or newer. Keep the temporary directory for step 3.

```sh
work=$(mktemp -d)
python3 fit.py learn example.csv --out "$work/rule.json"
printf ' Desk_27 \n' | python3 fit.py apply "$work/rule.json"
```

Trace one row through `read_pairs` in [fit.py](fit.py), `optimize` in [search.py](search.py) and `execute` in [evolve.py](evolve.py). Predict what happens when two operations switch order. Find one input on which a rule could pass validation and still be wrong.

## 2. Challenge the baseline (25 min)

Run `python3 budget.py`. In [the saved report](budget-results.json), compare search, random starts and Llama starts at 256 evaluations. Divide 1,540, 4,478 and 5,999 by 10,000. Which comparison isolates the value of a model proposal better? Why do 97 model calls still matter? Use [the task breakdown](index.html#budget) to find a family that reverses the average. Describe why bootstrapping entire families differs from sampling individual inputs. This is an offline replay of saved proposals.

## 3. Find the collision neither file exposes (20 min)

```sh
printf 'id\nDesk_27\nLamp_4\n' > "$work/first.csv"
printf 'id\ndesk.27\nLamp_4\n' > "$work/second.csv"
python3 fit.py batch "$work/rule.json" "$work/first.csv" --column id
python3 fit.py batch "$work/rule.json" "$work/second.csv" --column id
python3 fit.py batch "$work/rule.json" "$work/first.csv" "$work/second.csv" --column id --out "$work/results"
cat "$work/results/review.csv"
```

The combined run exits 1 by design. Both desk rows need review. Repeated identical lamp IDs remain ready. Trace the first differing raw string through [batch.py](batch.py). Why would a streaming exporter that immediately emits the first row be wrong? Add a third file with the original desk ID and predict its status. Check with `python3 -m unittest test_batch`.

**Interview checkpoint.** Draw the boundary between learning a useful transformation and verifying it on real inputs. Explain why checking all files together still cannot guarantee correctness for a future file.
