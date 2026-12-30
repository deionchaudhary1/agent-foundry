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

## 4. Measure repeated work (20 min)

How many transformations would four rows need for `trim → lower` followed by `trim → lower → remove_digits`? The interpreter makes 20 calls. Reusing both shared steps brings that down to 12.

```sh
work=$(mktemp -d)
python3 fit.py learn example.csv --reference --out "$work/reference.json"
python3 fit.py learn example.csv --out "$work/optimized.json"
python3 - "$work" <<'PY'
import json, pathlib, sys
old, new = [json.loads((pathlib.Path(sys.argv[1]) / name).read_text())
            for name in ("reference.json", "optimized.json")]
for key in ("selected", "audit", "evaluations", "dev_correct"):
    assert old[key] == new[key], key
print(old["training"], new["training"])
PY
python3 benchmark_search.py
```

On the example, expect 2,968 training tool calls in the reference path and 1,352 with reuse. The validation examples stay outside the prefix cache. Trace `_TrainingColumns.apply` in [search.py](search.py) and find the forced eviction case in [the tests](test_search.py). What happens when even one column exceeds the limit?

Compare the two budgets. Calculate the fraction of calls saved at each, then explain why wall time changes by a different fraction. Consider edit distance, the search frontier, per-row validation and cache lookup. Report decision parity separately from timing. Neither tells you whether the chosen program handles a new input format.
