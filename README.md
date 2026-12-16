# Agent Foundry

Agent Foundry learns reusable string transformations from reviewed input/output pairs. It searches ordered programs of up to six steps from a registry of 21 operations. An optional local model proposes starting programs from failures. Weights stay fixed.

![Benchmark comparison](preview.png)

## Does adding a model help?

Open the [offline evaluation](index.html) to inspect decisions, selected workflows and failure examples. Each row below pools three seeds and 180 synthetic test inputs with new formats.

| Task | Trim + lower | Model proposals | Search | Model + search |
|---|---:|---:|---:|---:|
| Account IDs | 0 | 39 | 0 | 16 |
| Inventory codes | 0 | 60 | 84 | 180 |
| URL slugs | 0 | 0 | 120 | 60 |
| Filenames | 0 | 0 | 0 | 60 |
| **Exact matches / 720** | **0** | **99** | **204** | **316** |

The hybrid improved pooled exact match by **15.6 percentage points** over search alone. Across 12 task/seed pairs it won four, tied seven and lost one. Much of the advantage came from inventory codes. Single programs often pass or fail whole templates. The test cases are correlated, and only three seeds were run per family.

## Try it offline

Run with Python 3.11+ from this folder. The example learns to turn ` Desk_27 ` into `desk.27`. Use a new path for each workflow to retain older versions.

```sh
python3 fit.py learn example.csv --out example-run.json
echo ' Desk_27 ' | python3 fit.py apply example-run.json
python3 -m unittest
python3 suite.py
```

For custom data, use [example.csv](example.csv) with unique inputs, separate train and dev rows, and strings up to 128 characters. Apply consumes one raw value per line. Inspect validation scores and test custom workflows on new examples before using their outputs. The optional `--model llama3.1:8b --task "describe the desired format"` flags on learn send training errors to local Ollama.

## Reproduce the study

`suite.py` regenerates splits and replays saved proposals through search and scoring, checking the [reference records](benchmark.json). To collect a separate live run with Ollama serving the installed tag, use `python3 suite.py --live --report fresh-run.json`. Generation can vary. Run `python3 report.py` to rebuild the HTML from benchmark.json.

Each seeded task uses 18 training, 18 validation and 60 held-out examples. Test templates introduce combinations such as mixed separators or dotted queries. Only training failures enter the model prompt. At most two proposals are evaluated sequentially on validation data. The previous validation decision affects the next proposal. Direct model scoring uses the accepted sequence. The hybrid seeds search with all raw proposals, including rejected ones.

[Search](search.py) explores insertions, deletions, replacements and adjacent swaps. It merges equivalent training outputs, prioritizing exact matches, lower Levenshtein distance and shorter plans. At two checkpoints it promotes a candidate only when it improves validation and preserves every previously correct validation example. This cannot protect unfamiliar formats. At slug seed 113 the hybrid omitted underscore handling and failed all 60 held-out cases.

Both search methods evaluated 256 distinct plans per run. The hybrid also used 23 Llama 3.1 8B calls across the study (945 generated tokens, about 51 seconds) and the proposal validation history. This controls the search budget only. The study tests the combined procedure and cannot isolate the effect of the model from extra feedback. The fixed baseline is intentionally simple. Handwritten task-specific rules could outperform all four methods.

## Original pilot

Run from here with Python 3.11+. Applying the saved workflow and tests works offline.

```sh
python3 evolve.py --apply repaired.json '  Ari..Example4+demo@example.test '
python3 -m unittest
```

For live runs, start Ollama on loopback with an installed llama3.1:8b, or specify a different local tag with --model. No models download automatically.

```sh
python3 evolve.py --out baseline-run.json
python3 evolve.py --repair --out repaired-run.json
```

### Pilot experiment

Four rounds by default. Twelve synthetic names are split into disjoint groups for training, validation and testing. Each has six formatting patterns. The proposer sees up to twelve training failures, the current workflow and prior proposals. Optional repair tries deleting one proposed tool or adding one to the incumbent at each position, then selects by training accuracy and length. A candidate must improve validation without breaking any previously correct case. The report stores every decision and the final test comparison. Keep separate output files to roll back with --apply.

The original [pilot](pilot.json) rejected all four proposals. Each removed meaningful digits. The [repair run](repaired.json) accepted one revision and improved from 4/24 to 8/24 test examples. Try a hyphenated name to see a remaining failure. The original pilot predates separate logging of raw and repaired proposals.

These are exploratory results on a shared seed. The repair strategy was developed after observing the first run, so a fresh task family is needed for independent evaluation. The same formats recur across splits. The extra local search also spends more evaluations per proposal. No general agent improvement is established.
