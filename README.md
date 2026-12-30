# Agent Foundry

Agent Foundry learns reusable string transformations from reviewed input/output pairs. It searches ordered programs of up to six steps from a registry of 21 operations. An optional local model proposes starting programs from failures. Weights stay fixed.

![Benchmark comparison](preview.png)

## Check a CSV for identifier collisions

A rule that passes validation can still merge distinct identifiers. Run a local preview before exporting a cleaned column. The preview prints counts only. No model calls are needed.

```sh
python3 fit.py learn example.csv --out demo-run.json
python3 fit.py batch demo-run.json batch-example.csv --column item
python3 fit.py batch demo-run.json batch-example.csv --column item --out batch-output
```

Both batch commands deliberately exit **1** on this example. Two of five rows are ready. The whitespace-only value needs review, as do both ` Desk_27 ` and `desk.27` because they produce the same ID. Repeated copies of an identical input are allowed. The comparison is exact within the supplied file, so include all records that share an ID namespace.

- **0** means every row passed these checks. This does not measure semantic accuracy.
- **1** means at least one row needs review. With `--out`, inspect `review.csv` alongside `ready.csv`. Each file retains the original columns and order, adding a one-based data record number, proposed value and decision.
- **2** means invalid input or an operational error. Use a fresh output folder. Only consume a completed export with its final `summary.json`.

Input must be a rectangular UTF-8 CSV with unique, nonempty headers. The names `foundry_record`, `foundry_value` and `foundry_status` are reserved. Treat exports as sensitive data. Original cells are preserved verbatim as values, so import untrusted CSV fields as text in spreadsheet programs.

The [batch processor](batch.py) indexes groups in temporary SQLite storage before writing either output. It needs local scratch space for identifiers and, during export, the original rows. [Run the stress check](benchmark_batch.py) with `python3 benchmark_batch.py`. In a local preview of one million synthetic rows, the last input collided with the first. Both were flagged and 999,998 were ready. The timing excludes fixture creation and CSV export.

## How much work does search repeat?

If two candidate programs start with `trim → lower`, search can reuse the transformed training strings. [The evaluator](search.py) validates each complete plan before lookup and runs the remaining tools column by column. Each search has its own least-recently-used prefix cache, capped at 256 columns and 32,768 cached string entries. Larger training sets can disable reuse entirely. String sizes vary and the search frontier still retains distinct output columns. Validation runs separately through the interpreter.

Run `python3 benchmark_search.py` for a paired offline comparison with the original row-by-row interpreter. These are local Python 3.14.7 measurements.

| Candidate budget | Reference tool calls | Optimized tool calls | Median paired speedup |
| ---: | ---: | ---: | ---: |
| 256 | 354,564 | 156,420 | 1.35× |
| 1,024 | 2,083,536 | 1,047,672 | 1.71× |

Each row totals 24 pairs across four tasks, three seeds and both execution orders, with 18 training rows per search. Each timing starts with a cleared edit-distance cache. The benchmark checks the chosen program, both validation decisions and evaluation count for every pair. The speedup is the median of the individual reference/optimized time ratios. It includes reduced validation overhead and column execution. Times depend on the machine and workload. Tool counts cover only training transformations. No model calls are timed.

Use `fit.py learn` with `--reference` to compare your own data. The workflow JSON includes a `training` summary. See the [hands-on comparison](LEARNING.md#4-measure-repeated-work-20-min).

## Local models on real time zone names

Qwen led on direct proposals. Llama led after search, largely because it handled more slug cases. The difference depended on the task and seed. For example, on compact names at seed 19, Llama's direct program got all 300 cases right. Search selected a different program that missed three.

| Method | Direct proposals | 64 programs | 256 programs | Proposal time |
|---|---:|---:|---:|---:|
| Search alone | — | 58.33% | 94.11% | — |
| Llama 3.1 8B | 80.67% | 96.89% | 98.22% | 16 calls, 32.41 s |
| Qwen 3.5 9B | 83.33% | 95.56% | 96.89% | 17 calls, 33.05 s |

Each score counts 2,700 exact matches or misses across **300 unique held-out identifiers** × three tasks × three seeds. These repeated observations are correlated. The [418 input names](zones.txt) come from the sorted, unique third column of the public-domain IANA tzdb 2026f `zone.tab`. The [tasks](zones.py) are constructed string transformations of the last path component into a lowercase display label, an uppercase compact name or a lowercase slug. They do not test timezone rules.

Every split reserves all 25 nested paths for testing along with 275 single-level paths. Each seed draws 18 training and 18 disjoint validation examples from the remaining 118. The models receive instructions and training errors. The validation gate and search budgets match the study below. Each model's proposals are reused across budgets. Proposal time includes local requests and possible model loading, excludes search, and comes from one sequential run with Llama first and Qwen thinking disabled. Both models have a 128-token generation cap per call. Timings and scores have limited scope.

Run `python3 zones.py` to verify the saved trials offline, including split hashes, proposal decisions and selected programs. [Full results with matched random starts](zone-study/results.json) · [Llama requests' outcomes](zone-study/llama3.1.jsonl) · [Qwen requests' outcomes](zone-study/qwen3.5.jsonl)

To run a separate study with both models installed locally in Ollama, use `python3 zones.py --collect fresh-zones` and then `python3 zones.py --replay fresh-zones`. Collection requires a new directory and fresh model outputs can vary.

## Budget study

[Explore the ten-family comparison](index.html#budget) · [All selected programs, validation decisions and first failures](budget-results.json) · [Recorded proposals](proposals.jsonl)

The follow-up uses the original four families plus handles, package identifiers, regions, URL routes, titles and document IDs. Five new seeds each supply 18 training, 18 validation and 200 held-out examples per family. Targets come from clean components. Inputs are unique within each family across seeds and splits. The test formats change separators, path depth, numeric lengths or other combinations. No program or feedback carries between trials.

| Distinct programs per run | Search | Random starts + search | Llama proposals + search |
|---|---:|---:|---:|
| 64 | 0.00% | 2.00% | 38.95% |
| 256 | 15.40% | 44.78% | 59.99% |

At 256 evaluations, model-seeded search beat plain search on 27 task/seed pairs, tied on 20 and lost on three. The mean difference of +44.59 percentage points had a family bootstrap interval of +15.27 to +73.25 points. Random starts alone closed much of that gap. Model starts led random starts by 15.21 points in this run. The fixed trim/lowercase baseline scored zero and model proposals with validation alone scored 20.92%.

The aggregate hides failures. At 256 evaluations every search arm missed all 1,000 filename tests, and random starts beat model starts on handles (1,000 vs 800) and slugs (732 vs 400). The original study below has different tasks and seeds, so the percentages should not be read as a before-and-after comparison.

Both budgets reused the same 97 local Llama 3.1 8B calls (4,024 generated tokens, 208.55 seconds of proposal time in one run). The model revision, split hashes, accepted and rejected plans and reported token counts are recorded in the proposal file. No model weights changed.

Each arm evaluates 64 or 256 distinct training programs. The hybrid starts with all raw model proposals. A control uses the same count and lengths of starting programs, sampling operations without replacement within each program. These choices consume the search budget. Fixed and direct-model baselines are scored separately. Search selection uses only training ranks and two validation checkpoints. Up to two proposal rounds also use validation feedback. A matched search budget does not equalize total compute or validation access.

The 95% percentile intervals resample ten whole families with replacement 10,000 times using seed 441, retaining all seeds and templates in each family. The families are hand-designed and some share operations. Treat these as sensitivity checks on the family mix. Examples sharing one selected workflow are highly correlated. The experiment only measures bounded string programs on synthetic data.

### Reproduce

Run `python3 budget.py` to regenerate every split, verify its hash and validation decisions, repeat search and check the saved scores offline. Run `python3 report.py` to rebuild the browser report. To collect a separate experiment with an already installed local model, use fresh filenames.

```sh
python3 study.py fresh.jsonl --model llama3.1:8b
python3 budget.py --proposals fresh.jsonl --output fresh.json --write
python3 budget.py --proposals fresh.jsonl --output fresh.json
```

## Earlier four-family study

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

## Check multiple files together

Pass several CSV paths after the workflow to audit one shared identifier namespace.
For a runnable example, follow the [learning path](LEARNING.md). Inputs must each have
data and identical ordered headers. All rows are staged before classification, so a
collision discovered in the last file flags earlier members too. Outputs preserve
input order within each partition. Multi-file exports add `foundry_source` (one-based
argument position) and restart `foundry_record` per input. Keep the argument order
for reconciliation. The summary adds `sources` and `cross_file_groups`, the number
of collision groups spanning inputs. Single-file columns and counters are unchanged.
