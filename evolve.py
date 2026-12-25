"""Learn a bounded data-cleaning workflow from input/output feedback."""

import argparse
import json
from pathlib import Path
import random
import re
import time
from urllib.request import Request, urlopen

TOOLS = {
    "trim": str.strip,
    "lower": str.lower,
    "upper": str.upper,
    "drop_domain": lambda s: s.split("@")[0],
    "drop_tag": lambda s: s.split("+")[0],
    "remove_digits": lambda s: re.sub(r"\d", "", s),
    "remove_dots": lambda s: s.replace(".", ""),
    "dash_to_dot": lambda s: s.replace("-", "."),
    "space_to_dash": lambda s: s.replace(" ", "-"),
    "underscore_to_dot": lambda s: s.replace("_", "."),
    "collapse_dots": lambda s: re.sub(r"\.+", ".", s),
    "dash_to_space": lambda s: s.replace("-", " "),
    "underscore_to_space": lambda s: s.replace("_", " "),
    "squeeze_spaces": lambda s: " ".join(s.split()),
    "collapse_dashes": lambda s: re.sub("-+", "-", s),
    "basename": lambda s: s.split("/")[-1],
    "drop_extension": lambda s: s.rsplit(".", 1)[0],
    "drop_query": lambda s: s.split("?")[0],
    "remove_spaces": lambda s: s.replace(" ", ""),
    "remove_dashes": lambda s: s.replace("-", ""),
    "remove_underscores": lambda s: s.replace("_", ""),
}
LIMIT = 6


def validate(plan):
    if (
        type(plan) != list
        or len(plan) > LIMIT
        or any(type(step) != str or step not in TOOLS for step in plan)
    ):
        raise ValueError("Invalid tool plan")
    return plan


def execute(plan, raw):
    for step in validate(plan):
        raw = TOOLS[step](raw)
    return raw


def tasks(seed):
    # Each split uses distinct names. Labels come from clean components.
    rng = random.Random(seed)
    names = [
        "Aria",
        "Bo",
        "Cy",
        "Drew",
        "Eli",
        "Fay",
        "Gus",
        "Hana",
        "Ivo",
        "Jin",
        "Kit",
        "Luz",
    ]
    rng.shuffle(names)
    splits = []
    for group in range(3):
        rows = []
        for name in names[group * 4 : group * 4 + 4]:
            for i, sep in enumerate([".", "_", "-", "..", "__", "-."]):
                tail = rng.choice(["Lab", "Desk", "East", "Dev"]) + str(
                    rng.randrange(10)
                )
                raw = name + sep + tail
                if i % 2:
                    raw += "+trial"
                if i % 3:
                    raw += "@example.test"
                if i % 4:
                    raw = "  " + raw + " "
                rows.append((raw, f"{name}.{tail}".lower()))
        rng.shuffle(rows)
        splits.append(rows)
    return splits


def score(plan, data):
    failures = []
    for raw, target in data:
        answer = execute(plan, raw)
        if answer != target:
            failures.append(dict(raw=raw, got=answer, want=target))
    return dict(correct=len(data) - len(failures), n=len(data), failures=failures)


def propose(
    model, plan, feedback, history, seed, task="normalize user IDs and preserve digits"
):
    goal = (
        f"Design an ordered list of at most six string tools to {task}. "
        "Each step takes the previous string. drop_domain keeps text before @ and drop_tag "
        "keeps text before +. collapse_dots replaces runs of dots with one dot. "
        "Fix the errors without losing working behavior. "
        "Reply with JSON only, key steps containing tool names. Available tools: "
    )
    prompt = (
        goal
        + json.dumps(list(TOOLS))
        + "\n"
        + json.dumps(dict(current=plan, errors=feedback, prior_attempts=history))
    )
    schema = dict(
        type="object",
        required=["steps"],
        properties={
            "steps": {
                "type": "array",
                "maxItems": LIMIT,
                "items": {"type": "string", "enum": list(TOOLS)},
            }
        },
    )
    body = dict(
        model=model,
        prompt=prompt,
        format=schema,
        stream=False,
        options=dict(seed=seed, temperature=0.3, num_ctx=4096, num_predict=128),
    )
    if model.startswith("qwen3.5:"):
        body["think"] = False
    start = time.perf_counter()
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    return validate(json.loads(result["response"])["steps"]), dict(
        seconds=time.perf_counter() - start,
        tokens=result.get("eval_count"),
        prompt_tokens=result.get("prompt_eval_count"),
    )


def improve(old, new):
    # Every previously correct validation case must remain correct.
    previous = {f["raw"] for f in old["failures"]}
    return new["correct"] > old["correct"] and all(
        f["raw"] in previous for f in new["failures"]
    )


def repair(plan, candidate, train):
    """Keep the best training variant after a single deletion or insertion."""
    variants = [candidate]
    for i, step in enumerate(candidate):
        variants.append(candidate[:i] + candidate[i + 1 :])
        if len(plan) < LIMIT and step not in plan:
            variants.extend(plan[:j] + [step] + plan[j:] for j in range(len(plan) + 1))
    return max(variants, key=lambda p: (score(p, train)["correct"], -len(p)))


def experiment(seed, rounds, proposer, repair_enabled=False):
    train, dev, test = tasks(seed)
    base = ["trim", "lower"]
    best = base
    attempts = []
    for i in range(rounds):
        feedback = score(best, train)["failures"]
        if not feedback:
            break
        random.Random(seed + i).shuffle(feedback)
        raw, cost = proposer(
            best, feedback[:12], [a["proposal"] for a in attempts], seed + i
        )
        candidate = repair(best, raw, train) if repair_enabled else raw
        before, after = score(best, dev), score(candidate, dev)
        accept = improve(before, after)
        attempts.append(
            dict(
                parent=best,
                proposal=raw,
                candidate=candidate,
                accepted=accept,
                dev_correct=after["correct"],
                dev_n=len(dev),
                **cost,
            )
        )
        if accept:
            best = candidate
    return dict(
        seed=seed,
        repair=repair_enabled,
        baseline=base,
        attempts=attempts,
        selected=best,
        test_before=score(base, test),
        test_after=score(best, test),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--out", default="run.json")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--apply", metavar="REPORT")
    parser.add_argument("values", nargs="*")
    args = parser.parse_args()
    try:
        if args.apply:
            plan = validate(json.loads(Path(args.apply).read_text())["selected"])
            for s in args.values:
                print(execute(plan, s))
            return
        if not 1 <= args.rounds <= 12:
            parser.error("Choose 1 to 12 rounds")
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as res:
            local = {
                m["name"]: m["digest"]
                for m in json.load(res)["models"]
                if not m.get("remote_host") and "cloud" not in m["name"]
            }
        if args.model not in local:
            parser.error("Specify an installed local tag")
        report = experiment(
            args.seed, args.rounds, lambda *a: propose(args.model, *a), args.repair
        )
        report.update(model=args.model, digest=local[args.model])
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(report["selected"])
        for key in ["test_before", "test_after"]:
            print(key, report[key]["correct"], "/", report[key]["n"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
