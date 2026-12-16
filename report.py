"""Render an offline, script-free comparison with per-run inspection."""

from html import escape
import json
from pathlib import Path
from suite import TASKS, summary

ROOT = Path(__file__).resolve().parent
LABELS = {
    "fixed": "Trim + lowercase",
    "model": "Llama proposals",
    "search": "Search alone",
    "hybrid": "Llama + search",
}


def plan(steps):
    return escape(" → ".join(steps) or "identity")


def detail(row):
    out = []
    for key, entry in row["runs"].items():
        out.append(
            f"<h3>{LABELS[key]} · {entry['correct']}/{entry['n']}</h3><code>{plan(entry['selected'])}</code>"
        )
        error = entry["example_error"]
        if error:
            out.append(
                "<p>Missed example</p>"
                + "".join(
                    f"<div>{label} <code>{escape(error[k])}</code></div>"
                    for k, label in [
                        ("raw", "Input"),
                        ("want", "Expected"),
                        ("got", "Returned"),
                    ]
                )
            )
    out.append("<h3>Model proposals and validation decisions</h3>")
    for a in row["attempts"]:
        verdict = "Accepted" if a["accepted"] else "Rejected"
        out.append(
            f"<p>{verdict} · {a['correct']}/18 · {a['tokens']} tokens</p><code>{plan(a['plan'])}</code>"
        )
    return "".join(out)


def render(data):
    rows = data["records"]
    n = sum(r["runs"]["fixed"]["n"] for r in rows)
    html = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Agent Foundry · Evaluation</title>
<style>
*{box-sizing:border-box}body{max-width:935px;margin:0 auto;padding:32px 5% 80px;background:#11151c;color:#f6f5f2;font:16px/1.55 system-ui}header,small{font:600 14px monospace;color:#8de2cd;letter-spacing:1px}h1{font-size:clamp(34px,6vw,55px);line-height:1.12;letter-spacing:-1.7px;margin:26px 0 8px}p{color:#bac4d1}section{padding:18px 0;border-top:1px solid #3e4653}h2{margin:0;font-size:24px}article{background:#212734;padding:22px;border-radius:16px;margin:30px 0}label{display:flex;gap:10px;justify-content:space-between;align-items:center;font-variant-numeric:tabular-nums}progress{width:100%;height:17px;accent-color:#84dec6;margin:6px 0 14px}details{border-top:1px solid #3e4653;padding:12px 0}summary{cursor:pointer;color:#a9c9ff}summary:hover{text-decoration:underline}code{white-space:pre-wrap;overflow-wrap:anywhere;color:#9ce9c6}h3{font-size:16px;margin-bottom:4px}details p{margin-bottom:4px}a{color:#a9c9ff}
</style><header>AGENT FOUNDRY / 01</header><h1>Does a model help search?</h1>
<p>Exact matches on new input formats · Four tasks · Three seeds · Llama 3.1 8B</p><article>"""
    ]
    for k, num in summary(rows).items():
        html.append(
            f'<label for="{k}">{LABELS[k]} <b>{num}/{n} · {num / n:.1%}</b></label><progress id="{k}" value="{num}" max="{n}"></progress>'
        )
    html.append(
        """</article><p>Both search methods scored 256 distinct programs per run. The hybrid also used model calls and validation feedback. Each seed has 60 synthetic tests per task. Scores can change sharply when a single program fails an entire format.</p>"""
    )
    for task, description in TASKS.items():
        group = [r for r in rows if r["task"] == task]
        counts = summary(group)
        html.append(
            f"<section><h2>{task.title()}</h2><p>{escape(description.capitalize())}.</p><p>Search {counts['search']}/180 · Hybrid {counts['hybrid']}/180</p>"
        )
        for r in group:
            runs = r["runs"]
            html.append(
                f"<details><summary>Seed {r['seed']} · Search {runs['search']['correct']}/60 · Hybrid {runs['hybrid']['correct']}/60</summary>{detail(r)}</details>"
            )
        html.append("</section>")
    html.append('<a href="benchmark.json">Raw run records</a></html>')
    return "\n".join(html)


if __name__ == "__main__":
    (ROOT / "index.html").write_text(
        render(json.loads((ROOT / "benchmark.json").read_text()))
    )
