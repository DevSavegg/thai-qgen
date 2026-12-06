"""
Blind rubric review of generated questions: builds the review page, then scores the reviewer's file.

    uv run python evaluation/review_sheet.py build --setup base --setup sft
    uv run python evaluation/review_sheet.py score ~/Downloads/qgen-review-scores-<id>.csv

`build` samples questions that passed every automatic check from scorecard runs
(runs/scorecard/<setup>/*.json), evenly per setup and language and spread over lessons, shuffles
them, hides which setup wrote each one, appends a few repeats to measure consistency, and writes
evaluation/reports/review/review.html (open it in a browser) plus evaluation/reports/review/key.json (the unblinding
key; don't open it before scoring). How to review: evaluation/rubric.md.

`score` joins the downloaded scores with the key and writes evaluation/reports/rubric_results.md: per setup
and language, the share usable unedited and the other rubric figures, the automatic checker's
precision as judged by the reviewer, and the reviewer's consistency on the repeats.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

RUNS_DIR = ROOT / "runs" / "scorecard"
"""Scorecard job folders, one per setup (evaluation/scorecard.py --out-dir)."""

OUT_DIR = ROOT / "evaluation" / "reports" / "review"
"""Where the review page and its key go."""

RESULTS = ROOT / "evaluation" / "reports" / "rubric_results.md"
"""The scored report."""

PER_CELL = 15
"""Questions per setup and language. Two setups x two languages x 15 = 60 questions, about an hour
at one minute each (evaluation/rubric.md)."""

REPEATS = 5
"""Questions shown twice (the copy comes at the end) to measure how consistent the scores are."""

CONTEXT_CHARS = 700
"""Characters of the source chunk shown on each side of the cited sentence; the rest is cut with
an ellipsis so long chunks stay readable."""

DEV_LESSON_IDS = ("th-photosynthesis", "en-photosynthesis", "th-cell", "en-cell")
"""Lessons the prompts were tuned on; never sampled (same list as evaluation/scorecard.py)."""

FIELDS = ("key_correct", "single_answer", "evidence_supports", "clarity", "plausible", "usable")
"""Rubric answers, in the order of evaluation/rubric.md."""


def collect(setup: str, runs_dir: Path) -> list[dict[str, Any]]:
    """
    Reads every passed question of one setup with the context the reviewer needs.

    @param setup the setup's folder name under runs_dir
    @param runs_dir the scorecard runs folder
    @return one dict per passed question: lesson, language, item fields and context with the
            highlighted span
    @throws FileNotFoundError if the setup has no saved jobs
    """
    paths = sorted((runs_dir / setup).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no scorecard jobs in {runs_dir / setup}")
    questions = []
    for path in paths:
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["lesson_id"] in DEV_LESSON_IDS:
            continue
        chunks = job["chunks"]
        for entry in job["items"]:
            if not entry["passed"]:
                continue
            chunk = chunks[entry["chunk_index"]]
            span = entry.get("evidence_span")
            before, quote, after = chunk["text"], "", ""
            if span:
                start, end = span["start"] - chunk["start"], span["end"] - chunk["start"]
                before, quote, after = chunk["text"][:start], chunk["text"][start:end], chunk["text"][end:]
            if len(before) > CONTEXT_CHARS:
                before = "… " + before[-CONTEXT_CHARS:]
            if len(after) > CONTEXT_CHARS:
                after = after[:CONTEXT_CHARS] + " …"
            item = entry["item"]
            questions.append({
                "setup": setup, "lesson_id": job["lesson_id"], "lang": job["lang"], "title": job.get("title") or "",
                "slot": entry["slot"], "round": entry["round"],
                "stem": item["stem"], "options": item["options"], "key": item["answer_index"],
                "rationale": item["rationale"], "bloom": item["bloom"], "difficulty": item["difficulty"],
                "before": before, "quote": quote, "after": after,
            })
    return questions


def sample(questions: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """
    Picks k questions spread over lessons: lessons in random order, one question each per round.

    @param questions candidates (one setup and language)
    @param k how many to pick
    @param rng random source
    @return up to k questions
    """
    by_lesson: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for question in questions:
        by_lesson[question["lesson_id"]].append(question)
    lessons = list(by_lesson)
    rng.shuffle(lessons)
    for pool in by_lesson.values():
        rng.shuffle(pool)
    picked: list[dict[str, Any]] = []
    while len(picked) < k and any(by_lesson.values()):
        for lesson in lessons:
            if by_lesson[lesson] and len(picked) < k:
                picked.append(by_lesson[lesson].pop())
    return picked


def build(args: argparse.Namespace) -> int:
    """
    Writes the review page and its key.

    @param args parsed command line (setup, per_cell, repeats, seed, runs_dir, out_dir)
    @return the exit code
    """
    rng = random.Random(args.seed)
    chosen: list[dict[str, Any]] = []
    for setup in args.setup:
        questions = collect(setup, args.runs_dir)
        for lang in ("th", "en"):
            pool = [q for q in questions if q["lang"] == lang]
            picked = sample(pool, args.per_cell, rng)
            if len(picked) < args.per_cell:
                print(f"note: {setup}/{lang} has only {len(picked)} passed questions", file=sys.stderr)
            chosen += picked
    rng.shuffle(chosen)
    repeats = rng.sample(chosen[: max(len(chosen) // 2, 1)], min(args.repeats, len(chosen) // 2))
    sheet_id = f"{args.seed}-{len(chosen)}-{time.strftime('%Y%m%d%H%M')}"
    page_items, key = [], {"sheet_id": sheet_id, "setups": args.setup, "questions": {}}
    for number, question in enumerate(chosen + repeats, 1):
        review_id = f"Q{number:02d}"
        original = f"Q{chosen.index(question) + 1:02d}" if number > len(chosen) else None
        key["questions"][review_id] = {k: question[k] for k in ("setup", "lesson_id", "lang", "slot", "round")} | {
            "repeat_of": original}
        page_items.append({"id": review_id} | {k: question[k] for k in (
            "lang", "title", "stem", "options", "key", "rationale", "bloom", "difficulty", "before", "quote", "after")})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(page_items, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__ITEMS__", data).replace("__SHEET_ID__", json.dumps(sheet_id))
    (args.out_dir / "review.html").write_text(page, encoding="utf-8")
    (args.out_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out_dir / 'review.html'}: {len(chosen)} questions + {len(repeats)} repeats (sheet {sheet_id})")
    return 0


def score(args: argparse.Namespace) -> int:
    """
    Unblinds the reviewer's scores and writes the results report.

    @param args parsed command line (scores CSV, out_dir, results)
    @return the exit code (1 if the scores don't belong to the current key)
    """
    key = json.loads((args.out_dir / "key.json").read_text(encoding="utf-8"))
    with open(args.scores, encoding="utf-8-sig", newline="") as handle:
        rows = {row["review_id"]: row for row in csv.DictReader(handle)}
    unknown = set(rows) - set(key["questions"])
    if unknown:
        print(f"these ids aren't in the current key (another sheet?): {sorted(unknown)[:5]}", file=sys.stderr)
        return 1
    answered = {rid: row for rid, row in rows.items() if all(row.get(f) for f in FIELDS)}
    cells: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for rid, row in answered.items():
        meta = key["questions"][rid]
        if meta["repeat_of"] is None:
            cells[(meta["setup"], meta["lang"])].append(row)

    def share(rows_: list[dict[str, str]], field: str, *values: str) -> str:
        return f"{sum(r[field] in values for r in rows_) / len(rows_):.0%}" if rows_ else "–"

    def mean(rows_: list[dict[str, str]], field: str) -> str:
        return f"{statistics.fmean(float(r[field]) for r in rows_):.2f}" if rows_ else "–"

    lines = [
        "# Rubric review results",
        "",
        f"Scored by `evaluation/review_sheet.py` on {time.strftime('%Y-%m-%d %H:%M')} from sheet `{key['sheet_id']}`: "
        f"{len(answered)} of {len(key['questions'])} questions answered. Every question had passed all automatic "
        "checks; the reviewer didn't know which setup wrote it. How the review works: [evaluation/rubric.md](../rubric.md).",
        "",
        "| Setup | Lang | Questions | Usable unedited | Usable, at most a minor edit | Key correct | Only one correct answer "
        "| Evidence supports key | Clarity (1–3) | Plausible wrong options (0–3) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for setup in key["setups"]:
        for lang in ("th", "en"):
            group = cells.get((setup, lang), [])
            lines.append(
                f"| {setup} | {lang} | {len(group)} | {share(group, 'usable', 'yes')} | {share(group, 'usable', 'yes', 'minor')} "
                f"| {share(group, 'key_correct', 'yes')} | {share(group, 'single_answer', 'yes')} "
                f"| {share(group, 'evidence_supports', 'yes')} | {mean(group, 'clarity')} | {mean(group, 'plausible')} |")
    lines += [
        "",
        "**Reading it.** Key correct and only one correct answer are also the automatic checker's precision: every "
        "question shown had passed its answerable and single-answer checks, so a reviewer \"no\" is a checker miss.",
    ]
    pairs = [(rid, key["questions"][rid]["repeat_of"]) for rid in answered if key["questions"][rid]["repeat_of"]]
    pairs = [(a, b) for a, b in pairs if b in answered]
    if pairs:
        lines += ["", "## Consistency on repeated questions", "", "| Answer | Same both times |", "|---|---|"]
        for field in FIELDS:
            same = sum(answered[a][field] == answered[b][field] for a, b in pairs)
            lines.append(f"| {field} | {same} of {len(pairs)} |")
    notes = [(rid, row["note"]) for rid, row in sorted(answered.items()) if row.get("note", "").strip()]
    if notes:
        lines += ["", "## Reviewer notes", ""]
        for rid, note in notes:
            meta = key["questions"][rid]
            lines.append(f"- `{rid}` ({meta['setup']}, {meta['lesson_id']}): {note.strip()}")
    args.results.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    @param argv command-line arguments (None: sys.argv)
    @return the exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write evaluation/reports/review/review.html and key.json")
    b.add_argument("--setup", action="append", required=True, help="scorecard setup folder; repeat")
    b.add_argument("--per-cell", type=int, default=PER_CELL)
    b.add_argument("--repeats", type=int, default=REPEATS)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    b.add_argument("--out-dir", type=Path, default=OUT_DIR)
    s = sub.add_parser("score", help="unblind a downloaded scores CSV")
    s.add_argument("scores", type=Path)
    s.add_argument("--out-dir", type=Path, default=OUT_DIR)
    s.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    return build(args) if args.command == "build" else score(args)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Question review</title>
<style>
:root { --bg:#f7f6f2; --fg:#1d1d1b; --muted:#66655f; --card:#ffffff; --line:#dcdad3; --accent:#1f5fa8; --hl:#fbeea0; --key:#e6f0e2; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#151513; --fg:#ebebe7; --muted:#a3a29b; --card:#1e1e1b; --line:#3b3a35; --accent:#86b4ea; --hl:#5b5016; --key:#22351f; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.65 "Segoe UI","Leelawadee UI","Noto Sans Thai",system-ui,sans-serif; }
main { max-width:860px; margin:0 auto; padding:16px; }
header { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:baseline; justify-content:space-between; margin-bottom:12px; }
h1 { font-size:20px; margin:0; }
.muted { color:var(--muted); font-size:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px; }
.context { white-space:pre-wrap; border-left:3px solid var(--line); padding:4px 0 4px 12px; margin:8px 0 16px; font-size:15px; }
mark { background:var(--hl); color:inherit; padding:0 2px; }
.stem { font-weight:600; font-size:17px; margin:8px 0; }
ol.options { margin:0 0 8px; padding-left:28px; }
ol.options li { padding:2px 6px; border-radius:4px; }
ol.options li.key { background:var(--key); }
.rationale { font-size:15px; margin:4px 0 12px; }
fieldset { border:0; border-top:1px solid var(--line); margin:0; padding:10px 0 6px; }
legend { font-weight:600; padding:0; }
fieldset label { display:inline-flex; align-items:center; gap:6px; margin:4px 16px 4px 0; cursor:pointer; }
fieldset label.off { opacity:.4; cursor:not-allowed; }
textarea { width:100%; min-height:56px; font:inherit; background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:6px; }
nav { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
button { font:inherit; padding:8px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }
button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
.todo { outline:2px dashed var(--accent); outline-offset:2px; }
</style>
</head>
<body>
<main>
<header>
  <h1>Question review</h1>
  <span class="muted" id="progress"></span>
</header>
<p class="muted">Guide: evaluation/rubric.md. Judge each question on its own; your answers save in this browser as you go.</p>
<section class="card" id="card"></section>
<nav>
  <button id="prev">Previous</button>
  <button id="next" class="primary">Next</button>
  <button id="todo">Next unanswered</button>
  <button id="download">Download scores</button>
</nav>
</main>
<script>
const ITEMS = __ITEMS__;
const SHEET = __SHEET_ID__;
const STORE = "qgen-review-" + SHEET;
const QUESTIONS = [
  ["key_correct", "1. Key correct?", [["yes","Yes"],["no","No"]]],
  ["single_answer", "2. Only one correct answer?", [["yes","Yes"],["no","No"]]],
  ["evidence_supports", "3. Evidence supports the key?", [["yes","Yes"],["no","No"]]],
  ["clarity", "4. Question clear?", [["3","3 clear"],["2","2 awkward"],["1","1 confusing"]]],
  ["plausible", "5. Plausible wrong options (0-3)", [["0","0"],["1","1"],["2","2"],["3","3"]]],
  ["usable", "6. Usable as is?", [["yes","Yes"],["minor","Minor edit"],["no","No"]]],
];
let state = { index: 0, answers: {} };
try { const saved = JSON.parse(localStorage.getItem(STORE) || "null"); if (saved && saved.answers) state = saved; } catch (e) {}
let shownAt = Date.now();

function save() { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) {} }
function answer(id) { return state.answers[id] || (state.answers[id] = { seconds: 0 }); }
function complete(a) { return QUESTIONS.every(([f]) => a && a[f]); }
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

function leave() {
  const item = ITEMS[state.index];
  if (item) { answer(item.id).seconds += Math.round((Date.now() - shownAt) / 1000); save(); }
}

function render() {
  const item = ITEMS[state.index];
  const a = answer(item.id);
  const card = document.getElementById("card");
  card.replaceChildren();
  card.append(el("div", "muted", `${item.id} · ${item.lang === "th" ? "Thai" : "English"} · ${item.title} · labelled ${item.bloom}, ${item.difficulty}`));
  const ctx = el("div", "context");
  ctx.append(document.createTextNode(item.before));
  ctx.append(el("mark", null, item.quote));
  ctx.append(document.createTextNode(item.after));
  card.append(el("div", "muted", "Context (cited sentence highlighted)"), ctx);
  card.append(el("div", "stem", item.stem));
  const ol = el("ol", "options"); ol.type = "A";
  item.options.forEach((o, i) => { const li = el("li", i === item.key ? "key" : null, o + (i === item.key ? "   ← marked answer" : "")); ol.append(li); });
  card.append(ol, el("div", "rationale muted", "Rationale: " + item.rationale));
  const forced = a.key_correct === "no" || a.single_answer === "no";
  if (forced && a.usable !== "no") { a.usable = "no"; save(); }
  for (const [field, label, options] of QUESTIONS) {
    const fs = el("fieldset"); fs.append(el("legend", null, label));
    if (!a[field]) fs.classList.add("todo");
    for (const [value, text] of options) {
      const lab = el("label"); const input = document.createElement("input");
      input.type = "radio"; input.name = field; input.value = value; input.checked = a[field] === value;
      const locked = field === "usable" && forced && value !== "no";
      input.disabled = locked; if (locked) lab.classList.add("off");
      input.addEventListener("change", () => { a[field] = value; save(); render(); });
      lab.append(input, document.createTextNode(text)); fs.append(lab);
    }
    card.append(fs);
  }
  const note = el("textarea"); note.placeholder = "Note (optional; please add one for any No)"; note.value = a.note || "";
  note.addEventListener("input", () => { a.note = note.value; save(); });
  card.append(note);
  const done = ITEMS.filter(i => complete(state.answers[i.id])).length;
  document.getElementById("progress").textContent = `Question ${state.index + 1} of ${ITEMS.length} · ${done} answered`;
  document.getElementById("prev").disabled = state.index === 0;
  document.getElementById("next").disabled = state.index === ITEMS.length - 1;
  shownAt = Date.now();
}

function go(i) { leave(); state.index = Math.max(0, Math.min(ITEMS.length - 1, i)); save(); render(); window.scrollTo(0, 0); }
document.getElementById("prev").onclick = () => go(state.index - 1);
document.getElementById("next").onclick = () => go(state.index + 1);
document.getElementById("todo").onclick = () => {
  for (let k = 1; k <= ITEMS.length; k++) { const j = (state.index + k) % ITEMS.length; if (!complete(state.answers[ITEMS[j].id])) return go(j); }
  alert("Every question is answered. Click Download scores.");
};
document.getElementById("download").onclick = () => {
  leave();
  const cols = ["review_id", ...QUESTIONS.map(q => q[0]), "note", "seconds"];
  const quote = v => '"' + String(v ?? "").replaceAll('"', '""') + '"';
  const lines = [cols.join(",")];
  for (const item of ITEMS) { const a = state.answers[item.id] || {}; lines.push([item.id, ...QUESTIONS.map(q => a[q[0]] || ""), a.note || "", a.seconds || 0].map(quote).join(",")); }
  const blob = new Blob(["﻿" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = `qgen-review-scores-${SHEET}.csv`; link.click();
};
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
