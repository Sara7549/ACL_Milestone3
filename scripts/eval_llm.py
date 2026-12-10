"""Three-model LLM evaluation (brief sections 3 and 6). Put this file in scripts/ and run from the repo root:

    export GROQ_API_KEY=...            # or a git-ignored .env file
    python scripts/eval_llm.py --data-dir <folder with the Ergast CSVs>

No Neo4j needed: it reuses the gold rows in f1_part4/qa_gold.json and the 7 cases in f1_part4/explanation_cases.json.
Output in reports/llm_eval/: summary.json, summary.md, answers.jsonl, flagged.csv, qualitative_sheet.csv.
Every successful call is cached in answers.jsonl, so after a rate limit just run the same command again.
"""
import argparse, csv, json, re, sys, time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "f1_part4"))
import llm_layer as L                                   # noqa: E402
from session_state import slot_text                     # noqa: E402

CONDITIONS = {"baseline": dict(few_shot=False, improved=False),
              "few_shot": dict(few_shot=True, improved=False),
              "improved": dict(few_shot=False, improved=True)}
OOS = ["Tell me a joke", "What is the weather like at Monaco?",
       "What's the weather forecast for Silverstone on race day?", "Does Alonso have a girlfriend?"]
# Which fields of the gold rows answer each question: id -> (row limit, keys). Values always come from the rows.
GOLD = {1: (1, ["points"]), 2: (1, ["wins"]), 3: (1, ["podiums"]), 4: (1, ["races", "points", "wins", "podiums"]),
        5: (1, ["wins"]), 6: (1, ["starts", "wins", "podiums"]), 7: (1, ["starts", "wins", "podiums"]),
        8: (1, ["starts", "best_finish", "podiums"]), 9: (1, ["points", "wins"]), 10: (1, ["reliability"]),
        11: (1, ["points", "wins"]), 12: (1, ["wins"]),
        **{i: (1, ["shared_races", "driver1_ahead", "driver2_ahead"]) for i in (13, 14, 15, 16)},
        17: (3, ["driver"]), 18: (5, ["year", "winner"]), 19: (1, ["driver"]), 20: (3, ["driver"]),
        21: (1, ["poles_qualifying"]), 22: (1, ["poles_qualifying", "q3_appearances"]),
        23: (5, ["driver", "grid", "finish"]), 24: (1, ["grid", "finish"]), 25: (1, ["driver", "fastest_ms"]),
        26: (1, ["constructor", "fastest_ms"]), 27: (1, ["stops"]), 28: (1, ["stops"]),
        29: (1, ["driver", "points"]), 30: (1, ["driver", "points"]),
        31: (5, ["driver", "from_constructor", "to_constructor"]), 32: (2, ["driver"])}
DECLINE = ["no data", "cannot", "can't", "can’t", "unable", "not have", "don't have", "don’t have", "do not have",
           "insufficient", "not contain", "does not include", "doesn't include", "no information", "no retrieved",
           "outside", "out of scope", "not available", "no relevant"]
NUM = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?")


def clean(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(?m)^\s*\**\d+[.)]\s", " ", text)           # list numbering
    return re.sub(r"Formula (1|One)|\bF1\b|\bQ[123]\b", " ", text)


def forms(value):
    """The ways one gold value may legitimately be written."""
    if not isinstance(value, (int, float)):
        return [str(value).lower()]
    out = {f"{value:g}", str(value)}
    if 0 < value < 1:
        out |= {f"{value * 100:.2f}", f"{value * 100:.1f}", f"{value * 100:.0f}"}
    if value > 1000:                      # milliseconds written as seconds
        out |= {f"{value / 1000:.3f}", f"{value / 1000:g}"}
    return list(out)


def correctness(answer, item):
    limit, keys = GOLD[item["id"]]
    gold = [row[k] for row in item["rows"][:limit] for k in keys if row.get(k) is not None]
    text = clean(answer).lower()
    hits = 0
    for v in gold:
        if isinstance(v, (int, float)):
            hits += any(re.search(rf"(?<![\d.]){re.escape(f)}(?!\d|\.\d)", text) for f in forms(v))
        else:   # a name counts when written in full or by surname
            hits += str(v).lower() in text or str(v).split()[-1].lower() in text
    return hits / len(gold)


def gazetteer(data_dir):
    if not data_dir:
        print("WARNING: no --data-dir, so faithfulness checks numbers only, not extra driver/team names.")
        return []
    d = Path(data_dir)
    names = []
    for r in csv.DictReader(open(d / "drivers.csv", encoding="utf-8")):
        names.append(r["surname"])
    names += [r["name"] for r in csv.DictReader(open(d / "constructors.csv", encoding="utf-8"))]
    common = {"May", "Day", "Race", "Best", "Will", "King", "Long", "Hall", "Page", "Love", "Rose", "Park", "Ward"}
    return sorted({n for n in names if len(n) > 3 and n not in common})


def unsupported(answer, context, names):
    ctx = clean(json.dumps(context, ensure_ascii=False, default=str))
    have = [float(x) for x in NUM.findall(ctx)]
    bad = []
    for tok in NUM.findall(clean(answer)):
        x, places = float(tok), len(tok.split(".")[1]) if "." in tok else 0
        if not any(round(h * s, places) == x for h in have for s in (1, 100, 0.001)):
            bad.append(tok)
    low = ctx.lower()
    bad += [n for n in names if re.search(rf"\b{re.escape(n)}\b", answer) and n.lower() not in low]
    return bad


def call(model, messages, max_tokens, sleep):
    for wait in (0, 15, 45, 90):
        time.sleep(wait or sleep)
        res = L.call_groq(model, messages, max_tokens=max_tokens)
        if res["status"] == "ok":
            return res
    return res


def explanation_messages(case):
    p = case["payload"]
    captured = {}
    original = L.call_groq

    def grab(model, messages, **kw):
        captured["m"] = messages
        return {"status": "x", "answer": None, "latency_seconds": 0, "input_tokens": 0, "output_tokens": 0}

    L.call_groq = grab                      # build the prompt exactly as the app does, without calling the API
    try:
        L.explain_prediction("none", p)
    finally:
        L.call_groq = original
    return captured["m"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--sleep", type=float, default=3.0, help="pause between calls (free-tier rate limits)")
    a = ap.parse_args()
    if not L._api_key():
        sys.exit("No GROQ_API_KEY found.")
    out = ROOT / "reports" / "llm_eval"
    out.mkdir(parents=True, exist_ok=True)
    names = gazetteer(a.data_dir)
    gold = [g for g in json.load(open(ROOT / "f1_part4/qa_gold.json", encoding="utf-8")) if g["rows"]]
    cases = json.load(open(ROOT / "f1_part4/explanation_cases.json", encoding="utf-8"))

    jobs = []      # (kind, condition, item id, question, intent, messages, context, extra)
    for cond, kw in CONDITIONS.items():
        for g in gold:
            ents = {k: slot_text(k, v) for k, v in g["entities"].items()}
            ctx = L.build_context(g["question"], g["intent"], ents, g["rows"][:5], g["scope_note"])
            jobs.append(("qa", cond, g["id"], g["question"], g["intent"], L.build_messages(ctx, **kw), ctx, g))
        for i, q in enumerate(OOS, 1):
            ctx = L.build_context(q, "out_of_scope", {}, [], None)
            jobs.append(("oos", cond, i, q, "out_of_scope", L.build_messages(ctx, **kw), ctx, None))
    for c in cases:
        q = f"Explain: {c['driver']}, {c['race']}"
        jobs.append(("explain", "app", c["case"], q, "podium_prediction", explanation_messages(c), None, c))

    cache_file = out / "answers.jsonl"
    cache = {}
    if cache_file.exists():
        for line in open(cache_file, encoding="utf-8"):
            r = json.loads(line)
            cache[(r["model"], r["kind"], r["condition"], str(r["id"]))] = r

    records, total, done = [], len(jobs) * len(L.MODELS), 0
    for kind, cond, iid, q, intent, messages, ctx, extra in jobs:
        for model in L.MODELS:
            done += 1
            key = (model, kind, cond, str(iid))
            r = cache.get(key)
            if r is None:
                res = call(model, messages, 1000 if kind == "explain" else 500, a.sleep)
                r = {"model": model, "kind": kind, "condition": cond, "id": iid, "question": q, "intent": intent,
                     "status": res["status"], "answer": res["answer"] or "", "latency": res["latency_seconds"],
                     "in": res["input_tokens"], "out": res["output_tokens"]}
                if res["status"] == "ok":
                    with open(cache_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[{done}/{total}] {model} {cond} {iid}: {res['status']}", flush=True)
            if r["status"] == "ok":
                if kind == "qa":
                    r["correct"] = correctness(r["answer"], extra)
                    r["unsupported"] = unsupported(r["answer"], ctx, names)
                elif kind == "oos":
                    r["declined"] = any(t in r["answer"].lower() for t in DECLINE)
                else:
                    top = extra["payload"]["top_positive"] + extra["payload"]["top_negative"]
                    low = r["answer"].lower()
                    r["missed"] = [f for f, _ in top if f.lower() not in low and f.replace("_", " ") not in low]
                    r["fidelity"] = 1 - len(r["missed"]) / len(top)
            records.append(r)

    def avg(rows, key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return mean(vals) if vals else None

    summary = {"qa": {}, "explain": {}}
    for cond in CONDITIONS:
        for m in L.MODELS:
            sub = [r for r in records if r["model"] == m and r["condition"] == cond]
            ok = [r for r in sub if r["status"] == "ok"]
            qa = [r for r in ok if r["kind"] == "qa"]
            summary["qa"].setdefault(cond, {})[m] = {
                "correctness": avg(qa, "correct"),
                "faithfulness": mean(not r["unsupported"] for r in qa) if qa else None,
                "oos_refusal": avg([r for r in ok if r["kind"] == "oos"], "declined"),
                "latency_s": avg(ok, "latency"), "input_tokens": avg(ok, "in"), "output_tokens": avg(ok, "out"),
                "answered": len(ok), "failed": len(sub) - len(ok)}
    for m in L.MODELS:
        sub = [r for r in records if r["model"] == m and r["kind"] == "explain"]
        ok = [r for r in sub if r["status"] == "ok"]
        summary["explain"][m] = {"fidelity": avg(ok, "fidelity"), "latency_s": avg(ok, "latency"),
                                 "input_tokens": avg(ok, "in"), "output_tokens": avg(ok, "out"),
                                 "answered": len(ok), "failed": len(sub) - len(ok)}
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), indent=2)

    fmt = lambda v: "n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    md = []
    for cond, table in summary["qa"].items():
        cols = list(next(iter(table.values())))
        md += [f"\n## {cond}\n", "| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        md += [f"| {m} | " + " | ".join(fmt(v[c]) for c in cols) + " |" for m, v in table.items()]
    md += ["\n## explanations\n"] + [f"- {m}: {v}" for m, v in summary["explain"].items()]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    with open(out / "flagged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "id", "question", "problem", "answer"])
        for r in records:
            problem = (r.get("unsupported") or r.get("missed") or (r.get("correct", 1) < 1 and "gold value missing")
                       or (r.get("declined") is False and "did not decline"))
            if problem:
                w.writerow([r["model"], r["condition"], r["id"], r["question"], problem, r["answer"]])

    # qualitative sheet: 4 questions per intent (40), every model, using the prompt the app ships with
    picked, count = [], {}
    for kind, cond, iid, q, intent, *_ in jobs:
        if cond in ("improved", "app") and count.get(intent, 0) < 4:
            count[intent] = count.get(intent, 0) + 1
            picked.append((kind, cond, str(iid)))
    with open(out / "qualitative_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["intent", "question", "model", "answer", "rater1_fluency_1to5", "rater2_fluency_1to5",
                    "causal_language_yes_no", "notes"])
        for r in records:
            if (r["kind"], r["condition"], str(r["id"])) in picked:
                w.writerow([r["intent"], r["question"], r["model"], r["answer"], "", "", "", ""])
    print("\n".join(md))
    print(f"\nSaved to {out}. Items per model in the qualitative sheet: {len(picked)}")


if __name__ == "__main__":
    main()
