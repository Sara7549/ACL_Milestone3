#!/usr/bin/env python
"""
llm_eval.py - Member 3 evaluation (Section 3 + Section 6), built on llm_layer.py (NOT the old notebook).

It uses the SAME prompt builders and the SAME Groq call as the app (llm_layer.build_context / build_messages /
build_prediction_explanation_messages / call_groq), so the numbers you report describe the deployed system.

Inputs (all in this folder):
  qa_gold.json               written by qa_retrieval.py (rerun it first: the gold rows are the template results)
  explanation_payloads.json  written by capture_payloads.py (the prediction-explanation cases)

What it produces, in ./eval_out/ :
  llm_results.csv       one row per (config, model, item): answer + every automatic score
  llm_summary.csv       one row per (config, model): the report table
  qualitative_sheet.csv the 40-item fluency / causal-language sheet (raters fill it in by hand)
  llm_calls.jsonl       cache of every successful API call (re-running skips finished calls)

Configs (same models, same retrieved rows, only the prompt changes):
  baseline_zero   original task prompt, zero-shot                (the "first run")
  improved_zero   + final evidence check, zero-shot              (the deployed default)
  improved_few    + worked examples, few-shot                    (zero- vs few-shot = improved_zero vs improved_few)

Usage (from f1_part4/):
  python llm_eval.py --inspect            # no API: shows which items/scopes/payloads were found
  python llm_eval.py --dry-run            # no API: sanity-checks the scoring code with canned answers
  python llm_eval.py --smoke              # 1 question per intent, to test the key and the rate limit
  python llm_eval.py                      # the full run (resumable: just run it again after a rate-limit stop)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict

import llm_layer as L

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out")
GOLD = os.path.join(HERE, "qa_gold.json")
PAYLOADS = os.path.join(HERE, "explanation_payloads.json")
CACHE = os.path.join(OUT, "llm_calls.jsonl")

CONFIGS = {
    "baseline_zero": dict(improved=False, few_shot=False),
    "improved_zero": dict(improved=True, few_shot=False),
    "improved_few": dict(improved=True, few_shot=True),
}
NO_DATA_SENTENCE = "The knowledge graph has no data for that question."
# used only if qa_gold.json has fewer than 4 empty-result cases: questions the graph cannot answer
OOS_FALLBACK = ["Who will win the next Formula 1 championship?",
                "What tyre pressure did Hamilton use at Monza in 2019?",
                "What is the best pizza restaurant in Rome?",
                "How many fans attended the 2018 British Grand Prix?"]


# ----------------------------------------------------------------------------------------------- items
def _pick(group, n):
    out, used = [], set()
    for g in group:                                   # first pass: distinct templates
        if g.get("template") not in used and len(out) < n:
            out.append(g)
            used.add(g.get("template"))
    for g in group:
        if g not in out and len(out) < n:
            out.append(g)
    return out


def _scope_for(g):
    for k in ("scope", "scope_note", "data_scope"):
        if g.get(k):
            return g[k]
    try:
        import retrieval as R
    except Exception:
        return None
    t = g.get("template")
    for val in vars(R).values():
        if isinstance(val, dict) and t in val:
            v = val[t]
            if isinstance(v, (tuple, list)):
                c = [x for x in v if isinstance(x, str)]
            elif isinstance(v, dict):
                c = [x for x in v.values() if isinstance(x, str)]
            else:
                c = [getattr(v, a) for a in ("scope", "scope_note", "note") if isinstance(getattr(v, a, None), str)]
            c = [x for x in c if "MATCH" not in x and "RETURN" not in x]
            if c:
                return c[-1]
    return None


def _readable(entities):
    try:
        return L._readable(entities or {})
    except Exception:
        return {}


def build_items(per_intent):
    items = []
    gold = json.load(open(GOLD, encoding="utf-8")) if os.path.exists(GOLD) else []
    seen, by_intent, empties = set(), defaultdict(list), []
    for g in gold:
        q = g.get("question")
        if not q or q in seen:
            continue
        seen.add(q)
        (by_intent[g["intent"]] if g.get("rows") else empties).append(g)
    for intent in sorted(by_intent):
        for i, g in enumerate(_pick(by_intent[intent], per_intent), 1):
            items.append(dict(id=f"{intent}-{i}", kind="qa", gold_id=g["id"] , intent=intent, llm_intent=intent, question=g["question"],
                              rows=g["rows"], scope=_scope_for(g), entities=_readable(g.get("entities")),
                              template=g.get("template"), sheet=True))
    emp = _pick(empties, per_intent)
    for i in range(per_intent):
        if i < len(emp):
            g = emp[i]
            items.append(dict(id=f"out_of_scope-{i+1}", kind="empty", intent="out_of_scope", llm_intent=g["intent"],
                              question=g["question"], rows=[], scope=_scope_for(g), entities=_readable(g.get("entities")),
                              template=g.get("template"), sheet=True))
        elif i - len(emp) < len(OOS_FALLBACK):
            items.append(dict(id=f"out_of_scope-{i+1}", kind="empty", intent="out_of_scope", llm_intent="out_of_scope",
                              question=OOS_FALLBACK[i - len(emp)], rows=[], scope=None, entities={}, template=None, sheet=True))
    if os.path.exists(PAYLOADS):
        cases = json.load(open(PAYLOADS, encoding="utf-8"))
        is_pod = lambda c: "podium" in str(c["payload"].get("label", "")).lower() and "not" not in str(c["payload"].get("label", "")).lower()
        order = ([c for c in cases if is_pod(c)][:1] + [c for c in cases if not is_pod(c)][:1])
        order += [c for c in cases if c not in order]
        for i, c in enumerate(order, 1):
            items.append(dict(id=f"podium_prediction-{i}", kind="expl", intent="podium_prediction", llm_intent="podium_prediction",
                              question=f"Explain the prediction: {c.get('case', i)}", rows=[], scope=None, entities={},
                              template=None, payload=c["payload"], sheet=(i <= per_intent)))
    return items


# ----------------------------------------------------------------------------------------------- prompts
def explanation_messages(payload, few_shot):
    """Build the exact explanation prompt of the app by running explain_prediction with the network call stubbed."""
    cap = {}
    orig_call, orig_fs = L.call_groq, L.FEW_SHOT

    def spy(model_id, messages, **kw):
        cap["m"] = messages
        return {"status": "spy", "answer": None, "latency_seconds": 0.0, "input_tokens": None,
                "output_tokens": None, "model": model_id}
    L.call_groq, L.FEW_SHOT = spy, few_shot
    try:
        L.explain_prediction("spy", payload)
    finally:
        L.call_groq, L.FEW_SHOT = orig_call, orig_fs
    return cap["m"]


def messages_for(item, cfg):
    if item["kind"] == "expl":
        return explanation_messages(item["payload"], cfg["few_shot"]), 1500
    ctx = L.build_context(item["question"], item["llm_intent"], item["entities"], item["rows"], item["scope"])
    return L.build_messages(ctx, few_shot=cfg["few_shot"], improved=cfg["improved"]), 1000


# ----------------------------------------------------------------------------------------------- scoring
NUM_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?!\w)")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CAUSAL_RE = re.compile(r"\b(caused?|causing|because of|because|due to|led to|leads to|resulted in|as a result of|"
                       r"is why|reason (?:for|why)|thanks to|responsible for|explains why)\b", re.I)
NEG = re.compile(r"\b(not|never|no|nor|cannot)\b[^.]{0,40}$|n't\b[^.]{0,40}$", re.I)

def has_causal(t):
    return any(not NEG.search(t[max(0, m.start() - 45):m.start()]) for m in CAUSAL_RE.finditer(t))

STOP = set("""the this that these those there based according in on at it he she they his her their its data graph knowledge
formula one note however overall please here within during across between since from for and but also so if when while
over total career season seasons race races grand prix sprint grid pole retrieved context scope neo4j cypher gp yes no
which what who how why where not none""".split())


def fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def numbers(text):
    # text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)           # drop list markers "1. "
    text = re.sub(r"(?<=\d)[\u202f\u00a0\u2009](?=\d{3}\b)", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    out = []
    for m in NUM_RE.finditer(text):
        s = m.group(1).replace(",", "")
        try:
            out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
        except ValueError:
            pass
    return out


# def num_match(a, adec, v):
#     """answer number a (typed with adec decimals) matches context value v: exact, rounded to the typed decimals,
#     or a percentage form of a 0-1 value (0.775 -> 77.5)."""
#     if abs(a - v) < 1e-9:
#         return True
#     if adec >= 1 and abs(a - round(v, adec)) < 1e-9:
#         return True
#     if 0 < abs(v) <= 1 and adec >= 1 and abs(a - round(v * 100, adec - 1 if adec > 1 else adec)) < 1e-9:
#         return True
#     return False

# 1. numbers: handle %, ms->s, thin spaces
def num_match(a, adec, v):
    if abs(a - v) < 1e-9:
        return True
    if adec < 1:
        return False
    cands = [v]
    if 0 < abs(v) <= 1: cands.append(v * 100)      # 0.9444 -> 94.44
    if abs(v) >= 1000:  cands.append(v / 1000)     # 23795 ms -> 23.795 s
    return any(abs(a - round(c, adec)) < 1e-9 for c in cands)


def unsupported_numbers(answer, ctx_text):
    ctx = numbers(ctx_text)
    return [a for a, d in numbers(answer) if not any(num_match(a, d, v) for v, _ in ctx)]


# def unsupported_names(answer, ctx_text):
#     toks = set(re.findall(r"[^\W\d_]+", fold(ctx_text).lower()))
#     bad = []
#     for m in re.finditer(r"\b([A-ZÀ-ÖØ-Ý][\w'’\-]*)", answer):
#         w = re.sub(r"['’]s$", "", fold(m.group(1)).lower()).strip("'’-")
#         if len(w) < 3 or w in STOP or w in toks:
#             continue
#         prev = answer[:m.start()].rstrip()
#         at_start = prev == "" or prev[-1] in ".!?:\n*#-•"
#         if at_start and not re.match(r"\s+[A-ZÀ-Ý]", answer[m.end():m.end() + 30]):
#             continue
#         bad.append(m.group(1))
#     return sorted(set(bad))
# 2. names: gazetteer instead of "any capitalised word" (from eval_llm.py)
GAZ = []
def load_gazetteer(d):
    names = set()
    for fn, col in (("drivers.csv", "surname"), ("constructors.csv", "name")):
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            names |= {r[col] for r in csv.DictReader(f)}
    common = {"May", "Day", "Race", "Best", "Will", "King", "Long", "Hall", "Page", "Love", "Rose", "Park", "Ward"}
    return sorted(n for n in names if len(n) > 3 and n not in common)

def unsupported_names(answer, ctx_text):
    low, ans = fold(ctx_text).lower(), fold(answer)
    return sorted({n for n in GAZ if re.search(rf"\b{re.escape(fold(n))}\b", ans, re.I) and fold(n).lower() not in low})

# in main(): ap.add_argument("--data-dir"); after parse_args:
# if a.data_dir: GAZ[:] = load_gazetteer(a.data_dir)

# def gold_recall(rows, answer):
#     nums, names = set(), set()
#     for r in rows[:3]:
#         for v in r.values():
#             if isinstance(v, bool):
#                 continue
#             if isinstance(v, (int, float)):
#                 nums.add(float(v))
#             elif isinstance(v, str) and len(v) <= 40 and not DATE_RE.match(v):
#                 names.add(v)
#     ans_nums = numbers(answer)
#     low = fold(answer).lower()
#     hit = sum(1 for v in nums if any(num_match(a, d, v) for a, d in ans_nums))
#     hit += sum(1 for n in names if fold(n).lower() in low or fold(n.split()[-1]).lower() in low)
#     total = len(nums) + len(names)
#     return (hit / total) if total else None

# 3. gold recall only on the fields the question asks for
KEYS = {1: (1, ["points"]), 2: (1, ["wins"]), 3: (1, ["podiums"]), 4: (1, ["races", "points", "wins", "podiums"]),
        5: (1, ["wins"]), 6: (1, ["starts", "wins", "podiums"]), 7: (1, ["starts", "wins", "podiums"]),
        8: (1, ["starts", "best_finish", "podiums"]), 9: (1, ["points", "wins"]), 10: (1, ["reliability"]),
        11: (1, ["points", "wins"]), 12: (1, ["wins"]),
        **{i: (1, ["shared_races", "driver1_ahead", "driver2_ahead"]) for i in (13, 14, 15, 16)},
        17: (3, ["driver"]), 18: (5, ["year", "winner"]), 19: (1, ["driver"]), 20: (3, ["driver"]),
        21: (1, ["poles_qualifying"]), 22: (1, ["poles_qualifying", "q3_appearances"]),
        23: (5, ["driver", "grid", "finish"]), 24: (1, ["grid", "finish"]), 25: (1, ["driver", "fastest_ms"]),
        26: (1, ["constructor", "fastest_ms"]), 27: (1, ["stops"]), 28: (1, ["stops"]),
        29: (1, ["driver", "points"]), 30: (1, ["driver", "points"]),
        31: (5, ["driver", "from_constructor", "to_constructor"]), 32: (2, ["driver"])}   # copy the GOLD dict from eval_llm.py unchanged
# in build_items, for kind="qa" items add:  gold_id=g["id"]

def gold_recall(item, answer):
    limit, keys = KEYS[item["gold_id"]]
    vals = [r[k] for r in item["rows"][:limit] for k in keys if r.get(k) is not None]
    ans_nums, low = numbers(answer), fold(answer).lower()
    hit = 0
    for v in vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            hit += any(num_match(a, d, float(v)) for a, d in ans_nums)
        else:
            hit += fold(str(v)).lower() in low or fold(str(v).split()[-1]).lower() in low
    return hit / len(vals) if vals else None
# in score(): s["recall"] = gold_recall(item, answer)

def score(item, messages, answer):
    ctx = messages[-1]["content"]
    s = {"unsupported_numbers": unsupported_numbers(answer, ctx), "causal": has_causal(answer),
         "unsupported_names": [], "recall": None, "all_values": None, "refusal_ok": None,
         "top_named": None, "values_quoted": None, "extra_features": []}
    if item["kind"] in ("qa", "empty"):
        s["unsupported_names"] = unsupported_names(answer, ctx)
    if item["kind"] == "qa":
        s["recall"] = gold_recall(item, answer)
        s["all_values"] = None if s["recall"] is None else s["recall"] >= 0.999
    elif item["kind"] == "empty":
        s["refusal_ok"] = ("no data" in answer.lower()) and not s["unsupported_numbers"]
    else:
        p = item["payload"]
        tops = list(p["top_positive"]) + list(p["top_negative"])
        names = [f for f, _ in tops]
        s["top_named"] = sum(f in answer for f in names) / len(names) if names else None
        ans_nums = numbers(answer)
        s["values_quoted"] = (sum(any(num_match(a, d, abs(float(v))) for a, d in ans_nums) for _, v in tops) / len(tops)) if tops else None
        glob = json.dumps(p.get("global_findings", []))
        s["extra_features"] = [f for f in p["features"] if f in answer and f not in names and f not in glob]
    s["faithful"] = not s["unsupported_numbers"] and not s["unsupported_names"]
    return s


# ----------------------------------------------------------------------------------------------- API + cache
def load_cache():
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            try:
                r = json.loads(line)
                cache[r["key"]] = r
            except Exception:
                pass
    return cache


def api_call(model, messages, max_tokens, cache, sleep):
    key = hashlib.sha1((model + str(max_tokens) + json.dumps(messages, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
    if key in cache:
        return cache[key], True
    res = None
    for _ in range(3):
        res = L.call_groq(model, messages, max_tokens=max_tokens)
        if res["status"] == "ok":
            break
        time.sleep(8)
    rec = {"key": key, **res}
    if res["status"] == "ok":
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cache[key] = rec
    time.sleep(sleep)
    return rec, False


def dry_answer(item):
    if item["kind"] == "expl":
        p = item["payload"]
        up = "; ".join(f"{f} ({v:+.4f})" for f, v in p["top_positive"])
        down = "; ".join(f"{f} ({v:+.4f})" for f, v in p["top_negative"])
        return f"Pushed the score up: {up}. Pushed it down: {down}. These are signals the model used, not causes."
    return L.direct_reading(item["rows"], item["scope"] or "")


# ----------------------------------------------------------------------------------------------- aggregation
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(results):
    rows = []
    for cfg in CONFIGS:
        for model in sorted({r["model"] for r in results}):
            rs = [r for r in results if r["config"] == cfg and r["model"] == model]
            if not rs:
                continue
            ok = [r for r in rs if r["status"] == "ok"]
            qa = [r for r in ok if r["kind"] == "qa"]
            em = [r for r in ok if r["kind"] == "empty"]
            ex = [r for r in ok if r["kind"] == "expl"]
            rows.append({
                "config": cfg, "model": model, "calls": len(rs), "api_failure_rate": round(1 - len(ok) / len(rs), 3),
                "value_recall": mean(r["recall"] for r in qa),
                "all_values_rate": mean(r["all_values"] for r in qa),
                "faithful_rate": mean(r["faithful"] for r in ok),
                "oos_refusal_rate": mean(r["refusal_ok"] for r in em),
                "expl_top_named": mean(r["top_named"] for r in ex),
                "expl_values_quoted": mean(r["values_quoted"] for r in ex),
                "expl_extra_features_per_answer": mean(len(r["extra_features"]) for r in ex),
                "causal_rate_expl": mean(r["causal"] for r in ex),
                "causal_rate_qa": mean(r["causal"] for r in qa),
                "mean_latency_s": mean(r["latency"] for r in ok),
                "mean_input_tokens": mean(r["in_tok"] for r in ok),
                "mean_output_tokens": mean(r["out_tok"] for r in ok)})
    return rows


def print_table(rows, cols):
    if not rows:
        return
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))


HIGHER = ["value_recall", "all_values_rate", "faithful_rate", "oos_refusal_rate", "expl_top_named", "expl_values_quoted"]


def comparisons(summary):
    by = {(r["config"], r["model"]): r for r in summary}
    models = sorted({r["model"] for r in summary})
    print("\n=== Zero-shot vs few-shot (improved prompt, same models, same rows) ===")
    rows = []
    for m in models:
        a, b = by.get(("improved_zero", m)), by.get(("improved_few", m))
        if a and b:
            rows.append({"model": m, **{c: f"{a[c]} -> {b[c]}" for c in HIGHER + ["mean_input_tokens"]}})
    print_table(rows, ["model"] + HIGHER + ["mean_input_tokens"])
    print("\n=== Before / after (baseline prompt -> improved prompt, zero-shot) ===")
    base = [by[("baseline_zero", m)] for m in models if ("baseline_zero", m) in by]
    if not base:
        return
    QA_METRICS = ["value_recall", "all_values_rate", "faithful_rate", "oos_refusal_rate"]
    macro = {c: mean(r[c] for r in base) for c in QA_METRICS}
    macro = {c: v for c, v in macro.items() if v is not None}
    weakest = min(macro, key=macro.get)
    print(f"Weakest metric on the first (baseline) run, averaged over models: {weakest} = {macro[weakest]}")
    rows = []
    for m in models:
        a, b = by.get(("baseline_zero", m)), by.get(("improved_zero", m))
        if a and b:
            rows.append({"model": m, "metric": weakest, "before": a[weakest], "after": b[weakest]})
    print_table(rows, ["model", "metric", "before", "after"])
    # print("(Explanation prompts are identical in baseline and improved, so expl_* metrics only change through sampling.)")
    print("(Explanation prompts are identical in baseline and improved, so their cached answers are reused and those metrics are unchanged by construction.)")

# ----------------------------------------------------------------------------------------------- sheet
def write_sheet(items, results, cfg, models):
    sheet_items = [i for i in items if i["sheet"]]
    rows = []
    for n, it in enumerate(sheet_items, 1):
        for m in models:
            r = next((x for x in results if x["config"] == cfg and x["model"] == m and x["item_id"] == it["id"]), None)
            ans = (r["answer"] if r and r["status"] == "ok" else "API connection error")
            rows.append({"sheet_no": n, "intent": it["intent"], "question": it["question"], "model": m, "answer": ans,
                         "auto_causal_flag": "Y" if (r and r["causal"]) else "N",
                         "rater1_fluency_1to5": "", "rater2_fluency_1to5": "", "rater1_causal_YN": "", "rater2_causal_YN": ""})
    path = os.path.join(OUT, "qualitative_sheet.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n=== Qualitative sheet ({len(sheet_items)} items x {len(models)} models) -> {path} ===")
    last = None
    for r in rows:
        if r["sheet_no"] != last:
            last = r["sheet_no"]
            print(f"\n[{r['sheet_no']}] intent={r['intent']}  Q: {r['question']}")
        print(f"   ({r['model']}) causal-flag={r['auto_causal_flag']}: {r['answer']}")


# ----------------------------------------------------------------------------------------------- main
def inspect(items):
    n = defaultdict(int)
    for i in items:
        n[i["intent"]] += 1
    print("items per intent:", dict(n), "| total", len(items))
    print("sheet items:", sum(i["sheet"] for i in items), "(milestone: 40)")
    missing = [i["id"] for i in items if i["kind"] in ("qa", "empty") and i["template"] and not i["scope"]]
    print("items without a data-scope note:", missing or "none")
    print("explanation payloads:", sum(i["kind"] == "expl" for i in items), "(file exists)" if os.path.exists(PAYLOADS) else "(MISSING: run capture_payloads.py)")
    if os.path.exists(GOLD):
        g = json.load(open(GOLD, encoding="utf-8"))
        print("qa_gold.json keys per item:", sorted(g[0].keys()) if g else "empty file")
    else:
        print("qa_gold.json MISSING: run python qa_retrieval.py first")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--per-intent", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=1.5, help="seconds between API calls (free-tier rate limits)")
    ap.add_argument("--sheet-config", default="improved_zero", choices=list(CONFIGS))
    ap.add_argument("--smoke", action="store_true", help="1 item per intent")
    ap.add_argument("--dry-run", action="store_true", help="no API; canned answers to test the scoring code")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--data-dir")
    a = ap.parse_args()

    if a.data_dir:
        GAZ[:] = load_gazetteer(a.data_dir)

    os.makedirs(OUT, exist_ok=True)
    items = build_items(1 if a.smoke else a.per_intent)
    if a.inspect:
        inspect(items)
        return
    if not items:
        sys.exit("No items: run qa_retrieval.py (qa_gold.json) first.")
    models = a.models or L.MODELS
    if not a.dry_run and not L._api_key():
        sys.exit("No GROQ_API_KEY found (environment variable or .env). Use --dry-run to test without the API.")
    cache, results = load_cache(), []
    total = len(a.configs) * len(models) * len(items)
    done = 0
    for cfg_name in a.configs:
        cfg = CONFIGS[cfg_name]
        for model in models:
            for it in items:
                done += 1
                messages, max_tokens = messages_for(it, cfg)
                if a.dry_run:
                    rec, hit = {"status": "ok", "answer": dry_answer(it), "latency_seconds": 0, "input_tokens": 0, "output_tokens": 0}, True
                else:
                    rec, hit = api_call(model, messages, max_tokens, cache, 0 if True else a.sleep)
                    if not hit:
                        time.sleep(a.sleep)
                ans = rec.get("answer") or ""
                sc = score(it, messages, ans) if rec["status"] == "ok" else {}
                results.append({"config": cfg_name, "model": model, "item_id": it["id"], "kind": it["kind"], "intent": it["intent"],
                                "question": it["question"], "status": rec["status"], "answer": ans,
                                "latency": rec.get("latency_seconds"), "in_tok": rec.get("input_tokens"), "out_tok": rec.get("output_tokens"),
                                **sc})
                print(f"[{done}/{total}] {cfg_name} | {model} | {it['id']} | {rec['status']}{' (cached)' if hit and not a.dry_run else ''}")
    flat = []
    for r in results:
        r = dict(r)
        for k in ("unsupported_numbers", "unsupported_names", "extra_features"):
            r[k] = ", ".join(map(str, r.get(k) or []))
        flat.append(r)
    keys = sorted({k for r in flat for k in r}, key=lambda k: (k not in ("config", "model", "item_id", "kind", "intent", "question", "answer"), k))
    with open(os.path.join(OUT, "llm_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    summary = summarise(results)
    with open(os.path.join(OUT, "llm_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\n=== LLM comparison (all configs) ===")
    print_table(summary, list(summary[0].keys()))
    comparisons(summary)
    if a.sheet_config in a.configs:
        write_sheet(items, results, a.sheet_config, models)
    print(f"\nFiles written to {OUT}")


if __name__ == "__main__":
    main()