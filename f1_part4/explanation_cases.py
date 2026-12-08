"""Member 2 - explanation cases for the podium predictor (7 cases, incl. podium, non-podium, borderline, no graph history).

Run from f1_part4/ :   python explanation_cases.py
Needs: models in repo/models, Neo4j running, an LLM (otherwise the case shows '(LLM error)').
Rows come from feature_table.csv.gz (real races), scored with the same payload that pipeline.run_prediction builds.
Output: explanation_cases.json (+ a printed summary). READ every explanation: it is a manual check.
"""
import json

import time

import pandas as pd

import llm_layer as L
import prediction as P
import retrieval as R
from global_shap_findings import GLOBAL_SHAP_FINDINGS

MODELS_TO_RUN = L.MODELS[:1]            # use L.MODELS to run all three models
CAUSAL = ["because", "caused", "due to", "led to", "resulted in", "thanks to", "as a result"]
HISTORY_WORDS = ["previous", "past ", "earlier", "history", "before this", "last season", "career", "record", "has won", "won at"]

pr = P.load_predictor()
ft = pd.read_csv(pr.dir + "/feature_table.csv.gz")
assert {"raceId", "driverId", "year"} <= set(ft.columns), "feature_table.csv.gz needs raceId, driverId, year"

pool = ft[(ft.year >= 2018) & ft.grid_clean.notna()].sample(60, random_state=1).copy()
pool["p"] = [pr.predict(r.to_dict()).probability for _, r in pool.iterrows()]
ordered = pool.sort_values("p")
picks = {
    "predicted_podium": ordered.iloc[-1],
    "predicted_non_podium": ordered.iloc[0],
    "borderline": pool.iloc[(pool.p - pr.threshold).abs().argsort().iloc[0]],
}
# no graph history: a debut in the first rounds of a season (nothing before it for the driver, few team entries)
cand = ft[(ft.year >= 2018) & (ft.drv_career_starts_prior == 0)].sort_values(["round", "year"])
for _, r in cand.head(80).iterrows():
    if not R.prerace_facts({"driver_id": int(r.driverId), "race_id": int(r.raceId)}):
        picks["no_graph_history"] = r
        break
else:
    print("NOTE: no debut row without graph facts was found; pick a no-history case by hand.")
for j, (_, r) in enumerate(pool.sample(3, random_state=7).iterrows()):
    picks[f"random_{j + 1}"] = r

results = []
for name, row in picks.items():
    d, rid = int(row.driverId), int(row.raceId)
    r = row.to_dict()
    res = pr.predict(r)
    ctx = {"driver_id": d, "race_id": rid}
    facts = R.prerace_facts(ctx)
    actual = R.actual_finish(ctx)
    race = R._resolve_race(R._ctx(ctx)) or {}
    dn = R._run("MATCH (d:Driver {driverId: $i}) RETURN d.forename + ' ' + d.surname AS n", {"i": d})
    driver = dn[0]["n"] if dn else str(d)
    contrib = sorted(res.contributions.items(), key=lambda kv: kv[1], reverse=True)        # same as pipeline.run_prediction
    pos = [(f, round(v, 4)) for f, v in contrib if v > 0][:3]
    neg = [(f, round(v, 4)) for f, v in reversed(contrib) if v < 0][:3]
    payload = {"context": {"driver": {"id": d, "name": driver}, "gp": race.get("race"), "year": race.get("year")},
               "features": {k: r.get(k) for k in pr.feats}, "probability": res.probability, "label": res.label,
               "top_positive": pos, "top_negative": neg, "global_findings": GLOBAL_SHAP_FINDINGS,
               "graph_facts": [f["text"] for f in facts]}
    for m in MODELS_TO_RUN:
        # llm = L.explain_prediction(m, payload)
        # time.sleep(25)
        # if llm.error:
        #     print("DEBUG LLM error detail:", llm)
        llm = L.explain_prediction(m, payload)
        for wait in (30, 60):
            if not llm.error:
                break
            print(f"LLM error ({llm.error}), retrying in {wait}s")
            time.sleep(wait)
            llm = L.explain_prediction(m, payload)
        time.sleep(25)
        text = llm.text if not llm.error else "(LLM error)"
        low = text.lower()
        print("=" * 100)
        print(f"{name} [{m}]: {driver} | {race.get('year')} {race.get('race')} | P={res.probability:.3f} -> {res.label} "
              f"(threshold {res.threshold:.3f}) | graph facts: {len(facts)} | actual: {actual}")
        print("UP:", pos, "| DOWN:", neg)
        print(text)
        flags = {"causal_words": [w for w in CAUSAL if w in low]}
        if not facts:
            flags["history_words_to_check"] = [w for w in HISTORY_WORDS if w in low]
        print("FLAGS:", flags)
        results.append({"case": name, "model": m, "driver": driver, "race": f"{race.get('year')} {race.get('race')}",
                        "probability": round(res.probability, 4), "label": res.label, "graph_facts": len(facts),
                        "actual": actual, "flags": flags, "explanation": text, "payload": payload})

json.dump(results, open("explanation_cases.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
print("\nSaved explanation_cases.json. Check for each case: SHAP values quoted as supplied, no invented feature, no causal wording,")
print("and for no_graph_history: the text says no history was available and mentions no past result.")
