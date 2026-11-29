"""Evaluate both intent classifiers on the labelled set: accuracy + confusion matrix (PNG/CSV) per approach.
Abstentions ("rephrase") count as errors (they get their own column). Usage:
  python scripts/eval_intents.py --data-dir path/to/csvs [--backend sbert|tfidf] [--tune]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nlu.entities import EntityExtractor
from nlu.rule_intent import RuleIntentClassifier
from nlu.embed_intent import EmbeddingIntentClassifier, SbertEncoder, TfidfEncoder
from nlu.intents import LABELS, INTENTS

def predict(clf, items, ents):
    return [(p.intent or "rephrase") for p in (clf.classify(t, e) for (t, _), e in zip(items, ents))]

def report(name, gold, pred, out):
    cols = LABELS + ["rephrase"]
    cm = pd.crosstab(pd.Categorical(gold, LABELS), pd.Categorical(pred, cols), dropna=False)
    acc = np.mean([g == p for g, p in zip(gold, pred)]); ans = [(g, p) for g, p in zip(gold, pred) if p != "rephrase"]
    print(f"\n== {name}: accuracy {acc:.3f} | coverage {len(ans)/len(gold):.3f} | accuracy on answered "
          f"{np.mean([g == p for g, p in ans]):.3f}" if ans else f"\n== {name}: no answers")
    for l in LABELS:
        n = sum(g == l for g in gold); print(f"   {l:24s} recall {sum(g == p == l for g, p in zip(gold, pred))}/{n}")
    cm.to_csv(out / f"confusion_{name}.csv")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7.5)); ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm.values[i, j]: ax.text(j, i, cm.values[i, j], ha="center", va="center")
    ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(f"{name}: accuracy {acc:.2f}")
    fig.tight_layout(); fig.savefig(out / f"confusion_{name}.png", dpi=150); plt.close(fig)
    return acc

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--eval", default="data/intent_eval_set.json")
    ap.add_argument("--backend", default="sbert"); ap.add_argument("--out", default="reports/intent_eval")
    ap.add_argument("--tune", action="store_true"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = [tuple(x) for x in json.load(open(a.eval, encoding="utf-8"))]
    gold = [g for _, g in items]
    assert all(sum(g == l for g in gold) >= 4 for l in LABELS) and len(items) >= 50, "need >=50 items, >=4 per intent"
    x = EntityExtractor(a.data_dir); ents = [x.extract(t) for t, _ in items]
    enc = SbertEncoder() if a.backend == "sbert" else TfidfEncoder([e for d in INTENTS.values() for e in d["examples"]])
    rule, emb = RuleIntentClassifier(), EmbeddingIntentClassifier(enc)
    res = {"rule": predict(rule, items, ents), "embedding": predict(emb, items, ents)}
    for k, p in res.items(): report(k, gold, p, out)
    pd.DataFrame({"question": [t for t, _ in items], "gold": gold, **res}).assign(
        rule_ok=lambda d: d.gold == d.rule, embedding_ok=lambda d: d.gold == d.embedding
    ).to_csv(out / "predictions.csv", index=False)
    if a.tune:  # tune thresholds on even items, report on held-out odd items (avoid tuning on the test items)
        ev, od = list(range(0, len(items), 2)), list(range(1, len(items), 2))
        best = max(((m, g) for m in (.3, .35, .4, .45, .5, .55, .6) for g in (0, .01, .02, .03, .05, .08)),
                   key=lambda mg: np.mean([gold[i] == predict(EmbeddingIntentClassifier(enc, *mg), [items[i] for i in ev], [ents[i] for i in ev])[k]
                                           for k, i in enumerate(ev)]))
        c = EmbeddingIntentClassifier(enc, *best)
        p = predict(c, [items[i] for i in od], [ents[i] for i in od])
        print(f"\ntuned (min,margin)={best} on even items; held-out odd-item accuracy {np.mean([gold[i] == q for i, q in zip(od, p)]):.3f}")
