"""Neural intent classifier: embedding similarity with a minimum score and a margin.

Example phrasings of each intent are embedded ONCE (cached on disk); a message is assigned to the nearest
intent by cosine similarity. If the best score < MIN or best - second-best < MARGIN the classifier abstains
(the app asks the user to rephrase). OUT-OF-SCOPE IS NEVER DECIDED BY SIMILARITY ALONE: an OOS winner is only
accepted when a lexical check (unsupported topic) confirms it; a message with no F1 signal at all
(no F1 words, no entities) is refused as OOS by that lexical check, otherwise low similarity means "rephrase".
"""
from __future__ import annotations
import hashlib, os
from pathlib import Path
import numpy as np
from .entities import Entities
from .intents import INTENTS, OOS
from .rule_intent import Prediction, oos_signal

DEFAULT_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class SbertEncoder:
    def __init__(self, model_name=DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        self.name, self.m = model_name, SentenceTransformer(model_name)
    def encode(self, texts): return np.asarray(self.m.encode(list(texts), normalize_embeddings=True))


class TfidfEncoder:
    """Offline fallback for tests only (NOT neural). Use SbertEncoder for reported results."""
    name = "tfidf-fallback"
    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)
    def encode(self, texts):
        x = self.v.transform(list(texts)).toarray()
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class EmbeddingIntentClassifier:
    name = "embedding"

    def __init__(self, encoder=None, min_score=0.45, margin=0.03, cache_dir=".cache"):
        self.min_score, self.margin = min_score, margin
        self.texts = [(i, ex.lower().rstrip("?.")) for i, d in INTENTS.items() for ex in d["examples"]]
        self.labels = np.array([i for i, _ in self.texts])
        self.enc = encoder or SbertEncoder()
        key = hashlib.md5((self.enc.name + "|".join(t for _, t in self.texts)).encode()).hexdigest()[:10]
        f = Path(cache_dir) / f"intent_emb_{key}.npy"
        if f.exists(): self.emb = np.load(f)
        else:
            self.emb = self.enc.encode([t for _, t in self.texts])
            if self.enc.name != "tfidf-fallback": f.parent.mkdir(exist_ok=True); np.save(f, self.emb)

    def classify(self, text: str, ents: Entities | None = None) -> Prediction:
        no_f1, unsupported = oos_signal(text, ents)
        if no_f1:
            return Prediction(OOS, "no F1 signal (lexical)")
        q = (ents.masked if ents and ents.masked else text.lower().rstrip("?."))
        sims = self.emb @ self.enc.encode([q])[0]
        per = {i: float(sims[self.labels == i].max()) for i in INTENTS}
        ranked = sorted(per, key=per.get, reverse=True)
        best, second = ranked[0], ranked[1]
        sc, mg = per[best], per[best] - per[second]
        if sc < self.min_score: return Prediction(None, "score below minimum", sc, mg, per)
        if mg < self.margin: return Prediction(None, "too close to second-best intent", sc, mg, per)
        if best == OOS:
            return Prediction(OOS, "similarity + unsupported topic", sc, mg, per) if unsupported \
                else Prediction(None, "OOS by similarity alone is not accepted", sc, mg, per)
        return Prediction(best, "similarity", sc, mg, per)
