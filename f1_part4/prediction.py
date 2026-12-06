"""
prediction.py - Part 2 (podium prediction), Milestone 3.

Loads the SAVED Milestone 1 model + preprocessing from files (no retraining), scores one row, and computes the LIVE local
SHAP explanation. Interface (contracts.py): load_predictor() -> object with .predict(row: dict) -> PredictionResult.

Files expected in the model folder (created by the save cell in the Milestone 1 notebook, unzipped from m3_models.zip):
    model_meta.json, shap_background.csv, podium_prep.py,
    rf_pipeline.joblib                         (Pipeline: Prep -> RandomForest)
    nn_model.keras + nn_prep.joblib            (Keras network + its fitted Prep)
Folder lookup: env F1_MODEL_DIR, else ./models, ./m3_models (here, one level up, or the working directory).
Model choice:  env F1_PODIUM_MODEL = RF | NN. Default = the Milestone 1 validation-best model if it is RF or NN,
               otherwise RF.
SHAP setup:    RF -> shap.Explainer(algorithm="permutation") on P(podium), Independent masker over the saved
               background rows. RF -> exact shap.TreeExplainer on the forest.
Run `python prediction.py` for a smoke test on a real row of feature_table.csv.gz.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from contracts import PredictionResult
except ImportError:
    from f1_part4.contracts import PredictionResult

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE: Dict[str, "PodiumPredictor"] = {}


# def _find_model_dir() -> str:
#     cands = [os.environ.get("F1_MODEL_DIR")]
#     for base in (_HERE, os.path.dirname(_HERE), os.getcwd()):
#         cands += [os.path.join(base, "models"), os.path.join(base, "m3_models")]
#     for c in cands:
#         if c and os.path.isfile(os.path.join(c, "model_meta.json")):
#             return c
#     raise FileNotFoundError("model_meta.json not found. Unzip m3_models.zip into ./models or set F1_MODEL_DIR.")
def _find_model_dir() -> str:
    d = os.environ.get("F1_MODEL_DIR") or os.path.join(os.path.dirname(_HERE), "models")
    if not os.path.isfile(os.path.join(d, "model_meta.json")):
        raise FileNotFoundError(f"model_meta.json not found in {d}. Put the model files in repo/models.")
    return d

def _unify(sv) -> np.ndarray:
    """Different shap versions return an array, a list [no-podium, podium] or a 3-D array: return (rows, features)."""
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    return sv[:, :, -1] if sv.ndim == 3 else sv


def _figure(values, base, data, names, title):
    import matplotlib.pyplot as plt
    try:
        import shap
        plt.figure(figsize=(7, 4.2))
        shap.plots.waterfall(shap.Explanation(values=np.asarray(values), base_values=float(base),
                                              data=np.asarray(data, dtype=float), feature_names=list(names)),
                             max_display=10, show=False)
        fig = plt.gcf()
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        return fig
    except Exception:                                           # fallback: plain bar chart of the top contributions
        plt.close("all")
        order = np.argsort(-np.abs(values))[:10][::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([names[i] for i in order], [values[i] for i in order],
                color=["#c0392b" if values[i] > 0 else "#2980b9" for i in order])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("contribution to P(podium)")
        fig.tight_layout()
        return fig


class PodiumPredictor:
    def __init__(self, model_dir: Optional[str] = None, which: Optional[str] = None):
        self.dir = model_dir or _find_model_dir()
        self.meta = json.load(open(os.path.join(self.dir, "model_meta.json"), encoding="utf-8"))
        self.feats: List[str] = list(self.meta["features"])
        self.notes: List[str] = []

        best = str(self.meta.get("best_by_val_pr_auc", ""))
        which = "RF"
        if which not in ("RF", "NN"):
            raise ValueError("F1_PODIUM_MODEL must be RF or NN")
        self.which = which
        self.threshold = float(self.meta["thresholds"][f"{which} tuned"])

        # pickles store only the NAME of the Prep class: make it importable and visible as __main__.Prep
        if self.dir not in sys.path:
            sys.path.insert(0, self.dir)
        try:
            import __main__
            from podium_prep import Prep
            __main__.Prep = Prep
        except ImportError as exc:
            raise ImportError("podium_prep.py (the Prep class from the Milestone 1 notebook) must be in the model "
                              "folder or on the path") from exc

        import joblib
        import shap
        self._shap = shap
        want = self.meta.get("versions", {}).get("sklearn")
        import sklearn
        if want and want != sklearn.__version__:
            self.notes.append(f"scikit-learn {sklearn.__version__} differs from the training version {want}")

        if which == "RF":
            self.model = joblib.load(os.path.join(self.dir, "rf_pipeline.joblib"))
            self.prep, clf = self.model.named_steps["prep"], self.model.named_steps["clf"]
            self.names = list(self.prep.names_)
            self.explainer = shap.TreeExplainer(clf)
            self.explainer_name = "SHAP TreeExplainer (exact, probability scale)"
        else:
            from tensorflow import keras
            self.nn = keras.models.load_model(os.path.join(self.dir, "nn_model.keras"))
            self.nn_prep = joblib.load(os.path.join(self.dir, "nn_prep.joblib"))
            bg = pd.read_csv(os.path.join(self.dir, "shap_background.csv"))[self.feats]
            self.names = list(self.feats)
            self.explainer = shap.Explainer(self._nn_proba, shap.maskers.Independent(bg, max_samples=100),
                                            algorithm="permutation")
            self.explainer_name = "SHAP permutation explainer (Milestone 1 setup, probability scale)"

    # ---- scoring helpers -------------------------------------------------------------------------------------
    def _nn_proba(self, d) -> np.ndarray:
        X = pd.DataFrame(d, columns=self.feats)
        return self.nn.predict(self.nn_prep.transform(X).astype("float32"), verbose=0).ravel()

    def _frame(self, row: Dict[str, Any]) -> pd.DataFrame:
        return pd.DataFrame([{c: pd.to_numeric(row.get(c), errors="coerce") for c in self.feats}],
                            columns=self.feats).astype(float)

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1] if self.which == "RF" else self._nn_proba(X)

    # ---- main entry --------------------------------------------------------------------------------------------
    def predict(self, row: Dict[str, Any]) -> PredictionResult:
        X = self._frame(row)
        p = float(self.proba(X)[0])
        notes = list(self.notes)
        missing = [c for c in self.feats if pd.isna(X[c].iloc[0])]
        if missing:
            notes.append(f"{len(missing)} of {len(self.feats)} features unknown (filled by the model's training median)")

        if self.which == "RF":
            Z = self.prep.transform(X)
            vals = _unify(self.explainer.shap_values(Z))[0]
            ev = np.atleast_1d(self.explainer.expected_value)
            base, data = float(ev[-1]), np.asarray(Z)[0]
        else:
            e = self.explainer(X)
            vals, base, data = np.asarray(e.values)[0], float(np.mean(e.base_values)), X.iloc[0].values

        err = abs(base + float(np.sum(vals)) - p)
        if err > 0.02:
            notes.append(f"SHAP additivity error {err:.3f}")
        order = np.argsort(-np.abs(vals))
        contributions = {self.names[i]: float(vals[i]) for i in order}
        title = f"Local SHAP - P(podium) = {p:.2f} (base {base:.2f}), model {self.which}"
        return PredictionResult(probability=p, label="podium" if p >= self.threshold else "not podium",
                                threshold=self.threshold, contributions=contributions, base_value=base,
                                explainer=self.explainer_name, figure=_figure(vals, base, data, self.names, title),
                                notes=notes)


def load_predictor() -> PodiumPredictor:
    """Cached: the model and explainer are loaded once per process."""
    key = f"{os.environ.get('F1_MODEL_DIR', '')}|{os.environ.get('F1_PODIUM_MODEL', '')}"
    if key not in _CACHE:
        _CACHE[key] = PodiumPredictor()
    return _CACHE[key]


if __name__ == "__main__":
    pr = load_predictor()
    ft = pd.read_csv(os.path.join(pr.dir, "feature_table.csv.gz"))
    row = ft.dropna(subset=["grid_clean"]).iloc[-1].to_dict()
    res = pr.predict(row)
    print(f"model {pr.which} | threshold {res.threshold:.3f} | P(podium) = {res.probability:.3f} -> {res.label}")
    for k, v in list(res.contributions.items())[:6]:
        print(f"  {k:28s} {v:+.3f}")
    print("notes:", res.notes)
    res.figure.savefig("smoke_shap.png", dpi=120, bbox_inches="tight")
    print("saved smoke_shap.png")
