"""Five detectors + weighted ensemble + 0-100 risk score."""
import itertools
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from .features import FEATURE_COLUMNS

MODEL_NAMES = ["Isolation Forest", "Local Outlier Factor", "One-Class SVM", "Autoencoder", "Robust Z-Score"]
SHORT = ["iforest", "lof", "ocsvm", "autoenc", "robustz"]
NAME_OF = dict(zip(SHORT, MODEL_NAMES))
PROBS = 1 - np.logspace(0, -3.7, 300)
LOF_COLS = [i for i, c in enumerate(FEATURE_COLUMNS) if c not in ("is_weekend", "is_guest", "rare_category_payment", "amount_log")]
ROBUST_COLS = [FEATURE_COLUMNS.index(c) for c in ["peer_amount_robust_z", "customer_amount_ratio", "quantity",
                                                  "hour_rarity", "velocity_1h", "category_payment_rarity"]]
RISK_DEPTH_FULL = 3.5      # tail depth that maps to risk 100 (3.5 ~ top 0.03% of normal behaviour)


def fit_depth(sc):
    q = np.quantile(sc, PROBS)
    q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12
    return {"q": q, "d": -np.log10(1 - PROBS), "spread": max(q[-1] - np.quantile(sc, .99), 1e-9)}


def depth(T, s):
    """Score -> tail depth. 2.0 = as unusual as the top 1% of normal, 3.0 = top 0.1%."""
    return np.interp(s, T["q"], T["d"]) + np.log10(1 + np.maximum(s - T["q"][-1], 0) / T["spread"])


class ModelSuite:
    def __init__(self, contamination=.01, seed=42):
        self.contamination, self.seed = contamination, seed
        self.w = np.full(5, .2)

    def _lof_view(self, Z):
        return Z[:, LOF_COLS] + np.random.default_rng(0).normal(0, .05, (len(Z), len(LOF_COLS)))

    def fit(self, Z):
        rng = np.random.default_rng(self.seed); n = len(Z); perm = rng.permutation(n)
        n_fit = max(min(int(n * .6), 100_000), min(n, 300))
        fit_i = perm[:n_fit]; cal_i = perm[n_fit:n_fit + 30_000]
        if len(cal_i) < 200:
            cal_i = perm[:min(n, 30_000)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.iforest = IsolationForest(n_estimators=200, max_samples=min(512, n_fit), contamination=self.contamination,
                                           random_state=self.seed, n_jobs=1).fit(Z[fit_i])
            lo = fit_i[:min(n_fit, 15_000)]
            self.lof = LocalOutlierFactor(n_neighbors=max(5, min(35, len(lo) - 1)), novelty=True, n_jobs=1).fit(self._lof_view(Z[lo]))
            self.ocsvm = make_pipeline(Nystroem(gamma=.05, n_components=min(150, n_fit), random_state=self.seed),
                                       SGDOneClassSVM(nu=.02, random_state=self.seed, tol=1e-4)).fit(Z[fit_i])
            ae_i = fit_i[:min(n_fit, 30_000)]
            Zc = np.clip(Z[ae_i], -8, 8)
            self.ae = MLPRegressor(hidden_layer_sizes=(16, 6, 16), max_iter=60, random_state=self.seed, tol=1e-4).fit(Zc, Zc)
        raw = self.raw_scores(Z[cal_i])
        self.tf = {m: fit_depth(raw[m]) for m in SHORT}
        self.D_cal = np.column_stack([depth(self.tf[m], raw[m]) for m in SHORT])
        self.set_weights(self.w)
        return self

    def raw_scores(self, Z):
        Zc = np.clip(Z, -8, 8)
        return {"iforest": -self.iforest.score_samples(Z),
                "lof": -self.lof.score_samples(self._lof_view(Z)),
                "ocsvm": -self.ocsvm.decision_function(Z),
                "autoenc": ((self.ae.predict(Zc) - Zc) ** 2).mean(1),
                "robustz": np.abs(Z[:, ROBUST_COLS]).max(1)}

    def depth_matrix(self, Z):
        raw = self.raw_scores(Z)
        return np.column_stack([depth(self.tf[m], raw[m]) for m in SHORT])

    def set_weights(self, w):
        w = np.asarray(w, float); self.w = w / w.sum()
        self.rtf = fit_depth(self.D_cal @ self.w)

    def predict(self, Z):
        D = self.depth_matrix(Z)
        ens = D @ self.w
        risk = np.clip(100 * depth(self.rtf, ens) / RISK_DEPTH_FULL, 0, 100)
        out = pd.DataFrame(D, columns=["depth_" + m for m in SHORT])
        out["ensemble_score"] = ens
        out["risk_score"] = np.round(risk, 1)
        out["models_flagged"] = (D >= 2).sum(1)
        return out

    def tune_weights(self, D, y):
        """Pick ensemble weights on a small labelled sample by average precision (every model keeps weight >= 0.1)."""
        best = None
        for k in itertools.product(range(1, 7), repeat=5):
            if sum(k) != 10:
                continue
            w = np.array(k) / 10
            ap = average_precision_score(y, D @ w)
            if best is None or ap > best[0] + 1e-9:
                best = (ap, w)
        self.set_weights(best[1])
        return dict(zip(SHORT, [float(x) for x in best[1]])), float(best[0])
