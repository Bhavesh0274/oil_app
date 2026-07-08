"""Pure model logic (no Streamlit) so it can be tested and reused.

Both saved pipelines rely on a module-level `snv`; defining it here (and keeping
the class in scope) makes model loading/rebuilding deterministic.
"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RNG = 42
OLIVE_THRESH = 85.0
GNUT_MAP = {"pure": 0.0, "6.25% adulteration": 6.25,
            "25% adulteration": 25.0, "50% adulteration": 50.0}
GNUT_LEVELS = [0.0, 6.25, 25.0, 50.0]

# ---- known honest metrics (computed during analysis) shown as context in the UI
OLIVE_METRICS = {"cv_accuracy": 0.75, "cv_f1": 0.775, "cv_auc": 0.83,
                 "grey_zone_acc": 0.64, "clear_case_acc": 0.83}
GNUT_METRICS = {"random_cv_acc": 1.00, "loco_r2": -57.0}


def snv(A):
    """Standard Normal Variate — row-wise scatter correction (leakage-free)."""
    A = np.asarray(A, float)
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-8)


SNV = FunctionTransformer(snv)


class PLSDA(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components=6):
        self.n_components = n_components
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.pls_ = PLSRegression(self.n_components).fit(X, y.astype(float)); return self
    def decision_function(self, X):
        return self.pls_.predict(X).ravel()
    def predict(self, X):
        return (self.decision_function(X) >= 0.5).astype(int)
    def predict_proba(self, X):
        s = np.clip(self.decision_function(X), 0, 1)
        return np.column_stack([1 - s, s])


# ----------------------------------------------------------------- Olive Oil (NIR)
def load_olive(path):
    df = pd.read_excel(path, sheet_name="Libro1", header=1)
    wl = [c for c in df.columns if isinstance(c, (int, float))]
    X = df[wl].to_numpy(float)
    evoo = df["% EVOO"].to_numpy(float)
    names = df.iloc[:, 0].astype(str).to_numpy()
    return df, X, np.array([float(c) for c in wl]), evoo, names


def train_olive(X, evoo):
    y = (evoo < OLIVE_THRESH).astype(int)          # 1 = adulterated
    pipe = Pipeline([("snv", SNV), ("sc", StandardScaler()),
                     ("pca", PCA(12, random_state=RNG)),
                     ("clf", LogisticRegression(C=1.0, max_iter=5000))])
    pipe.fit(X, y)
    return pipe


def predict_olive(pipe, x_row):
    x = np.asarray(x_row, float).reshape(1, -1)
    p = float(pipe.predict_proba(x)[0, 1])
    return ("Adulterated" if p >= 0.5 else "Authentic"), p


# ----------------------------------------------------------------- Groundnut (ATR-MIR)
def load_groundnut(path):
    df = pd.read_csv(path)
    spec = df.columns[1:-1]
    X = df[spec].to_numpy(float)
    y = df["target"].map(GNUT_MAP).to_numpy(float)
    return df, X, np.array([float(c) for c in spec]), y


def train_groundnut(X, y):
    ycat = np.array([f"{v}%" for v in y])
    pipe = Pipeline([("snv", SNV), ("sc", StandardScaler()),
                     ("rf", RandomForestClassifier(400, random_state=RNG))])
    pipe.fit(X, ycat)
    return pipe


def predict_groundnut(pipe, x_row):
    x = np.asarray(x_row, float).reshape(1, -1)
    proba = pipe.predict_proba(x)[0]
    classes = pipe.named_steps["rf"].classes_
    i = int(np.argmax(proba))
    return classes[i], float(proba[i]), dict(zip(classes, proba.round(3)))
