"""
Edible Oil Adulteration Detector — Streamlit app
================================================
Two NIR/MIR spectroscopy models:
  1. Olive Oil (NIR)      — binary: authentic (EVOO>=85%) vs adulterated
  2. Groundnut Oil (ATR-MIR) — 4-level palm-oil discriminator (0/6.25/25/50%)

Both trained on load (cached). Honest scope notes are shown in the UI so the app
never over-claims what the underlying data can support.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import oil_models as M

HERE = os.path.dirname(os.path.abspath(__file__))
OLIVE_PATH = os.path.join(HERE, "data", "OliveOil_NIR_Dataset.xlsx")
GNUT_PATH  = os.path.join(HERE, "data", "Groundnut_Oil_Adulteration_ATR-MIR.csv")

GREEN, RED, BLUE, AMBER = "#2a9d5a", "#c0392b", "#2274a5", "#e08e0b"

st.set_page_config(page_title="Oil Adulteration Detector", page_icon="🫒", layout="wide")


# --------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner=False)
def get_olive():
    df, X, wl, evoo, names = M.load_olive(OLIVE_PATH)
    model = M.train_olive(X, evoo)
    return df, X, wl, evoo, names, model


@st.cache_resource(show_spinner=False)
def get_groundnut():
    df, X, wn, y = M.load_groundnut(GNUT_PATH)
    model = M.train_groundnut(X, y)
    return df, X, wn, y, model


def spectrum_plot(wl, x, overlays, xlabel, title):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for arr, lab, c in overlays:
        ax.plot(wl, arr, color=c, lw=1.5, alpha=.55, label=lab)
    ax.plot(wl, M.snv(np.asarray(x).reshape(1, -1))[0], color="black", lw=2.2, label="your sample")
    ax.set_xlabel(xlabel); ax.set_ylabel("SNV signal"); ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------- header
st.title("🫒 Edible Oil Adulteration Detector")
st.caption("NIR / ATR-MIR spectroscopy + machine learning. Built on real lab datasets — "
           "with the honest limits of each dataset shown, not hidden.")

tab_olive, tab_gnut, tab_about = st.tabs(
    ["Olive Oil · NIR", "Groundnut Oil · ATR-MIR", "About / methodology"])

# =============================================================== OLIVE OIL
with tab_olive:
    df, X, wl, evoo, names, model = get_olive()
    m = M.OLIVE_METRICS
    st.subheader("Olive oil — authentic vs adulterated")
    st.write("Predicts whether an olive-oil sample is **authentic (≥85% extra-virgin) "
             "or adulterated (<85%)** from its 124-band NIR spectrum (908–1670 nm).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CV accuracy", f"{m['cv_accuracy']:.0%}")
    c2.metric("CV F1", f"{m['cv_f1']:.2f}")
    c3.metric("CV ROC-AUC", f"{m['cv_auc']:.2f}")
    c4.metric("Clear-case acc", f"{m['clear_case_acc']:.0%}")

    mode = st.radio("Input", ["Try a dataset sample", "Upload a spectrum (CSV)"],
                    horizontal=True, key="olive_mode")

    x_in, ctx = None, ""
    if mode == "Try a dataset sample":
        idx = st.selectbox("Pick a sample", range(len(names)),
                           format_func=lambda i: f"{names[i]}  (true EVOO = {evoo[i]:.0f}%)")
        x_in = X[idx]
        ctx = f"True EVOO content: **{evoo[idx]:.0f}%** → truly " \
              f"{'authentic' if evoo[idx] >= 85 else 'adulterated'}"
    else:
        up = st.file_uploader("CSV with 124 numeric NIR values per row", type="csv", key="olive_up")
        if up is not None:
            u = pd.read_csv(up)
            num = u.select_dtypes("number")
            if num.shape[1] >= 124:
                x_in = num.iloc[0, -124:].to_numpy(float)
                st.success(f"Read {num.shape[1]} numeric columns; using the last 124 as the spectrum.")
            else:
                st.error(f"Need ≥124 numeric columns, got {num.shape[1]}.")

    if x_in is not None and st.button("Predict", key="olive_btn", type="primary"):
        label, p = M.predict_olive(model, x_in)
        col = RED if label == "Adulterated" else GREEN
        st.markdown(f"### Prediction: <span style='color:{col}'>**{label}**</span>",
                    unsafe_allow_html=True)
        st.progress(p, text=f"P(adulterated) = {p:.2f}")
        if ctx:
            st.caption(ctx)
        if 0.4 <= p <= 0.6:
            st.warning("⚠️ This sample sits in the **grey zone** near the 85% boundary, where "
                       f"the model is genuinely uncertain (grey-zone accuracy ≈ {m['grey_zone_acc']:.0%}). "
                       "Treat as inconclusive.")
        ov = [(M.snv(X[evoo >= 85]).mean(0), "authentic mean", GREEN),
              (M.snv(X[evoo < 85]).mean(0), "adulterated mean", RED)]
        st.pyplot(spectrum_plot(wl, x_in, ov, "Wavelength (nm)", "Your NIR spectrum vs class means"))

# =============================================================== GROUNDNUT
with tab_gnut:
    df, X, wn, y, model = get_groundnut()
    gm = M.GNUT_METRICS
    st.subheader("Groundnut oil — palm-oil level discriminator")
    st.write("Identifies the **palm-oil adulteration level (0 / 6.25 / 25 / 50%)** from a "
             "128-band ATR-MIR spectrum (5.5–10.9 µm).")
    st.info("**Scope note (important):** the source data has only 4 physical blends, each scanned "
            "40×. This model reliably *recognizes those blends*, but it is **not** a validated "
            "continuous % quantifier — an honest leave-one-concentration-out test gave R² ≈ "
            f"{gm['loco_r2']:.0f}. See the About tab.")

    mode = st.radio("Input", ["Try a dataset sample", "Upload a spectrum (CSV)"],
                    horizontal=True, key="gnut_mode")

    x_in, ctx = None, ""
    if mode == "Try a dataset sample":
        idx = st.selectbox("Pick a sample", range(len(y)),
                           format_func=lambda i: f"row {i}  (true = {y[i]}% palm oil)")
        x_in = X[idx]
        ctx = f"True adulteration: **{y[idx]}% palm oil**"
    else:
        up = st.file_uploader("CSV with 128 numeric ATR-MIR values per row", type="csv", key="gnut_up")
        if up is not None:
            u = pd.read_csv(up)
            num = u.select_dtypes("number")
            if num.shape[1] >= 128:
                x_in = num.iloc[0, -128:].to_numpy(float)
                st.success(f"Read {num.shape[1]} numeric columns; using the last 128 as the spectrum.")
            else:
                st.error(f"Need ≥128 numeric columns, got {num.shape[1]}.")

    if x_in is not None and st.button("Predict", key="gnut_btn", type="primary"):
        cls, conf, dist = M.predict_groundnut(model, x_in)
        st.markdown(f"### Predicted level: <span style='color:{BLUE}'>**{cls} palm oil**</span>",
                    unsafe_allow_html=True)
        st.progress(conf, text=f"confidence = {conf:.2f}")
        if ctx:
            st.caption(ctx)
        st.write("Class probabilities:")
        st.bar_chart(pd.Series(dist).rename("probability"))
        cols = {0.0: GREEN, 6.25: AMBER, 25.0: BLUE, 50.0: RED}
        ov = [(M.snv(X[y == lv]).mean(0), f"{lv}% mean", c) for lv, c in cols.items()]
        st.pyplot(spectrum_plot(wn, x_in, ov, "Wavelength (µm)", "Your ATR-MIR spectrum vs level means"))

# =============================================================== ABOUT
with tab_about:
    st.subheader("How these models were built — and their honest limits")
    st.markdown("""
**Shared method.** Both use the chemometrics-standard pipeline for spectral data:
**SNV** scatter-correction (row-wise, leakage-free) → dimensionality reduction / regularization →
a linear or ensemble model. All metrics come from cross-validation, because both datasets are small.

**Olive oil (NIR).** 48 samples × 124 wavelengths. Only one pure sample exists, so a literal
"pure vs adulterated" split is degenerate (always-say-adulterated ≈ 97.9%). We set a documented
**85% EVOO** decision boundary. Model = SNV → PCA(12) → L2 logistic regression. Honest CV:
accuracy ≈ 0.75, F1 ≈ 0.77, ROC-AUC ≈ 0.83. Errors concentrate in the ±5% grey zone around the
threshold — where a human chemist would also hesitate.

**Groundnut oil (ATR-MIR).** 160 spectra, but only **4 physical blends** scanned 40× each
(within-level scan correlation ≈ 0.9999). Random cross-validation reports R² ≈ 0.98 for %
prediction — but that is *replicate leakage*: the model recognizes blends it has already
memorized. A **leave-one-concentration-out** test (predict a blend never seen in training)
gives **R² ≈ −57**. So the data cannot support a validated continuous quantifier; it supports a
4-level *discriminator*, which is what this app serves.

**What a real % quantifier would need.** Many *independently prepared* blends across a fine
concentration grid (e.g. 0–50% in small steps, several batches each) with a blend-ID column for
`GroupKFold`. A synthetic grid built from pure-endpoint spectra (linear mixing + Monte-Carlo
noise) is a legitimate way to create that continuous training signal.
""")
    st.caption("Models retrain from the bundled datasets on startup — fully reproducible, "
               "no pickle/version drift.")
