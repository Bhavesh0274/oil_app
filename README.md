# 🫒 Edible Oil Adulteration Detector

Two spectroscopy + ML models in one Streamlit app:

1. **Olive Oil (NIR)** — binary classifier: authentic (EVOO ≥ 85%) vs adulterated.
2. **Groundnut Oil (ATR-MIR)** — 4-level palm-oil discriminator (0 / 6.25 / 25 / 50%).

Both retrain from the bundled datasets on startup (cached), so there's no pickle /
scikit-learn version drift. Each model's **honest validation limits** are shown in the UI.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free, ~2 min)
1. Push this folder to a GitHub repo (e.g. `oil-adulteration-app`):
   ```bash
   git init && git add . && git commit -m "oil adulteration streamlit app"
   git branch -M main
   git remote add origin https://github.com/Bhavesh0274/oil-adulteration-app.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io → **New app** → pick the repo/branch → main file `app.py` → **Deploy**.
3. Done — you get a public `*.streamlit.app` URL.

## Layout
```
oil_app/
├── app.py            # Streamlit UI
├── oil_models.py     # model logic (no Streamlit; unit-testable)
├── requirements.txt
├── data/
│   ├── OliveOil_NIR_Dataset.xlsx
│   └── Groundnut_Oil_Adulteration_ATR-MIR.csv
└── README.md
```

## Honest scope (defensible in interviews)
- **Olive:** 48 samples, 1 pure → 85% threshold is a documented choice; CV AUC ≈ 0.83; errors cluster in the ±5% grey zone.
- **Groundnut:** only 4 physical blends scanned 40× → random-CV R² ≈ 0.98 is replicate leakage; honest leave-one-concentration-out R² ≈ −57, so it's served as a *discriminator*, not a continuous quantifier.
