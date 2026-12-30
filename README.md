# 🏎️ 2027 British Grand Prix (Silverstone) Predictor

An interactive machine learning web application built with **XGBoost**, **Plotly**, and **Streamlit** to predict win probabilities for the **2027 F1 British Grand Prix at Silverstone**.

Because FastF1 isn't used in this setup, historical race data is pulled directly from the **Jolpica F1 API** (community successor to Ergast).

---

##  Features

* **Win Probability Forecast:** Predicts each driver's win likelihood (%) using an XGBoost classifier trained on recent F1 seasons (2022–2026).
* **Interactive Grid Simulator:** Use sidebar sliders to simulate hypothetical 2027 qualifying grid positions and watch win probabilities update in real time.
* **Interactive Visualizations:** Dynamic Plotly bar charts and grid-vs-probability scatter plots.
* **Racer Profiles & Track History:** Inspect any driver's dataset wins, total points, and historical finishing positions specifically at Silverstone.

---

##  Project Structure

```text
f1-silverstone-2027-predictor/
├── app.py                   # Interactive Streamlit dashboard
├── data_fetch.py            # Fetches F1 race results via Jolpica API
├── GPtrain_model.py         # Feature engineering & XGBoost model training
├── requirements.txt         # Python dependencies
├── data/
│   ├── f1_historical.csv    # Raw historical race results (2022–2026)
│   └── f1_processed.csv     # Processed dataset with engineered features
└── models/
    └── silverstone_xgb.pkl  # Saved XGBoost model artifact
