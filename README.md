# 🎓 CAP Admission Predictor (ML from scratch + Streamlit UI)

Give your **category** and **marks (percentile)** → get every college/branch you are
Safe / Likely / Borderline / Reach for, with a chance % for each.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. It ships with the CAP Round-I 2025-26 list (`data/`).
To use your own file, upload `.xlsx` / `.csv` in the sidebar (several files = several years;
give each a year label).

## Expected columns (names are matched flexibly)
`College Code, College Name, Branch Code, Branch Name, Status, Home University,
State Level (stage), Category, Merit Number, Marks` – optional: `Seat Section`, `Year`.
Rows missing Category or Marks are dropped and reported in the *Data* tab.

## How it works
1. **Cut-off table** – closing cut-off per (college-branch, category, seat section). Multiple years →
   exponentially weighted expected cut-off.
2. **Eligibility** – your category + Open seats (optional); Home-University / Other-than-Home /
   State-level seat rules applied from your home university.
3. **Chance** – logistic probability that marks ≥ closing cut-off. The spread (σ) is **learned from
   year-to-year cut-off drift** when ≥2 years are loaded, else the sidebar slider (default ±2.5).
4. **From-scratch gradient boosting** (`cutoff_ml/gbm.py`, NumPy only: histogram splits, L2 leaves,
   row/column subsampling) estimates cut-offs for seats *not published* this round. Hold-out MAE is
   shown in the *Model quality* tab. Estimated seats are flagged and carry extra uncertainty.

## Honest limits
* One year of data has no admission outcomes to learn from, so chances are a calibrated
  heuristic, not a validated probability. Load more years to let the model learn drift.
* Low-demand seats have noisy cut-offs: the estimator beats a simple baseline but is only a hint.
* Always verify against the official CAP notifications; cut-offs change every year/round.

## Files
`app.py` UI · `cutoff_ml/data.py` cleaning/category parsing · `cutoff_ml/gbm.py` boosting ·
`cutoff_ml/model.py` cut-off table, features, chance, recommend · `tests/` · `data/` sample.
