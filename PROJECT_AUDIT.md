# Requirement map (cell numbers count from 1 in the updated notebook)
"Present" means the code is there; it is not a full quality review.

| Requirement | Status | Where | Evidence / gap |
|---|---|---|---|
| Problem definition, source, licence, limitations | Present | 1-2 | Target distribution table not confirmed |
| Data understanding | Present | 3-24 | Executed |
| Leakage and ID risks | Present | 25 | Executed; no independent leakage audit |
| Before-merge cleaning and outliers | Present | 28-30 | Executed |
| Aggregation and merge | Completed | 31-32 | One row per order asserted in 38 |
| Post-merge validation, cleaning, outliers | Completed | 33-40 | 96,470 rows before and after |
| EDA and insights | Present | 41-55 | Executed; interpretations not re-checked against new run |
| Feature engineering and preprocessing | Present | 56-60 | Executed |
| Three models, baselines, tuning | Partial | 61-65 | Tuning not re-run here |
| Evaluation and error analysis | Partial | 66-72 | Stored results predate the cleaning change |
| SHAP | Partial | 73-77 | Not re-run |
| Model and schema saving | Partial | 78-79 | Not re-run; historical lookup file not seen |
| Streamlit app | Partial | 80 | Asks users to type historical statistics; needs a lookup. Not launched |
| Success criteria | Present | 81 | Stored test PR-AUC 0.0522 is below the 0.20 target |
| src/, tests/, README, DATA_PROVENANCE, requirements.txt as separate deliverables | Missing | none delivered | The notebook may generate some; unverified |
| Deployment and demo | Missing | none | No evidence |
