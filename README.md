# Late-delivery risk app
    pip install -r requirements.txt
    streamlit run app.py
Needs Python 3.12 or newer. The model files are already in `models/`.

To rebuild them: `python build_artifacts.py machine_final_codex.ipynb <folder with the Olist CSVs>`
(the geolocation file must be named `olist_geolocation_dataset.csv`).
Random Forest uses the best settings printed in the notebook instead of repeating the search.

The app assumes one seller, identical items and a single payment.
Do not rerun the notebook's app cell inside this folder: it overwrites `app.py`.
