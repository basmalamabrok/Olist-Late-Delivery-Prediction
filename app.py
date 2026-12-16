import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", APP_DIR / "models"))
PIPELINE_PATH = MODEL_DIR / "late_delivery_pipeline.joblib"
SCHEMA_PATH = MODEL_DIR / "feature_schema.json"
SHAP_BACKGROUND_PATH = MODEL_DIR / "shap_background.joblib"

st.set_page_config(page_title="Olist | Delivery Risk", page_icon="📦", layout="wide")
st.markdown("""<style>.block-container{max-width:1180px;padding-top:2rem;padding-bottom:3rem}div[data-testid="stMetric"]{background:#f5f8fc;border:1px solid #e7edf5;border-radius:14px;padding:16px 20px}</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    if not PIPELINE_PATH.exists() or not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Expected late_delivery_pipeline.joblib and "
            f"feature_schema.json inside: {MODEL_DIR}"
        )
    pipeline = joblib.load(PIPELINE_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    background = joblib.load(SHAP_BACKGROUND_PATH) if SHAP_BACKGROUND_PATH.exists() else None
    return pipeline, schema, background

try:
    pipeline, schema, background = load_artifacts()
except Exception as exc:
    st.title("📦 Olist Delivery Risk")
    st.error(str(exc))
    st.info(
        "Run the notebook training and save cells first. Put the generated models folder "
        "next to this app, or set MODEL_DIR to its location."
    )
    st.stop()

st.title("📦 Olist Delivery Risk")
st.caption(
    f"Model: {schema.get('model_name', 'trained model')} · "
    "Estimate late-delivery risk using information available at purchase time."
)

NUMERIC = schema["numeric_features"]
CATEGORICAL = schema["categorical_features"]
FEATURES = schema["features"]
DERIVED = {
    "same_state", "is_weekend", "freight_ratio", "price_per_item",
    "payment_minus_price_freight", "est_minus_hist_actual", "est_per_1000km",
    "log1p_total_price", "log1p_total_freight", "log1p_total_weight_g",
    "log1p_total_volume_cm3", "log1p_distance_km",
}
RANGES = {
    "estimated_days": (1, 90), "distance_km": (0, 6000),
    "n_items": (1, 50), "n_sellers": (1, 20),
    "total_price": (0, 100000), "total_freight": (0, 10000),
    "purchase_month": (1, 12), "purchase_dow": (0, 6),
    "purchase_hour": (0, 23), "total_payment": (0, 110000),
    "seller_hist_late_rate": (0, 1), "customer_hist_late_rate": (0, 1),
}


def add_derived(values):
    v = dict(values)
    v["same_state"] = float(v["customer_state"] == v["seller_state"])
    v["is_weekend"] = float(v["purchase_dow"] >= 5)
    v["freight_ratio"] = v["total_freight"] / v["total_price"] if v["total_price"] else np.nan
    v["price_per_item"] = v["total_price"] / max(v["n_items"], 1)
    v["payment_minus_price_freight"] = v["total_payment"] - v["total_price"] - v["total_freight"]
    v["est_minus_hist_actual"] = v["estimated_days"] - v["seller_hist_actual_days"]
    v["est_per_1000km"] = v["estimated_days"] / (1 + v["distance_km"] / 1000)
    for col in ["total_price", "total_freight", "total_weight_g", "total_volume_cm3", "distance_km"]:
        v[f"log1p_{col}"] = math.log1p(max(float(v[col]), 0))
    return v



median = schema["numeric_median"]
mode = schema["categorical_mode"]
cat_values = schema["categories"]

LABELS = {
    "n_items":"Number of items", "n_sellers":"Number of sellers", "total_price":"Order value (R$)",
    "total_freight":"Shipping cost (R$)", "max_item_price":"Most expensive item (R$)",
    "mean_item_price":"Average item price (R$)", "total_payment":"Total payment (R$)",
    "n_payments":"Number of payments", "max_installments":"Payment installments",
    "n_payment_types":"Payment methods", "total_weight_g":"Total product weight (g)",
    "max_weight_g":"Heaviest item (g)", "total_volume_cm3":"Total product volume (cm³)",
    "mean_photos":"Average product photos", "shipping_limit_days_min":"Earliest shipping limit (days)",
    "shipping_limit_days_max":"Latest shipping limit (days)", "estimated_days":"Promised delivery window (days)",
    "distance_km":"Seller-to-customer distance (km)", "purchase_month":"Purchase month",
    "purchase_dow":"Day of week (0 = Monday, 6 = Sunday)", "purchase_hour":"Purchase hour (0–23)",
    "customer_state":"Customer state", "seller_state":"Seller state", "main_category":"Main product category",
    "payment_type":"Payment method", "seller_hist_orders":"Seller's previous delivered orders",
    "seller_hist_late_rate":"Seller's previous late-delivery rate",
    "seller_hist_dispatch_days":"Seller's previous dispatch time (days)",
    "seller_hist_actual_days":"Seller's previous delivery time (days)",
    "seller_hist_slack_days":"Seller's previous delivery-window difference (days)",
    "customer_hist_orders":"Customer's previous delivered orders",
    "customer_hist_late_rate":"Customer's previous late-delivery rate",
    "route_hist_orders":"Previous orders on this route", "route_hist_late_rate":"Previous late-delivery rate on this route",
    "custstate_hist_late_rate":"Previous late-delivery rate in customer state",
}


def safe_default(feature):
    try:
        value = float(median.get(feature, 0.0))
        if not math.isfinite(value): value = 0.0
    except (TypeError, ValueError):
        value = 0.0
    bounds = RANGES.get(feature)
    if bounds: value = min(max(value, bounds[0]), bounds[1])
    return value


st.subheader("Order details")
st.caption("Edit any field below. The prediction refreshes automatically when an input changes.")
st.info("Historical fields start with typical training-set values. Replace them with real history when available.", icon="ℹ️")
values = {}
sections = {
    "Order and payment":["n_items","n_sellers","total_price","total_freight","max_item_price","mean_item_price","total_payment","n_payments","max_installments","n_payment_types"],
    "Product and shipping":["total_weight_g","max_weight_g","total_volume_cm3","mean_photos","shipping_limit_days_min","shipping_limit_days_max","estimated_days","distance_km"],
    "Purchase timing":["purchase_month","purchase_dow","purchase_hour"],
    "Historical context":[c for c in NUMERIC if "hist" in c],
}
entered = set()
for section, fields in sections.items():
    fields = [f for f in fields if f in NUMERIC and f not in DERIVED]
    if fields:
        with st.container(border=True):
            st.markdown(f"#### {section}")
            cols = st.columns(2)
            for idx, feat in enumerate(fields):
                integer = feat in {"n_items","n_sellers","purchase_month","purchase_dow","purchase_hour","seller_hist_orders","customer_hist_orders","route_hist_orders"}
                lo, hi = RANGES.get(feat, (None,None))
                values[feat] = cols[idx % 2].number_input(
                    LABELS.get(feat, feat.replace("_"," ").title()), value=safe_default(feat),
                    min_value=float(lo) if lo is not None else None,
                    max_value=float(hi) if hi is not None else None,
                    step=1.0 if integer else 0.1, format="%.0f" if integer else "%.2f", key=f"num_{feat}"
                )
                entered.add(feat)

remaining = [c for c in NUMERIC if c not in entered and c not in DERIVED]
if remaining:
    with st.expander("Additional numeric features"):
        cols = st.columns(2)
        for idx, feat in enumerate(remaining):
            values[feat] = cols[idx % 2].number_input(LABELS.get(feat, feat.replace("_"," ").title()), value=safe_default(feat), format="%.2f", key=f"extra_{feat}")

with st.container(border=True):
    st.markdown("#### Location and product details")
    cols = st.columns(2)
    for idx, feat in enumerate(CATEGORICAL):
        options = list(cat_values.get(feat, []))
        if "unknown" not in options: options.append("unknown")
        default = mode.get(feat, options[0] if options else "unknown")
        if default not in options: options.insert(0, default)
        values[feat] = cols[idx % 2].selectbox(LABELS.get(feat, feat.replace("_"," ").title()), options, index=options.index(default), key=f"cat_{feat}")

try:
    full_values = add_derived(values)
    missing = [f for f in FEATURES if f not in full_values]
    if missing: raise ValueError(f"Missing model inputs: {missing}")
    row = pd.DataFrame([{f: full_values[f] for f in FEATURES}], columns=FEATURES)
    score = float(pipeline.predict_proba(row)[0, 1])
    threshold = float(schema.get("threshold", 0.5))
    result_label = "Risk score" if not schema.get("is_probability", False) else "Estimated late-delivery probability"
    st.markdown("### Prediction")
    col1, col2 = st.columns(2)
    col1.metric(result_label, f"{score:.3f}")
    col2.metric("Alert threshold", f"{threshold:.3f}")
    if score >= threshold:
        st.warning("Higher risk than the selected threshold. Consider reviewing this order for early action.")
    else:
        st.success("Below the alert threshold selected during validation.")

    with st.expander("Why did the model make this prediction?", expanded=True):
        if background is None:
            st.info("SHAP background file is missing. Re-run the notebook's SHAP and save cells to enable explanations.")
        else:
            try:
                import shap
                prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
                transformed = prep.transform(row)
                if hasattr(transformed, "toarray"): transformed = transformed.toarray()
                explanation = shap.Explainer(model, background)(transformed)
                vals = np.asarray(explanation.values)
                vals = vals[0, :, 1] if vals.ndim == 3 else vals[0]
                reasons = pd.Series(vals, index=prep.get_feature_names_out())
                top = reasons.reindex(reasons.abs().sort_values(ascending=False).head(10).index)
                st.bar_chart(top.sort_values())
                st.caption("Positive SHAP values push the score higher; negative values push it lower. This explains model behavior, not causation.")
            except Exception as exc:
                st.warning(f"SHAP explanation could not be displayed: {exc}")
except Exception as exc:
    st.error(f"Prediction failed. Check that the input schema matches the saved model. Details: {exc}")

