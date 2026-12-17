import datetime as dt
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE = Path(__file__).parent


@st.cache_resource
def load():
    models = BASE / "models"
    return (joblib.load(models / "late_delivery_pipeline.joblib"),
            json.loads((models / "feature_schema.json").read_text()),
            json.loads((models / "app_data.json").read_text()),
            joblib.load(models / "shap_background.joblib"))


pipeline, schema, data, background = load()
threshold = schema["threshold"]
categories = schema["categories"]
nan = float("nan")

st.set_page_config(page_title="Olist Late-Delivery Risk", page_icon="📦")
st.title("📦 Olist Late-Delivery Risk")
st.caption(f"Model: {schema['model_name']}. Historical data, conditions as of {data['as_of']}.")

st.subheader("Route and promise")
a, b = st.columns(2)
states = sorted(data["customer_state"])
seller_state = a.selectbox("Seller state", data["seller_state"],
                           index=data["seller_state"].index("SP") if "SP" in data["seller_state"] else 0)
customer_state = b.selectbox("Customer state", states, index=states.index("SP") if "SP" in states else 0)
route = data["route"].get(f"{seller_state}->{customer_state}", {})
known_km = route.get("distance_km")
distance = a.number_input("Distance (km)", 0.0, 6000.0,
                          float(round(known_km if known_km is not None else 800.0)),
                          key=f"km_{seller_state}_{customer_state}",
                          help="Pre-filled with the typical distance for this route.")
estimated_days = b.number_input("Promised delivery window (days)", 1.0, 200.0, 20.0, step=1.0)
day = a.date_input("Purchase date", dt.date.fromisoformat(data["as_of"]))
hour = b.slider("Purchase hour", 0, 23, 14)

st.subheader("Order")
a, b = st.columns(2)
category = a.selectbox("Main product category", categories["main_category"])
payment_type = b.selectbox("Payment type", categories["payment_type"], index=1)
n_items = a.number_input("Number of items", 1, 50, 1)
installments = b.number_input("Installments", 1, 24, 1)
price = a.number_input("Total price (R$)", 1.0, 100000.0, 100.0)
freight = b.number_input("Total freight (R$)", 0.0, 10000.0, 20.0)
weight = a.number_input("Total weight (g)", 1.0, 500000.0, 1000.0)
volume = b.number_input("Total volume (cm³)", 1.0, 2000000.0, 8000.0)

with st.expander("Seller history (optional)"):
    seller_kind = st.radio("Seller", ["Typical seller", "New seller", "Enter history"], horizontal=True)
    seller = dict(data["typical_seller"])
    if seller_kind == "New seller":
        seller = {k: None for k in seller}
        seller["seller_overdue_open"] = 0
    elif seller_kind == "Enter history":
        for name, value in seller.items():
            seller[name] = st.number_input(name, value=float(value or 0), format="%.3f")

with st.expander("Current network conditions (optional)"):
    st.caption("Pre-filled with the latest values in the data. A live system would refresh these daily.")
    conditions = dict(data["global"])
    conditions.update(data["customer_state"][customer_state])
    edited = st.data_editor(pd.DataFrame({"value": pd.Series(conditions, dtype=float)}),
                            key=f"cond_{customer_state}", width="stretch")
    conditions = edited["value"].to_dict()


def build_row():
    v = {k: (nan if x is None else x) for k, x in {**seller, **conditions}.items()}
    v.update(
        customer_state=customer_state, seller_state=seller_state, main_category=category,
        payment_type=payment_type, n_items=n_items, n_sellers=1, total_price=price,
        total_freight=freight, max_item_price=price / n_items, mean_item_price=price / n_items,
        total_weight_g=weight, max_weight_g=weight / n_items, total_volume_cm3=volume,
        mean_photos=schema["numeric_median"]["mean_photos"], n_payments=1,
        total_payment=price + freight, max_installments=installments, n_payment_types=1,
        estimated_days=estimated_days, distance_km=distance,
        same_state=float(customer_state == seller_state), purchase_month=day.month,
        purchase_dow=day.weekday(), purchase_hour=hour, is_weekend=float(day.weekday() >= 5),
        freight_ratio=freight / price, price_per_item=price / n_items,
        payment_minus_price_freight=0.0, customer_hist_orders=nan, customer_hist_late_rate=nan,
    )
    for name in ["route_hist_orders", "route_hist_late_rate"]:
        v[name] = route.get(name) if route.get(name) is not None else nan
    v["est_minus_hist_actual"] = estimated_days - v["seller_hist_actual_days"]
    v["est_per_1000km"] = estimated_days / (1 + distance / 1000)
    v["promise_cushion_global"] = estimated_days - v["recent_dispatch_14d"] - v["recent_transit_14d"]
    v["promise_cushion_state"] = estimated_days - v["recent_dispatch_14d"] - v["state_transit_30d"]
    for name in ["total_price", "total_freight", "total_weight_g", "total_volume_cm3", "distance_km"]:
        v["log1p_" + name] = math.log1p(max(v[name], 0))
    return pd.DataFrame([{f: v[f] for f in schema["features"]}])


if st.button("Predict late-delivery risk", type="primary"):
    row = build_row()
    score = float(pipeline.predict_proba(row)[0, 1])
    label = "Probability of late delivery" if schema["is_probability"] else "Risk score"
    st.metric(label, f"{score:.1%}" if schema["is_probability"] else f"{score:.3f}")
    if score >= threshold:
        st.warning(f"HIGH RISK (threshold {threshold:.0%}): consider expediting or warning the customer.")
    else:
        st.success(f"Below the flag threshold ({threshold:.0%}).")
    if estimated_days <= 10:
        st.info("Short promises were rare in training and were often late in the test period, "
                "so the model may understate this risk.")

    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    x = prep.transform(row)
    x = x.toarray() if hasattr(x, "toarray") else x
    explainer = shap.Explainer(lambda z: model.predict_proba(z)[:, 1], background, seed=42)
    with st.spinner("Explaining the score..."):
        values = explainer(x, silent=True).values[0]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    impact = pd.Series(values, index=names)
    top = impact.loc[impact.abs().sort_values(ascending=False).head(8).index]
    st.subheader("Main reasons for this score")
    st.bar_chart((top * 100).rename("percentage points"), horizontal=True)
    st.caption("SHAP values explain the model, not the real causes of a delay.")

with st.expander("How reliable is this?"):
    m = schema["test_metrics"]
    st.write(f"On later, unseen orders: PR-AUC {m['PR-AUC']:.3f}, precision {m['precision']:.1%}, "
             f"recall {m['recall']:.1%}. The model is weak: most flags are false alarms and most late "
             "orders are missed. Use it as a demonstration, not for operational decisions.")
