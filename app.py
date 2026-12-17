import json
from datetime import date, time, timedelta
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap, streamlit as st

M = Path(__file__).parent / "models"
st.set_page_config(page_title="Olist late-delivery risk", page_icon="📦")

@st.cache_resource
def load():
    h = pd.read_csv(M / "history.csv.gz", parse_dates=["order_delivered_customer_date"])
    return (json.loads((M / "schema.json").read_text()), joblib.load(M / "pipeline.joblib"),
            joblib.load(M / "background.joblib"), h,
            pd.read_csv(M / "sellers.csv").set_index("seller_id"),
            pd.read_csv(M / "zips.csv").set_index("zip"))

schema, model, background, history, sellers, zips = load()
cats, med = schema["categories"], schema["medians"]

def km(a, b, c, d):
    a, b, c, d = np.radians([a, b, c, d])
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return float(12742 * np.arcsin(np.sqrt(x)))

st.title("Will this order arrive late?")
st.caption("Enter an order as it looks at purchase time. Seller, route and customer history are looked up for you.")
t = schema["test"]
st.warning(f"Demonstration only. On the newest unseen orders the model is barely better than chance "
           f"(PR-AUC {t['PR-AUC']:.3f} against {schema['prevalence']:.3f} for random ranking).")

counts = history.main_seller_id.value_counts()
last = date.fromisoformat(schema["last_purchase"])
with st.form("order"):
    a, b = st.columns(2)
    sid = a.selectbox("Seller", counts.index,
                      format_func=lambda s: f"{s[:8]} ({sellers.seller_state.get(s, '?')}, {counts[s]} orders)")
    prefix = b.number_input("Customer zip prefix (first 5 digits)", 1000, 99999, 22041)
    bought = a.date_input("Purchase date", last)
    promised = b.date_input("Promised delivery date", last + timedelta(days=20))
    hour = a.slider("Purchase hour", 0, 23, 14)
    ship_days = b.number_input("Days the seller has to ship", 0.0, 60.0,
                               round(med["shipping_limit_days_max"], 1))
    category = a.selectbox("Product category", cats["main_category"])
    payment = b.selectbox("Payment type", cats["payment_type"])
    qty = a.number_input("Number of items", 1, 20, 1)
    installments = b.number_input("Installments", 1, 24, 1)
    price = a.number_input("Price per item (R$)", 0.01, 10000.0, 80.0)
    freight = b.number_input("Total freight (R$)", 0.0, 1000.0, 17.0)
    weight = a.number_input("Weight per item (g)", 1, 40000, 700)
    volume = b.number_input("Volume per item (cm³)", 1, 300000, 6500)
    photos = a.number_input("Product photos", 1, 20, 2)
    customer = b.text_input("Customer unique ID (optional)")
    go = st.form_submit_button("Check this order", type="primary")

if go:
    if promised <= bought:
        st.error("The promised delivery date must be after the purchase date.")
        st.stop()
    if prefix not in zips.index:
        st.error("That zip prefix is not in the location data. Try another one.")
        st.stop()
    when = pd.Timestamp.combine(bought, time(hour))
    seller, dest = sellers.loc[sid], zips.loc[prefix]
    state, origin = dest.geo_state, seller.seller_state
    past = history[history.order_delivered_customer_date < when]  # no future information
    groups = {"seller": past[past.main_seller_id == sid],
              "route": past[past.route == f"{origin}->{state}"],
              "custstate": past[past.customer_state == state],
              "customer": past[past.customer_unique_id == customer.strip()]}
    days = (pd.Timestamp(promised) - when).total_seconds() / 86400
    distance = km(dest.lat, dest.lng, seller.lat, seller.lng)
    total, pay = price * qty, price * qty + freight
    v = dict(
        n_items=qty, n_sellers=1, total_price=total, total_freight=freight, max_item_price=price,
        mean_item_price=price, total_weight_g=weight * qty, max_weight_g=weight,
        total_volume_cm3=volume * qty, mean_photos=photos, n_payments=1, total_payment=pay,
        max_installments=installments, n_payment_types=1, estimated_days=days,
        distance_km=distance, same_state=float(state == origin), purchase_month=when.month,
        purchase_dow=when.dayofweek, purchase_hour=hour, is_weekend=float(when.dayofweek >= 5),
        freight_ratio=freight / total, price_per_item=price, payment_minus_price_freight=0.0,
        shipping_limit_days_min=ship_days, shipping_limit_days_max=ship_days,
        customer_state=state, seller_state=origin, main_category=category, payment_type=payment)
    for name, g in groups.items():
        v[f"{name}_hist_orders"] = len(g) or np.nan
        v[f"{name}_hist_late_rate"] = g.is_late.mean()
    for col in ("dispatch_days", "actual_days", "slack_days"):
        v[f"seller_hist_{col}"] = groups["seller"][col].mean()
    v["est_minus_hist_actual"] = days - v["seller_hist_actual_days"]
    v["est_per_1000km"] = days / (1 + distance / 1000)
    for c in ("total_price", "total_freight", "total_weight_g", "total_volume_cm3", "distance_km"):
        v["log1p_" + c] = np.log1p(v[c])
    row = pd.DataFrame([{f: v[f] for f in schema["features"]}])
    score = float(model.predict_proba(row)[0, 1])

    st.metric("Risk score (0 to 1, not a probability)", f"{score:.2f}")
    if score >= schema["threshold"]:
        st.error(f"Flag this order: the score reaches the threshold of {schema['threshold']:.2f}.")
    else:
        st.success(f"No flag: the score is below the threshold of {schema['threshold']:.2f}.")
    info = f"{days:.0f} days promised, " + (f"{distance:,.0f} km, " if distance == distance else "distance unknown, ")
    st.write(info + f"{len(groups['seller'])} earlier deliveries by this seller.")

    prep, forest = model.named_steps["prep"], model.named_steps["model"]
    x = prep.transform(row)
    x = x.toarray() if hasattr(x, "toarray") else x
    sv = shap.TreeExplainer(forest, background)(x, check_additivity=False).values
    sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    s = pd.Series(sv, index=[n.split("__", 1)[1] for n in prep.get_feature_names_out()])
    st.subheader("What moved the score")
    st.bar_chart(s[s.abs().nlargest(8).index], horizontal=True)
    st.caption("Bars above zero raise the score, below zero lower it. This explains the model, not the cause of delays.")
