import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒")


@st.cache_resource
def load_files():
    return joblib.load("segment_model.pkl"), joblib.load("recommendations.pkl")


model, similar = load_files()

st.title("🛒 Shopper Spectrum")
tab1, tab2 = st.tabs(["Product recommendations", "Customer segmentation"])

with tab1:
    query = st.text_input("Product name", placeholder="e.g. white hanging heart")
    matches = [p for p in similar if query.strip().upper() in p.upper()] if query.strip() else []
    product = None
    if matches:
        exact = [p for p in matches if p.upper() == query.strip().upper()]
        product = exact[0] if exact else st.selectbox("Matching products", sorted(matches))

    if st.button("Get recommendations"):
        if product is None:
            st.warning("No product found. Type part of a product name.")
        else:
            st.subheader(f"Similar to {product}")
            for name in similar[product]:
                with st.container(border=True):
                    st.write(name)

with tab2:
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=1000.0)

    if st.button("Predict cluster"):
        row = pd.DataFrame([[recency, frequency, monetary]],
                           columns=["Recency", "Frequency", "Monetary"])
        X = model["scaler"].transform(np.log1p(row))
        cluster = model["kmeans"].predict(X)[0]
        st.success(f"Segment: {model['labels'][cluster]}")
