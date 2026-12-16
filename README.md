# 🛒 Shopper Spectrum

Customer segmentation and product recommendations on e-commerce transaction data.

**Live app:** (https://qjdghxkdd9yyzpwkuxxrfs.streamlit.app/)

## Features
- **Product recommendations:** 5 similar products using item-based collaborative filtering (cosine similarity)
- **Customer segmentation:** predicts High-Value, Regular, Occasional or At-Risk from Recency, Frequency and Monetary values using KMeans (k=4)

## Files
- `Shopper_Spectrum_Customer_Segmentation_and_Product_Recommendations_in_E_Commerce.ipynb`: cleaning, EDA, clustering and similarity
- `app.py`: Streamlit app
- `segment_model.pkl`, `recommendations.pkl`: saved model and recommendations
- `requirements.txt`: dependencies

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
To rerun the notebook, place `online_retail.csv` in the same folder. The notebook also needs `matplotlib` and `seaborn`.
