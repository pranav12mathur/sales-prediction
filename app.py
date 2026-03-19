import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
st.title("📊 Sales Prediction & Business Insights")
file = st.file_uploader("Upload your sales dataset (CSV)", type=["csv"])
if file is not None:
    df = pd.read_csv(file)
    st.subheader("Dataset Preview")
    st.write(df.head())
    if 'Order Date' in df.columns:
        df.rename(columns={
            'Order Date': 'Date',
            'Sub-Category': 'Product'
        }, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    st.subheader("📍 Sales by Region")
    region_sales = df.groupby('Region')['Sales'].sum()
    fig1, ax1 = plt.subplots()
    ax1.bar(region_sales.index, region_sales.values)
    ax1.set_title("Sales by Region")
    st.pyplot(fig1)
    st.subheader("📅 Monthly Sales Trend")
    monthly_sales = df.groupby('month')['Sales'].sum()
    fig2, ax2 = plt.subplots()
    ax2.plot(monthly_sales.index, monthly_sales.values, marker='o')
    ax2.set_title("Monthly Sales")
    st.pyplot(fig2)
    st.subheader("🏆 Top Products")
    top_products = df.groupby('Product')['Sales'].sum().sort_values(ascending=False)
    st.write(top_products.head())
else:
    st.write("Please upload a dataset to continue.")
import joblib
st.subheader("🔮 Predict Future Sales")
try:
    model = joblib.load("model/sales_model.pkl")
    region = st.selectbox("Select Region", df['Region'].unique())
    category = st.selectbox("Select Category", df['Category'].unique())
    product = st.selectbox("Select Product", df['Product'].unique())
    month = st.slider("Select Month", 1, 12, 1)
    input_data = pd.DataFrame({
        'Region': [region],
        'Category': [category],
        'Product': [product],
        'Profit': [0],   
        'day': [1],
        'month': [month],
        'year': [2023]
    })
    for col in ['Region', 'Category', 'Product']:
        input_data[col] = input_data[col].astype('category').cat.codes

    if st.button("Predict Sales"):
        prediction = model.predict(input_data)
        st.success(f"Predicted Sales: ₹ {prediction[0]:.2f}")
except:
    st.warning("Model file not found. Please run main.py first.")    