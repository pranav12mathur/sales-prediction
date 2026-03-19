import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("data/sales.csv", encoding='latin1', sep=',')
print("Dataset Loaded Successfully!\n")
print(df.head())
df.rename(columns={
    'Order Date': 'Date',
    'Sub-Category': 'Product'
}, inplace=True)
df = df[['Date', 'Region', 'Category', 'Product', 'Sales', 'Profit']]
df['Date'] = pd.to_datetime(df['Date'])
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['year'] = df['Date'].dt.year
df.drop('Date', axis=1, inplace=True)
le = LabelEncoder()
for col in ['Region', 'Category', 'Product']:
    df[col] = le.fit_transform(df[col])
X = df.drop('Sales', axis=1)
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("\n--- Business Insights ---")
top_products = df.groupby('Product')['Sales'].sum().sort_values(ascending=False)
print("\nTop 5 Products:\n", top_products.head())
region_sales = df.groupby('Region')['Sales'].sum()
region_labels = ['West', 'East', 'South', 'North']  # adjust if needed
plt.figure()
plt.bar(region_labels, region_sales.values)
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.show()
monthly_sales = df.groupby('month')['Sales'].sum()
plt.figure()
monthly_sales.plot(marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()
importances = model.feature_importances_
features = X.columns
plt.figure()
sns.barplot(x=importances, y=features)
plt.title("Feature Importance")
plt.show()
joblib.dump(model, "model/sales_model.pkl")
print("\nModel saved successfully in 'model/sales_model.pkl'")