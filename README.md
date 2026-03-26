# 📈 Company Sales Predictor

A machine learning project that predicts daily retail store sales using the **Rossmann Store Sales** dataset. Built with XGBoost and deployed as an interactive Streamlit dashboard.

🔗 **Live Demo**: [your-app.streamlit.app](#) *(update after deployment)*

---

## 🧠 Project Overview

This project builds an end-to-end ML pipeline to forecast daily sales for 1,115 drugstores across Germany. It covers:

- **Exploratory Data Analysis (EDA)**
- **Feature Engineering** (date features, competition metrics, promotions)
- **Model Training** (Linear Regression baseline → XGBoost)
- **Evaluation** using RMSE and RMSPE
- **Interactive Dashboard** with Streamlit

---

## 📁 Project Structure

```
sales-prediction/
├── data/               ← place train.csv and store.csv here
├── notebooks/
│   └── eda.ipynb       ← exploratory data analysis
├── model/
│   └── xgb_model.pkl   ← saved trained model
├── utils/
│   └── preprocess.py   ← data loading, cleaning, feature engineering
├── train.py            ← model training script
├── app.py              ← Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/sales-prediction.git
cd sales-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `train.csv` and `store.csv` from [Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data) and place them in the `data/` folder.

### 4. Train the model
```bash
python train.py
```

### 5. Run the dashboard
```bash
streamlit run app.py
```

---

## 📊 Results

| Model | RMSE | RMSPE |
|-------|------|-------|
| Linear Regression (baseline) | ~2,800 | ~0.28 |
| XGBoost | ~800 | ~0.11 |

> XGBoost achieves ~70% RMSE improvement over the baseline.

---

## 🛠️ Tech Stack

- **Python** — core language
- **Pandas / NumPy** — data manipulation
- **Scikit-learn** — baseline model & evaluation
- **XGBoost** — main prediction model
- **Plotly / Seaborn** — visualization
- **Streamlit** — dashboard & deployment

---

## 📦 Dataset

[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) — Kaggle competition dataset containing 1,017,209 sales records across 1,115 stores from 2013–2015.

---

## 👤 Author

Your Name — [LinkedIn](#) | [GitHub](#)
