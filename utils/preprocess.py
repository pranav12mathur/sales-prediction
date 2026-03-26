import pandas as pd
import numpy as np


def load_data(train_path, store_path=None):
    """Load and merge train and store data."""
    df = pd.read_csv(train_path, low_memory=False, parse_dates=["Date"])

    if store_path:
        store = pd.read_csv(store_path)
        df = df.merge(store, on="Store", how="left")

    return df


def clean_data(df):
    """Basic cleaning — remove closed stores, fill nulls."""
    # Remove rows where store is closed or sales is 0
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

    # Fill missing numeric values
    df["CompetitionDistance"].fillna(df["CompetitionDistance"].median(), inplace=True)
    df["CompetitionOpenSinceMonth"].fillna(0, inplace=True)
    df["CompetitionOpenSinceYear"].fillna(0, inplace=True)
    df["Promo2SinceWeek"].fillna(0, inplace=True)
    df["Promo2SinceYear"].fillna(0, inplace=True)

    # Fill categorical nulls
    df["PromoInterval"].fillna("None", inplace=True)

    return df


def feature_engineering(df):
    """Extract date features and encode categoricals."""
    df = df.copy()

    # Date features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeek"].apply(lambda x: 1 if x >= 5 else 0)
    df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)

    # Competition open duration in months
    df["CompetitionOpenMonths"] = (
        12 * (df["Year"] - df["CompetitionOpenSinceYear"])
        + (df["Month"] - df["CompetitionOpenSinceMonth"])
    ).clip(lower=0)

    # Encode categorical columns
    df["StoreType"] = df["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3}).fillna(0)
    df["Assortment"] = df["Assortment"].map({"a": 0, "b": 1, "c": 2}).fillna(0)
    df["StateHoliday"] = df["StateHoliday"].map({"0": 0, 0: 0, "a": 1, "b": 2, "c": 3}).fillna(0)

    return df


def get_features():
    """Return the list of features used for training."""
    return [
        "Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
        "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpenMonths",
        "Promo2", "Year", "Month", "Day", "WeekOfYear", "IsWeekend",
        "IsMonthStart", "IsMonthEnd",
    ]
