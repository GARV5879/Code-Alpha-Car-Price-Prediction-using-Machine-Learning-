
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split, KFold, cross_val_score, GridSearchCV, learning_curve
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

sns.set_style("whitegrid")
RANDOM_STATE = 42

# ======================================================
# 1. LOAD & EXPLORE
# ======================================================
df = pd.read_csv("C:/Users/haris/Downloads/archive (4)/car data.csv")
print("Shape:", df.shape)
print(df.head())
print(df.describe(include="all"))
print("\nMissing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)

# ======================================================
# 2. OUTLIER HANDLING (IQR method on numeric columns)
# ======================================================
def remove_outliers_iqr(data, cols, factor=1.5):
    clean = data.copy()
    for col in cols:
        q1, q3 = clean[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        clean = clean[(clean[col] >= lower) & (clean[col] <= upper)]
    return clean

before = len(df)
df = remove_outliers_iqr(df, ["Selling_Price", "Present_Price", "Driven_kms"])
print(f"\nRemoved {before - len(df)} outlier rows ({len(df)} remaining)")

# ======================================================
# 3. FEATURE ENGINEERING
# ======================================================
CURRENT_YEAR = 2026

df["Car_Age"] = CURRENT_YEAR - df["Year"]
df["Brand"] = df["Car_Name"].str.split().str[0].str.lower()

# Brand goodwill (mean Present_Price per brand) — computed pre-split here for
# simplicity; in a stricter production setup this should be fit on train only.
brand_goodwill = df.groupby("Brand")["Present_Price"].mean()
df["Brand_Goodwill"] = df["Brand"].map(brand_goodwill)

# Usage intensity
df["Kms_Per_Year"] = df["Driven_kms"] / df["Car_Age"].replace(0, 1)

# Price retention (ratio of Present_Price relative to brand average) — does NOT
# use Selling_Price, so it's safe (no target leakage)
df["Price_Tier"] = df["Present_Price"] / df["Brand_Goodwill"]

df = df.drop(columns=["Car_Name", "Brand", "Year"])

print("\nEngineered features sample:")
print(df.head())

# Log-transform skewed target for modeling, convert back when evaluating
df["Selling_Price_Log"] = np.log1p(df["Selling_Price"])

# ======================================================
# 4. VISUAL EXPLORATION
# ======================================================
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(11, 8))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df["Selling_Price"], kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Selling Price (raw)")
sns.histplot(df["Selling_Price_Log"], kde=True, ax=axes[1], color="darkorange")
axes[1].set_title("Selling Price (log-transformed)")
plt.tight_layout()
plt.savefig("price_distribution.png", dpi=120)
plt.close()

# ======================================================
# 5. TRAIN/TEST SPLIT
# ======================================================
target_col = "Selling_Price_Log"
drop_cols = ["Selling_Price", "Selling_Price_Log"]

X = df.drop(columns=drop_cols)
y = df[target_col]

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# ======================================================
# 6. PREPROCESSING PIPELINE (leak-proof: fit only on train)
# ======================================================
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

# ======================================================
# 7. CANDIDATE MODELS
# ======================================================
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Lasso": Lasso(alpha=0.01, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE
    ),
}

# ======================================================
# 8. K-FOLD CROSS-VALIDATION COMPARISON
# ======================================================
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = []

print("\n" + "=" * 55)
print("5-FOLD CROSS-VALIDATION (on training data, log target)")
print("=" * 55)

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")
    cv_results.append({"Model": name, "CV_R2_Mean": scores.mean(), "CV_R2_Std": scores.std()})
    print(f"{name:20s}  R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

cv_df = pd.DataFrame(cv_results).sort_values("CV_R2_Mean", ascending=False)
print("\nRanked models:\n", cv_df)

best_model_name = cv_df.iloc[0]["Model"]
print(f"\nBest model from CV: {best_model_name}")

# ======================================================
# 9. HYPERPARAMETER TUNING (GridSearchCV) on the best model family
# ======================================================
param_grids = {
    "Random Forest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "Gradient Boosting": {
        "model__n_estimators": [200, 300, 500],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    },
    "XGBoost": {
        "model__n_estimators": [200, 300, 500],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
    },
    "Ridge": {"model__alpha": [0.1, 1.0, 10.0, 50.0]},
    "Lasso": {"model__alpha": [0.001, 0.01, 0.1, 1.0]},
    "Linear Regression": {},
}

best_pipe = Pipeline([("prep", preprocessor), ("model", models[best_model_name])])
grid = param_grids.get(best_model_name, {})

if grid:
    search = GridSearchCV(best_pipe, grid, cv=kf, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    final_model = search.best_estimator_
    print(f"\nBest params for {best_model_name}: {search.best_params_}")
    print(f"Best CV R2: {search.best_score_:.4f}")
else:
    best_pipe.fit(X_train, y_train)
    final_model = best_pipe

# ======================================================
# 10. FINAL EVALUATION ON HELD-OUT TEST SET
# ======================================================
y_pred_log = final_model.predict(X_test)

# Convert back from log scale to actual lakhs for interpretable metrics
y_test_actual = np.expm1(y_test)
y_pred_actual = np.expm1(y_pred_log)

r2 = r2_score(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
mae = mean_absolute_error(y_test_actual, y_pred_actual)

print("\n" + "=" * 55)
print(f"FINAL MODEL: {best_model_name}")
print("=" * 55)
print(f"Test R2 Score : {r2:.4f}")
print(f"Test RMSE     : {rmse:.3f} lakhs")
print(f"Test MAE      : {mae:.3f} lakhs")

# ======================================================
# 11. COMPARE ALL MODELS ON THE SAME TEST SET (for the report)
# ======================================================
test_comparison = []
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds_log = pipe.predict(X_test)
    preds_actual = np.expm1(preds_log)
    test_comparison.append({
        "Model": name,
        "R2": r2_score(y_test_actual, preds_actual),
        "RMSE": np.sqrt(mean_squared_error(y_test_actual, preds_actual)),
        "MAE": mean_absolute_error(y_test_actual, preds_actual),
    })

comparison_df = pd.DataFrame(test_comparison).sort_values("R2", ascending=False)
comparison_df.to_csv("model_comparison.csv", index=False)
print("\nFull model comparison (test set):\n", comparison_df)

plt.figure(figsize=(9, 5))
sns.barplot(data=comparison_df, x="R2", y="Model", palette="viridis")
plt.title("Model Comparison — Test R2 Score")
plt.tight_layout()
plt.savefig("model_comparison_chart.png", dpi=120)
plt.close()

# ======================================================
# 12. FEATURE IMPORTANCE (if tree-based final model)
# ======================================================
try:
    ohe_cols = final_model.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(categorical_features)
    all_feature_names = numeric_features + list(ohe_cols)
    importances = final_model.named_steps["model"].feature_importances_
    imp_series = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)

    plt.figure(figsize=(9, 6))
    imp_series.head(15).plot(kind="bar", color="darkorange")
    plt.title(f"Feature Importance ({best_model_name})")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)
    plt.close()
    print("\nTop feature importances:\n", imp_series.head(10))
except (AttributeError, KeyError):
    print("\nFinal model has no feature_importances_ attribute (e.g. linear model) — skipping.")

# ======================================================
# 13. RESIDUAL ANALYSIS
# ======================================================
residuals = y_test_actual.values - y_pred_actual

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_pred_actual, residuals, alpha=0.7, color="seagreen")
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_xlabel("Predicted Selling Price")
axes[0].set_ylabel("Residual (Actual - Predicted)")
axes[0].set_title("Residual Plot")

sns.histplot(residuals, kde=True, ax=axes[1], color="indianred")
axes[1].set_title("Residual Distribution")
plt.tight_layout()
plt.savefig("residual_analysis.png", dpi=120)
plt.close()

# ======================================================
# 14. ACTUAL VS PREDICTED
# ======================================================
plt.figure(figsize=(7, 7))
plt.scatter(y_test_actual, y_pred_actual, alpha=0.7, color="steelblue")
lims = [0, max(y_test_actual.max(), y_pred_actual.max())]
plt.plot(lims, lims, "k--", linewidth=1)
plt.xlabel("Actual Selling Price (Lakhs)")
plt.ylabel("Predicted Selling Price (Lakhs)")
plt.title(f"Actual vs Predicted — {best_model_name}")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=120)
plt.close()

# ======================================================
# 15. LEARNING CURVE (diagnose under/overfitting)
# ======================================================
train_sizes, train_scores, val_scores = learning_curve(
    final_model, X_train, y_train, cv=kf, scoring="r2",
    train_sizes=np.linspace(0.2, 1.0, 5), random_state=RANDOM_STATE
)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Training R2")
plt.plot(train_sizes, val_scores.mean(axis=1), "o-", label="Validation R2")
plt.xlabel("Training Set Size")
plt.ylabel("R2 Score")
plt.title(f"Learning Curve — {best_model_name}")
plt.legend()
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=120)
plt.close()

# ======================================================
# 16. SAVE FINAL MODEL FOR REUSE
# ======================================================
joblib.dump(final_model, "car_price_model.pkl")
print("\nFinal trained pipeline saved to car_price_model.pkl")

print("\nAll outputs saved:")
print(" - correlation_heatmap.png, price_distribution.png")
print(" - model_comparison.csv, model_comparison_chart.png")
print(" - feature_importance.png, residual_analysis.png")
print(" - actual_vs_predicted.png, learning_curve.png")
print(" - car_price_model.pkl (trained pipeline)")


# ======================================================
# 17. EXAMPLE: LOAD MODEL & PREDICT ON NEW DATA
# ======================================================
def predict_new_car(present_price, driven_kms, fuel_type, selling_type,
                     transmission, owner, car_age, brand_goodwill):
    """
    Example helper showing how to use the saved pipeline to score a new car.
    Note: kms_per_year and price_tier are recomputed to match training features.
    """
    model = joblib.load("car_price_model.pkl")
    kms_per_year = driven_kms / max(car_age, 1)
    price_tier = present_price / brand_goodwill

    new_row = pd.DataFrame([{
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Fuel_Type": fuel_type,
        "Selling_type": selling_type,
        "Transmission": transmission,
        "Owner": owner,
        "Car_Age": car_age,
        "Brand_Goodwill": brand_goodwill,
        "Kms_Per_Year": kms_per_year,
        "Price_Tier": price_tier,
    }])

    pred_log = model.predict(new_row)[0]
    return np.expm1(pred_log)


if __name__ == "__main__":
    example_price = predict_new_car(
        present_price=9.85, driven_kms=6900, fuel_type="Petrol",
        selling_type="Dealer", transmission="Manual", owner=0,
        car_age=9, brand_goodwill=9.76
    )
    print(f"\nExample prediction for a sample car: {example_price:.2f} lakhs")
