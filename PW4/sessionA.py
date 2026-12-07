import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score
)

os.makedirs("results", exist_ok=True)

# A1-A2: Load and clean data
df = pd.read_csv("data/concrete.csv")
print("Duplicates:", df.duplicated().sum())
print("Missing values:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)

X, y = df.drop(columns="strength"), df["strength"]
print(df.describe())
print("Dataset shape:", df.shape)

# A2: Data plots
for feature in ["cement", "age"]:
    plt.figure()
    plt.scatter(df[feature], y)
    plt.xlabel(feature)
    plt.ylabel("Strength (MPa)")
    plt.title(f"Strength vs {feature.title()}")
    plt.savefig(f"results/strength_{feature}.png")
    plt.show()

# A3: Regression train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training:", X_train.shape, "Testing:", X_test.shape)

# A4: Linear regression
model = LinearRegression().fit(X_train, y_train)
train_pred, test_pred = model.predict(X_train), model.predict(X_test)
train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
test_mae = mean_absolute_error(y_test, test_pred)
train_r2, test_r2 = r2_score(y_train, train_pred), r2_score(y_test, test_pred)
n, p = len(X_train), X_train.shape[1]
train_adj_r2 = 1 - (1 - train_r2) * (n - 1) / (n - p - 1)

print("\n--- LINEAR REGRESSION ---")
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Train RMSE:", train_rmse, "Test RMSE:", test_rmse)
print("Test MAE:", test_mae)
print("Train R2:", train_r2, "Adjusted R2:", train_adj_r2)
print("Test R2:", test_r2)

residuals = y_test - test_pred
plt.figure()
plt.scatter(X_test["age"], residuals)
plt.xlabel("Age (days)")
plt.ylabel("Residuals (MPa)")
plt.title("Residuals vs Age")
plt.xscale("log")
plt.axhline(0)
plt.savefig("results/residuals_age.png")
plt.show()

# A5: Polynomial regression
poly_results = []
for degree in [1, 2, 3, 4]:
    poly = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    ).fit(X_train, y_train)

    pred_train, pred_test = poly.predict(X_train), poly.predict(X_test)
    features_count = poly.named_steps["polynomialfeatures"].n_output_features_
    r2_train, r2_test = r2_score(y_train, pred_train), r2_score(y_test, pred_test)
    adj_r2 = 1 - (1 - r2_train) * (n - 1) / (n - features_count - 1)

    poly_results.append([
        degree, features_count,
        np.sqrt(mean_squared_error(y_train, pred_train)),
        np.sqrt(mean_squared_error(y_test, pred_test)),
        r2_train, adj_r2, r2_test
    ])

poly_df = pd.DataFrame(poly_results, columns=[
    "Degree", "Features (p)", "Train RMSE", "Test RMSE",
    "Train R2", "Train Adjusted R2", "Test R2"
])
print("\n--- POLYNOMIAL REGRESSION ---")
print(poly_df.to_string(index=False))
poly_df.to_csv("results/polynomial_results.csv", index=False)

# Bonus: Physics-based features
X_log_train, X_log_test = X_train.copy(), X_test.copy()
X_log_train["age"] = np.log(X_log_train["age"])
X_log_test["age"] = np.log(X_log_test["age"])
log_model = LinearRegression().fit(X_log_train, y_train)
print("\n--- BONUS: LOG AGE ---")
print("Test R2:", log_model.score(X_log_test, y_test))
print("Number of features:", X_log_train.shape[1])

X_phys_train, X_phys_test = X_log_train.copy(), X_log_test.copy()
for data in [X_phys_train, X_phys_test]:
    data["water_binder"] = data["water"] / (data["cement"] + data["slag"] + data["ash"])
X_phys_train = X_phys_train.drop(columns="water")
X_phys_test = X_phys_test.drop(columns="water")
physics_model = LinearRegression().fit(X_phys_train, y_train)
print("\n--- BONUS: PHYSICS FEATURES ---")
print("Test R2:", physics_model.score(X_phys_test, y_test))
print("Number of features:", X_phys_train.shape[1])

# A6: Classification
y_class = (df["strength"] >= 40).astype(int)
print("\n--- CLASS DISTRIBUTION ---")
print(y_class.value_counts(normalize=True))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)
print("Classification split:", Xc_train.shape, Xc_test.shape)
print("Training classes:\n", c_train.value_counts())
print("Testing classes:\n", c_test.value_counts())

# KNN
k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_results = []
for k in k_values:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(Xc_train, c_train)
    knn_results.append([k, knn.score(Xc_train, c_train), knn.score(Xc_test, c_test)])

knn_df = pd.DataFrame(knn_results, columns=["K", "Train Accuracy", "Test Accuracy"])
print("\n--- KNN RESULTS ---")
print(knn_df.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.plot(k_values, knn_df["Train Accuracy"], marker="o", label="Train")
plt.plot(k_values, knn_df["Test Accuracy"], marker="o", label="Test")
plt.xscale("log")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("KNN: Accuracy vs K")
plt.legend()
plt.grid()
plt.savefig("results/A6_knn_accuracy.png")
plt.show()

knn_final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
knn_final.fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=7).fit(Xc_train, c_train)
print("\n--- SCALING COMPARISON ---")
print("With scaling:", knn_final.score(Xc_test, c_test))
print("Without scaling:", knn_unscaled.score(Xc_test, c_test))

print("\n--- KNN: FIVE DIFFERENT SPLITS ---")
for state in range(5):
    X_split_train, X_split_test, y_split_train, y_split_test = train_test_split(
        X, y_class, test_size=0.2, random_state=state, stratify=y_class
    )
    split_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
    split_model.fit(X_split_train, y_split_train)
    print(f"Random state {state}:", split_model.score(X_split_test, y_split_test))

# Decision Tree
depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_results = []
for depth in depths:
    tree = DecisionTreeClassifier(
        criterion="entropy", max_depth=depth, min_samples_leaf=1, random_state=0
    ).fit(Xc_train, c_train)
    tree_results.append([
        str(depth), tree.get_n_leaves(),
        tree.score(Xc_train, c_train), tree.score(Xc_test, c_test)
    ])

tree_df = pd.DataFrame(
    tree_results, columns=["Depth", "Leaves", "Train Accuracy", "Test Accuracy"]
)
print("\n--- DECISION TREE RESULTS ---")
print(tree_df.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.plot(range(len(depths)), tree_df["Train Accuracy"], marker="o", label="Train")
plt.plot(range(len(depths)), tree_df["Test Accuracy"], marker="o", label="Test")
plt.xticks(range(len(depths)), [str(d) for d in depths])
plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Accuracy vs Depth")
plt.legend()
plt.grid()
plt.savefig("results/A6_tree_accuracy.png")
plt.show()

tree_final = DecisionTreeClassifier(
    criterion="entropy", max_depth=5, min_samples_leaf=1, random_state=0
).fit(Xc_train, c_train)
print("Tree depth:", tree_final.get_depth())
print("Number of leaves:", tree_final.get_n_leaves())
print("\n--- TOP TWO LEVELS ---")
print(export_text(tree_final, feature_names=list(X.columns), max_depth=2))

# A7: Classification metrics
models = {"KNN": knn_final, "Decision Tree": tree_final}
metric_rows = []
for name, classifier in models.items():
    predictions = classifier.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, predictions, labels=[0, 1]).ravel()
    metric_rows.append({
        "Model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": accuracy_score(c_test, predictions),
        "Precision": precision_score(c_test, predictions, zero_division=0),
        "Recall": recall_score(c_test, predictions, zero_division=0),
        "F1": f1_score(c_test, predictions, zero_division=0)
    })

metrics_df = pd.DataFrame(metric_rows)
print("\n--- FINAL CLASSIFICATION METRICS ---")
print(metrics_df.to_string(index=False))

probabilities = knn_final.predict_proba(Xc_test)[:, 1]
print("\n--- THRESHOLD COMPARISON ---")
for threshold in [0.3, 0.5, 0.7, 0.9]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, predictions, labels=[0, 1]).ravel()
    print(f"\nThreshold: {threshold}")
    print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
    print("Precision:", precision_score(c_test, predictions, zero_division=0))
    print("Recall:", recall_score(c_test, predictions, zero_division=0))

metrics_df.to_csv("results/A_metrics.csv", index=False)
print("\nMetrics saved successfully!")

# A8: Feature importance
regression_model = LinearRegression().fit(X_train, y_train)
standard_model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)

knn_importance = permutation_importance(
    knn_final, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
tree_importance = permutation_importance(
    tree_final, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Raw Coefficients": regression_model.coef_,
    "Standardized Coefficients": standard_model[-1].coef_,
    "Tree Importance": tree_final.feature_importances_,
    "KNN Permutation": knn_importance.importances_mean,
    "Tree Permutation": tree_importance.importances_mean
})
print("\n--- FEATURE IMPORTANCE ---")
print(importance_df.to_string(index=False))
importance_df.to_csv("results/A8_feature_importance.csv", index=False)

plots = {
    "A8_standardized_importance.png": ("Standardized Coefficients", "Feature Importance — Standardized Coefficients"),
    "A8_tree_importance.png": ("Tree Importance", "Feature Importance — Decision Tree"),
    "A8_knn_importance.png": ("KNN Permutation", "Feature Importance — KNN Permutation"),
    "A8_tree_permutation.png": ("Tree Permutation", "Feature Importance — Tree Permutation")
}
for filename, (column, title) in plots.items():
    plt.figure(figsize=(10, 6))
    values = importance_df[column].abs() if column == "Standardized Coefficients" else importance_df[column]
    plt.barh(importance_df["Feature"], values)
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"results/{filename}")
    plt.show()

print("\nFeature importance saved successfully!")
