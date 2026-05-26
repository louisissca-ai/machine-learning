import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    VotingClassifier, StackingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import RandomizedSearchCV

# ── 1. Load data ──────────────────────────────────────────────────────────────
TRAIN_PATH = "/bohr/train-dataset-fvus/v2/train_dataset.csv"

if os.environ.get("DATA_PATH"):
    data_path = os.environ.get("DATA_PATH") + "/"
else:
    data_path = "/bohr/test-dataset-xemz/v4/"
TEST_PATH = f"{data_path}test_dataset_nolabel.csv"

print("Loading training data...")
train_df = pd.read_csv(TRAIN_PATH)
print(f"Train shape: {train_df.shape}")
print(train_df.head())
print("\nLabel distribution:")
print(train_df.iloc[:, -1].value_counts())

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

label_col = train_df.columns[-1]
train_df[label_col].value_counts().plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Class Distribution (Training Set)")
axes[0].set_xlabel("Label")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=0)

# Missing values heatmap summary
missing = train_df.isnull().sum()
missing[missing > 0].plot(kind="bar", ax=axes[1], color="tomato") if (missing > 0).any() else \
    axes[1].text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=13)
axes[1].set_title("Missing Values per Column")
plt.tight_layout()
plt.show()

# Correlation heatmap (features only)
feature_cols = train_df.columns[:-1]
corr = train_df[feature_cols].corr()
fig, ax = plt.subplots(figsize=(min(len(feature_cols), 14), min(len(feature_cols), 10)))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax)
ax.set_xticks(range(len(feature_cols))); ax.set_xticklabels(feature_cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(feature_cols))); ax.set_yticklabels(feature_cols, fontsize=8)
ax.set_title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# ── 3. Preprocessing ──────────────────────────────────────────────────────────
X = train_df[feature_cols].copy()
y = train_df[label_col].copy()

# Encode categorical features
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
le_map = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    le_map[col] = le

# Encode target if string
if y.dtype == object or y.dtype.name == "category":
    le_y = LabelEncoder()
    y = le_y.fit_transform(y.astype(str))
    print("Target classes:", le_y.classes_)
else:
    le_y = None

X = X.fillna(X.median())
X = X.values
y = np.array(y)

# ── 4. Train / validation split ───────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Validation size: {X_val.shape[0]}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)

# ── 5. Model training & selection ─────────────────────────────────────────────
n_classes = len(np.unique(y))
avg_method = "macro" if n_classes > 2 else "binary"

models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=400, max_depth=-1, learning_rate=0.05,
        num_leaves=63, subsample=0.8, colsample_bytree=0.8,
        class_weight="balanced", random_state=42, n_jobs=-1,
        verbose=-1
    ),
    "SVM": Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10, gamma="scale",
                    class_weight="balanced", probability=True, random_state=42))
    ]),
}

print("\n── 5-fold CV scores ─────────────────────────────────────────────────")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_s if "SVM" not in name else X_train,
                             y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    cv_results[name] = scores
    print(f"  {name:<16}  F1-macro = {scores.mean():.4f} ± {scores.std():.4f}")

# ── 6. Fit all models on full train split, evaluate on val ────────────────────
print("\n── Validation scores ────────────────────────────────────────────────")
val_results = {}
fitted_models = {}
for name, model in models.items():
    if "SVM" in name:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
    else:
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_val_s)

    acc = accuracy_score(y_val, y_pred)
    f1  = f1_score(y_val, y_pred, average=avg_method)
    val_results[name] = {"acc": acc, "f1": f1}
    fitted_models[name] = model
    print(f"  {name:<16}  Acc={acc:.4f}  F1={f1:.4f}")

# ── 7. Stacking ensemble ──────────────────────────────────────────────────────
print("\n── Stacking Ensemble ───────────────────────────────────────────────")
estimators = [
    ("rf",  RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=42, n_jobs=-1)),
    ("xgb", xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                use_label_encoder=False, eval_metric="mlogloss",
                                random_state=42, n_jobs=-1)),
    ("lgb", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                 num_leaves=63, class_weight="balanced",
                                 random_state=42, n_jobs=-1, verbose=-1)),
]
stack = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(C=1.0, max_iter=1000),
    passthrough=True, cv=5, n_jobs=-1
)
stack.fit(X_train_s, y_train)
stack_pred = stack.predict(X_val_s)
stack_acc  = accuracy_score(y_val, stack_pred)
stack_f1   = f1_score(y_val, stack_pred, average=avg_method)
val_results["Stacking"] = {"acc": stack_acc, "f1": stack_f1}
fitted_models["Stacking"] = stack
print(f"  {'Stacking':<16}  Acc={stack_acc:.4f}  F1={stack_f1:.4f}")

# ── 8. Pick best model by F1 ──────────────────────────────────────────────────
best_name = max(val_results, key=lambda k: val_results[k]["f1"])
best_model = fitted_models[best_name]
print(f"\n★ Best model: {best_name}  (F1={val_results[best_name]['f1']:.4f})")

# ── 9. Visualise results ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

names  = list(val_results.keys())
accs   = [val_results[n]["acc"] for n in names]
f1s    = [val_results[n]["f1"]  for n in names]
x = np.arange(len(names))
w = 0.35
bars1 = axes[0].bar(x - w/2, accs, w, label="Accuracy", color="steelblue")
bars2 = axes[0].bar(x + w/2, f1s,  w, label=f"F1 ({avg_method})", color="darkorange")
axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=20, ha="right")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Model Comparison on Validation Set")
axes[0].legend()
for bar in bars1: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
for bar in bars2: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

# Confusion matrix for best model
y_best_pred = best_model.predict(X_val_s)
cm = confusion_matrix(y_val, y_best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.show()

# Detailed classification report
print(f"\n── Classification Report ({best_name}) ──────────────────────────────")
print(classification_report(y_val, y_best_pred))

# Feature importance (if available)
try:
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "named_steps"):  # Pipeline
        importances = None
    else:
        importances = None

    if importances is not None:
        idx = np.argsort(importances)[::-1][:20]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(idx)), importances[idx], color="teal")
        ax.set_xticks(range(len(idx)))
        ax.set_xticklabels([feature_cols[i] for i in idx], rotation=45, ha="right", fontsize=9)
        ax.set_title(f"Top-20 Feature Importances — {best_name}")
        ax.set_ylabel("Importance")
        plt.tight_layout()
        plt.show()
except Exception:
    pass

# ── 10. Retrain best model on full dataset, generate submission ───────────────
print("\n── Retraining on full training data ────────────────────────────────")
X_full_s = scaler.fit_transform(X)
best_model.fit(X_full_s, y)

try:
    print("Loading test data...")
    test_df = pd.read_csv(TEST_PATH)
    print(f"Test shape: {test_df.shape}")

    X_test = test_df.copy()
    for col in cat_cols:
        if col in X_test.columns:
            X_test[col] = le_map[col].transform(X_test[col].astype(str))
    X_test = X_test.fillna(X_test.median()).values
    X_test_s = scaler.transform(X_test)

    y_test_pred = best_model.predict(X_test_s)
    if le_y is not None:
        y_test_pred = le_y.inverse_transform(y_test_pred)

    # Build submission: Feature_1, Feature_2, Feature_3, Label
    result = test_df[["Feature_1", "Feature_2", "Feature_3"]].copy()
    result["Label"] = y_test_pred
    result.to_csv("submission.csv", index=False)
    print(f"submission.csv saved. Shape: {result.shape}")
    print(result.head())

except FileNotFoundError:
    print(f"Test file not found at {TEST_PATH}.")
    print("Generating a demo submission from the validation split instead...")

    y_val_pred = best_model.predict(X_val_s)
    if le_y is not None:
        y_val_pred = le_y.inverse_transform(y_val_pred)

    val_raw = pd.DataFrame(X_val, columns=feature_cols)
    demo_cols = ["Feature_1", "Feature_2", "Feature_3"] \
        if all(c in val_raw.columns for c in ["Feature_1", "Feature_2", "Feature_3"]) \
        else val_raw.columns[:3].tolist()
    result = val_raw[demo_cols].copy()
    result["Label"] = y_val_pred
    result.to_csv("submission.csv", index=False)
    print(f"Demo submission.csv saved. Shape: {result.shape}")
    print(result.head())

print("\nDone.")
