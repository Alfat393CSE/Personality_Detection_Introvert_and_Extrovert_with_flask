import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, BaggingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from lightgbm import LGBMClassifier

import matplotlib.pyplot as plt
import seaborn as sns

# Optional: SHAP
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

RANDOM_STATE = 42
DATA_PATH = "personality_dataset.csv"
TARGET = "Personality"  # set this to your target column name

# Load data
df = pd.read_csv(DATA_PATH)
if TARGET not in df.columns:
    raise ValueError(f"TARGET column '{TARGET}' not found in dataframe. Available columns: {list(df.columns)}")

# Separate features and target before any preprocessing (avoid leakage)
X_raw = df.drop(columns=[TARGET])
y = df[TARGET].copy()

# Auto-detect numeric / categorical on X_raw
numeric_cols = X_raw.select_dtypes(include="number").columns.tolist()
categorical_cols = X_raw.select_dtypes(exclude="number").columns.tolist()

print("\nNumeric feature summary")
if numeric_cols:
    print(X_raw[numeric_cols].describe().T)
else:
    print("No numeric columns detected")

print("\nCategorical feature summary (top counts)")
for col in categorical_cols:
    print(f"\n{col}")
    print(X_raw[col].value_counts(dropna=False).head(10))

# Preprocessing pipelines
# numeric: mean impute + standard scale
numeric_pl_mean = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# numeric: knn impute + minmax scale (optional alternative)
numeric_pl_knn = Pipeline(steps=[
    ("imputer", KNNImputer(n_neighbors=5)),
    ("scaler", MinMaxScaler())
])

# categorical: mode impute + one-hot encode
categorical_pl = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
])

# Choose numeric pipeline here (swap to numeric_pl_knn if you prefer)
numeric_pipeline_to_use = numeric_pl_mean

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline_to_use, numeric_cols),
        ("cat", categorical_pl, categorical_cols)
    ],
    sparse_threshold=0.3  # prefer dense if small number of categories; adjust as needed
)

# Fit & transform
X_processed = preprocessor.fit_transform(X_raw)

# Get feature names (safe)
try:
    feature_names = preprocessor.get_feature_names_out()
except Exception:
    # Fallback: create generic column names
    n_cols = X_processed.shape[1]
    feature_names = [f"f_{i}" for i in range(n_cols)]

# Convert to dense DataFrame if sparse
if sp.issparse(X_processed):
    X_processed = X_processed.toarray()

processed_df = pd.DataFrame(X_processed, columns=feature_names, index=X_raw.index)

print("\nPreprocessing complete. Shape:", processed_df.shape)

# Train / Test split
X = processed_df.copy()

# If target is non-numeric strings, keep as-is for classifiers (sklearn accepts strings) but for some metrics we might encode
le_for_metrics = LabelEncoder()
y_encoded = le_for_metrics.fit_transform(y)  # numeric labels for some metric computations

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

# Baseline models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM (RBF kernel)": SVC(probability=True, kernel='rbf', random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(),
    "LightGBM": LGBMClassifier(random_state=RANDOM_STATE)
}

print("\n BASELINE MODEL RESULTS")
for name, model in models.items():
    # Fit on train set and evaluate on test
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    try:
        cv = cross_val_score(model, X_train, y_train, cv=5)
        cv_mean = cv.mean()
        cv_std = cv.std()
    except Exception:
        cv_mean, cv_std = np.nan, np.nan
    print(f"\n {name}")
    print(f"Test Accuracy: {score:.4f}")
    if not np.isnan(cv_mean):
        print(f"CV Accuracy: {cv_mean:.4f} ± {cv_std:0.4f}")
    y_pred = model.predict(X_test)
    print("Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Hybrid models
voting_hard = VotingClassifier(estimators=[
    ("lr", models["Logistic Regression"]),
    ("rf", models["Random Forest"]),
    ("svc", models["SVM (RBF kernel)"])
], voting="hard")

voting_soft = VotingClassifier(estimators=[
    ("lr", models["Logistic Regression"]),
    ("lgbm", models["LightGBM"]),
    ("svc", models["SVM (RBF kernel)"])
], voting="soft")

stack_model = StackingClassifier(
    estimators=[
        ("lr", models["Logistic Regression"]),
        ("rf", models["Random Forest"]),
        ("knn", models["KNN"])
    ],
    final_estimator=LogisticRegression(),
    cv=5,
    n_jobs=-1
)

hybrid_models = {
    "Voting (Hard)": voting_hard,
    "Voting (Soft)": voting_soft,
    "Stacking": stack_model
}

print("\n\n HYBRID MODEL RESULTS")
for name, model in hybrid_models.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"\n {name}: {acc:.4f}")

# Bagging vs Boosting
bagging = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE), n_estimators=100, random_state=RANDOM_STATE)
boosting = LGBMClassifier(random_state=RANDOM_STATE)

print("\nBAGGING VS BOOSTING")
for name, model in {
    "Bagging (Random Trees)": bagging,
    "Boosting (LightGBM)": boosting
}.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"{name}: {acc:.4f}")

# Simple MLP
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, alpha=1e-4, solver='adam', random_state=RANDOM_STATE)
mlp.fit(X_train, y_train)
mlp_acc = mlp.score(X_test, y_test)
print("\nMLP Classifier Accuracy:", mlp_acc)

# Accuracy Comparison (collect scores)
accuracy_scores = {}

print("\nCalculating Baseline Model Accuracies")
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracy_scores[name] = acc
    print(f"  {name}: {acc:.4f}")

print("\nCalculating Hybrid Model Accuracies")
for name, model in hybrid_models.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracy_scores[name] = acc
    print(f"  {name}: {acc:.4f}")

print("\nCalculating Bagging vs Boosting Accuracies")
for name, model in {"Bagging (Random Trees)": bagging, "Boosting (LightGBM)": boosting}.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracy_scores[name] = acc
    print(f"  {name}: {acc:.4f}")

print("\nCalculating MLP Classifier Accuracy")
mlp.fit(X_train, y_train)
accuracy_scores["MLP Classifier"] = mlp.score(X_test, y_test)
print(f"  MLP Classifier: {accuracy_scores['MLP Classifier']:.4f}")

# Plot accuracy comparison
plt.figure(figsize=(12, 6))
sns.barplot(x=list(accuracy_scores.keys()), y=list(accuracy_scores.values()))
plt.xticks(rotation=45, ha="right")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
for i, acc in enumerate(accuracy_scores.values()):
    plt.text(i, acc + 0.01, f"{acc:.2f}", ha='center', va='bottom')
plt.tight_layout()
plt.show()

# Highlight best model
best_model_name = max(accuracy_scores, key=accuracy_scores.get)
best_accuracy = accuracy_scores[best_model_name]
colors = ['crimson' if model == best_model_name else 'lightgray' for model in accuracy_scores]

plt.figure(figsize=(12, 6))
sns.barplot(x=list(accuracy_scores.keys()), y=list(accuracy_scores.values()), palette=colors)
for i, acc in enumerate(accuracy_scores.values()):
    plt.text(i, acc + 0.01, f"{acc:.2f}", ha='center', va='bottom')
plt.title(f"Best Model: {best_model_name} ({best_accuracy:.2%})")
plt.ylabel("Accuracy")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# Binary subset: Extrovert vs Introvert (if those labels exist)

if set(["Extrovert", "Introvert"]).issubset(set(y.unique())):
    df_ei = df[df[TARGET].isin(["Extrovert", "Introvert"])].copy()
    X_ei = processed_df.loc[df_ei.index].drop(columns=[c for c in processed_df.columns if TARGET in c], errors='ignore')
    y_ei = df_ei[TARGET]

    X_train_ei, X_test_ei, y_train_ei, y_test_ei = train_test_split(
        X_ei, y_ei, test_size=0.2, stratify=y_ei, random_state=RANDOM_STATE
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    clf.fit(X_train_ei, y_train_ei)
    y_pred_ei = clf.predict(X_test_ei)
    print("\nExtrovert vs Introvert Classification Report:\n")
    print(classification_report(y_test_ei, y_pred_ei, zero_division=0))

    # Confusion matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_test_ei, y_pred_ei), annot=True, fmt='d', cmap='Blues',
                xticklabels=["Extrovert", "Introvert"],
                yticklabels=["Extrovert", "Introvert"])
    plt.title("Confusion Matrix: Extrovert vs Introvert")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # Predictions with confidence
    try:
        probs = clf.predict_proba(X_test_ei)
        confidences = np.max(probs, axis=1) * 100
        results_ei = X_test_ei.copy()
        results_ei["Actual"] = y_test_ei.values
        results_ei["Predicted"] = y_pred_ei
        results_ei["Confidence (%)"] = confidences
        print("\n Top 10 Most Confident Extrovert/Introvert Predictions:")
        print(results_ei.sort_values(by="Confidence (%)", ascending=False).head(10))
        plt.figure(figsize=(10, 5))
        sns.histplot(results_ei["Confidence (%)"], bins=20, kde=True)
        plt.title("Prediction Confidence: Extrovert vs Introvert")
        plt.xlabel("Confidence (%)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()
    except Exception:
        print("Model does not provide predict_proba for confidence display.")

# Cross-validated metrics and ROC (multi-class handling)
print("\nRunning cross-validated evaluation (StratifiedKFold)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Ensure we have numeric encoded labels for some metrics
y_encoded_all = le_for_metrics.fit_transform(y)

# Use SVM wrapped in CalibratedClassifierCV to get probabilities
models_for_cv = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM": CalibratedClassifierCV(estimator=SVC(probability=True, kernel='rbf', random_state=RANDOM_STATE)),
    "KNN": KNeighborsClassifier(),
    "LightGBM": LGBMClassifier(random_state=RANDOM_STATE)
}

results = []
roc_data = {}

# For multiclass ROC we need binarized labels
is_binary = len(np.unique(y_encoded_all)) == 2
if not is_binary:
    y_bin_all = LabelEncoder().fit_transform(y)  # we will reuse y_encoded_all above
    # For multi-class ROC we will label-binarize separately when needed
    from sklearn.preprocessing import label_binarize
    y_binarized_full = label_binarize(y_encoded_all, classes=np.unique(y_encoded_all))

for name, model in models_for_cv.items():
    print(f"\nEvaluating {name}...")
    try:
        y_pred = cross_val_predict(model, X, y_encoded_all, cv=cv, method='predict')
    except Exception:
        # fallback: predict via simple cross_val_score inference (not ideal), skip
        print(f"  WARNING: cross_val_predict predict failed for {name}. Skipping.")
        continue

    # try to obtain probabilities
    y_proba = None
    try:
        y_proba = cross_val_predict(model, X, y_encoded_all, cv=cv, method='predict_proba')
    except Exception:
        # try decision_function and convert (binary only)
        try:
            dec = cross_val_predict(model, X, y_encoded_all, cv=cv, method='decision_function')
            # convert decision function to probabilities via softmax for multiclass or sigmoid for binary
            if is_binary:
                # sigmoid
                from scipy.special import expit
                y_proba = np.vstack([1 - expit(dec), expit(dec)]).T
            else:
                # multiclass: apply softmax on axis=1
                from scipy.special import softmax
                if dec.ndim == 1:
                    # cannot convert scalar decision outputs to probs for multiclass
                    y_proba = None
                else:
                    y_proba = softmax(dec, axis=1)
        except Exception:
            y_proba = None

    # metrics (use encoded labels)
    acc = accuracy_score(y_encoded_all, y_pred)
    prec = precision_score(y_encoded_all, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_encoded_all, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_encoded_all, y_pred, average='weighted', zero_division=0)

    # AUC calculation
    auc_score = np.nan
    try:
        if y_proba is not None:
            if is_binary:
                auc_score = roc_auc_score(y_encoded_all, y_proba[:, 1])
            else:
                auc_score = roc_auc_score(y_binarized_full, y_proba, average='macro', multi_class='ovr')
    except Exception:
        auc_score = np.nan

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc_score
    })

    # Save ROC curve data for plotting (binary or multiclass average)
    try:
        if y_proba is not None:
            if is_binary:
                fpr, tpr, _ = roc_curve(y_encoded_all, y_proba[:, 1], pos_label=1)
                roc_data[name] = (fpr, tpr, auc(fpr, tpr))
            else:
                # create fpr/tpr per class
                from sklearn.preprocessing import label_binarize
                y_bin = label_binarize(y_encoded_all, classes=np.unique(y_encoded_all))
                fpr = dict(); tpr = dict(); roc_auc = dict()
                for i in range(y_bin.shape[1]):
                    fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                roc_data[name] = (fpr, tpr, roc_auc)
    except Exception:
        pass

result_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\nModel Performance Table:\n")
print(result_df)

# Plot comparison of metrics (simple)
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
plt.figure(figsize=(14, 8))
for i, metric in enumerate(metrics):
    plt.subplot(2, 2, i + 1)
    sns.barplot(y="Model", x=metric, data=result_df, orient="h")
    plt.title(metric)
    plt.tight_layout()
plt.suptitle("Model Metric Comparison", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# ROC plotting
plt.figure(figsize=(8, 6))
for name, roc_vals in roc_data.items():
    if isinstance(roc_vals[0], dict):  # multiclass
        avg_fpr = np.linspace(0, 1, 100)
        avg_tpr = np.mean([np.interp(avg_fpr, roc_vals[0][i], roc_vals[1][i]) for i in roc_vals[0].keys()], axis=0)
        avg_auc = np.mean(list(roc_vals[2].values()))
        plt.plot(avg_fpr, avg_tpr, label=f"{name} (AUC = {avg_auc:.2f})")
    else:
        fpr, tpr, auc_score = roc_vals
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.show()

# SHAP feature importance
if HAS_SHAP:
    print("\nRunning SHAP on LightGBM model (this may take a while for large datasets)...")
    # fit LGBM on full data (encoded labels are fine)
    lgbm_for_shap = LGBMClassifier(random_state=RANDOM_STATE)
    lgbm_for_shap.fit(X, y)
    explainer = shap.TreeExplainer(lgbm_for_shap)
    shap_values = explainer.shap_values(X)  # list for multiclass, array for binary

    if isinstance(shap_values, list):
        # multiclass: compute mean absolute across classes
        shap_arr = np.vstack([np.abs(sv) for sv in shap_values]).mean(axis=0)
    else:
        shap_arr = np.abs(shap_values).mean(axis=0)

    feature_ranking = pd.DataFrame({
        "feature": X.columns,
        "importance": shap_arr
    }).sort_values("importance", ascending=False)

    print("\nTop features by SHAP importance:\n", feature_ranking.head(15))

    TOP_N = 7
    top_features = feature_ranking["feature"].head(TOP_N).tolist()

    # Train LGBM on top features and evaluate
    X_shap = X[top_features]
    X_train_shap, X_test_shap, y_train_shap, y_test_shap = train_test_split(
        X_shap, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    final_model = LGBMClassifier(random_state=RANDOM_STATE)
    final_model.fit(X_train_shap, y_train_shap)
    acc = final_model.score(X_test_shap, y_test_shap)
    print("Accuracy with SHAP-selected features:", acc)

    # Summary plot (will open a matplotlib window)
    try:
        if isinstance(shap_values, list):
            # shap.summary_plot expects shap_values for one class or a shape. We'll show for class 1 (if exists)
            shap.summary_plot(shap_values[0], X[top_features], show=True)
        else:
            shap.summary_plot(shap_values[:, :len(top_features)], X[top_features], show=True)
    except Exception as e:
        print("Could not display SHAP summary plot:", e)
else:
    print("\nSHAP not installed. Skip SHAP analysis if you don't want it, otherwise `pip install shap`.")

# Final SVM training and save
# Use all processed features
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
svm_rbf.fit(X, y)  # X = processed_df with all features
pickle.dump(svm_rbf, open('svm_rbf_model_all_features.pkl', 'wb'))

import pickle
with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

print("\nSaved fitted preprocessor to 'preprocessor.pkl'")

print("\nSaved SVM model to 'svm_rbf_model.pkl'")

# Done
print("\nAll done!")
