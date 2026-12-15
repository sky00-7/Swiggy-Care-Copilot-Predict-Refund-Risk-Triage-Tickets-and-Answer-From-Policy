import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

df = pd.get_dummies(pd.read_csv("data/processed/orders_model.csv"), columns=["segment"], dtype=int)
X = df.drop(columns=["refund_requested"]).select_dtypes(include=["number", "bool"])
y = df["refund_requested"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000)),
    "Random Forest": RandomForestClassifier(oob_score=True, random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
}

rows = []
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    rows.append({
        "Model": name,
        "Test Precision": round(precision_score(y_test, y_pred), 4),
        "Test Recall": round(recall_score(y_test, y_pred), 4),
        "Test F1": round(f1_score(y_test, y_pred), 4),
        "Test ROC AUC": round(roc_auc_score(y_test, y_prob), 4),
        "5-Fold CV ROC AUC Mean": round(cv_mean, 4),
        "5-Fold CV ROC AUC Std": round(cv_std, 4),
    })

# Print baseline comparison table (test metrics and 5-fold CV ROC AUC) for LR, RF, and XGBoost
# print(pd.DataFrame(rows).to_markdown(index=False))

rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 10, None],
    "min_samples_leaf": [1, 3, 5],
}
rf_search = GridSearchCV(
    estimator=RandomForestClassifier(oob_score=True, random_state=42),
    param_grid=rf_param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
)
rf_search.fit(X_train, y_train)

xgb_param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}
xgb_search = RandomizedSearchCV(
    estimator=XGBClassifier(random_state=42, eval_metric="logloss"),
    param_distributions=xgb_param_dist,
    n_iter=20,
    cv=cv,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
)
xgb_search.fit(X_train, y_train)

tuned_rows = []
for name, search in [("Tuned Random Forest (GridSearchCV)", rf_search), ("Tuned XGBoost (RandomizedSearchCV)", xgb_search)]:
    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    tuned_rows.append({
        "Model": name,
        "Combinations Evaluated": len(search.cv_results_["params"]),
        "CV ROC AUC (best_score_)": round(search.best_score_, 4),
        "Test Precision": round(precision_score(y_test, y_pred), 4),
        "Test Recall": round(recall_score(y_test, y_pred), 4),
        "Test F1": round(f1_score(y_test, y_pred), 4),
        "Test ROC AUC": round(roc_auc_score(y_test, y_prob), 4),
    })

# Print tuned Random Forest and XGBoost evaluation table and best hyperparameters
# print("\nTuned Models:")
# print(pd.DataFrame(tuned_rows).to_markdown(index=False))
# print(f"\nRandom Forest best_params_: {rf_search.best_params_}")
# print(f"XGBoost best_params_: {xgb_search.best_params_}")
