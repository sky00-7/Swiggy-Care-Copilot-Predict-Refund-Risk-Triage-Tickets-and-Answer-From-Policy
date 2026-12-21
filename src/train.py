from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

if __name__ == "__main__":
    df = pd.get_dummies(pd.read_csv("data/processed/orders_model.csv"), columns=["segment"], dtype=int)
    X = df.drop(columns=["refund_requested"]).select_dtypes(include=["number", "bool"])
    y = df["refund_requested"]

    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Print train/test split class counts and refund rates
    '''
    print(f"Train counts: {y_train.value_counts().sort_index().to_dict()} | rate: {y_train.mean() * 100:.3f}%")
    print(f"Test counts:  {y_test.value_counts().sort_index().to_dict()} | rate: {y_test.mean() * 100:.3f}%")
    '''

    # Print dummy baseline ("always predict no refund") test accuracy
    '''
    print(f"Dummy baseline (always predict 0) test accuracy: {(y_test == 0).mean():.5f}")
    '''

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000)),
        "Random Forest": RandomForestClassifier(oob_score=True, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    }

    rows = []
    for name, model in models.items():
        cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(x_train, y_train)

        y_pred = model.predict(x_test)
        y_prob = model.predict_proba(x_test)[:, 1]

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
    '''
    print(pd.DataFrame(rows).to_markdown(index=False))
    '''

    # Print baseline test confusion matrices and overfitting check (Training ROC AUC vs. 5-Fold CV Mean ROC AUC)
    '''
    for name, model in models.items():
        cm_df = pd.DataFrame(
            confusion_matrix(y_test, model.predict(x_test)),
            index=["Actual 0", "Actual 1"],
            columns=["Pred 0", "Pred 1"],
        )
        print(f"\n{name} Confusion Matrix:\n{cm_df.to_markdown()}")
        train_auc = roc_auc_score(y_train, model.predict_proba(x_train)[:, 1])
        cv_mean = next(r["5-Fold CV ROC AUC Mean"] for r in rows if r["Model"] == name)
        print(f"{name} Training ROC AUC: {train_auc:.4f} | CV Mean ROC AUC: {cv_mean:.4f} | Gap: {train_auc - cv_mean:.4f}")
    '''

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
    rf_search.fit(x_train, y_train)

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
    xgb_search.fit(x_train, y_train)

    tuned_rows = []
    for name, search in [("Tuned Random Forest (GridSearchCV)", rf_search), ("Tuned XGBoost (RandomizedSearchCV)", xgb_search)]:
        best_model = search.best_estimator_
        y_pred = best_model.predict(x_test)
        y_prob = best_model.predict_proba(x_test)[:, 1]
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
    '''
    print("\nTuned Models:")
    print(pd.DataFrame(tuned_rows).to_markdown(index=False))
    print(f"\nRandom Forest best_params_: {rf_search.best_params_}")
    print(f"XGBoost best_params_: {xgb_search.best_params_}")
    '''

    # Print tuned model test confusion matrices (default threshold 0.5)
    '''
    for name, search in [("Tuned Random Forest", rf_search), ("Tuned XGBoost", xgb_search)]:
        cm_df = pd.DataFrame(
            confusion_matrix(y_test, search.best_estimator_.predict(x_test)),
            index=["Actual 0", "Actual 1"],
            columns=["Pred 0", "Pred 1"],
        )
        print(f"\n{name} Confusion Matrix:\n{cm_df.to_markdown()}")
    '''

    # Use the champion model (Tuned XGBoost from RandomizedSearchCV)
    champion = xgb_search.best_estimator_
    y_prob_champ = champion.predict_proba(x_test)[:, 1]

    # Evaluate champion across probability thresholds using INR 15/FP and INR 120/FN
    threshold_rows = []
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        y_pred_t = (y_prob_champ >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t).ravel()
        total_cost = 15 * fp + 120 * fn
        threshold_rows.append({
            "Threshold": threshold,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Precision": round(precision_score(y_test, y_pred_t), 4),
            "Recall": round(recall_score(y_test, y_pred_t), 4),
            "F1": round(f1_score(y_test, y_pred_t), 4),
            "Cost (INR)": int(total_cost),
        })

    best_row = min(threshold_rows, key=lambda r: r["Cost (INR)"])
    best_threshold = best_row["Threshold"]

    # Print threshold sweep table and cheapest threshold for Tuned XGBoost
    '''
    print(pd.DataFrame(threshold_rows).to_markdown(index=False))
    print(f"\nCheapest threshold: {best_threshold} (Cost: INR {best_row['Cost (INR)']})")
    '''

    # Regularization comparison: L2 vs L1 Logistic Regression (alpha=1.0, solver="liblinear")
    lr_l2 = make_pipeline(
        StandardScaler(),
        LogisticRegression(l1_ratio=0.0, alpha=1.0, solver="liblinear", max_iter=1000, random_state=42),
    )
    lr_l1 = make_pipeline(
        StandardScaler(),
        LogisticRegression(l1_ratio=1.0, alpha=1.0, solver="liblinear", max_iter=1000, random_state=42),
    )
    lr_l2.fit(x_train, y_train)
    lr_l1.fit(x_train, y_train)

    l2_coefs = lr_l2.named_steps["logisticregression"].coef_[0]
    l1_coefs = lr_l1.named_steps["logisticregression"].coef_[0]
    l1_zero_features = X.columns[l1_coefs == 0].tolist()

    # Print L2 vs L1 regularization comparison
    '''
    print(f"Solver: liblinear | alpha=1.0 | Total features: {len(X.columns)}")
    print(f"L2 exact zero coefficients: {int((l2_coefs == 0).sum())}")
    print(f"L1 exact zero coefficients: {int((l1_coefs == 0).sum())}")
    print("Features removed by L1:", l1_zero_features)
    '''

    # Random Forest OOB score, top 10 impurity importances, and test-set permutation importance (roc_auc)
    rf_model = rf_search.best_estimator_
    # Print Random Forest OOB score
    '''
    print(f"\nRandom Forest OOB score: {rf_model.oob_score_:.4f}")
    '''

    perm = permutation_importance(
        rf_model, x_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    imp_df = (
        pd.DataFrame({
            "Feature": X.columns,
            "Impurity Importance": rf_model.feature_importances_,
            "Permutation Importance (ROC AUC)": perm.importances_mean,
            "Perm Std": perm.importances_std,
        })
        .sort_values("Impurity Importance", ascending=False)
        .head(10)
    )
    # Print top 10 Random Forest impurity and permutation importances
    '''
    print(imp_df.to_markdown(index=False, floatfmt=".4f"))
    '''

    # Save best untuned baseline (v1) and tuned champion (v2) with joblib, and update model_registry.md
    root_dir = Path(__file__).resolve().parent.parent
    models_dir = root_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    best_baseline_row = max(rows, key=lambda r: r["5-Fold CV ROC AUC Mean"])
    best_baseline_name = best_baseline_row["Model"]
    best_baseline_model = models[best_baseline_name]

    v1_path = models_dir / "model_v1.pkl"
    v2_path = models_dir / "model_v2.pkl"
    joblib.dump(best_baseline_model, v1_path)
    joblib.dump(champion, v2_path)

    champ_y_pred = champion.predict(x_test)
    champ_y_prob = champion.predict_proba(x_test)[:, 1]
    today_str = date.today().isoformat()

    registry_df = pd.DataFrame([
        {
            "File Name": "models/model_v1.pkl",
            "Training Data File": "data/processed/orders_model.csv",
            "Model Type": f"{best_baseline_name} (StandardScaler pipeline)",
            "Key Hyperparameters": "random_state=42, max_iter=1000",
            "Test ROC AUC": best_baseline_row["Test ROC AUC"],
            "Test F1": best_baseline_row["Test F1"],
            "Date": today_str,
        },
        {
            "File Name": "models/model_v2.pkl",
            "Training Data File": "data/processed/orders_model.csv",
            "Model Type": "XGBClassifier (RandomizedSearchCV champion)",
            "Key Hyperparameters": ", ".join(f"{k}={v}" for k, v in sorted(xgb_search.best_params_.items())),
            "Test ROC AUC": round(roc_auc_score(y_test, champ_y_prob), 4),
            "Test F1": round(f1_score(y_test, champ_y_pred), 4),
            "Date": today_str,
        },
    ])
    registry_path = models_dir / "model_registry.md"
    registry_path.write_text("# Model Registry\n\n" + registry_df.to_markdown(index=False) + "\n", encoding="utf-8")
