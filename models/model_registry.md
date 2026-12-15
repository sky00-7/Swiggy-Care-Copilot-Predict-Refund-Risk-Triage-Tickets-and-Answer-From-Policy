# Model Registry

| File Name           | Training Data File              | Model Type                                    | Key Hyperparameters                                                                      |   Test ROC AUC |   Test F1 | Date       |
|:--------------------|:--------------------------------|:----------------------------------------------|:-----------------------------------------------------------------------------------------|---------------:|----------:|:-----------|
| models/model_v1.pkl | data/processed/orders_model.csv | Logistic Regression (StandardScaler pipeline) | random_state=42, max_iter=1000                                                           |         0.7903 |    0.3429 | 2026-12-16 |
| models/model_v2.pkl | data/processed/orders_model.csv | XGBClassifier (RandomizedSearchCV champion)   | colsample_bytree=0.85, learning_rate=0.02, max_depth=2, n_estimators=200, subsample=0.85 |         0.7955 |    0.3462 | 2026-12-16 |
