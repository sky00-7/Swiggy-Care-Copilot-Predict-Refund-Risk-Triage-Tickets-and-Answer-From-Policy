# Customer Segments and Refund-Risk Modelling Report

## K-Means Evaluation (K = 2 to 6)

|   K |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |   1761.79 |             0.4815 |
|   3 |    465.91 |             0.7    |
|   4 |    362.45 |             0.5825 |
|   5 |    305.3  |             0.577  |
|   6 |    283.04 |             0.5607 |

## Choice of K

K = 3 is chosen because inertia drops sharply from 1,761.79 (K = 2) to 465.91 (K = 3), forming a clear elbow before flattening out at K = 4 to 6. At the same time, the silhouette score reaches its peak at K = 3 (0.7000), well above K = 2 (0.4815) and K = 4 (0.5825). Together, both metrics confirm that three clusters give the cleanest and best-separated customer segments.

## Segment Profiles (K = 3)

|   segment | business_name           |   customers |   orders_last_90d_mean |   avg_order_value_inr_mean |   customer_tenure_days_mean |   order_refund_rate |
|----------:|:------------------------|------------:|-----------------------:|---------------------------:|----------------------------:|--------------------:|
|         0 | New & Casual Buyers     |         366 |                   2.22 |                     325.95 |                       60.99 |              0.1141 |
|         1 | Loyal Frequent Regulars |         412 |                  14    |                     278.58 |                      704.57 |              0.099  |
|         2 | High-Value Spenders     |         270 |                   5.12 |                     740    |                      510.99 |              0.1278 |

## Train / Test Split (80 / 20 Stratified on `refund_requested`)

| `refund_requested` | `train_count` (80%) | `test_count` (20%) |
|-------------------:|--------------------:|-------------------:|
|                  0 |                2858 |                715 |
|                  1 |                 342 |                 85 |
| **Total**          |            **3200** |            **800** |
| **Refund rate**    |         **10.688%** |        **10.625%** |

## Baseline & Logistic Regression Evaluation

- **Dummy baseline ("always predict no refund") test accuracy:** `0.89375` (`89.38%`, predicting `0` for all `800` test orders where `715` are `0` and `85` are `1`).

Because `refund_requested` is heavily imbalanced (`89.38%` non-refunds vs `10.62%` refunds in the test set), a model that always predicts "no refund" achieves nearly `90%` accuracy while catching `0%` of actual refunds. In refund-risk prediction, missing real refunds is the costly mistake, so metrics focused on the positive class (`precision`, `recall`, `F1`, and `ROC AUC`) are needed instead of accuracy.

### Logistic Regression (StandardScaler fitted on training set only)

|          |   Pred 0 |   Pred 1 |
|:---------|---------:|---------:|
| Actual 0 |      713 |        2 |
| Actual 1 |       67 |       18 |

- **Precision:** `0.9000`
- **Recall:** `0.2118`
- **F1:** `0.3429`
- **ROC AUC:** `0.7903`

### Baseline Random Forest & XGBoost Confusion Matrices (Test Set)

**Random Forest (baseline):**

|          |   Pred 0 |   Pred 1 |
|:---------|---------:|---------:|
| Actual 0 |      714 |        1 |
| Actual 1 |       69 |       16 |

**XGBoost (baseline):**

|          |   Pred 0 |   Pred 1 |
|:---------|---------:|---------:|
| Actual 0 |      704 |       11 |
| Actual 1 |       68 |       17 |

## Model Comparison & 5-Fold Stratified Cross-Validation

| Model               |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |   5-Fold CV ROC AUC Mean |   5-Fold CV ROC AUC Std |
|:--------------------|-----------------:|--------------:|----------:|---------------:|-------------------------:|------------------------:|
| Logistic Regression |           0.9    |        0.2118 |    0.3429 |         0.7903 |                   0.7635 |                  0.0245 |
| Random Forest       |           0.9412 |        0.1882 |    0.3137 |         0.7401 |                   0.7286 |                  0.0191 |
| XGBoost             |           0.6071 |        0.2    |    0.3009 |         0.7069 |                   0.7034 |                  0.0315 |

### Overfitting Check (Training ROC AUC vs. 5-Fold CV Mean ROC AUC)

- **Logistic Regression:** Does **not** suggest meaningful overfitting — training ROC AUC (`0.7866`) exceeds CV mean ROC AUC (`0.7635`) by `0.0231`.
- **Random Forest:** **Yes**, strongly suggests overfitting — training ROC AUC (`1.0000`) exceeds CV mean ROC AUC (`0.7286`) by `0.2714`.
- **XGBoost:** **Yes**, strongly suggests overfitting — training ROC AUC (`1.0000`) exceeds CV mean ROC AUC (`0.7034`) by `0.2966`.

## Hyperparameter Tuning (5-Fold Stratified CV, `roc_auc`)

| Model                              |   Combinations Evaluated |   CV ROC AUC (best_score_) |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |
|:-----------------------------------|-------------------------:|---------------------------:|-----------------:|--------------:|----------:|---------------:|
| Tuned Random Forest (GridSearchCV) |                       36 |                     0.7641 |           1      |        0.1765 |    0.3    |         0.7774 |
| Tuned XGBoost (RandomizedSearchCV) |                       20 |                     0.774  |           0.9474 |        0.2118 |    0.3462 |         0.7955 |

Random Forest best_params_: {'max_depth': 6, 'min_samples_leaf': 5, 'n_estimators': 300}
XGBoost best_params_: {'subsample': 0.85, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.02, 'colsample_bytree': 0.85}

- **Scoring & search:** Tuned with 5-fold stratified CV on `X_train` using `roc_auc` (threshold-independent ranking metric suited to the ~10.7% positive imbalance), comparing 36 grid combinations for Random Forest against `n_iter=20` randomized combinations for XGBoost.
- **Champion:** **Tuned XGBoost** (`0.7740`), selected strictly by cross-validated `roc_auc` score (above Tuned Random Forest at `0.7641` and Logistic Regression at `0.7635`), not by test-set score.

### Tuned Models Confusion Matrices (Test Set, Default Threshold `0.5`)

**Tuned Random Forest (`GridSearchCV`):**

|          |   Pred 0 |   Pred 1 |
|:---------|---------:|---------:|
| Actual 0 |      715 |        0 |
| Actual 1 |       70 |       15 |

**Tuned XGBoost (`RandomizedSearchCV` Champion):**

|          |   Pred 0 |   Pred 1 |
|:---------|---------:|---------:|
| Actual 0 |      714 |        1 |
| Actual 1 |       67 |       18 |

## Decision threshold with a cost

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------:|
|         0.2 |  654 |   61 |   47 |   38 |      0.3838 |   0.4471 | 0.413  |         6555 |
|         0.3 |  698 |   17 |   60 |   25 |      0.5952 |   0.2941 | 0.3937 |         7455 |
|         0.4 |  711 |    4 |   65 |   20 |      0.8333 |   0.2353 | 0.367  |         7860 |
|         0.5 |  714 |    1 |   67 |   18 |      0.9474 |   0.2118 | 0.3462 |         8055 |

Cheapest threshold: 0.2 (Cost: INR 6555)

*Limitation:* Selecting `RISK_THRESHOLD = 0.2` from this threshold-cost table is a decision made on the test set, which uses test-set outcomes and may slightly understate true out-of-sample cost compared to tuning the threshold on a separate validation split.

## Regularization and Interpretation

## L2 vs. L1 Logistic Regression (`StandardScaler`, `alpha=1.0`, `solver="liblinear"`)

- **Solver used:** `liblinear` (required instead of `lbfgs`, which raises an error for L1 regularization; `l1_ratio=0.0` for L2, `l1_ratio=1.0` for L1).
- **L2 exact zero coefficients:** `0` out of `36`
- **L1 exact zero coefficients:** `8` out of `36`
- **Features removed by L1:** `delivery_distance_km`, `promised_eta_min`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Wallet`, `segment_1`, `segment_2`

## Random Forest Out-of-Bag Score & Top 10 Features

- **Random Forest OOB score (`oob_score_`):** `0.9031`

| Feature              |   Impurity Importance |   Permutation Importance (ROC AUC) |   Perm Std |
|:---------------------|----------------------:|-----------------------------------:|-----------:|
| delay_min            |                0.2283 |                             0.0336 |     0.0142 |
| delay_ratio          |                0.2092 |                             0.0457 |     0.0174 |
| actual_delivery_min  |                0.1869 |                             0.0158 |     0.0070 |
| restaurant_rating    |                0.0496 |                             0.0196 |     0.0082 |
| delivery_distance_km |                0.0357 |                            -0.0016 |     0.0037 |
| order_hour           |                0.0308 |                            -0.0061 |     0.0033 |
| value_per_item       |                0.0294 |                            -0.0023 |     0.0023 |
| promised_eta_min     |                0.0288 |                            -0.0030 |     0.0029 |
| customer_tenure_days |                0.0277 |                             0.0010 |     0.0007 |
| avg_order_value_inr  |                0.0246 |                            -0.0017 |     0.0027 |

- **Business sense:** Yes — the top four features (`delay_min`, `delay_ratio`, `actual_delivery_min`, and `restaurant_rating`) make clear business sense because late deliveries and lower-rated restaurants directly drive customer dissatisfaction and refund claims. The remaining six features reflect plausible order and customer context (`delivery_distance_km`, `order_hour`, `value_per_item`, `promised_eta_min`, `customer_tenure_days`, `avg_order_value_inr`), though their much smaller impurity scores indicate secondary influence.

- **Features carrying no real signal (permutation importance on `x_test` with `scoring="roc_auc"`):** Only the top four features show meaningful positive `roc_auc` signal (`delay_ratio` `+0.0457`, `delay_min` `+0.0336`, `restaurant_rating` `+0.0196`, `actual_delivery_min` `+0.0158`); the remaining six — `order_hour` (`-0.0061`), `promised_eta_min` (`-0.0030`), `value_per_item` (`-0.0023`), `avg_order_value_inr` (`-0.0017`), `delivery_distance_km` (`-0.0016`), and `customer_tenure_days` (`+0.0010`) — carry no real out-of-sample signal (negative or near-zero within noise).

## Fairness Check (`city_tier` at `RISK_THRESHOLD = 0.2`)

| city_tier   |   Test N |   Positive Count |   Predicted Risky Share |   Recall |   Precision |
|:------------|---------:|-----------------:|------------------------:|---------:|------------:|
| Metro       |      634 |               67 |                  0.1088 |   0.4328 |      0.4203 |
| Tier-2      |      166 |               18 |                  0.1807 |   0.5    |      0.3    |

- **Absolute gaps (`|Metro - Tier-2|`, indicative only since `Tier-2` has only `18` positive test orders):**
- **Predicted Risky Share (Demographic Parity) gap:** `0.0719` — borderline/not ideal (`Tier-2` is flagged ~1.66× as often despite nearly identical base rates of `10.84%` vs. `10.57%`).
- **Recall (Equalized Odds) gap:** `0.0672` — acceptable (~1 order difference out of `18`, and `Tier-2` is not under-detected).
- **Precision gap:** `0.1203` — not acceptable if sustained (`70%` of `Tier-2` flags are false alarms vs. `58%` in `Metro`).
- **Concrete mitigation:** Apply **group-specific threshold calibration** on validation/CV probabilities (raising the `Tier-2` threshold slightly above `0.2`) to bring `Tier-2` predicted risky share and precision closer to `Metro` while monitoring recall.

### Multi-Group Fairness Audit (`python src/predict.py --all-groups`, `RISK_THRESHOLD = 0.2`)

Max–min gap summary across all 6 available attributes on the 800-row stratified test split (`model_v2.pkl`):

| Attribute        |   Groups |   Max Risky Share Gap |   Max Recall Gap |   Max Precision Gap |
|:-----------------|---------:|----------------------:|-----------------:|--------------------:|
| city_tier        |        2 |                0.0719 |           0.0672 |              0.1203 |
| membership_level |        3 |                0.0508 |           0.1551 |              0.1250 |
| payment_mode     |        4 |                0.0108 |           0.2614 |              0.3041 |
| cuisine_category |        6 |                0.0745 |           0.4667 |              0.5758 |
| weather          |        2 |                0.1812 |           0.1899 |              0.1030 |
| age_band         |        3 |                0.0402 |           0.1936 |              0.1501 |

Per-group breakdown:

| Attribute        | Group            |   Test N |   Positive Count |   Predicted Risky Share |   Recall |   Precision |
|:-----------------|:-----------------|---------:|-----------------:|------------------------:|---------:|------------:|
| city_tier        | Metro            |      634 |               67 |                  0.1088 |   0.4328 |      0.4203 |
| city_tier        | Tier-2           |      166 |               18 |                  0.1807 |   0.5000 |      0.3000 |
| membership_level | Basic            |      133 |               15 |                  0.1203 |   0.3333 |      0.3125 |
| membership_level | Silver           |      221 |               27 |                  0.1584 |   0.4444 |      0.3429 |
| membership_level | Gold             |      446 |               43 |                  0.1076 |   0.4884 |      0.4375 |
| payment_mode     | Card             |      137 |               11 |                  0.1314 |   0.3636 |      0.2222 |
| payment_mode     | Cash on Delivery |      154 |               16 |                  0.1234 |   0.6250 |      0.5263 |
| payment_mode     | UPI              |      423 |               49 |                  0.1206 |   0.3878 |      0.3725 |
| payment_mode     | Wallet           |       86 |                9 |                  0.1279 |   0.5556 |      0.4545 |
| cuisine_category | Biryani          |      150 |               17 |                  0.1333 |   0.4118 |      0.3500 |
| cuisine_category | Chinese          |       95 |               17 |                  0.0947 |   0.3529 |      0.6667 |
| cuisine_category | Desserts         |       65 |                5 |                  0.1692 |   0.2000 |      0.0909 |
| cuisine_category | Fast Food        |      179 |               18 |                  0.1229 |   0.4444 |      0.3636 |
| cuisine_category | North Indian     |      192 |               18 |                  0.1198 |   0.6667 |      0.5217 |
| cuisine_category | South Indian     |      119 |               10 |                  0.1176 |   0.4000 |      0.2857 |
| weather          | Clear            |      640 |               61 |                  0.0875 |   0.3934 |      0.4286 |
| weather          | Rain             |      160 |               24 |                  0.2687 |   0.5833 |      0.3256 |
| age_band         | 18-29            |      191 |               23 |                  0.1257 |   0.4348 |      0.4167 |
| age_band         | 30-44            |      260 |               31 |                  0.1462 |   0.5484 |      0.4474 |
| age_band         | 45+              |      349 |               31 |                  0.1060 |   0.3548 |      0.2973 |

- **Key observations:** `payment_mode` has a narrow risky-share gap (`0.0108`), while `weather` shows the largest operational risky-share gap (`0.1812`, `Rain` `0.2687` vs `Clear` `0.0875`). Large recall/precision gaps in `cuisine_category` (`Desserts` has only `5` positives) and `payment_mode` (`Wallet` `9`, `Card` `11`) reflect small subgroup counts and reinforce the need for more data and validation-set calibration before production use.