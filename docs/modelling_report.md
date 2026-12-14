# Customer Segmentation Modelling Report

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
