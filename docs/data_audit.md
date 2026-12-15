#shape
|    0 |   1 |
|-----:|----:|
| 4080 |  21 |
#datatype
|                      | dtypes   |
|:---------------------|:---------|
| order_id             | str      |
| customer_id          | str      |
| order_date           | str      |
| order_hour           | int64    |
| city                 | str      |
| city_tier            | str      |
| cuisine_category     | str      |
| membership_level     | str      |
| payment_mode         | str      |
| weather              | str      |
| items_count          | int64    |
| order_value_inr      | int64    |
| delivery_distance_km | float64  |
| promised_eta_min     | int64    |
| actual_delivery_min  | int64    |
| restaurant_rating    | float64  |
| customer_age         | float64  |
| customer_tenure_days | int64    |
| orders_last_90d      | int64    |
| avg_order_value_inr  | int64    |
| refund_requested     | int64    |

#numbers of missing values
|                      |   missing_values |
|:---------------------|-----------------:|
| order_id             |                0 |
| customer_id          |                0 |
| order_date           |                0 |
| order_hour           |                0 |
| city                 |                0 |
| city_tier            |                0 |
| cuisine_category     |                0 |
| membership_level     |                0 |
| payment_mode         |                0 |
| weather              |                0 |
| items_count          |                0 |
| order_value_inr      |                0 |
| delivery_distance_km |                0 |
| promised_eta_min     |                0 |
| actual_delivery_min  |                0 |
| restaurant_rating    |              169 |
| customer_age         |              195 |
| customer_tenure_days |                0 |
| orders_last_90d      |                0 |
| avg_order_value_inr  |                0 |
| refund_requested     |                0 |

#duplicate rows
|    |   duplicate_rows |
|---:|-----------------:|
|  0 |               80 |

#numeric summary
|                      |   count |       mean |        std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|-----------:|-----------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.2833   |   3.78039  |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.58922  |   1.58362  |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344    | 370.4      |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13203  |   2.36874  |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.5123   |   9.91718  |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.9583   |  18.8397   |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08405  |   0.491884 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.7977   |  13.8887   |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574    | 293.422    |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913    |   5.77506  |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72     | 184.174    | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.106863 |   0.308977 |   0   |   0    |   0   |   0   |     1 |


## Part A — Task 5: Data Cleaning Decisions

- Missing `restaurant_rating` values were filled with the mean restaurant rating. This preserves the mean of the observed ratings.

- Missing `customer_age` values were filled with the median customer age because the median is less affected by extreme values.

- A Boolean column, `is_high_value_order`, was added to flag `order_value_inr` outliers detected using the IQR rule. The rows were not deleted because high-value orders may represent valid customer purchases.


## Feature Engineering Decisions

- `distance_band` bins `delivery_distance_km` (0.4 to 14.0 km) using edges `[0, 3, 6, 9, inf]` (`include_lowest=True`) with labels `near`, `medium`, `far`, and `very_far`, ensuring every row lands in a band.

- `membership_level_code` uses an explicit ordinal mapping (`Basic=0`, `Silver=1`, `Gold=2`) because alphabetical integer encoding would assign `Basic=0`, `Gold=1`, `Silver=2` and wrongly rank `Gold` below `Silver`. Using the explicit tier order preserves the true progression `Basic < Silver < Gold` so downstream models interpret higher numbers as higher membership tiers.

- Feature scaling is deferred to Part B modelling so the scaler is fitted only on the training split after train/test splitting, preventing test-set data leakage and keeping evaluation honest.

- **Known simplification:** Part A cleaning statistics and Part B segmentation statistics are computed across all rows by design.
