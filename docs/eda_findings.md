Part A
Task 4
a. Calculate the five-number summary (min, Q1, median, Q3, and max) before cleaning

        order_value_inr  delivery_distance_km  actual_delivery_min  restaurant_rating
min          95.000000              0.400000            13.000000           2.500000
25%         244.750000              2.400000            39.000000           3.700000
50%         312.000000              3.700000            49.000000           4.100000
75%         430.000000              5.400000            59.000000           4.400000
max        8874.000000             14.000000           290.000000           5.000000

 order_value_inr is the most skewed because it has the largest positive skewness

b.
Number of outliers in order_value_inr: 421
Number of outliers in delivery_distance_km: 106
Number of outliers in actual_delivery_min: 108
Number of outliers in restaurant_rating: 13

c. correlation between 4 columns.
                      order_value_inr  delivery_distance_km  actual_delivery_min  restaurant_rating
order_value_inr              1.000000             -0.008124            -0.010027           0.013480
delivery_distance_km        -0.008124              1.000000             0.519881          -0.008338
actual_delivery_min         -0.010027              0.519881             1.000000           0.004996
restaurant_rating            0.013480             -0.008338             0.004996           1.000000

d. Refund percentage using group-by aggregation.
            refund_percentage
city_tier                   
Tier-2             13.126492
Metro              10.055521
                  refund_percentage
payment_mode                       
Cash on Delivery          12.068966
Wallet                    11.483254
Card                      10.949868
UPI                       10.009058
         refund_percentage
weather                   
Rain             14.468630
Clear             9.790846