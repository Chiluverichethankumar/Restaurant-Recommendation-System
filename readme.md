# Restaurant Recommendation System for Soulpage IT Solutions Intern Assignment


## Overview
This document summarizes the findings and insights from the exploratory data analysis (EDA) conducted on the datasets for the Soulpage IT Solutions Data Scientist Intern Assignment. The goal is to build a restaurant recommendation system by predicting which vendors test customers will order from, based on historical order data. The EDA focuses on understanding customer behavior, vendor popularity, and key features (e.g., distance) that influence orders, using datasets: train_customers.csv, train_locations.csv, orders.csv, vendors.csv, test_customers.csv, and test_locations.csv.

### requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

### Dataset Summary


- Train Customers: 34,674 customers with details like age, gender, and language.
- Train Locations: 59,503 locations, averaging ~1.7 locations per customer, with latitude, longitude, and location type (e.g., Home, Work).
- Orders: 270,244 orders linking customers to vendors and locations, with details like grand total and item count.
- Vendors: 100 vendors, all restaurants, with metadata like ratings and cuisine tags (e.g., Burgers, Desserts).
- Test Customers: 9,768 customers, similar to train customers, for whom predictions are needed.
- Test Locations: Locations for test customers, with similar structure to train locations.
- Insight: The large order dataset (270,244) and small vendor set (100) suggest a focus on predicting customer preferences across a fixed set of restaurants. The test set size indicates ~1.9M predictions (9,768 customers × ~2 locations × 100 vendors).


### Missing Values





- Train Customers:

```bash

- dob: 91% missing (31,628/34,674), imputed with median.

- gender: 35% missing (12,154/34,674), set to 0 (Female or unknown).

- language: 39% missing (13,575/34,674), one-hot encoded.

```


- Orders:
```bash
# vendor_rating: 83% missing (225,024/270,244), filled with mean.

- Other columns (e.g., delivery_time, promo_code): 50-98% missing, not used in analysis.

# Insight: High missing values in dob and vendor_rating reduce their reliability, emphasizing the need for robust features like distance.
```

### Customers:

```bash
- age: Mean ~32 years (after clipping to 0-100), skewed due to median imputation.

- gender: ~65% Male (after mapping Male=1, Female/unknown=0).
```

### Orders:
```bash


- grand_total: Mean ~15.4, max 783.8 (potential outlier).

- item_count: Mean ~2.4 items, indicating small orders.

- vendor_rating: Mean ~4.3, but sparse due to missing data.

- Vendors: 100 unique vendors.

- Customers: 34,523 unique customers (slightly less than 34,674 rows, indicating duplicates).

# Insight: Customers are relatively young, orders are small, and sparse ratings limit their utility. The fixed vendor set simplifies predictions.
```
### Customer Behavior
```bash

- Average Orders per Customer: ~7.8 orders (270,244/34,523).

- Finding: Some customers have few orders, making predictions challenging for sparse data. Frequent customers provide stronger patterns for the model.


- Insight: Adding a feature like order frequency (e.g., order_freq) can capture customer activity levels.
```

## Vendor Popularity


- Top 10 Vendors: A few vendors dominate orders (e.g., vendor 4 likely has thousands of orders, visualized in bar plot).



- Finding: Popular vendors are likely preferred due to quality, cuisine, or proximity.



- Insight: A vendor_popularity feature (order count per vendor) can boost model performance by prioritizing frequently ordered vendors.

## Distance Analysis

- Calculation: Merged orders with train_locations and vendors to compute Euclidean distance between customer (latitude_x, longitude_x) and vendor (latitude_y, longitude_y) for each order.



- Histogram: Distance distribution peaks near 0, with most orders within 5 units (visualized in histogram).



- Finding: Customers strongly prefer nearby vendors, likely due to faster delivery and lower costs.



- Insight: Distance is a critical feature for the recommendation model, as proximity drives order decisions. The masked coordinates (e.g., latitude=126.032278) are suitable for relative distance calculations.

### Age Distribution


- Histogram: Customer ages peak around 32, with a spike due to 91% missing dob filled with median.



- Finding: Age data is less reliable due to imputation, but younger customers (~20-40) dominate.



- Insight: Age may influence cuisine preferences (e.g., fast food for younger customers), but its impact is limited by missing data.

### Location Type


- Bar Plot: Orders by location type (e.g., loc_type_Home, loc_type_Work) show more orders from Home than Work.



- Finding: Home locations are more common for orders, possibly due to larger or more frequent orders.



- Insight: Location type is a useful feature, as order patterns may differ (e.g., larger orders at home).

### Correlations

- Features Analyzed: distance, grand_total, vendor_rating.

- Correlation Matrix: Weak correlations (near 0), likely due to sparse vendor_rating and varied grand_total.

- Finding: Distance has little direct correlation with order cost or rating, but its importance is evident in the histogram.

- Insight: Distance’s predictive power lies in its distribution (low distances preferred), not correlations with other features.

## Implications for Recommendation System

- Key Features: Distance, vendor popularity, and location type are critical for predicting orders. Age and gender are less reliable due to missing data.



- Model Guidance: The XGBoost model should prioritize distance (low values increase likelihood of target=1) and incorporate vendor_popularity and order_freq to capture trends.



- Submission: Insights ensure the model predicts some target=1 (e.g., ICE2DJP X 0 X 4,1) for nearby or popular vendors, avoiding all-zeros in submission.csv.


## Conclusion

- The EDA reveals that proximity (low distances), vendor popularity, and location type (Home vs. Work) are key drivers of customer orders. Sparse data (e.g., missing dob, vendor_rating) highlights the need for robust features like distance and order frequency. These insights guide the XGBoost model to predict vendor preferences accurately, improving the quality of submission.csv for the recommendation system.