# Customer Churn Classification & Revenue Exposure Prioritization

# Project Overview

This project analyzes historical customer churn patterns in a fictional telecommunications company in California using a Q3 snapshot of 7,043 customer records. It combines exploratory data analysis, statistical testing, and machine learning to examine customer characteristics associated with churn and support customer retention prioritization.

Four machine learning algorithms—Logistic Regression, Decision Tree, Random Forest, and XGBoost—were benchmarked across two feature sets, resulting in eight model configurations. XGBoost-B with Sigmoid Calibration was selected as the final model, achieving **0.7133 Average Precision** and **0.8721 ROC-AUC** on the held-out test set.

To support customer retention decisions under limited outreach capacity, a revenue-weighted ranking strategy was developed by combining predicted churn probability with monthly charges. On the held-out test set, the strategy achieved **70% Precision@30**, identifying 21 actual churners among 30 prioritized customers and capturing **10.16% of the total historical monthly charges associated with actual churners in the test set**.

The project is framed as historical customer churn classification and customer prioritization simulation rather than a validated future-period churn prediction system, due to the absence of individual observation timestamps and precise churn event dates.

# Business Understanding

## 1. Business Background

Telecommunications companies operate subscription-based services with customers having different demographic characteristics, service preferences, contract terms, and payment methods. Customer churn can disrupt ongoing customer relationships and put recurring revenue at risk.

Understanding customer churn is therefore important for identifying customer groups that may require retention attention. However, when retention resources are limited, identifying customers who may churn is not sufficient. Businesses also need a structured approach to determine which customers should be prioritized for retention outreach.

## 2. Business Problem

The Q3 customer snapshot contains 7,043 records, of which 1,869 customers (26.54%) are recorded as churned. This indicates a notable level of historical customer churn within the dataset.

However, the overall churn rate does not reveal which individual customers should receive retention attention. A customer-level assessment is needed to understand historical churn patterns, estimate churn probabilities, and prioritize customers based on their monthly-charge exposure.

To represent limited retention outreach capacity, this project evaluates three assumed contact scenarios: 100, 200, and 300 customers per campaign. The 200-customer scenario is selected as the primary reference for the final prioritization policy. These capacities are simulation assumptions rather than verified operational limits of the fictional company.

## 3. Business Questions

1. What customer characteristics are associated with historical churn?
2. How effectively can machine learning models distinguish customers recorded as churned from those who stayed and generate useful churn probability estimates?
3. Under limited outreach capacity, which customers should be prioritized by combining churn probability with monthly-charge exposure?

## 4. Project Objectives

**Data Science Objectives**

- Analyze historical customer characteristics and churn patterns through exploratory data analysis and statistical testing.
- Develop and compare machine learning classification models across different feature sets using cross-validation and hyperparameter tuning.
- Evaluate model discrimination, classification performance, and probability calibration on validation and held-out test data.

**Business Objectives**

- Develop a customer ranking strategy by combining predicted churn probability with monthly charges.
- Evaluate customer prioritization across simulated outreach capacities of 100, 200, and 300 customers per campaign.
- Build a four-segment retention priority matrix to support differentiated customer outreach strategies.

## 5. KPIs & Evaluation Metrics

| Evaluation Area | Metrics | Purpose |
|---|---|---|
| Model Selection | Average Precision | Compare positive-class ranking performance under class imbalance |
| Classification | Precision, Recall, F1-score, Balanced Accuracy, ROC-AUC | Evaluate classification performance and model discrimination |
| Probability Quality | Brier Score, ECE, Calibration Curve | Assess the reliability of predicted churn probabilities |
| Customer Prioritization | Precision@K, Recall@K, False Positives@K | Evaluate the quality of the prioritized customer list |
| Monthly-Charge Exposure | Revenue Exposure Capture@K | Measure the share of historical monthly charges from actual churners in the evaluation set represented in the Top-K list |
| Operational Constraints | Assumed Contact Capacity | Evaluate prioritization under different outreach capacity scenarios |

The primary model selection metric is Average Precision. Classification threshold and customer prioritization are evaluated separately: threshold-based metrics assess binary predictions, while Top-K metrics assess the quality of the ranked customer list.

## Dataset Description

### Dataset Source & Scope

This project uses the Telco Customer Churn dataset, representing a fictional telecommunications company operating in California. The dataset contains a Q3 snapshot of **7,043 customer records**, with each row representing an individual customer.

The data provides information about customer demographics, subscribed telecommunication services, contract arrangements, payment methods, billing information, and customer churn status.

The target variable is `churn_value`, which identifies whether a customer is recorded as churned or non-churned during the observed period.

**Dataset Source:** [Why Do Customers Leave? Can You Spot the Churners?](https://www.kaggle.com/datasets/hassanelfattmi/why-do-customers-leave-can-you-spot-the-churners)  
**License:** [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)

### Data Sources & Integration

The dataset consists of five related CSV files containing customer information, online services, payment information, service options, and customer status analysis.

The tables were consolidated using `customer_id` as the join key through left joins with one-to-one validation. Before integration, overlapping service columns in the service options table were removed to prevent duplicate columns.

The initial merged dataset contained **7,043 customer records and 44 columns**.

### Dataset Structure

The initial merged dataset consists of **7,043 rows and 44 columns**, with one record representing one customer.

Three additional helper columns were subsequently created for data quality and consistency checks: `offer_missing_flag`, `revenue_difference`, and `tenure_charge_anomaly`. This resulted in a 47-column analytical dataframe.

The dataset contains numerical and categorical variables. Column names were standardized to lowercase and snake_case formatting.

A duplicate check confirmed **7,043 unique customer IDs**, with no duplicate rows or duplicate customer identifiers.

### Feature Overview

The dataset contains customer information across several business domains:

| Feature Group | Example Variables | Description |
|---|---|---|
| Customer Demographics | `age`, `gender`, `married`, `number_of_dependents` | Customer demographic characteristics |
| Telecommunication Services | `phone_service`, `multiple_lines`, `internet_type` | Subscribed telephone and internet services |
| Internet Add-ons | `online_security`, `online_backup`, `device_protection`, `premium_tech_support` | Additional internet service subscriptions |
| Entertainment Services | `streaming_tv`, `streaming_movies`, `streaming_music` | Entertainment-related subscriptions |
| Contract & Billing | `contract`, `paperless_billing`, `payment_method`, `monthly_charges` | Contract arrangements and billing information |
| Customer Activity & Value | `tenure`, `total_charges`, `total_revenue`, `total_refunds`, `cltv`, `number_of_referrals` | Customer tenure, billing history, and value-related attributes |
| Customer Engagement & Usage | `avg_monthly_gb_download`, `avg_monthly_long_distance_charges`, `referred_a_friend` | Internet usage, communication activity, and referrals |
| Customer Outcome | `customer_status`, `churn_label`, `churn_value`, `churn_category`, `churn_reason` | Customer status and historical churn information |
| Existing Customer Score | `churn_score`, `satisfaction_score` | Pre-existing customer scoring and satisfaction information |

These feature groups provide a broad view of customer demographics, service usage, account arrangements, customer activity, and historical outcomes.

The feature groups describe the variables available in the analytical dataset and do not represent the final model predictors. Feature selection and leakage assessment are discussed in the Data Preparation section.

### Target Variable

The target variable is `churn_value`, representing the historical churn outcome of each customer.

| Target Value | Label | Customers | Percentage |
|---|---|---:|---:|
| 0 | Non-Churn | 5,174 | 73.46% |
| 1 | Churn | 1,869 | 26.54% |
| **Total** | | **7,043** | **100%** |

The target distribution indicates class imbalance, with non-churn customers representing the majority class. This characteristic is considered during model development and evaluation.

### Data Quality Overview

Initial data quality checks identified missing values in three main columns:

| Column | Missing Records | Treatment |
|---|---:|---|
| `internet_type` | 1,526 | Replaced with `No Internet Service` |
| `offer` | 3,877 | Replaced with `Unknown` |
| `churn_reason` | 5,174 | Replaced with `Not Applicable` |

Duplicate checks identified no duplicate rows or duplicate customer IDs. The dataset also underwent numerical range validation, categorical consistency checks, and revenue reconciliation.

Potential outliers were identified using the Interquartile Range (IQR) method. Extreme values were reviewed based on their business context rather than automatically removed, as high customer charges or usage values may represent valid customer behavior.

After the documented missing-value handling, no null values remained in the analytical dataset.

## Exploratory Data Analysis
EDA was conducted to explore historical customer churn patterns across demographic characteristics, subscribed services, contract arrangements, payment methods, and numerical customer attributes.

The analysis combines descriptive statistics and data visualization to compare churn rates between customer groups. Statistical testing was also performed to evaluate categorical associations and numerical differences between churn and non-churn customers.

The objective is to identify relevant historical patterns and generate insights that can inform subsequent machine learning experiments and customer prioritization strategies.

### 1. Demographic Analysis

Customer churn rates differed across certain demographic groups.

Customers without a spouse had a higher historical churn rate (32.96%) compared with married customers (19.66%). A similar pattern was observed for dependents: customers without dependents recorded a churn rate of 32.55%, while customers with dependents recorded 6.52%.

In contrast, churn rates between female (26.92%) and male customers (26.16%) were relatively similar.

These findings suggest that marital status and dependent status show more noticeable historical differences in churn rates than gender in this dataset.

### 2. Service & Subscription Analysis

Historical churn rates varied across subscribed service categories.

Fiber Optic customers recorded the highest churn rate at 40.72%, compared with Cable (25.66%) and DSL (18.58%). Fiber Optic customers also had the highest average monthly charges at $91.53. Additionally, 62.01% of Fiber Optic customers were on Month-to-Month contracts.

Differences were also observed in additional internet services. Customers without Online Security had a churn rate of 31.33%, compared with 14.61% among customers with the service. A similar pattern was found for Premium Tech Support (31.19% without the service versus 15.17% with it).

These patterns highlight differences in historical churn across service and subscription groups, while further analysis is needed to understand the interaction between service choices, customer characteristics, and contract arrangements.

### 3. Contract & Payment Analysis

Contract arrangements showed substantial differences in historical churn rates. Month-to-Month customers recorded a churn rate of 45.84%, compared with 10.71% for One Year contracts and 2.55% for Two Year contracts.

Payment methods also showed notable differences. Electronic Check customers had the highest churn rate (45.29%), while customers using automatic bank transfer and credit card recorded lower rates of 16.71% and 15.24%, respectively.

Further exploration showed that 71.71% of Electronic Check customers were on Month-to-Month contracts. This overlap suggests that contract arrangements and payment methods should be considered together when understanding historical customer churn patterns.

These findings identify contract type and payment method as important areas for further statistical analysis and model experimentation.

<img width="824" height="624" alt="image" src="https://github.com/user-attachments/assets/16f0b96c-96a2-4c59-8271-7565711aecbe" />
<img width="803" height="621" alt="image" src="https://github.com/user-attachments/assets/974d6d89-be2b-46c8-a314-8613cb96f7e0" />
<img width="982" height="620" alt="image" src="https://github.com/user-attachments/assets/61b3be91-83e3-48ac-96f5-6be9184d135e" />
<img width="802" height="617" alt="image" src="https://github.com/user-attachments/assets/f668134f-ab64-4e56-8176-bf679430e87a" />
<img width="856" height="619" alt="image" src="https://github.com/user-attachments/assets/c1fef5ac-e033-44cb-b7d0-df42d4eecf4c" />
<img width="811" height="619" alt="image" src="https://github.com/user-attachments/assets/0d74d8a2-fc06-4526-9b41-5a05eb489278" />

### 4. Numerical Comparison

Numerical analysis showed differences in Age and Monthly Charges between churn and non-churn customers.

Churn customers had a higher average age (49.74 years) than non-churn customers (45.34 years). The difference in Monthly Charges was more pronounced: churn customers had an average of $74.44, compared with $61.27 among non-churn customers.

The median Monthly Charges were also higher among churn customers ($79.65) than non-churn customers ($64.43).

These findings indicate that historical churn customers were associated with higher monthly billing levels in the observed dataset.

### Categorical Statistical Analysis

Chi-square tests of independence were conducted to examine the association between categorical customer characteristics and historical churn. Holm correction was applied to adjust p-values for multiple comparisons, while Cramer's V was used to assess association strength.

| No. | Feature | Chi-square Statistic | Holm-adjusted p-value | Cramer's V | Significance |
|---:|---|---:|---:|---:|---|
| 1 | `contract` | 1,445.29 | < 0.001 | 0.453 | Significant |
| 2 | `internet_type` | 653.83 | 3.44e-140 | 0.305 | Significant |
| 3 | `payment_method` | 648.14 | 5.52e-139 | 0.303 | Significant |
| 4 | `dependents_group` | 433.73 | 3.50e-95 | 0.248 | Significant |
| 5 | `paperless_billing` | 258.28 | 5.30e-57 | 0.191 | Significant |
| 6 | `online_security` | 205.63 | 1.48e-45 | 0.171 | Significant |
| 7 | `unlimited_data` | 194.55 | 3.55e-43 | 0.166 | Significant |
| 8 | `premium_tech_support` | 190.17 | 2.92e-42 | 0.164 | Significant |
| 9 | `married` | 158.73 | 1.93e-35 | 0.150 | Significant |
| 10 | `online_backup` | 47.26 | 4.97e-11 | 0.082 | Significant |
| 11 | `device_protection` | 30.51 | 2.32e-07 | 0.066 | Significant |
| 12 | `streaming_tv` | 27.86 | 7.81e-07 | 0.063 | Significant |
| 13 | `streaming_movies` | 26.25 | 1.50e-06 | 0.061 | Significant |
| 14 | `streaming_music` | 14.42 | 5.85e-04 | 0.045 | Significant |
| 15 | `multiple_lines` | 11.14 | 2.53e-03 | 0.040 | Significant |
| 16 | `gender` | 0.48 | 6.78e-01 | 0.008 | Not Significant |
| 17 | `phone_service` | 0.92 | 6.78e-01 | 0.011 | Not Significant |

**Notes:**
- Statistical significance was evaluated using Holm-adjusted p-values at a significance level of α = 0.05.
- Cramer's V measures the strength of association between categorical variables and churn. Higher values indicate stronger associations.
- Statistical significance does not necessarily indicate a strong association.
- Contract, Internet Type, and Payment Method showed the highest Cramer's V values.
- These results represent historical associations and do not imply causation.

### Numerical Statistical Analysis

Welch's t-tests were conducted to compare mean values between churn and non-churn customers. Hedges' g was used to quantify effect sizes, and Holm correction was applied to adjust for multiple comparisons.

| Feature | Mean (Churn) | Mean (Non-Churn) | Mean Difference | Hedges' g | Holm-adjusted p-value |
|---|---:|---:|---:|---:|---:|
| `age` | 49.74 | 45.34 | +4.39 | 0.264 | 8.07e-21 |
| `monthly_charges` | $74.44 | $61.27 | +$13.18 | 0.446 | 1.72e-72 |

**Additional non-parametric analysis: Monthly Charges**

| Metric | Churn | Non-Churn |
|---|---:|---:|
| Median Monthly Charges | $79.65 | $64.43 |

The Mann-Whitney U test showed a statistically significant difference in Monthly Charges between the two groups (p = 3.31e-54), with a rank-biserial correlation of 0.242.

### Key EDA Findings

The exploratory analysis identified several customer characteristics associated with historical churn. Contract type showed the strongest categorical association with churn (Cramer's V = 0.453), followed by Internet Type (0.305) and Payment Method (0.303).

Customers on Month-to-Month contracts, Fiber Optic users, and Electronic Check users recorded comparatively higher historical churn rates. Differences were also observed across additional internet services, particularly Online Security and Premium Tech Support.

Numerical analysis further showed that customers recorded as churned had higher average Monthly Charges ($74.44) than non-churn customers ($61.27), with a larger effect size than Age.

These findings provided exploratory context for subsequent feature selection and model experimentation. They also motivated the inclusion of monthly_charges in Experiment B and its use as a value component in the revenue-weighted customer prioritization strategy.

**EDA Scope & Limitation**

EDA and statistical testing were conducted on the full dataset before the train-validation-test split. Therefore, the findings are treated as exploratory observations rather than independent holdout evidence. The observed associations should not be interpreted as causal relationships.

Additionally, the dataset does not provide individual observation timestamps or precise churn event dates. Consequently, the temporal availability of the analyzed features before churn cannot be fully verified.

## Data Preparation & Feature Selection

## Model Experimentation & Selection

## Calibration & Final Model

## Final Test Evaluation

## Business Evaluation & Customer Prioritization

## Retention Priority Matrix

## Key Findings & Business Recommendations

## Limitations & Future Improvements

## How to Run the Project

## Tools & Technologies






