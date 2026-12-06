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

The tables were consolidated using `customer_id` as the primary join key through left joins with one-to-one validation. Before integration, overlapping service columns in the service options table were removed to prevent duplicate columns.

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
| Customer Activity & Value | `tenure`, `total_charges`, `total_revenue`, `number_of_referrals`, `cltv` | Customer tenure, billing history, and value-related attributes |
| Customer Outcome | `customer_status`, `churn_label`, `churn_value`, `churn_category`, `churn_reason` | Customer status and historical churn information |

These feature groups provide a broad view of customer demographics, service usage, account arrangements, and historical outcomes.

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






