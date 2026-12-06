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

## Data Description

| File | Area informasi |
|--------|--------|
| `customer_info.csv` | Informasi demografi pelanggan |
| `online_service.csv` | Layanan telepon dan internet |
| `payment_info.csv` | Kontrak, tagihan, dan pembayaran |
| `service_option.csv` | Opsi atau layanan tambahan |
| `status_analysis.csv` | Status dan informasi churn |

Kelima tabel digabungkan menggunakan customer_id sebagai key dengan left join dan validasi one_to_one.

Hasil penggabungan awal: 7043 customer records
Initial merged columns: 44
Duplicate rows: 0
Duplicate customer ID 0
Unique customers 7.043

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






