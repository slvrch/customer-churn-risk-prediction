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

<img width="795" height="551" alt="image" src="https://github.com/user-attachments/assets/e75ba2fd-d559-4972-93a1-65d186b95d75" />

<img width="786" height="561" alt="image" src="https://github.com/user-attachments/assets/0a187314-94c4-474c-9b9d-3e14480cbb0f" />

<img width="796" height="533" alt="image" src="https://github.com/user-attachments/assets/8631f836-1aff-4d17-8541-f39158cc37db" />

<img width="774" height="539" alt="image" src="https://github.com/user-attachments/assets/10cf9499-bae9-4992-b916-5b1d1924158a" />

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

## Data Preparation

Before model development, data quality checks and preparation were performed to ensure data consistency and feature reliability.

Missing values were handled based on their business meaning. Missing `internet_type` values were replaced with `No Internet Service`, missing `offer` values with `Unknown`, and missing `churn_reason` values with `Not Applicable`.

Numerical variables were reviewed using range validation and the Interquartile Range (IQR) method to identify potential outliers. Extreme values were assessed based on their business context rather than automatically removed.

Additional consistency checks were conducted on derived and related variables, while revenue reconciliation was performed to validate `total_revenue` against its available billing components.

The prepared analytical dataset was subsequently used for feature selection and model development. Model-specific preprocessing transformations were implemented within machine learning pipelines to ensure consistent data preparation during cross-validation.

## Leakage & Feature Audit

A feature leakage assessment was conducted to identify variables that could expose the target outcome or introduce information unavailable at the intended prediction point.

Direct leakage variables, including `churn_label`, `customer_status`, `churn_category`, and `churn_reason`, were excluded from model inputs. The existing `churn_score` was also excluded from the baseline experiments because it represents an externally generated churn score.

Additional variables with uncertain measurement timing or calculation periods, such as `satisfaction_score`, `cltv`, `offer`, and cumulative revenue-related attributes, were not selected for the final feature sets.

Redundant and derived variables were also excluded to avoid overlapping information in the predictor set. Examples included `partner`, which was identical to `married`; `under_30`, derived from `age`; `dependents`, derived from `number_of_dependents`; and `internet_service`, which was deterministically related to `internet_type`.

Monthly Charges was separately evaluated in Experiment B due to its relevance to customer billing exposure, although its availability before individual churn events cannot be verified.

## Feature Selection & Experiment Design

Two feature sets were designed to evaluate the incremental contribution of Monthly Charges to customer churn classification.

- **Experiment A – Baseline:** 18 predictors covering customer demographics, subscribed services, and account characteristics.
- **Experiment B – Extended:** The same 18 baseline predictors with `monthly_charges` added, resulting in 19 features.

The inclusion of `monthly_charges` in Experiment B was motivated by the EDA findings, which showed higher average monthly charges among churn customers ($74.44) compared with non-churn customers ($61.27). The experiment was designed to examine whether this billing information provides additional predictive value beyond the baseline customer and service attributes.

This comparison was designed to assess whether monthly billing information improves model performance and to examine its relevance to the subsequent revenue-weighted customer prioritization strategy.

Both experiments used the same target variable (`churn_value`) and identical data splits to ensure a consistent comparison.

## Data Splitting & Preprocessing

The dataset was split into training (70%), validation (15%), and test (15%) sets using stratified sampling with `random_state=42`.

| Split | Records | Purpose |
|---|---:|---|
| Training | 4,930 | Model training, cross-validation, and hyperparameter tuning |
| Validation | 1,056 | Model comparison and model selection |
| Test | 1,057 | Final model evaluation |

Separate preprocessing pipelines were constructed for numerical and categorical features. Numerical features were imputed using the median, while categorical features were imputed with a dedicated "Missing" category and transformed using One-Hot Encoding.
The categorical encoding process used `OneHotEncoder` with `handle_unknown="ignore"` to accommodate previously unseen categories during model evaluation.

StandardScaler was applied in the Logistic Regression pipeline, whereas tree-based model pipelines used numerical imputation without scaling.

Preprocessing steps were integrated into model pipelines to ensure that transformations were fitted within each training fold during cross-validation.

## Cross-Validation & Evaluation Strategy

Stratified 5-Fold Cross-Validation was used on the training set to assess model performance across multiple folds while maintaining class proportions.

A `DummyClassifier` using the prior strategy was included as a baseline benchmark. Average Precision was selected as the primary model selection metric due to the imbalanced target distribution.

<img width="343" height="306" alt="image" src="https://github.com/user-attachments/assets/d7e241e2-1c38-4bcf-831c-66261db207c5" />

The Dummy Classifier achieved a cross-validation Average Precision of 0.2653, providing a baseline reference based on the positive-class prevalence in the training data. This benchmark helps assess whether the developed machine learning models provide meaningful improvement beyond a simple prior-based prediction strategy.

Additional metrics included ROC-AUC, Precision, Recall, F1-score, and Balanced Accuracy to provide a broader assessment of classification performance.

Cross-validation was performed exclusively on the training set, while the validation set was reserved for comparing model performance and making model selection decisions.

## Model Experimentation & Hyperparameter Tuning

Four machine learning algorithms were benchmarked across two feature sets, resulting in eight model configurations.

<img width="699" height="198" alt="image" src="https://github.com/user-attachments/assets/14b03814-8bd9-490a-bd9e-1ee418ff0bfe" />

- Logistic Regression was used as a linear classification baseline.
- Decision Tree was evaluated to capture non-linear patterns and decision rules.
- Random Forest was used as an ensemble tree-based approach.
- XGBoost was evaluated as a gradient boosting model.

Hyperparameter tuning was conducted using GridSearchCV for Logistic Regression and RandomizedSearchCV for Decision Tree, Random Forest, and XGBoost. Average Precision was used as the primary tuning objective.

| Algorithms | Search Method | Search Budget per Feature Set |
|---|---:|---|
| Logistic Regression | GridSearchCV | 12 parameter combinations |
| Decision Tree | RandomizedSearchCV | 30 sampled configurations |
| Random Forest | RandomizedSearchCV | 40 sample configurations |
| XGBoost | RandomizedSearchCV | 40 sample configurations |

The experiments were evaluated using five-fold stratified cross-validation and subsequently compared on the validation set.

## Model Comparison & Candidate Selection

**A. Cross-Validation Comparison**

| Model | Feature Set | Best CV AP | CV Std | Train-CV Gap |
|--------|--------|--------|--------|--------|
| Logistic Regression | A | 0.6803 | 0.0254 | 0.0124 |
| Logistic Regression | B | 0.6985 | 0.0185 | 0.0120 |
| Decision Tree | A | 0.6643 | 0.0177 | 0.0678 |
| Decision Tree | B | 0.6534 | 0.0186 | 0.0403 |
| Random Forest | A | 0.7049 | 0.0158 | 0.0243 |
| Random Forest | B | 0.7036 | 0.0208 | 0.1328 |
| XGBoost | A | **0.7135** | 0.0175 | 0.0423 |
| XGBoost | B | 0.7131 | 0.0195 | 0.0370 |

**B. Validation Performance Comparison**
| Model | Feature Set | Validation AP | ROC-AUC | Brier |
|--------|--------|--------|--------|--------|
| Logistic Regression | A | 0.6642 | 0.8566 | 0.1314 |
| Logistic Regression | B | 0.6724 | 0.8582 | 0.1304 |
| Decision Tree | A | 0.6543 | 0.8564 | 0.1331 |
| Decision Tree | B | 0.6543 | 0.8639 | 0.1283 |
| Random Forest | A | 0.7021 | 0.8678 | 0.1274 |
| Random Forest | B | 0.7099 | 0.8685 | 0.1256 |
| XGBoost | A | 0.7090 | 0.8691 | 0.1392 |
| XGBoost | B | **0.7125** | 0.8695 | 0.1382 |

**Note:**
- Recall, Precision, and F1-score were calculated using the default classification threshold of 0.50.
- Brier Scores represent the original, uncalibrated model probabilities. Probability calibration is evaluated separately in the next stage.
- Average Precision and ROC-AUC evaluate ranking and discrimination performance, respectively.

The cross-validation results showed that XGBoost-A achieved the highest Best CV Average Precision (0.7135), closely followed by XGBoost-B (0.7131). However, XGBoost-B achieved the highest validation Average Precision (0.7125), compared with 0.7090 for XGBoost-A.

The inclusion of `monthly_charges` improved validation Average Precision for Logistic Regression (0.6642 to 0.6724) and Random Forest (0.7021 to 0.7099). The improvement varied across algorithms, indicating that the additional billing feature did not contribute equally to all models.

Random Forest-B also achieved a lower Brier Score (0.1256) than XGBoost-B (0.1382) before probability calibration. Meanwhile, the train-CV gap of Random Forest-B (0.1328) indicated a potential overfitting concern that required further evaluation.

Based on the validation ranking performance and its relevance to the customer prioritization objective, XGBoost-B was retained as the leading candidate for subsequent probability calibration and business-oriented evaluation.

Final model selection was deferred until the calibration and business evaluation stages.

## Final Test Evaluation

## Business Evaluation & Customer Prioritization

## Retention Priority Matrix

## Key Findings & Business Recommendations

## Limitations & Future Improvements

## How to Run the Project

## Tools & Technologies






