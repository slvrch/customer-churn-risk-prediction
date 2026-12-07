# Customer Churn Classification & Revenue Exposure Prioritization
## Project Overview

This project analyzes historical customer churn patterns in a fictional telecommunications company in California using a Q3 snapshot of 7,043 customer records. It combines exploratory data analysis, statistical testing, and machine learning to examine customer characteristics associated with churn and support customer retention prioritization.

The project produces two main analytical outputs: a customer churn classification model and a revenue-weighted customer prioritization framework to support simulated retention outreach decisions.

Four machine learning algorithms—Logistic Regression, Decision Tree, Random Forest, and XGBoost—were benchmarked across two feature sets, resulting in eight model configurations. XGBoost-B with Sigmoid Calibration was selected as the final model, achieving **0.7133 Average Precision** and **0.8721 ROC-AUC** on the held-out test set.

To support customer retention decisions under limited outreach capacity, a revenue-weighted ranking strategy was developed by combining predicted churn probability with monthly charges. On the held-out test set, the strategy achieved **70% Precision@30**, identifying 21 actual churners among 30 prioritized customers and capturing **10.16% of the total historical monthly charges associated with actual churners in the test set**.

The project is framed as historical customer churn classification and customer prioritization simulation rather than a validated future-period churn prediction system, due to the absence of individual observation timestamps and precise churn event dates.

## Business Understanding

### Business Background

Telecommunications companies operate subscription-based services with customers having different demographic characteristics, service preferences, contract terms, and payment methods. Customer churn can disrupt ongoing customer relationships and put recurring revenue at risk.

Understanding customer churn is therefore important for identifying customer groups that may require retention attention. However, when retention resources are limited, identifying customers who may churn is not sufficient. Businesses also need a structured approach to determine which customers should be prioritized for retention outreach.

### Business Problem

The Q3 customer snapshot contains 7,043 records, of which 1,869 customers (26.54%) are recorded as churned. This indicates a notable level of historical customer churn within the dataset.

However, the overall churn rate does not reveal which individual customers should receive retention attention. A customer-level assessment is needed to understand historical churn patterns, estimate churn probabilities, and prioritize customers based on their monthly-charge exposure.

To represent limited retention outreach capacity, this project evaluates three assumed contact scenarios: 100, 200, and 300 customers per campaign. The 200-customer scenario is selected as the primary reference for the final prioritization policy. These capacities are simulation assumptions rather than verified operational limits of the fictional company.

### Business Questions

1. What customer characteristics are associated with historical churn?
2. How effectively can machine learning models distinguish customers recorded as churned from those who stayed and generate useful churn probability estimates?
3. Under limited outreach capacity, which customers should be prioritized by combining churn probability with monthly-charge exposure?

### Project Objectives

**Data Science Objectives**

- Analyze historical customer characteristics and churn patterns through exploratory data analysis and statistical testing.
- Develop and compare machine learning classification models across different feature sets using cross-validation and hyperparameter tuning.
- Evaluate model discrimination, classification performance, and probability calibration on validation and held-out test data.

**Business Objectives**

- Develop a customer ranking strategy by combining predicted churn probability with monthly charges.
- Evaluate customer prioritization across simulated outreach capacities of 100, 200, and 300 customers per campaign.
- Build a four-segment retention priority matrix to support differentiated customer outreach strategies.

### KPIs & Evaluation Metrics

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

### Final Model Predictors - Experiment B

| Feature Group | Selected Predictors |
|---|---|
| Demographics | `age`, `gender`, `married`, `number_of_dependents` |
| Services | `phone_service`, `multiple_lines`, `internet_type`, `online_security`, `online_backup`, `device_protection`, `premium_tech_support`, `streaming_tv`, `streaming_movies`, `streaming_music`, `unlimited_data` |
| Account & Billing | `contract`, `paperless_billing`, `payment_method`, `monthly_charges` |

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

<img width="786" height="561" alt="image" src="https://github.com/user-attachments/assets/0a187314-94c4-474c-9b9d-3e14480cbb0f" />

<img width="796" height="533" alt="image" src="https://github.com/user-attachments/assets/8631f836-1aff-4d17-8541-f39158cc37db" />

### 2. Service & Subscription Analysis

Historical churn rates varied across subscribed service categories.

Fiber Optic customers recorded the highest churn rate at 40.72%, compared with Cable (25.66%) and DSL (18.58%). Fiber Optic customers also had the highest average monthly charges at $91.53. Additionally, 62.01% of Fiber Optic customers were on Month-to-Month contracts.

Differences were also observed in additional internet services. Customers without Online Security had a churn rate of 31.33%, compared with 14.61% among customers with the service. A similar pattern was found for Premium Tech Support (31.19% without the service versus 15.17% with it).

These patterns highlight differences in historical churn across service and subscription groups, while further analysis is needed to understand the interaction between service choices, customer characteristics, and contract arrangements.

<img width="803" height="621" alt="image" src="https://github.com/user-attachments/assets/974d6d89-be2b-46c8-a314-8613cb96f7e0" />
<img width="802" height="617" alt="image" src="https://github.com/user-attachments/assets/f668134f-ab64-4e56-8176-bf679430e87a" />
<img width="856" height="619" alt="image" src="https://github.com/user-attachments/assets/c1fef5ac-e033-44cb-b7d0-df42d4eecf4c" />
<img width="811" height="619" alt="image" src="https://github.com/user-attachments/assets/0d74d8a2-fc06-4526-9b41-5a05eb489278" />

### 3. Contract & Payment Analysis

Contract arrangements showed substantial differences in historical churn rates. Month-to-Month customers recorded a churn rate of 45.84%, compared with 10.71% for One Year contracts and 2.55% for Two Year contracts.

Payment methods also showed notable differences. Electronic Check customers had the highest churn rate (45.29%), while customers using automatic bank transfer and credit card recorded lower rates of 16.71% and 15.24%, respectively.

Further exploration showed that 71.71% of Electronic Check customers were on Month-to-Month contracts. This overlap suggests that contract arrangements and payment methods should be considered together when understanding historical customer churn patterns.

These findings identify contract type and payment method as important areas for further statistical analysis and model experimentation.

<img width="824" height="624" alt="image" src="https://github.com/user-attachments/assets/16f0b96c-96a2-4c59-8271-7565711aecbe" />

<img width="982" height="620" alt="image" src="https://github.com/user-attachments/assets/61b3be91-83e3-48ac-96f5-6be9184d135e" />


### 4. Numerical Comparison

Numerical analysis showed differences in Age and Monthly Charges between churn and non-churn customers.

Churn customers had a higher average age (49.74 years) than non-churn customers (45.34 years). The difference in Monthly Charges was more pronounced: churn customers had an average of $74.44, compared with $61.27 among non-churn customers.

The median Monthly Charges were also higher among churn customers ($79.65) than non-churn customers ($64.43).

These findings indicate that historical churn customers were associated with higher monthly billing levels in the observed dataset.

<img width="806" height="619" alt="image" src="https://github.com/user-attachments/assets/456b21e8-a371-42ba-9d65-62a34ddb3600" />

<img width="783" height="539" alt="image" src="https://github.com/user-attachments/assets/9a6cab3f-f77b-4034-85e1-559c0de7db9f" />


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

**Notes:** Train-CV AP Gap represents the difference between training Average Precision and cross-validation Average Precision. A larger gap may indicate a greater risk of overfitting.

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

The cross-validation results showed that XGBoost-A achieved the highest Best CV Average Precision (0.7135), closely followed by XGBoost-B (0.7131). However, XGBoost-B achieved the highest validation Average Precision (0.7125), compared with 0.7090 for XGBoost-A.

The inclusion of `monthly_charges` improved validation Average Precision for Logistic Regression (0.6642 to 0.6724) and Random Forest (0.7021 to 0.7099). The improvement varied across algorithms, indicating that the additional billing feature did not contribute equally to all models.

Random Forest-B also achieved a lower Brier Score (0.1256) than XGBoost-B (0.1382) before probability calibration. Meanwhile, the train-CV gap of Random Forest-B (0.1328) indicated a potential overfitting concern that required further evaluation.

Based on the validation ranking performance and its relevance to the customer prioritization objective, XGBoost-B was retained as the leading candidate for subsequent probability calibration and business-oriented evaluation.

Final model selection was deferred until the calibration and business evaluation stages.

## Probability Calibration

### Calibration Objective

Probability calibration was performed to improve the reliability of predicted churn probabilities generated by the tuned XGBoost-B model.

Although XGBoost-B demonstrated strong ranking performance on the validation set, its predicted probabilities required further calibration. Discrimination and calibration measure different aspects of model performance: Average Precision (AP) and ROC-AUC assess the model's ability to distinguish churners from non-churners, while Brier Score, Expected Calibration Error (ECE), and calibration curves assess the reliability of predicted probabilities.

Therefore, calibration was introduced to improve probability quality while monitoring whether the model's ranking performance was preserved.

### Calibration Methods

Two calibration methods were evaluated using `CalibratedClassifierCV`:

- **Sigmoid Calibration:** Applies a sigmoid-based transformation to adjust predicted probabilities.
- **Isotonic Calibration:** Uses a non-parametric approach to learn a more flexible mapping between predicted probabilities and observed outcomes.

Both methods used the tuned XGBoost-B pipeline as the base estimator and a 5-fold `StratifiedKFold` configuration. The calibration models were fitted using the training set and evaluated on the validation set.

### Calibration Results

The original XGBoost-B probabilities were compared with the probabilities generated after applying Sigmoid and Isotonic Calibration. Average Precision and ROC-AUC were used to monitor ranking performance, while Brier Score and ECE were used to assess probability quality.

| Model | AP | ROC-AUC | Brier Score | ECE |
|---|---:|---:|---:|---:|
| XGB-B Original | 0.7125 | 0.8695 | 0.1382 | 0.0904 |
| XGB-B Sigmoid | **0.7125** | **0.8695** | 0.1269 | 0.0289 |
| XGB-B Isotonic | 0.6923 | 0.8679 | **0.1258** | **0.0189** |

The results show that Sigmoid Calibration preserved the original XGBoost-B ranking performance, maintaining an AP of 0.7125 and ROC-AUC of 0.8695. It also improved probability quality, reducing the Brier Score from 0.1382 to 0.1269 and ECE from 0.0904 to 0.0289.

Isotonic Calibration achieved slightly lower Brier Score (0.1258) and ECE (0.0189). However, its AP decreased to 0.6923, indicating a reduction in ranking performance compared with the original model.

Overall, the results demonstrate that improvements in calibration metrics do not necessarily correspond to improvements in ranking performance.

### Calibration Curve

Calibration curves were used to visually compare the relationship between mean predicted probabilities and observed churn rates. The diagonal reference line represents perfect calibration, where predicted probabilities match observed event frequencies.

<img width="665" height="534" alt="image" src="https://github.com/user-attachments/assets/56077ec6-ffc1-4536-9c75-9f4b9e4cc5f2" />

The visualization compares the original XGBoost-B, Sigmoid-calibrated XGBoost-B, and Isotonic-calibrated XGBoost-B. Random Forest-B Original is also included as an additional uncalibrated benchmark for probability quality comparison.

**Decision:** Sigmoid Calibration was selected because it improved probability quality while preserving the original XGBoost-B ranking performance. The selected calibrated model was carried forward to threshold optimization and subsequent business evaluation.

---

## Threshold Optimization

### Threshold Optimization Objective

After probability calibration, threshold optimization was performed to determine the classification threshold for identifying customers predicted to churn.

The classification threshold converts predicted probabilities into binary class predictions:

- **Predicted Churn (1):** Predicted probability is greater than or equal to the selected threshold.
- **Predicted Non-Churn (0):** Predicted probability is below the selected threshold.

A default threshold of 0.50 is not necessarily optimal for every classification problem. A lower threshold may identify more actual churners but can also increase false positives. Therefore, threshold optimization was conducted to identify a suitable balance between precision and recall.

### Optimization Method

Threshold optimization was performed on the validation set using four model configurations:

- XGB-B Sigmoid
- XGB-B Isotonic
- RF-B Original
- LR-B Original

The XGBoost-B configurations used calibrated probabilities from their respective calibration methods, while RF-B and LR-B used their original, uncalibrated predicted probabilities.

The evaluation procedure was:

1. Generate predicted churn probabilities for each model configuration on the validation set.
2. Evaluate thresholds ranging from 0.10 to 0.90, with an interval of 0.01.
3. Calculate Precision, Recall, F1-score, and Predicted Churn Rate at each threshold.
4. Identify the threshold that produces the highest F1-score for each model configuration.

The F1-score was used as the selection criterion to balance precision and recall.

### Threshold Optimization Results

| Model | Selected Threshold | Precision | Recall | F1-score | Predicted Churn Rate |
|---|---:|---:|---:|---:|---:|
| XGB-B Sigmoid | **0.24** | 0.5548 | **0.8321** | 0.6657 | 39.77% |
| XGB-B Isotonic | 0.36 | **0.6222** | 0.7000 | 0.6588 | 29.83% |
| RF-B Original | 0.40 | 0.6250 | 0.7143 | 0.6667 | 30.30% |
| LR-B Original | 0.36 | 0.5903 | 0.7821 | **0.6728** | 35.13% |

Each model configuration achieved its highest F1-score at its respective selected threshold.

XGB-B with Sigmoid Calibration achieved an F1-score of 0.6657 at a threshold of 0.24, with 55.48% precision and 83.21% recall. Compared with the isotonic-calibrated model, the sigmoid-calibrated model achieved higher recall but lower precision, indicating a stronger emphasis on identifying actual churners at the expense of more false positives.

RF-B Original achieved an F1-score of 0.6667 at a threshold of 0.40, while LR-B Original achieved the highest F1-score among the four configurations at 0.6728 with a threshold of 0.36.

These results show that the optimal classification threshold varies across model configurations and that the highest F1-score alone does not determine the final model selection. Ranking performance, probability quality, and business prioritization performance are also considered.

### Threshold Optimization Visualization

![Precision, Recall, and F1-score across classification thresholds for XGB-B Sigmoid, XGB-B Isotonic, RF-B Original, and LR-B Original.](https://github.com/user-attachments/assets/fdff4838-7ae2-4e66-960b-47e1eee27401)

The visualization illustrates how Precision, Recall, and F1-score change across the evaluated threshold values. The selected thresholds highlight the points at which each model configuration achieved its highest F1-score.

**Decision:** A classification threshold of **0.24** was selected for XGB-B with Sigmoid Calibration. Although LR-B Original achieved a slightly higher F1-score, XGB-B Sigmoid was retained as the leading candidate due to its higher validation Average Precision and improved probability calibration.

The selected threshold of 0.24 was retained for the final classification evaluation on the held-out test set.

---

## Candidate Model Shortlisting

Following model comparison, probability calibration, and threshold optimization, three model configurations were shortlisted for business evaluation:

- XGB-B Sigmoid
- RF-B Original
- LR-B Original

XGB-B Isotonic was not included in the final shortlist because its validation Average Precision decreased compared with the original XGBoost-B and sigmoid-calibrated model.

### Candidate Model Comparison

| Model | Selected Threshold | Validation AP | Brier Score | ECE | F1-score | Train-CV AP Gap |
|---|---:|---:|---:|---:|---:|---:|
| XGB-B Sigmoid | 0.24 | **0.7125** | 0.1269 | 0.0289 | 0.6657 | 0.0370 |
| RF-B Original | 0.40 | 0.7099 | **0.1256** | **0.0174** | 0.6667 | 0.1328 |
| LR-B Original | 0.36 | 0.6724 | 0.1304 | 0.0293 | **0.6728** | 0.0120 |

**Notes:**

- XGB-B Sigmoid uses sigmoid-calibrated probabilities, while RF-B Original and LR-B Original use their original, uncalibrated probabilities.
- Brier Score and ECE reflect the corresponding probability outputs: calibrated probabilities for XGB-B Sigmoid and original probabilities for RF-B and LR-B.
- F1-scores were calculated using the independently optimized validation threshold for each model configuration.
- Train-CV AP Gap refers to the gap between training and cross-validation Average Precision from the corresponding base model experiments. It is not a calibration-specific metric.

### Candidate Selection Considerations

The three candidates were retained for different reasons:

1. **XGBoost-B with Sigmoid Calibration:** Selected as the primary candidate due to its highest validation Average Precision (0.7125), improved probability quality, and relatively small train-CV AP gap (0.0370). It provides a competitive balance between ranking performance, probability reliability, and model generalization.

2. **Random Forest-B Original:** Retained as a comparison candidate due to its lowest Brier Score (0.1256) and ECE (0.0174) among the shortlisted models. However, its train-CV AP gap (0.1328) was considerably larger, indicating a potential overfitting concern that requires further consideration.

3. **Logistic Regression-B Original:** Retained as a simpler benchmark model. It achieved the highest F1-score (0.6728) after threshold optimization and had the smallest train-CV AP gap (0.0120), although its validation Average Precision was lower than the other candidates.

The shortlisting decision was not based on a single metric. It considered ranking performance, probability quality, classification performance at optimized thresholds, and the train-CV performance gap.

The three shortlisted configurations were subsequently evaluated using different customer prioritization strategies and simulated outreach capacities to determine their suitability for the business objective.

---

## Business Evaluation Strategy

### Business Objective

The business evaluation was designed to translate predicted churn probabilities into customer priority lists under limited customer outreach capacity.

Rather than assessing model performance solely through classification metrics, the analysis examined whether different customer ranking strategies could identify customers with historical churn outcomes and capture a greater proportion of their associated monthly charge exposure.

The evaluation focused on the trade-off between identifying more actual churners and prioritizing customers with higher historical monthly charges within a limited outreach capacity.

### Customer Prioritization Strategies

Two customer ranking strategies were compared using the predicted churn probabilities from the three shortlisted models.

**1. Churn Probability Ranking**

Customers are ranked in descending order of predicted churn probability.

`Ranking Score = P(Churn)`

This strategy prioritizes customers with the highest predicted probability of churn, focusing on identifying as many historical churners as possible within the selected Top-K list.

**2. Revenue-Weighted Ranking**

Customers are ranked using predicted churn probability multiplied by monthly charges.

`Ranking Score = P(Churn) × MonthlyCharges`

This strategy combines predicted churn risk with monthly charge exposure. Customers with higher combined scores receive higher ranking positions, allowing the prioritization process to consider both churn risk and the associated historical monthly charge value.

The ranking strategies use predicted probabilities directly and are independent of the binary classification threshold. The classification threshold is used for churn/non-churn predictions, whereas customer ranking is based on the respective ranking scores.

### Simulated Contact Capacity

The strategies were evaluated under three assumed contact capacities:

| Assumed Full-Population Capacity | Validation Top-K |
|---:|---:|
| 100 customers | 15 |
| 200 customers | 30 |
| 300 customers | 45 |

The validation Top-K values were calculated proportionally based on the full population of 7,043 customers and the validation set of 1,056 customers.

These scenarios represent simulated outreach constraints rather than confirmed operational limits of the fictional company. The 200-customer scenario was selected as the primary reference for subsequent business policy evaluation.

### Business Evaluation Metrics & Selection Criteria

The business evaluation focused on customer identification performance and historical monthly charge exposure within each selected Top-K list.

| Metric | Evaluation Role | Purpose |
|---|---|---|
| Revenue Exposure Capture@K | Primary KPI | Measures the proportion of historical monthly charges associated with actual churners captured within the Top-K list |
| Recall@K | Secondary KPI | Measures the proportion of all actual churners identified within the Top-K list |
| Precision@K | Guardrail | Measures the proportion of selected customers who were actually recorded as churners |
| False Positive Count | Guardrail | Counts selected customers who were not recorded as churners |

Revenue Exposure Capture@K was calculated as:

`Revenue Exposure Capture@K = Captured Monthly Charges from Actual Churners in Top-K / Total Monthly Charges from All Actual Churners`

The evaluation also considered model-level performance indicators, including Average Precision, Brier Score, ECE, and train-CV AP gap, as supporting criteria during candidate model selection.

The primary business objective was to capture a greater proportion of historical monthly charge exposure, while Recall@K provided a measure of churn detection coverage. Precision@K and False Positive Count were used as operational guardrails to assess the quality of the selected customer lists.

### Business Evaluation Results & Comparative Findings

The evaluation covered three shortlisted models, two ranking strategies, and three contact-capacity scenarios, resulting in 18 model-ranking-capacity combinations.

The following visualizations summarize the comparison across these scenarios.

**Historical Monthly Revenue Exposure Capture@K**

![Historical Monthly Revenue Exposure Capture at different Top-K capacities across shortlisted models and ranking strategies](https://github.com/user-attachments/assets/b3b78f5c-f85a-4942-8aad-7a7ef4953d4b)

**Business Evaluation Performance Comparison**

![Comparison of Recall at K, Precision at K, and Historical Monthly Revenue Exposure Capture across model and ranking scenarios](https://github.com/user-attachments/assets/2afca888-f5c2-484d-96c4-741e5c8d9961)

The results revealed different trade-offs between churn detection and historical monthly charge exposure:

- **XGBoost-B Sigmoid:** Revenue-Weighted Ranking achieved slightly higher Revenue Exposure Capture across all three contact capacities. At Top-15, Top-30, and Top-45, the strategy captured 6.68%, 11.78%, and 16.65%, respectively, compared with 5.97%, 11.32%, and 16.49% under Churn Probability Ranking. However, it identified fewer actual churners in each scenario.
- **Random Forest-B Original:** Revenue-Weighted Ranking achieved higher exposure capture at Top-15 and Top-45, while the Top-30 results were nearly identical to Churn Probability Ranking. At Top-45, it captured 17.16% of historical monthly charge exposure, compared with 15.70% under Churn Probability Ranking.
- **Logistic Regression-B Original:** Revenue-Weighted Ranking achieved lower exposure capture than Churn Probability Ranking across all three contact capacities, indicating that the benefit of incorporating monthly charges varied across model configurations.

For XGBoost-B Sigmoid under the primary 200-customer capacity scenario, Revenue-Weighted Ranking achieved 11.78% Revenue Exposure Capture@30, compared with 11.32% under Churn Probability Ranking. However, it captured 25 actual churners instead of 28, resulting in lower Recall@30 (8.93% versus 10.00%) and Precision@30 (83.33% versus 93.33%).

These findings demonstrate that incorporating monthly charges can improve historical monthly charge exposure captured by the priority list, but may reduce the number of actual churners identified within the same contact capacity.

**Business Evaluation Decision:** Revenue-Weighted Ranking was carried forward as the primary prioritization strategy for XGBoost-B Sigmoid under the simulated contact capacity of 200 customers. This decision reflects the project's primary focus on historical monthly charge exposure while retaining churn detection coverage, precision, and false positives as supporting evaluation criteria.

The results represent retrospective validation performance. Historical monthly charge exposure should not be interpreted as confirmed revenue loss, revenue savings, or the financial impact of actual retention interventions.

---

## Retention Priority Segmentation

### Customer Profiling & Retention Hypothesis

Customer profiling was conducted to better understand the characteristics of customers appearing in the Top-K priority lists.

The analysis compared XGBoost-B with Sigmoid Calibration and Random Forest-B Original across both ranking strategies and the Top-15, Top-30, and Top-45 validation customer lists.
<img width="1359" height="408" alt="image" src="https://github.com/user-attachments/assets/8323d11c-0d06-4ed4-9add-c993a3fa1c7d" />

The profiling focused on seven customer attributes:

- Contract
- Payment Method
- Internet Type
- Online Security
- Premium Tech Support
- Paperless Billing
- Unlimited Data

The selected customer lists showed concentrated representation of customers associated with Month-to-Month contracts, Electronic Check payments, Fiber Optic internet services, no Online Security, no Premium Tech Support, and Paperless Billing.

### Top-30 Customer Profile Comparison

A focused profiling analysis was conducted on the top 30 customers selected by XGBoost-B with Sigmoid Calibration using two ranking strategies on the validation set:

- **Churn Probability Ranking:** Customers ranked by predicted churn probability.
- **Revenue-Weighted Ranking:** Customers ranked by predicted churn probability multiplied by monthly charges.

The analysis examined seven customer attributes to understand the composition of the selected priority lists.

| Customer Characteristic | Churn Probability Ranking | Revenue-Weighted Ranking |
|---|---:|---:|
| Month-to-Month Contract | 30 (100.0%) | 30 (100.0%) |
| Electronic Check | 29 (96.7%) | 27 (90.0%) |
| Fiber Optic | 29 (96.7%) | 28 (93.3%) |
| No Online Security | 30 (100.0%) | 29 (96.7%) |
| No Premium Tech Support | 30 (100.0%) | 30 (100.0%) |
| Paperless Billing: Yes | 29 (96.7%) | 30 (100.0%) |
| Unlimited Data: Yes | 27 (90.0%) | 26 (86.7%) |

The results show that both ranking strategies selected customer lists with substantial representation of Month-to-Month contracts, Electronic Check payments, Fiber Optic internet services, customers without Online Security, and customers without Premium Tech Support.

These patterns are broadly consistent with the historical EDA findings, where several of these customer groups exhibited relatively high churn rates.

The comparison also shows some differences between ranking strategies. Revenue-Weighted Ranking selected fewer Electronic Check customers (90.0%) than Churn Probability Ranking (96.7%), while its selected list contained a slightly higher proportion of customers using Paperless Billing (100.0% versus 96.7%).

These results describe the composition of the selected customer lists rather than the individual predictive contribution of each feature. Further comparison against the overall customer population would be needed to determine whether these characteristics are genuinely overrepresented in the priority lists.

### Retention Hypotheses

Based on the historical EDA findings and customer profiles, several potential retention hypotheses were formulated:

| Customer Characteristic | Historical EDA Churn Rate | Potential Retention Hypothesis |
|---|---:|---|
| Month-to-Month Contract | 45.84% | Review contract renewal options and long-term plan incentives |
| Electronic Check | 45.29% | Review payment convenience and payment experience |
| Fiber Optic Internet | 40.72% | Investigate service quality and perceived value |
| No Online Security | 31.33% | Evaluate targeted security service education |
| No Premium Tech Support | 31.19% | Assess technical support needs and service assistance |
| Paperless Billing: Yes | 33.57% | Review billing communication and customer experience |
| Unlimited Data: Yes | 31.65% | Evaluate data plan value and service satisfaction |

The proposed interventions represent hypotheses for potential retention activities rather than proven solutions. Their effectiveness would need to be evaluated through controlled retention experiments.

These findings should also be interpreted in the context of the full-dataset EDA conducted before data splitting. The observed churn rates represent exploratory historical associations and do not establish causal relationships.

---

## Final Model Refit & Business Policy Configuration

### Final Model Selection

Based on the consolidated model comparison, probability calibration, threshold optimization, business evaluation, and customer profiling, **XGBoost-B with Sigmoid Calibration** was selected for final model refitting and held-out test evaluation.

The selection was supported by:

- The highest validation Average Precision (0.7125) among the shortlisted candidates.
- A relatively small train-CV AP gap (0.0370) compared with Random Forest-B Original.
- Improved probability quality after sigmoid calibration.
- Competitive business performance under the primary simulated contact capacity of 200 customers.

### Selected Ranking Strategy

**Revenue-Weighted Ranking** was selected as the primary customer prioritization strategy.

Customers are ranked using:

`Ranking Score = P(Churn) × MonthlyCharges`

The strategy was selected to prioritize customers based on the combination of predicted churn risk and historical monthly charge exposure.

Under the primary simulated capacity of 200 customers, the corresponding validation evaluation used Top-30.

At Top-30, XGBoost-B with Revenue-Weighted Ranking achieved:

| Metric | Validation Result |
|---|---:|
| Actual Churners Captured | 25 |
| False Positive Count | 5 |
| Precision@30 | 83.33% |
| Recall@30 | 8.93% |
| Historical Monthly Revenue Exposure Capture@30 | 11.78% |

These results represent retrospective validation performance and do not indicate actual future retention or revenue savings.

### Retention Priority Matrix

Two cutoffs were established to segment customers according to predicted churn risk and monthly charges.

The final cutoffs were calculated using the development set, which combines the training and validation sets (5,986 customers).

- **Churn Risk Cutoff: 0.505801** — calculated from the 75th percentile of five-fold out-of-fold sigmoid-calibrated churn probabilities on the development set.
- **Monthly Charges Cutoff: $89.95** — calculated from the 75th percentile of monthly charges in the development set.

The two cutoffs define four customer priority segments:

| Segment | Churn Risk | Monthly Charges |
|---|---|---|
| Priority 1 | High Risk | High Charges |
| Priority 2 | High Risk | Low/Moderate Charges |
| Priority 3 | Low/Moderate Risk | High Charges |
| Priority 4 | Low/Moderate Risk | Low/Moderate Charges |

The out-of-fold risk probabilities were generated using a five-fold outer cross-validation procedure, with sigmoid calibration performed inside each fold. The base model hyperparameters had already been selected during the earlier training-stage tuning process and were kept fixed; this procedure was not a nested hyperparameter search.

### Final Model Refit

After model and policy selection, the training and validation sets were combined into a development set containing 5,986 customers.

The selected XGBoost-B pipeline was refitted within a sigmoid-calibrated estimator using the development set. The hyperparameters obtained during the earlier tuning stage were retained.

The test set, containing 1,057 customers, remained separate and was not used to fit the final model, select the classification threshold, or determine the final priority cutoffs.

### Final Model & Policy Configuration

| Parameter | Final Configuration |
|---|---|
| Model | XGB-B Sigmoid |
| Calibration Method | Sigmoid |
| Ranking Strategy | Revenue-Weighted Ranking |
| Assumed Contact Capacity | 200 customers |
| Validation Top-K | 30 |
| Classification Threshold | 0.24 |
| Risk Cutoff | 0.505801 |
| Monthly Charges Cutoff | $89.95 |
| Development Set Size | 5,986 |
| Held-Out Test Set Size | 1,057 |

The classification threshold of 0.24 was selected using the validation set and retained for final classification evaluation. The risk cutoff and monthly charges cutoff were recalculated using the development set for the final retention priority segmentation.
The classification threshold is used for binary classification, whereas the risk and monthly charge cutoffs are used independently to construct the four-segment retention priority matrix.

### Benchmark Model

Random Forest-B Original was retained as a benchmark for comparing performance under a larger contact-capacity scenario.

At Top-45, corresponding approximately to a simulated capacity of 300 customers in the full population, Random Forest-B Revenue-Weighted Ranking achieved a higher Historical Monthly Revenue Exposure Capture (17.16%) than XGBoost-B Sigmoid (16.65%). It also captured 38 actual churners compared with 36 for XGBoost-B.

However, Random Forest-B had a considerably larger train-CV AP gap (0.1328 versus 0.0370 for XGBoost-B). Therefore, the Top-45 result was treated as a useful benchmark rather than a reason to replace the selected model under the primary 200-customer capacity scenario.

The selected XGBoost-B Sigmoid model, classification threshold, ranking strategy, and retention policy were saved as a final model bundle and verified before evaluation on the held-out test set.

**Evaluation Scope:** The project represents historical customer churn classification and retention prioritization simulation. The assumed contact capacity is a business scenario, and the dataset does not provide sufficient individual timestamps to establish prospective churn prediction. Historical monthly charge exposure must not be interpreted as revenue saved or confirmed retention impact.

## Final Test Evaluation

### Test Set Evaluation Setup

The final XGBoost-B Sigmoid model and business policy were evaluated using a held-out test set containing 1,057 customers, consisting of 281 churners and 776 non-churners.

The saved model bundle was loaded with its 19 selected features and previously established policy configuration. The evaluation used the locked classification threshold of 0.24 and the Revenue-Weighted Ranking strategy under the simulated contact capacity of 200 customers across the full population.

No model retraining, threshold optimization, or policy adjustment was performed using the test set.

### Classification Performance

The final model was evaluated using classification metrics, ranking metrics, and probability quality metrics.

| Metric | Test Result |
|---|---:|
| Accuracy | 76.25% |
| Balanced Accuracy | 77.81% |
| Precision | 53.52% |
| Recall | **81.14%** |
| F1-score | 64.50% |
| Average Precision | 0.7133 |
| ROC-AUC | 0.8721 |
| Brier Score | 0.1252 |
| Expected Calibration Error (ECE) | 0.0326 |

Using the selected classification threshold of 0.24, the model achieved 81.14% recall and 53.52% precision.

The confusion matrix provides further insight into the classification results:

| Actual / Predicted | Non-Churn | Churn |
|---|---:|---:|
| Actual Non-Churn | 578 | 198 |
| Actual Churn | 53 | 228 |

The model correctly identified 228 out of 281 actual churners, while 53 churners were misclassified as non-churners. Meanwhile, 198 non-churners were incorrectly classified as churners.

The results indicate that the model achieved relatively high churn detection coverage, although this came with a trade-off in classification precision.

In terms of ranking and probability quality, the model achieved an Average Precision of 0.7133 and ROC-AUC of 0.8721, with a Brier Score of 0.1252 and ECE of 0.0326 on the held-out test set.

### Business Evaluation — Top-K Prioritization

Under the simulated contact capacity of 200 customers across the full population of 7,043 customers, the test-set contact capacity was proportionally adjusted to Top-30.

The selected customers were ranked using the Revenue-Weighted Ranking strategy:

`Ranking Score = P(Churn) × MonthlyCharges`

The top 30 customers with the highest ranking scores were selected for evaluation.

The results are summarized below:

| Metric | Test Result |
|---|---:|
| Test Population | 1,057 |
| Simulated Top-K | 30 |
| Actual Churners Captured | **21** |
| False Positive Count | 9 |
| Precision@30 | **70.00%** |
| Recall@30 | 7.47% |
| Revenue Exposure Capture@30 | **10.16%** |

The historical monthly charge exposure captured by the selected customers was:

| Component | Amount |
|---|---:|
| Captured Monthly Charges from Actual Churners | $2,093.90 |
| Total Monthly Charges from All Actual Churners | $20,606.15 |
| Revenue Exposure Capture@30 | 10.16% |

Among the 30 selected customers, 21 were actual churners, resulting in 70.00% Precision@30 and 7.47% Recall@30.

The selected customers represented $2,093.90 in historical monthly charges out of $20,606.15 associated with all actual churners in the test set.

These results indicate that the Revenue-Weighted Ranking strategy concentrated actual churners and their associated historical monthly charge exposure within a limited priority list. However, the captured amount represents historical monthly charge exposure, not confirmed revenue loss or revenue saved through retention activities.

### Final Retention Priority Matrix

The final retention priority segmentation was evaluated on the test set using the risk and monthly charge cutoffs established from the development set:

- **Churn Risk Cutoff:** 0.505801
- **Monthly Charges Cutoff:** $89.95

The cutoffs were applied to divide customers into four priority segments.

| Priority Segment | Customers | Actual Churners | Historical Churn Rate |
|---|---:|---:|---:|
| Priority 1: High Risk + High Charges | 88 | 59 | 67.05% |
| Priority 2: High Risk + Low/Moderate Charges | 189 | 129 | 68.25% |
| Priority 3: Low/Moderate Risk + High Charges | 164 | 28 | 17.07% |
| Priority 4: Low/Moderate Risk + Low/Moderate Charges | 616 | 65 | 10.55% |
| **Total** | **1,057** | **281** | **26.58%** |

The segment results reveal different historical churn patterns:

- **Priority 1 — High Risk + High Charges:** This group contains 88 customers, with 59 actual churners. It represents an important outreach priority because it combines high predicted churn risk with relatively high monthly charge exposure.
- **Priority 2 — High Risk + Low/Moderate Charges:** This group contains 189 customers, with a historical churn rate of 68.25%, slightly higher than Priority 1. Despite having lower monthly charges, it remains important from a churn risk perspective.
- **Priority 3 — Low/Moderate Risk + High Charges:** This group contains 28 actual churners out of 164 customers, representing a 17.07% historical churn rate. These customers may be considered for continued monitoring because of their higher monthly charge exposure.
- **Priority 4 — Low/Moderate Risk + Low/Moderate Charges:** This is the largest segment, with 616 customers and a historical churn rate of 10.55%. It may be more suitable for routine monitoring rather than being a primary outreach priority.

### Top-30 Distribution by Retention Priority Segment

The Top-30 customers selected through Revenue-Weighted Ranking were further examined based on their retention priority segments.

| Priority Segment | Selected Customers | Actual Churners | Actual Churn Rate within Segment |
|---|---:|---:|---:|
| Priority 1: High Risk + High Charges | 29 | 20 | 69.0% |
| Priority 2: High Risk + Low/Moderate Charges | 1 | 1 | 100.0% |
| Priority 3: Low/Moderate Risk + High Charges | 0 | 0 | — |
| Priority 4: Low/Moderate Risk + Low/Moderate Charges | 0 | 0 | — |
| **Total** | **30** | **21** | **70.0%** |

The results show that 29 out of 30 selected customers (96.7%) belonged to Priority 1, while one customer belonged to Priority 2.

Among the selected customers, 20 Priority 1 customers were recorded as churners, resulting in a segment precision of 69.0%. The single Priority 2 customer was also recorded as churned; however, this result is based on only one observation and should not be generalized to the entire segment.

Overall, the Revenue-Weighted Ranking strategy achieved 70.0% Precision@30, identifying 21 actual churners among the 30 selected customers.

The concentration of selected customers in Priority 1 is consistent with the ranking and segmentation framework, which combines predicted churn risk and monthly charges. It provides a descriptive view of how the prioritization policy allocates customers across the four segments, rather than independent evidence of retention effectiveness.

### Retention Action Hypothesis

Priority 1 can be considered a candidate group for a pilot retention outreach program because these customers combine high predicted churn risk with relatively high monthly charges.

Potential interventions include reviewing contract renewal options, investigating service quality concerns, assessing technical support needs, and evaluating suitable plan alternatives.

Any proposed incentives or service interventions should be tested through controlled experiments before their effectiveness or financial impact can be established.

### Final Evaluation Summary

The final XGBoost-B Sigmoid model achieved an Average Precision of 0.7133 and ROC-AUC of 0.8721 on the held-out test set. Using a classification threshold of 0.24, the model achieved 81.14% recall and correctly identified 228 out of 281 actual churners.

Under the simulated contact capacity of 200 customers, the Revenue-Weighted Ranking strategy selected 30 customers from the test set. Among them, 21 were actual churners, resulting in 70.00% Precision@30 and 10.16% Revenue Exposure Capture@30.

The Retention Priority Matrix further differentiated customers based on predicted churn risk and monthly charges. Priority 1 and Priority 2 showed substantially higher historical churn rates than Priority 3 and Priority 4, highlighting their relevance for potential retention prioritization.

Overall, the project demonstrates how machine learning outputs can support historical customer churn assessment and customer prioritization under simulated outreach constraints.

<img width="601" height="489" alt="image" src="https://github.com/user-attachments/assets/175edfbd-9426-447c-ab9e-cc3d6477851b" />

<img width="988" height="588" alt="image" src="https://github.com/user-attachments/assets/383e4ea8-664c-458e-81db-36b6c524d43f" />

<img width="973" height="648" alt="image" src="https://github.com/user-attachments/assets/7ca0b0d3-a37d-49ef-9a90-6c992e1ad7c5" />

<img width="988" height="587" alt="image" src="https://github.com/user-attachments/assets/08843b37-ed1b-453d-8043-fb736a6043de" />

### Limitations

Several limitations should be considered when interpreting the results:

- **Temporal limitations:** The dataset does not provide sufficient individual observation timestamps or precise churn event dates to verify whether all selected features were available before churn occurred. Therefore, the results should not be interpreted as validated prospective churn predictions.
- **Exploratory analysis scope:** EDA and statistical testing were conducted on the full dataset before the train-validation-test split. Consequently, exploratory findings describe historical patterns and are not independent holdout evidence.
- **Simulated contact capacity:** The contact capacities of 100, 200, and 300 customers are business scenario assumptions rather than confirmed operational constraints.
- **Revenue exposure interpretation:** Revenue Exposure Capture represents historical monthly charges associated with actual churners in the selected priority list. It does not measure confirmed revenue loss or revenue saved through retention interventions.
- **Retention effectiveness:** The project evaluates historical churn patterns and customer prioritization. The effectiveness of proposed retention actions would require further validation through controlled retention experiments.

This project is presented as a historical customer churn classification and retention prioritization simulation, rather than a validated prospective churn prediction system.



