# Telco Customer Churn Prediction

Predicting which customers of a telecom company will cancel their subscription, so that the company can reach out to them before they leave.

## Business problem

Keeping an existing customer is usually cheaper than winning a new one. The goal is to build a machine learning model that flags customers who are likely to churn, and to understand which factors drive churn.

## Data

The [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) dataset describes 7,043 customers of a fictional telecom company in California. Each row is one customer. **26.5%** of the customers left in the last month.

| Group | Columns |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure` (months with the company), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Target | `Churn`: did the customer leave? (Yes / No) |

## Exploratory findings

- **Contract type matters most.** 42.7% of month-to-month customers churned, compared with 11.3% on one-year and 2.8% on two-year contracts.
- **New customers leave more often.** Churned customers had been with the company for 18 months on average, compared with 38 months for those who stayed.
- **Payment method:** 45.3% of customers who pay by electronic check churned, compared with about 15–19% for the other methods.
- **Senior citizens** churned more often (41.7% vs 23.6%).

## Method

1. **Cleaning:** `TotalCharges` is converted to a number. It is empty only for 11 new customers (tenure = 0), so it is set to 0.
2. **Feature engineering:** ten new features, for example tenure in years, whether the customer has a long-term contract, number of services, automatic payment, average monthly charge and charge per service.
3. **Train–test split:** 80% training and 20% test, stratified by churn. The test set is used only once, at the end.
4. **Model comparison:** eight models (logistic regression, KNN, SVM, decision tree, random forest, XGBoost, LightGBM, CatBoost) compared with 5-fold cross-validation on the training set.
5. **Tuning:** grid search with 5-fold cross-validation on the training set for the four tree-based ensembles.
6. **Final evaluation** on the test set.

## Results

Performance on the held-out test set (1,409 customers):

| Model | ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.849 | 0.802 | 0.668 | 0.505 | 0.575 |
| CatBoost | 0.849 | 0.803 | 0.661 | 0.527 | 0.586 |
| XGBoost | 0.846 | 0.797 | 0.655 | 0.497 | 0.565 |
| Random Forest | 0.846 | 0.807 | 0.675 | 0.527 | 0.592 |
| Logistic Regression | 0.846 | 0.808 | 0.671 | 0.540 | 0.599 |

**Takeaways**

- All models perform almost the same (ROC AUC 0.846–0.849). The tuned boosting models are not clearly better than a simple **logistic regression**, which is also easier to explain to the business.
- With the default 0.5 threshold, the models find about half of the customers who churn (recall ≈ 0.5). If missing a churner is costly, a lower threshold would catch more of them, at the price of more false alarms.
- The most important features are tenure and the charge-related variables:

<img src="images/feature_importance.png" width="550" alt="Feature importance of the LightGBM model">

## How to run

```bash
pip install -r requirements.txt
python churn_prediction.py --data data/Telco-Customer-Churn.csv          # models only
python churn_prediction.py --data data/Telco-Customer-Churn.csv --eda    # with exploratory analysis
```

Download the dataset from the link above and save it in the `data/` folder. The full run takes about 2 minutes. Results and figures are saved in the `output/` folder.

## Tech stack

Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib
