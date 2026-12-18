# Telco Customer Churn Prediction

Predicting which telecom customers are likely to leave (churn), using scikit-learn.

## The problem

A telecom company loses revenue when customers cancel. If it can flag likely churners early, it can offer them a retention deal. The goal is to predict `Churn` (Yes/No) for each customer.

## Data

[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, about 26% of whom churned. The CSV is not included in this repo. Download it and save it as `Telco-Customer-Churn.csv` in the same folder as the script.

## What I did

- **Cleaned the data.** `TotalCharges` had 11 blank values stored as a single space, which `isnull()` can't detect. I converted them to real missing values and filled them with 0 (these customers have `tenure = 0`, so they haven't been billed yet).
- **Built a pipeline.** Imputation and one-hot encoding of categorical columns are inside a scikit-learn `Pipeline`, so nothing from the validation data leaks into training.
- **Trained a random forest classifier** (100 trees, `class_weight="balanced"`, stratified 80/20 split).
- **Evaluated beyond accuracy** with a confusion matrix, precision, recall, ROC-AUC, 5-fold cross-validation, and a decision-threshold sweep.

## Results

| Version | Accuracy | Churn recall | Churn precision |
|---|---|---|---|
| Predict "No" for everyone | ~73.5% | 0 | n/a |
| Final model, 0.5 cutoff (validation set) | 78.4% | 0.46 | 0.63 |
| Final model, 0.5 cutoff (5-fold CV) | 78.5% | 0.47 | 0.63 |
| Final model, 0.3 threshold (validation set) | 75.4% | 0.73 | 0.53 |

**ROC-AUC:** 0.82 (5-fold CV)

## Key takeaways

- **Accuracy was misleading.** Predicting "No" for every customer already scores about 73.5% while catching zero churners, so I focused on recall for the churn class.
- **The default 0.5 cutoff was too strict.** At 0.5 the model caught only 46% of churners. Lowering the threshold to 0.3 raised recall to 73% and cut missed churners from 203 to 102, at the cost of more false alarms (245 vs 102) and about 3 points of accuracy.
- **The right threshold is a business decision**: the cost of losing a customer versus the cost of a retention offer to someone who wasn't leaving.
- `class_weight` and `stratify` barely changed recall; moving the threshold did most of the work.

## Limitations and next steps

- 5-fold cross-validation agreed closely with the single validation split at the default cutoff, so those numbers look stable.
- I chose the 0.3 threshold by looking at the validation set, so its recall and precision may be slightly optimistic. A cleaner approach is a separate test set or cross-validated threshold selection.
- Next steps: compare other models (e.g. logistic regression, gradient boosting), look at feature importances, and tune hyperparameters.

## How to run

```bash
pip install pandas numpy scikit-learn
python Telco_churn_prediction.py
```

## Notes

I wrote the data cleaning and pipeline myself. I used Claude (an AI assistant) to help me learn about evaluation metrics, threshold tuning, and cross-validation, and I can explain each part of the code.