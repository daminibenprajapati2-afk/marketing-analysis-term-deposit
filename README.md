# Bank Marketing Analysis — Term Deposit Subscription Prediction

A machine learning project predicting whether a bank customer will subscribe to a term deposit, based on direct marketing campaign data.

## Tools Used
- Python (pandas, scikit-learn, matplotlib)
- Jupyter Notebook

## Dataset
`bank.csv` — Bank marketing dataset with customer demographic, financial, and campaign-contact features (age, job, marital status, education, balance, housing/personal loan status, contact type, month, etc.), semicolon-delimited.

## Approach
1. Cleaned and wrangled the data (converted target `y` and `default` fields to boolean, binned account balance into classes)
2. Encoded categorical features using `OrdinalEncoder`
3. Split data into train/test sets (85/15, stratified on target)
4. Trained a **Decision Tree Classifier**, first with default parameters, then tuned via **GridSearchCV** across `max_depth`, `criterion`, `min_samples_split`, and `min_samples_leaf` with 10-fold cross-validation

## Results
| Model | Accuracy |
|---|---|
| Baseline Decision Tree | 83% |
| Tuned Decision Tree (GridSearchCV) | 88% |

Evaluated using confusion matrices and classification reports (precision/recall/F1) for both the baseline and tuned models.

## How to Run
```bash
pip install pandas matplotlib scikit-learn
jupyter notebook marketing_analysis.ipynb
```

## Files
- `marketing_analysis.ipynb` — analysis and model notebook
- `bank.csv` — dataset
