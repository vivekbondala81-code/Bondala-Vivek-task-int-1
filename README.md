# Credit Card Fraud Detection — Task 4

Educational rare-event classification experiment. This revised version builds on the previous fraud pipeline with a fresh dataset, unweighted model baseline, explicit resampling audit, per-transaction held-out predictions and an optional chronological holdout. It is not a production banking system.

## Setup
Python 3.11/3.12 recommended. From the project directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python make_demo.py
python train.py --demo
python train.py --demo --split chronological
python -m unittest discover -s tests -v
jupyter notebook
```

Open `credit_card_fraud.ipynb`, restart the kernel and run all cells. The notebook defaults to the stratified synthetic demonstration. For real data set `DEMO=False`. For chronological evaluation set `SPLIT="chronological"`. Both experiments use separate output folders.

## Data source
Original dataset: [ULB credit card fraud data](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), 284,807 transactions and 492 fraudulent labels (about 0.173%). Download `creditcard.csv` locally into `data/creditcard.csv` and run `python train.py` or `python train.py --split chronological`. The download was inaccessible in the execution environment; no real data is bundled and no real performance is claimed. `make_demo.py` creates fictional features V1–V28, Time, Amount and Class (seed 117), not actual anonymized banking data. Raw 8,006 rows; 5 duplicates and 1 invalid amount removed; 8,000 remain with 120 frauds (1.5%). Do not upload private or restricted financial data. The program expects rare positive labels and at least 50 valid examples of each class.

## Method
1. Validate columns, numeric values, labels, finite nonnegative Time and Amount. Remove all conflicting feature-label groups and exact duplicate feature rows. Identical observations may be genuine separate transactions, so document this policy.
2. Engineer log amount and sine/cosine elapsed-time features. Time is elapsed seconds, not clock time. Keep V1–V28.
3. Split 60/20/20 into training, validation and test. Stratify by Class, or use chronological timestamp boundaries with ties kept together. Training CV is five-fold stratified for both options; chronological CV itself is not implemented.
4. Compare dummy prior, unweighted logistic regression, weighted logistic regression, SMOTE logistic regression and undersampled random forest. Feature processing and scaling, then resampling, happen within each imbalanced-learn pipeline fit. No validation or test resampling. Sampling ratio 0.25 means minority/majority, not 25% of total.
5. Select by mean training CV average precision. Fit on full training partition. Optimize threshold on validation scores by minimizing 25*FN + 1*FP illustrative cost units. Break ties by fewer false positives, then higher threshold.
6. Evaluate once on held-out data. Compare default 0.5 and tuned threshold. Average precision and trapezoidal PR-AUC are reported separately. ROC-AUC measures ranking, not review capacity. Scores may be uncalibrated, particularly after resampling.

## Measured stratified demonstration results
| Model | 5-fold CV average precision |
|---|---:|
| Unweighted logistic regression | 0.9032 |
| SMOTE logistic regression | 0.9007 |
| Weighted logistic regression | 0.8222 |
| Undersampled random forest | 0.8130 |
| Dummy prior | 0.0150 |

Unweighted logistic regression selected; 4,800 training, 1,600 validation, 1,600 test rows. Test has 24 frauds. ROC-AUC 0.9915, AP 0.8859, trapezoidal PR-AUC 0.8851.

| Metric | Default | Tuned |
|---|---:|---:|
| Threshold | 0.5 | 0.029205 |
| Accuracy | 99.625% | 97.9375% |
| Precision | 100% | 41.18% |
| Recall | 75% | 87.5% |
| F1 | 0.8571 | 0.5600 |
| True positives | 18 | 21 |
| False negatives | 6 | 3 |
| False positives | 0 | 30 |
| Cost units | 150 | 105 |

Always legitimate costs 600 units. Tuned cost fell 30%, but precision and F1 fell. Full-training audit: original 4,728 legitimate / 72 fraud; SMOTE 4,728 / 1,182; undersampling 288 / 72. This audit is separate from fold-specific training counts.

## Chronological demonstration
Outputs in `outputs/chronological_demo`. 22 frauds in 1,600 held-out later rows. Unweighted logistic regression selected; AP 0.9789, ROC-AUC 0.9995. Default cost 25, tuned cost 35; both detected 21 of 22 frauds, with 0 versus 10 false positives. Tuning on validation does not guarantee improvement on a separate test set. The synthetic timestamps are random, so this comparison does not simulate actual drift or establish prospective performance.

## Prediction
```bash
python predict.py --model outputs/demo/fraud_model.joblib --input data/demo_prediction_input.csv --output predictions.csv
```
The scorer requires all 30 numeric features, not a card number. Use only locally generated trusted joblib files. Model outputs review flags, not proof of fraud. For a real model use `outputs/real/fraud_model.joblib` (or `outputs/chronological_real/fraud_model.joblib`).

## Outputs and screenshots
Each experiment includes eight charts, metrics JSON, classification report, split/resampling audits, validation threshold sweep, held-out predictions, trained model and insights. The stratified notebook executed successfully and 15 automated tests passed; sample CSV inference verified.

![Precision recall curve](outputs/demo/04_pr_curve.png)
![Threshold cost](outputs/demo/05_threshold_cost.png)
![Confusion matrix](outputs/demo/06_confusion_matrix.png)
![Resampling audit](outputs/demo/08_resampling_audit.png)

## Key lessons and limitations
Resampling does not automatically improve ranking; compare against an unweighted baseline. Retain natural prevalence for evaluation. A lower threshold may catch more fraud while increasing false alarms. Illustrative costs are assumptions, not money saved. A real deployment needs calibrated scores, time-based validation with drift monitoring, appropriate cost estimates, private data controls and human review. Real ULB evaluation remains pending. No starter ZIP URL was supplied.

## GitHub submission
Create a public repository `credit-card-fraud-task4` and run:
```bash
git init
git add .
git commit -m "Credit card fraud detection Task 4"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/credit-card-fraud-task4.git
git push -u origin main
```
Replace YOUR_USERNAME. Inspect files before publishing, do not publish private data, and update the README with real-data results. Submit the actual repository URL on LMS.

## References
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- https://imbalanced-learn.org/stable/common_pitfalls.html
- https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://docs.github.com/en/get-started
