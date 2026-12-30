# Bank customer churn prediction in R

**Rylee Hegedus & Aditya Tutika** · Business analytics course project

Which customers are likely to leave the bank, and how many should a retention team contact? We compared logistic regression, classification trees and random forests on 9,849 customer records.

**The choice depends on outreach capacity.** On the same test set, the tuned random forest flagged 360 customers, of whom 284 left. Logistic regression flagged 1,004 and identified 415 who left. That amounts to 131 additional churners identified for 644 additional contacts. Whether the extra outreach pays off depends on contact cost and how often an intervention prevents churn.

[Explore customer patterns (PDF)](01-exploratory-analysis.pdf) · [Review the R code](churn.R) · [View the modeling report (download HTML and open locally)](02-predictive-modeling.html)

## Test results

Of 2,956 customers in the test set, 607 left. Predicting that everyone would stay yields 79.47% accuracy while missing every churner. Recall measures the share of those 607 customers each model identified.

| Model | Accuracy | Churn recall | Churners identified | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Always predict stay | 79.47% | 0.00% | 0 | 0 |
| Logistic regression | 73.58% | **68.37%** | 415 | 589 |
| Classification tree, broad search | 82.92% | 51.57% | 313 | 211 |
| Classification tree, guided search | 84.71% | 52.06% | 316 | 161 |
| Random forest, default | 86.40% | 47.94% | 291 | 86 |
| Random forest, tuned | **86.50%** | 46.79% | 284 | 76 |
| Random forest, depth limited to 4 | 84.68% | 29.82% | 181 | 27 |

Metrics come from the Phase 2 confusion matrices. Logistic regression used a 0.2158 probability cutoff selected on the training data. The tree models used their default class predictions. A useful next test would compare recall at the same outreach budget across all models.

## Approach

1. Removed identifiers, encoded categorical variables and excluded customers aged 70 or older. The original 10,000 records yielded 6,893 training and 2,956 test observations after a stratified split.
2. Explored churn by age, location, product count and account activity. German customers had a higher observed churn rate than customers in France or Spain.
3. Compared logistic regression specifications using AIC and BIC. Used five-fold cross-validation and ROC AUC to select tree and forest settings.
4. Examined permutation importance for the random forest. Age, product count, active membership, balance and geography stood out as predictors.

These associations do not establish why customers left. The results only describe customers under 70. Before using the models for outreach, validate on a fresh cohort and check error rates across demographic groups.

## Dataset

[Download the cleaned CSV](churn_clean.csv) · 10,000 rows · 10 predictors and one outcome · No missing values

The CSV preserves the original row order and all modeling values. We removed `RowNumber`, `CustomerId` and `Surname` before publication. The script applies the original age filter, leaving 9,849 customers. Of these, 2,022 left the bank (`Exited = 1`) and 7,827 stayed (`Exited = 0`).

## Run the analysis

Download or clone this repository and open R in the repository root. The [R script](churn.R) reads the included CSV directly. The [Phase 2 report](02-predictive-modeling.html) preserves the original course analysis, including its import of the 14-column source file. Use the script to rerun the models.

Install the packages once, then run the script. The original package versions were not recorded, so results may vary across environments.

```r
install.packages(c("tidyverse", "tidymodels", "skimr", "ROCR", "rpart", "rpart.plot",
                   "rattle", "ranger", "vip", "caret"))
source("churn.R", echo = TRUE, print.eval = TRUE)
```

The script prints model summaries and confusion matrices and produces plots. Forest tuning evaluates 50 parameter combinations across five folds and may take several minutes.
