# Detecting Parkinson's Disease from Voice Recordings

ML project, ESILV 2026 · Maxence PERINEL, Octave GOUDON

We predict from voice features whether a person has Parkinson's disease. Dataset: [UCI Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) (Sakar et al., 2019): 252 people, 3 recordings each, 75% with Parkinson.

## Result

Final model: logistic regression with `SelectKBest` (k = 50), C = 0.01, `class_weight="balanced"`, decision threshold 0.379. It was chosen in cross-validation on 201 training people (per-person ROC AUC 0.846 ± 0.062), and the plan of the test was committed before the test (commit 5767645).

On the 51 locked test people (38 Parkinson, 13 healthy), evaluated once, with 95% intervals:

| ROC AUC | Balanced accuracy | Recall | Specificity |
|---|---|---|---|
| 0.796 [0.654, 0.923] | 0.729 [0.586, 0.870] | 0.842 [0.696, 0.926] | 0.615 [0.355, 0.823] |

- The recall is below the 0.90 target, and every test score is a little below its cross-validation mean.
- The comparison models (baseline, bagging of trees, stacking, MLP) get a ROC AUC of 0.806 to 0.816; all intervals overlap, so 51 people are too few to show a difference.
- Gender warning: specificity 0.800 for gender code 0 (10 healthy people) but 0.000 for code 1 (3 healthy people), the same direction as in cross-validation (0.806 vs 0.450); too few people to conclude.

## Method, notebook by notebook

1. [`data_cleaning.ipynb`](notebooks/data_cleaning.ipynb): 2 header rows, no missing values; 1 duplicated recording and 35 near-constant columns (rounding noise) removed; outliers checked with the IQR rule and kept. Output: `pd_speech_clean.csv` (755 recordings, 717 voice features), and `pd_speech_reduced.csv` without 97 near-copy columns (620 voice features).
2. [`baseline.ipynb`](notebooks/baseline.ipynb): split **by person** (201 train / 51 test), because the 3 recordings of a person look alike: mixing them raises the AUC from 0.809 to 0.896 (the model recognises the person, not the disease). Metrics: balanced accuracy and ROC AUC, since always saying "Parkinson" already gives 0.75 accuracy. Baseline logistic regression: per-person ROC AUC 0.845 ± 0.055 (on the folds of automl_v03).
3. [`automl_v03.ipynb`](notebooks/automl_v03.ipynb): course models only (logistic regression, Naive Bayes, k-NN, decision tree, SVM, bagging, random forest, gradient boosting, voting, stacking) plus one MLP outside the course for comparison. Nested cross-validation by person (5 outer folds x 3 repetitions, inner grid search with 3 folds), every step inside a `Pipeline`. No model is clearly better than the baseline (0.794 to 0.848). Class weights, SMOTE or undersampling and feature selection do not change the ROC AUC clearly (no clear gain or loss, but equivalence is not shown, see `statistical_checks.ipynb`). The final model is the simplest model tied with the best, by a rule written before the run; the threshold is the highest one with an out-of-fold recall ≥ 0.90 (recall 0.900, specificity 0.667). Saved in [`final_config_v03.json`](data/processed/final_config_v03.json).
4. [`statistical_checks.ipynb`](notebooks/statistical_checks.ipynb): checks of the audit, on the training people only.
5. [`final_evaluation.ipynb`](notebooks/final_evaluation.ipynb): the single evaluation on the test people. Results in [`test_results.json`](data/processed/test_results.json).

The week 3 notebooks (`automl_v01`, `feature_reduction`, `automl_v02`) used methods outside the course. They are kept as history in `notebooks/archive_week3/` and `data/processed/archive_week3/`, and were not re-run after the move.

## Structure

```
ML-parkinson/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/pd_speech_features.csv          original file
│   └── processed/                          clean data, train/test split, final config, predictions, test results
│       └── archive_week3/                  week 3 history files
├── notebooks/                              the 5 notebooks above
│   └── archive_week3/                      week 3 history
├── report/                                 final report
└── ai_governance/                          CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/data_cleaning.ipynb
jupyter notebook notebooks/baseline.ipynb
jupyter notebook notebooks/automl_v03.ipynb
jupyter notebook notebooks/statistical_checks.ipynb
jupyter notebook notebooks/final_evaluation.ipynb
```

Keep `N_JOBS=1` (default): `N_JOBS` > 1 does not work with our Python installation. Times on our computer: `automl_v03` about 25 minutes, `final_evaluation` about 1.3 minutes, `statistical_checks` about 1 minute.

`final_evaluation.ipynb` first checks in git that the test plan was committed before the test (commit 5767645). Without the git history or offline, it says so and continues. It was re-run on 10 December after this change: all results are identical except the runtime.

## AI use

We used an AI assistant to write and check code, and we audited its output (see `ai_governance/`). Rules: no raw data rows in prompts or outputs, no step fitted outside the training part of a fold, no decision made with the test people, no invented clinical threshold.
