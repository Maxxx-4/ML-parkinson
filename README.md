# Detecting Parkinson's Disease from Voice Recordings

We predict from the voice if someone has Parkinson.

ML project, ESILV 2026 · Maxence PERINEL, Octave GOUDON

Dataset: [UCI Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) (Sakar et al., 2019), 252 people, 3 recordings each, 75% with Parkinson.

## Progress

- Week 1: topic, dataset and project specification. Done.
- Week 2: data cleaning, data analysis and baseline. Done.
- Week 3: AutoML, feature selection, ensembles. Done.
- Week 4: models restarted with course methods only, final model and test plan committed before the test, single final evaluation on the locked test people. Done.

## Data analysis

Notebook: [`notebooks/data_cleaning.ipynb`](notebooks/data_cleaning.ipynb)

- The file has 2 header rows (read with `header=1`), no missing values and only numeric columns.
- We removed 1 duplicated recording (person 37) and 35 columns that are only rounding noise.
- 97 columns are near-copies of other columns (correlation > 0.99), removed in a second, reduced file.
- Saved in `data/processed/`: `pd_speech_clean.csv` (755 recordings, 717 voice features) and `pd_speech_reduced.csv` (620 voice features).
- The classes are imbalanced, no single feature separates them, and the 3 recordings of one person look alike, so we split by person.
- Outliers (IQR rule, 201 training people): 187 of 602 recordings have more than 10% outlying features, with the same share of Parkinson (0.727 vs 0.746), and no value is impossible, so all recordings are kept.

## Baseline

Notebook: [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb)

- Split by person: 201 people for training, 51 for testing, not touched until the final evaluation.
- Metrics: balanced accuracy and AUC, because a model that always says "Parkinson" gets 0.75 accuracy but only 0.5 balanced accuracy.
- Leakage test: if we mix the recordings of a person, the AUC goes from 0.809 to 0.896 (the model recognises the person, not the disease).
- Baseline: logistic regression, balanced accuracy 0.751 ± 0.068, AUC 0.809 ± 0.061 per recording (per person, on the folds of automl_v03: ROC AUC 0.845 ± 0.055).
- Gender is imbalanced between the classes, but removing it changes nothing (0.751 vs 0.753).

## Models (automl_v03)

Notebook: [`notebooks/automl_v03.ipynb`](notebooks/automl_v03.ipynb). Saved choice and test plan: [`data/processed/final_config_v03.json`](data/processed/final_config_v03.json)

- Course methods only, every step inside a `Pipeline`; one MLP outside the course, for comparison only.
- Nested cross-validation by person: 5 outer folds x 3 repetitions, grid search with an inner 3-fold CV grouped by person, all metrics per person.
- Models tested: logistic regression, Naive Bayes, k-NN, decision tree, SVM, bagging of trees and of SVM, random forest, gradient boosting, soft vote, stacking, MLP.
- No model is clearly better than the week 2 baseline (per-person ROC AUC 0.845 ± 0.055): the models go from 0.794 to 0.848 and every paired difference is smaller than its std.
- Imbalance: `class_weight`, SMOTE and undersampling trade recall for specificity (specificity +0.184 to +0.204) without changing the ROC AUC; we keep `class_weight="balanced"`.
- Does feature selection help? Filter, embedded, wrapper and PCA vs all 718 features: no clear difference (ROC AUC differences from -0.017 to +0.008), so 50 features give no clear gain or loss compared with 718 (equivalence is not shown, see `notebooks/statistical_checks.ipynb`).
- Final model, by a rule written before the run (simplest model tied with the best): logistic regression, `SelectKBest` k = 50, C = 0.01, per-person ROC AUC 0.846 ± 0.062.
- Threshold 0.379: highest threshold with an out-of-fold recall ≥ 0.90 (recall 0.900, specificity 0.667).

## Final evaluation (51 locked test people)

Notebook: [`notebooks/final_evaluation.ipynb`](notebooks/final_evaluation.ipynb). Results: [`data/processed/test_results.json`](data/processed/test_results.json)

- Official result (primary model, threshold 0.379, 38 Parkinson and 13 healthy people, 95% intervals): ROC AUC 0.796 [0.654, 0.923], balanced accuracy 0.729 [0.586, 0.870], recall 0.842 [0.696, 0.926], specificity 0.615 [0.355, 0.823].
- The recall is below the 0.90 target, and every test score of the primary model is a little below its cross-validation mean.
- Secondary models (baseline, bagging of trees, stacking, MLP): ROC AUC 0.806 to 0.816, all intervals overlap with the primary model, so the test shows no clear difference between the models (51 people are too few to show one).
- Gender warning: specificity 0.800 for gender code 0 (10 healthy people) but 0.000 for code 1 (3 healthy people), the same direction as in cross-validation (0.806 vs 0.450); too few people to conclude.

History: `automl_v01.ipynb`, `automl_v02.ipynb` and `feature_reduction.ipynb` are kept as the record of week 3; they used methods outside the course and were replaced by `automl_v03.ipynb`.

## Structure

```
ML-parkinson/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/pd_speech_features.csv          original file
│   └── processed/
│       ├── pd_speech_clean.csv             clean dataset
│       ├── pd_speech_reduced.csv           without near-copy features
│       ├── split_person_ids.csv            people in train / test
│       ├── final_config_v03.json           final model, threshold and test plan
│       ├── automl_v03_oof_predictions.csv  out-of-fold probabilities (ids, labels, probabilities only)
│       ├── test_results.json               final evaluation: metrics and 95% intervals
│       └── final_config.json, week3_oof_predictions.csv, automl_v02_oof_predictions.csv   week 3 history
├── notebooks/
│   ├── data_cleaning.ipynb                 cleaning, graphs, feature analysis, outliers
│   ├── baseline.ipynb                      split, metrics, baseline models
│   ├── automl_v01.ipynb                    week 3 history
│   ├── feature_reduction.ipynb             week 3 history
│   ├── automl_v02.ipynb                    week 3 history
│   ├── automl_v03.ipynb                    course models, nested CV, experiments, final model and test plan
│   ├── statistical_checks.ipynb            audit checks on the training people (no test data)
│   └── final_evaluation.ipynb              single evaluation on the 51 test people
├── report/                                 final report
└── ai_governance/
    ├── CONTRIBUTIONS.md
    ├── PROMPT_LOG.md
    └── AI_AUDIT.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/data_cleaning.ipynb
jupyter notebook notebooks/baseline.ipynb
jupyter notebook notebooks/automl_v01.ipynb        # week 3 history
jupyter notebook notebooks/feature_reduction.ipynb # week 3 history
jupyter notebook notebooks/automl_v02.ipynb        # week 3 history
jupyter notebook notebooks/automl_v03.ipynb
jupyter notebook notebooks/final_evaluation.ipynb
jupyter notebook notebooks/statistical_checks.ipynb
```

Keep `N_JOBS=1` (default): `N_JOBS` > 1 does not work with our Python installation. Times on our computer: `automl_v01` about 49 minutes, `automl_v02` 12.7 minutes, `automl_v03` about 25 minutes, `final_evaluation` about 1.5 minutes, `statistical_checks` about 1 minute.

`final_evaluation.ipynb` first checks in git that the test plan was committed before the test (commit 5767645). Without the git history or offline, it says so and continues. It was re-run on 10 December after this change: all results are identical except the runtime.

## AI use

We used an AI assistant to write and check code, and we audited its output (see `ai_governance/`).

Rules: no raw data rows in prompts or outputs, no step fitted outside the training part of a fold, no decision made with the test people, no invented clinical threshold.
