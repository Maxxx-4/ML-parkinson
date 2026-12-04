# Detecting Parkinson's Disease from Voice Recordings

ML project, ESILV 2026 · Maxence Périnel, Octave Goudon

We use the [UCI Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) dataset (Sakar et al., 2019): 756 voice recordings from 252 people (188 with Parkinson, 64 healthy), 3 recordings per person. The goal is to predict from the voice if someone has Parkinson.

## Progress

- **Week 1:** topic, dataset and project specification. Done.
- **Week 2:** data cleaning, data analysis and baseline. Done.
- **Week 3:** AutoML v0.1 and v0.2: feature selection, grid search, ensembles, probability calibration, error analysis, a first model outside the course (MLP), choice of the primary model, the secondary models and their decision thresholds. Done.
- **Week 4:** single final evaluation on the locked test people (primary model, secondary models for comparison only), report, oral defense. Planned.

## Data analysis

Notebook: [`notebooks/data_cleaning.ipynb`](notebooks/data_cleaning.ipynb)

The data was already in good shape. What we found and fixed:

- The file has 2 header rows, so we read it with `header=1`.
- No missing values and all columns are numeric.
- 1 duplicated recording (person 37), removed.
- 35 columns that are only rounding noise (std around 1e-20), removed.
- 97 columns are near-copies of other columns (correlation > 0.99, for example `ddaShimmer` = 3 × `apq3Shimmer`). They are removed in a second, reduced file.

We save two files in `data/processed/`:

- `pd_speech_clean.csv`: 755 recordings, 717 voice features.
- `pd_speech_reduced.csv`: same without the near-copies, 620 voice features.

What the graphs show:

- The classes are imbalanced (75% Parkinson, 25% healthy), so accuracy alone is not enough.
- No single feature separates the two classes, so the model has to combine many of them.
- The 3 recordings of one person look alike, so we have to split the data by person.

## Baseline

Notebook: [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb)

- **Split by person:** 201 people for training, 51 for testing. The test set is not touched until the final evaluation.
- **Why not accuracy:** a model that always says "Parkinson" gets 0.75 accuracy, but only 0.5 balanced accuracy.
- **Why split by person:** if we mix the recordings of a person, the AUC goes from 0.809 to 0.896 (the model recognises the person, not the disease).
- **Best simple model:** logistic regression, balanced accuracy 0.751 ± 0.068 and AUC 0.809 ± 0.061 (decision tree: 0.699, k-NN: 0.692).
- **One prediction per person** (mean of the 3 recordings): balanced accuracy 0.754, AUC 0.835, MCC 0.498.
- **Removing near-copy features** does not change much (0.754 / 0.744 / 0.738 vs 0.751).
- **Gender** is imbalanced between the classes, but removing it changes nothing (0.751 vs 0.753).
- **Probabilities** are over-confident, so we will calibrate them in week 3.
- **Paper benchmark:** Sakar et al. get 0.86 accuracy and 0.59 MCC, we get 0.81 and 0.50. The protocol is not the same, so it is only a rough comparison.

## Week 3: AutoML v0.1

Notebook: [`notebooks/automl_v01.ipynb`](notebooks/automl_v01.ipynb) (about 49 minutes on our computer with `N_JOBS=1`: the nested search took 2914 s in the saved run; `N_JOBS` > 1 does not work with our Python installation, see "How to run")

- **Protocol:** the correlation filter, scaling, feature selection and hyperparameter search are all inside the pipeline and refitted on the training part of each fold. Outer evaluation: 5 folds by person, repeated 2 times, with the search nested inside. The 51 test people are not used.
- **Feature selection:** no method is clearly better than all features with the logistic regression (balanced accuracy 0.751 ± 0.068). Embedded methods are the best (L1 logistic 0.765 ± 0.063, random forest top 50 0.753 ± 0.067) but the gap is smaller than the standard deviation. Only 20 features is worse (0.698). Note: in this notebook the L1 selection used the `saga` solver with `tol=1e-3`, which had not converged (48 features kept instead of 31 for the converged solution); v0.2 and the feature reduction study use `liblinear`.
- **Tuned models vs baseline** (balanced accuracy / ROC AUC per recording, same folds): baseline 0.753 / 0.804, gradient boosting 0.754 / 0.851, ensemble of the 4 tuned models 0.757 / 0.847, random forest 0.721 / 0.843, SVM 0.728 / 0.818, logistic regression 0.728 / 0.801. At the threshold 0.5 there is no clear gain in balanced accuracy; the AUC gain of about +0.04 is smaller than its standard deviation (0.06 to 0.07).
- **Calibration:** the baseline probabilities are over-confident (Brier 0.163); a sigmoid calibrator learned on out-of-fold predictions brings them to 0.135 (gradient boosting: 0.135 to 0.127).
- **Errors** (gradient boosting, per person): 16 of 150 patients missed and 17 of 51 healthy people flagged at the threshold 0.5. 19 people are misclassified by all 5 models. Healthy people with gender code 1 are flagged much more often (11 of 20) than with code 0 (6 of 31); the cause is not tested.
- **Feature reduction:** [`notebooks/feature_reduction.ipynb`](notebooks/feature_reduction.ipynb). With the logistic regression and the selection inside the cross-validation, about 50 features (instead of 718) give no detectable loss (differences between -0.02 and +0.01 balanced accuracy, 95% intervals containing 0, but too wide to prove a loss below 0.03 for any of the 4 reduced models). Reasons: 718 features for 201 people, two thirds of the voice features have a partner with a correlation above 0.90, and a stable core of 20 to 50 features. The gradient boosting is about 11 times faster with 50 features (63.1 s to 5.8 s per fit on our computer). The L1 selection now uses `liblinear` (C = 0.05: about 28 features per fold).
- **Limits:** small search, 201 people, folds not independent, "best model" chosen on the reported predictions, one hospital and one vowel. See step 8 of the notebook.

## Week 3: AutoML v0.2

Notebook: [`notebooks/automl_v02.ipynb`](notebooks/automl_v02.ipynb) (12.7 minutes on our computer with `N_JOBS=1`; some grids were reduced to stay under 20 minutes, see step 5 of the notebook)

- **Protocol:** same 10 outer folds as v0.1 (5 folds by person, 2 repetitions), with nested grid searches (3 inner folds by person). Correlation filter, scaling, selection (ANOVA top k or L1 logistic) and model are refitted inside each fold. The SVM probabilities are calibrated on grouped inner folds, the stacking is built by hand on grouped out-of-fold predictions, and bagging has no out-of-bag score. The 51 test people are not used. The out-of-fold probabilities are saved in `data/processed/automl_v02_oof_predictions.csv`.
- **Models:** logistic regression, decision tree, k-NN, SVM, MLP (outside the course), bagging of trees, bagging of SVMs, random forest, gradient boosting (HGB), soft vote and stacking of the 4 tuned models.
- **No model is better than the week 2 baseline:** every paired difference is smaller than its standard deviation. The largest per-person AUC differences are the soft vote (+0.033 ± 0.055), bagging of trees (+0.031 ± 0.082) and gradient boosting (+0.029 ± 0.076).
- **Rule deviation:** the selection rule fixed before the run counted a model as tied when its gap to the top was smaller than the std of that gap. This favours unstable models: it picked the decision tree (per-person AUC 0.838 ± 0.059, below the baseline 0.841 ± 0.053). After seeing the cross-validation results and **before any use of the test people**, we changed the rule: every model within one fold std (0.053) of the top model (soft vote, 0.874 ± 0.053) is tied, and we take the simplest one. All 11 models are tied, so the choice is decided by the simplicity order alone. Both rules are kept in the notebook and in `final_config.json`.
- **Primary model (the only official result):** logistic regression with L1 selection (C = 0.05, 31 features) and C = 0.01. Per person in cross-validation: AUC 0.858 ± 0.058, balanced accuracy 0.773 ± 0.082. Decision threshold 0.392 (highest threshold with an out-of-fold per-person sensitivity of at least 0.90): sensitivity 0.900, specificity 0.667.
- **Secondary models (week 4, for comparison only; they cannot replace the primary model):**

  | model | per-person AUC (CV) | threshold | sensitivity / specificity |
  |---|---|---|---|
  | Stacking (logistic meta-model) | 0.864 ± 0.048 | 0.365 | 0.900 / 0.667 |
  | Soft vote (4 tuned models) | 0.874 ± 0.053 | 0.520 | 0.900 / 0.667 |
  | Gradient boosting (HGB) | 0.870 ± 0.056 | 0.519 | 0.900 / 0.686 |

- **Threshold stability:** for these 4 models, the threshold that each repetition alone would give moves by 0.007 to 0.045, and the sensitivity of each repetition at the saved threshold stays between 0.880 and 0.907. A sensitivity a little below 0.90 on new people would not be a surprise.
- **Gender:** for every model, healthy people with gender code 1 are flagged more often (specificity 0.225 to 0.650 against 0.581 to 0.839 for code 0). Only 20 healthy people have code 1, so this is a lead, not a result.
- **Saved configuration:** [`data/processed/final_config.json`](data/processed/final_config.json): both rules, the primary and the secondary models with their pipelines, hyperparameters, number of features and thresholds.

## Structure

```
ML-parkinson/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/pd_speech_features.csv      original file
│   └── processed/
│       ├── pd_speech_clean.csv         clean dataset
│       ├── pd_speech_reduced.csv       without near-copy features
│       ├── split_person_ids.csv        people in train / test
│       ├── week3_oof_predictions.csv   week 3 out-of-fold probabilities (ids, labels, probabilities only)
│       ├── automl_v02_oof_predictions.csv  AutoML v0.2 out-of-fold probabilities (ids, labels, probabilities only)
│       └── final_config.json           primary and secondary models, hyperparameters, thresholds
├── notebooks/
│   ├── data_cleaning.ipynb             cleaning, graphs, feature analysis
│   ├── baseline.ipynb                  split, metrics, baseline models
│   ├── automl_v01.ipynb                week 3: feature selection, tuned models, calibration, errors
│   ├── feature_reduction.ipynb         how many features can we remove, and why
│   └── automl_v02.ipynb                week 3: grid search, ensembles, MLP, primary model and thresholds
├── report/                             final report (empty for now)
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
jupyter notebook notebooks/automl_v01.ipynb
jupyter notebook notebooks/feature_reduction.ipynb
jupyter notebook notebooks/automl_v02.ipynb
```

The notebooks run on 1 CPU core by default (`N_JOBS=1`). On our computer (Python 3.13 on Windows), `N_JOBS` > 1 does not work: every process-based joblib backend fails with `ModuleNotFoundError: No module named '_posixsubprocess'`. Measured times with `N_JOBS=1`: `automl_v01.ipynb` about 49 minutes, `automl_v02.ipynb` 12.7 minutes.

## AI use

We use an AI assistant as an engineering accelerator and audit its output (see `ai_governance/`). Rules: no raw data rows pasted into prompts (only schema and summary numbers), no step fitted outside the training part of a fold, no invented clinical threshold, every preprocessing decision justified.
