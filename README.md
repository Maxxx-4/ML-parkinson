# Detecting Parkinson's Disease from Voice Recordings

ML project, ESILV 2026 · Maxence Périnel, Octave Goudon

We use the [UCI Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) dataset (Sakar et al., 2019): 756 voice recordings from 252 people (188 with Parkinson, 64 healthy), 3 recordings per person. The goal is to predict from the voice if someone has Parkinson.

## Progress

- **Week 1:** topic, dataset and project specification. Done.
- **Week 2:** data cleaning, data analysis and baseline. Done.
- **Week 3:** AutoML v0.1, feature selection, tuned models, probability calibration, error analysis. Done (model outside the course: not yet).
- **Week 4:** model outside the course, final evaluation on the locked test people, report, oral defense. Planned.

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

Notebook: [`notebooks/automl_v01.ipynb`](notebooks/automl_v01.ipynb) (about 8 minutes with 2 CPU cores; set the environment variable `N_JOBS=2` to use 2 cores, default is 1)

- **Protocol:** the correlation filter, scaling, feature selection and hyperparameter search are all inside the pipeline and refitted on the training part of each fold. Outer evaluation: 5 folds by person, repeated 2 times, with the search nested inside. The 51 test people are not used.
- **Feature selection:** no method is clearly better than all features with the logistic regression (balanced accuracy 0.751 ± 0.068). Embedded methods are the best (L1 logistic 0.765 ± 0.063, random forest top 50 0.753 ± 0.067) but the gap is smaller than the standard deviation. Only 20 features is worse (0.698).
- **Tuned models vs baseline** (balanced accuracy / ROC AUC per recording, same folds): baseline 0.753 / 0.804, gradient boosting 0.754 / 0.851, ensemble of the 4 tuned models 0.757 / 0.847, random forest 0.721 / 0.843, SVM 0.728 / 0.818, logistic regression 0.728 / 0.801. At the threshold 0.5 there is no clear gain in balanced accuracy; the AUC gain of about +0.04 is smaller than its standard deviation (0.06 to 0.07).
- **Calibration:** the baseline probabilities are over-confident (Brier 0.163); a sigmoid calibrator learned on out-of-fold predictions brings them to 0.135 (gradient boosting: 0.135 to 0.127).
- **Errors** (gradient boosting, per person): 16 of 150 patients missed and 17 of 51 healthy people flagged at the threshold 0.5. 19 people are misclassified by all 5 models. Healthy people with gender code 1 are flagged much more often (11 of 20) than with code 0 (6 of 31); the cause is not tested.
- **Feature reduction:** [`notebooks/feature_reduction.ipynb`](notebooks/feature_reduction.ipynb). With the logistic regression and the selection inside the cross-validation, about 50 features (instead of 718) give no detectable loss (differences between -0.02 and +0.03 balanced accuracy, 95% intervals containing 0, but too wide to prove a loss below 0.03). Reasons: 718 features for 201 people, two thirds of the voice features have a partner with a correlation above 0.90, and a stable core of 20 to 50 features. The gradient boosting is about 12 times faster with 50 features (37.5 s to 3.1 s per fit).
- **Limits:** small search, 201 people, folds not independent, "best model" chosen on the reported predictions, one hospital and one vowel. See step 8 of the notebook.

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
│       └── week3_oof_predictions.csv   week 3 out-of-fold probabilities (ids, labels, probabilities only)
├── notebooks/
│   ├── data_cleaning.ipynb             cleaning, graphs, feature analysis
│   ├── baseline.ipynb                  split, metrics, baseline models
│   ├── automl_v01.ipynb                week 3: feature selection, tuned models, calibration, errors
│   └── feature_reduction.ipynb         how many features can we remove, and why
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
```

## AI use

We use an AI assistant as an engineering accelerator and audit its output (see `ai_governance/`). Rules: no raw data rows pasted into prompts (only schema and summary numbers), no step fitted outside the training part of a fold, no invented clinical threshold, every preprocessing decision justified.
