# Detecting Parkinson's Disease from Voice Recordings

We predict from the voice if someone has Parkinson.

ML project, ESILV 2026 · Maxence PERINEL, Octave GOUDON

Dataset: [UCI Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) (Sakar et al., 2019), 252 people, 3 recordings each, 75% with Parkinson.

## Progress

- Week 1: topic, dataset and project specification. Done.
- Week 2: data cleaning, data analysis and baseline. Done.
- Week 3: AutoML, feature selection, ensembles, choice of the primary model and its threshold. Done.
- Week 4: single final evaluation on the locked test people, report, oral defense. Planned.

## Data analysis

Notebook: [`notebooks/data_cleaning.ipynb`](notebooks/data_cleaning.ipynb)

- The file has 2 header rows (read with `header=1`), no missing values and only numeric columns.
- We removed 1 duplicated recording (person 37) and 35 columns that are only rounding noise.
- 97 columns are near-copies of other columns (correlation > 0.99), removed in a second, reduced file.
- Saved in `data/processed/`: `pd_speech_clean.csv` (755 recordings, 717 voice features) and `pd_speech_reduced.csv` (620 voice features).
- The classes are imbalanced, no single feature separates them, and the 3 recordings of one person look alike, so we split by person.

## Baseline

Notebook: [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb)

- Split by person: 201 people for training, 51 for testing, not touched until the final evaluation.
- Metrics: balanced accuracy and AUC, because a model that always says "Parkinson" gets 0.75 accuracy but only 0.5 balanced accuracy.
- Leakage test: if we mix the recordings of a person, the AUC goes from 0.809 to 0.896 (the model recognises the person, not the disease).
- Baseline: logistic regression, balanced accuracy 0.751 ± 0.068, AUC 0.809 ± 0.061.
- Gender is imbalanced between the classes, but removing it changes nothing (0.751 vs 0.753).

## Week 3: AutoML

Notebooks: [`notebooks/automl_v01.ipynb`](notebooks/automl_v01.ipynb), [`notebooks/feature_reduction.ipynb`](notebooks/feature_reduction.ipynb), [`notebooks/automl_v02.ipynb`](notebooks/automl_v02.ipynb). Saved choice: [`data/processed/final_config.json`](data/processed/final_config.json)

- Protocol: filter, scaling, feature selection and search are inside the pipeline, nested cross-validation by person (5 folds, repeated 2 times), the 51 test people are not used.
- Fewer features: about 30 to 50 features instead of 718 give no detectable loss (differences between -0.02 and +0.01 balanced accuracy).
- Models tested: logistic regression, decision tree, k-NN, SVM, MLP, bagging, random forest, gradient boosting, soft vote and stacking.
- No model is better than the week 2 baseline: every paired difference is smaller than its standard deviation (largest: soft vote, +0.033 ± 0.055 per-person AUC).
- The selection rule favoured unstable models, so we corrected it after the cross-validation results and before any use of the test people.
- Primary model: logistic regression on 31 features, per-person AUC 0.858 ± 0.058, balanced accuracy 0.773 ± 0.082, threshold 0.392 (sensitivity 0.900, specificity 0.667).
- Secondary models, for comparison only in week 4: stacking, soft vote, gradient boosting.
- Healthy people with gender code 1 are flagged more often by every model; there are only 20 of them, so this is a lead, not a result.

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

Keep `N_JOBS=1` (default): `N_JOBS` > 1 does not work with our Python installation. Times on our computer: `automl_v01` about 49 minutes, `automl_v02` 12.7 minutes.

## AI use

We use an AI assistant as an engineering accelerator and audit its output (see `ai_governance/`).

Rules: no raw data rows in prompts, no step fitted outside the training part of a fold, no invented clinical threshold.
