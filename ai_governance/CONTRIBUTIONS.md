# CONTRIBUTIONS

We worked on a machine learning project to detect Parkinson's disease from voice features. We divided the project into different stages, from data preparation to model selection and final evaluation. Claude and Claude Code were used to help us develop the notebooks, review our methodology and identify mistakes. ChatGPT was also used once, for a first review of the finished project. The main responsibilities are listed below.

| Part | Owner | Main files |
|------|-------|------------|
| 1. Data cleaning, baseline and initial experiments (weeks 1 and 2) | Maxence Périnel | `notebooks/data_cleaning.ipynb`, `notebooks/baseline.ipynb`, `data/processed/pd_speech_clean.csv`, `data/processed/pd_speech_reduced.csv`, `data/processed/split_person_ids.csv` |
| 2. AutoML v0.1 and v0.2, feature selection and model comparison (week 3) | Maxence Périnel | `notebooks/archive_week3/automl_v01.ipynb`, `notebooks/archive_week3/feature_reduction.ipynb`, `notebooks/archive_week3/automl_v02.ipynb`, `data/processed/archive_week3/final_config.json`, `data/processed/archive_week3/week3_oof_predictions.csv`, `data/processed/archive_week3/automl_v02_oof_predictions.csv` |
| 3. AutoML v0.3, course methods, final model selection and test plan (week 4) | Octave Goudon | `notebooks/automl_v03.ipynb`, `data/processed/final_config_v03.json`, `data/processed/automl_v03_oof_predictions.csv` |
| 4. Final evaluation, statistical analysis and reproducibility (week 4) | Maxence Périnel | `notebooks/final_evaluation.ipynb`, `data/processed/test_results.json`, `requirements.txt`, `README.md` |

Shared by both of us: the report, the files of `ai_governance/` and the preparation of the oral defense.

## 1. Data cleaning, baseline and initial experiments

We checked the quality of the raw file (two header rows, one duplicated recording, 35 columns of numerical noise, near-copies of features) and saved a clean dataset. We split the 252 people into 201 training people and 51 test people, so that the recordings of one person are never on both sides. We built simple baselines (dummy model, logistic regression, decision tree, k-NN). The leakage test showed that a split by recording raises the ROC AUC of the logistic regression from 0.809 to 0.896, because the model recognises the person instead of the disease.

## 2. AutoML v0.1 and v0.2, feature selection and model comparison

The first AutoML versions added a nested cross-validation by person, several feature selection methods (filter, wrapper, embedded, PCA), more models and ensembles. They answered our first questions, but they also used methods outside the course and a selection rule that was changed after the results were known. These limits led to AutoML v0.3.

## 3. AutoML v0.3, final model selection and test plan

Octave was responsible for AutoML v0.3. The objective was to bring the project closer to the methods studied in class, compare the models using the same validation protocol and select a final model before evaluating the test set. This part also included defining and documenting the final test plan.

No model was clearly better than the week 2 baseline (per-person ROC AUC 0.845 ± 0.055 over 15 outer folds). The final model is a logistic regression with `StandardScaler`, `SelectKBest` (k = 50), C = 0.01 and `class_weight="balanced"`, with a decision threshold of 0.379 chosen on the out-of-fold predictions of the training people. The model, the threshold and the test plan were saved in `final_config_v03.json` and committed on 10 December (commit 5767645) before the final evaluation was run.

## 4. Final evaluation, statistical analysis and reproducibility

The final model was fitted once on the 201 training people and evaluated once on the 51 test people, with 95% intervals (bootstrap for ROC AUC and balanced accuracy, Wilson for recall and specificity), an error analysis and a check by gender. During the final audit we checked our statistical claims on the training people only. For reproducibility, the package versions are pinned, the seeds are fixed, and `final_evaluation.ipynb` also runs without the git history or an Internet connection.
