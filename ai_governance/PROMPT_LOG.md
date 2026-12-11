# PROMPT_LOG

Tools: Claude (claude.ai) to plan the work, write the prompts for Claude Code and review the results; Claude Code on our computer to write and run the notebooks; ChatGPT once, for a first review of the finished project.

We document six key interactions. For weeks 2 and 3, the original messages were not saved word for word, so the prompts are retrospective reformulations of the available exchanges and project objectives, not exact transcripts. For week 4, we provide English summaries of our requests and exact extracts of the constraints given to Claude Code.

## Interaction 1 – Data cleaning and preprocessing

**Week and author:** week 2 (20-21 November), Maxence Périnel.

**Objective:** clean the raw file and understand its structure before building any model.

**Prompt (reformulated, original not saved):**

> Analyse the Parkinson dataset before building the models. Check missing values, duplicates, near-constant features and correlations between variables.
>
> For each problem, explain why it matters, propose a correction and verify the result. Justify every feature removal and keep the code simple. Use graphs only when they help the analysis.

**AI output:** `notebooks/data_cleaning.ipynb`. It found a file with two header rows, one duplicated recording (person 37) and 35 columns with a standard deviation below 1e-12 (rounding noise). It also found 97 near-copies of other features (correlation above 0.99) and saved `pd_speech_clean.csv` and `pd_speech_reduced.csv`. The outlier step (IQR rule on the 201 training people, all recordings kept) was added in week 4.

**What we checked and corrected:** `assert` checks at the end of the notebook, and every number in the text taken from a cell output. Some drafts were corrected (a wrong claim about two jitter features, graphs squashed by extreme values). The AI pointed out that the correlation filter was computed on all people, including the future test people. It was recomputed on the training people in `baseline.ipynb`, then moved inside the cross-validation in week 3 (AI_AUDIT, error 1).

## Interaction 2 – Baseline and data leakage

**Week and author:** week 2 (21-22 November), Maxence Périnel.

**Objective:** build simple reference models and a correct evaluation protocol.

**Prompt (reformulated, original not saved):**

> Build a baseline using simple classification models and a dummy classifier.
>
> Since each patient has several recordings, compare a split by recording with a split by patient to measure the effect of data leakage.
>
> The dataset is imbalanced, so compare ROC AUC, balanced accuracy, recall and specificity rather than accuracy alone. Also check the calibration of the probabilities.

**AI output:** `notebooks/baseline.ipynb` and `data/processed/split_person_ids.csv` (201 training people, 51 test people). It contains a dummy model, a leakage test, a logistic regression, a decision tree and a k-NN, a calibration curve and per-person scores.

**What we checked and corrected:** the dummy model reaches 0.746 accuracy but 0.500 balanced accuracy, so accuracy alone is misleading. The leakage test is real: with a split by recording the ROC AUC goes from 0.809 to 0.896 for the logistic regression and from 0.795 to 0.926 for the k-NN. The logistic regression was kept as the baseline (balanced accuracy 0.751 ± 0.068, ROC AUC 0.809 ± 0.061), but the text was corrected: its gaps with the tree and the k-NN are smaller than the standard deviation (AI_AUDIT, error 2). The parallel option `n_jobs=-1` failed on our Windows computer and was removed.

## Interaction 3 – AutoML and model comparison

**Week and author:** week 3 (27 November to 4 December), Maxence Périnel.

**Objective:** improve the baseline with a first AutoML pipeline, under the teacher's rules on AI use.

**Prompt (reformulated, original messages in French not saved):**

> Improve our baseline by comparing different models and feature selection methods. We have more features than patients, so dimensionality reduction is an important part of our research question.
>
> Keep the patient-level cross-validation and respect the teacher's three rules. Check for data leakage, justify preprocessing decisions and use metrics adapted to class imbalance.
>
> Compare the results with our baseline and explain the limitations of each method.

**Teacher's rules:** no raw data shared with external AI tools (only the schema and summary statistics); no data leakage, ignored class imbalance or accuracy as the only metric; no unjustified preprocessing decisions, blind `dropna()` or invented medical thresholds.

**AI output:** `notebooks/archive_week3/automl_v01.ipynb` (correlation filter inside the pipeline, filter, wrapper and embedded selection, nested search by person, ensemble, calibration, error analysis), then `notebooks/archive_week3/feature_reduction.ipynb` and `notebooks/archive_week3/automl_v02.ipynb`.

**What we checked and corrected:** the notebooks were run from top to bottom (twice for v0.1, with identical tables), an `assert` checks that no test person is used, and the numbers in the text come from the outputs. A deprecated scikit-learn syntax was replaced (AI_AUDIT, error 7). The limits of v0.2 led to v0.3: methods outside the course (`HistGradientBoostingClassifier`, `CalibratedClassifierCV`, bootstrap and non-inferiority tests, custom transformer, hand-made stacking), a selection rule changed after the results, and an MLP that stopped at `max_iter` in 6 of 10 outer folds.

## Interaction 4 – AutoML v0.3 with course methods

**Week and module owner:** week 4 (10 December), Octave Goudon.

**Objective:** redo the model part with the methods of our lessons and labs only, with one model outside the course (MLP) for comparison.

**Prompt (English summary of our requests):**

> Rework AutoML v0.2 using the methods from our course and labs. Keep the MLP as the additional model outside the course and restore the exact week 2 baseline.
>
> Use nested cross-validation by patient, exclude the test patients and keep preprocessing and feature selection inside the training pipelines.
>
> I prefer a simpler model if complex models do not show a clear improvement. Explain the proposed methodology before generating the Claude Code prompt.

**Constraints given to Claude Code (exact extract):**

> 2. Test set: drop the 51 test people right after loading, with an assert. Never use them in this notebook.

> 3. Leakage: everything that learns from data (scaler, feature selection, PCA, SMOTE, undersampling, model, threshold) is fitted only on the training part of a fold, inside a Pipeline (imblearn Pipeline when there is resampling). Every split is StratifiedGroupKFold with groups = id, so the 3 recordings of a person are never on both sides.

> 5. Numbers in markdown cells only from cell outputs. No invented clinical threshold.

**AI output:** `notebooks/automl_v03.ipynb`, `final_config_v03.json` and `automl_v03_oof_predictions.csv` (about 25 minutes with `N_JOBS=1`). Compared with v0.2:

- the exact week 2 baseline was restored (`class_weight="balanced"` had been forgotten in the first prompt);
- course models: logistic regression, Naive Bayes, k-NN, decision tree, SVM, bagging, random forest, gradient boosting, soft voting, stacking, plus the MLP for comparison;
- filter, wrapper and embedded feature selection and PCA, and `class_weight` vs SMOTE vs undersampling;
- a calibration curve and the precision-recall AUC of the healthy class (the minority class);
- a fixed protocol: 5 outer folds × 3 repetitions = 15 outer folds, inner 3-fold grid search, all splits grouped by person;
- outer cross-validation and final evaluation metrics computed per person, by averaging the probabilities of their recordings; inner grid search ROC AUC computed per recording.

**What we checked and corrected:** all cells and outputs were re-read. No model was clearly better than the baseline (per-person ROC AUC 0.845 ± 0.055; the other models from 0.794 to 0.848). The number of repetitions was first chosen from a runtime estimate and was then fixed (AI_AUDIT, error 3).

## Interaction 5 – Final model selection and test plan

**Week and module owner:** week 4 (10 December), Octave Goudon.

**Objective:** fix the final model, its threshold and the test plan before any use of the test people.

**Prompt (English summary of our requests):**

> Compare the cross-validation results and justify the final model choice, taking performance, variability and model complexity into account.
>
> Select the features, hyperparameters and decision threshold using only the training patients. Use out-of-fold predictions to study the trade-off between recall and specificity.
>
> Save the final configuration and test plan before evaluating the test set. No model or threshold changes should be made based on the test results.

**AI output and our explanation of the choices:**

- **Logistic regression:** the rule fixed in v0.3 takes the best mean per-person ROC AUC (bagging of trees, 0.848 ± 0.051), treats every model within one standard deviation as tied, and keeps the simplest tied model. 10 of the 11 models were tied, so this rule chooses by simplicity; it is not a proof that the logistic regression is better.
- **50 features:** k was searched in {30, 50}; k = 50 was the most frequent choice in the outer folds and the choice of the final search on the 201 training people.
- **C = 0.01:** chosen by the final grid search on the 201 training people (inner ROC AUC 0.821, see AI_AUDIT, error 4).
- **Threshold 0.379:** the highest threshold with an out-of-fold recall of at least 0.90 on the training people (recall 0.900, specificity 0.667; 0.867 to 0.907 for each repetition). The target of 0.90 is a project choice, not a clinical threshold.
- **Test plan:** saved in `final_config_v03.json` and committed (5767645) before the final evaluation. `final_evaluation.ipynb` stops if the grid search does not give the same C, k and inner AUC.

**What we checked and corrected:** the choice and the threshold were recomputed from the saved out-of-fold predictions. The commit shows that the plan was fixed before the test. It does not show that the selection rule was written before the v0.3 run, because the rule and its results are in the same commit.

## Interaction 6 – Final audit and reproducibility

**Week and author:** week 4 (10 December), Maxence Périnel.

**Objective:** check the whole project before the submission, without changing anything because of the test results.

**Prompt (English summary):**

> Independently verify the problems identified by ChatGPT using our notebooks and results.
>
> Check data leakage, SVM calibration, statistical conclusions, gender-related differences and reproducibility. Similar scores do not prove that two models are equivalent.
>
> Perform additional statistical checks using only training data and out-of-fold predictions. Do not change the final model or threshold.
>
> Check that the project can run from the Moodle ZIP without GitHub or Internet access. Work in read-only mode and provide correction prompts for Claude Code.

**AI output:** a verdict for each point, with checks run on the training people or on the saved out-of-fold predictions only:

- the 35 noise columns are the same on all people, on the training people only and in all 60 training folds;
- `SVC(probability=True)` only affects the SVM, soft voting and stacking probabilities, not the final model;
- a paired bootstrap by person shows no clear difference between the final model and the baseline, and no equivalence either;
- with a per-person inner score the grid search would choose C = 0.1 instead of 0.01;
- the `gender` column is never selected, but 9 of the 50 selected features differ strongly between gender codes;
- `final_evaluation.ipynb` could not run without git or Internet.

**What we checked and corrected:** `final_evaluation.ipynb` was changed so that the git check is optional (AI_AUDIT, error 6). We compared the new notebook with the committed version: only the git cells changed. It was run with git online, with git offline and without the `.git` folder, and `test_results.json` stayed identical except the runtime. The model and the threshold were not changed.

## Other AI interactions (not detailed)

Repository structure (week 1), feature analysis in the cleaning notebook, French and English rewriting of the markdown cells, the outlier step of `data_cleaning.ipynb`, README updates.
