# PROMPT_LOG

Tools: Claude (claude.ai) to plan the work, write the prompts for Claude Code and review the results; Claude Code on our computer to write and run the notebooks; ChatGPT once, for a first review of the finished project.

We document six key interactions. For weeks 2 and 3 the original messages were not saved word for word, so these prompts are reformulated and marked as such. For week 4 we kept the exact messages: they were written in French and are quoted as exact extracts, with a short English summary. Most Claude Code prompts were drafted by Claude from our requests; we read them and asked for corrections before running them.

## Interaction 1 – Data cleaning and preprocessing

**Week and author:** week 2 (20-21 November), Maxence Périnel.

**Objective:** clean the raw file and understand its structure before building any model.

**Prompt (reformulated, original not saved):**

> Write a notebook that cleans the Parkinson dataset. For each step, show the test that finds the problem, the result, the fix and a check that the problem is gone. Keep the code as simple as possible. Add only graphs that are useful for the analysis, and check them yourself.

**AI output:** `notebooks/data_cleaning.ipynb`. It found a file with two header rows, one duplicated recording (person 37) and 35 columns with a standard deviation below 1e-12 (rounding noise). It also found 97 near-copies of other features (correlation above 0.99) and saved `pd_speech_clean.csv` and `pd_speech_reduced.csv`. The outlier step (IQR rule on the 201 training people, all recordings kept) was added in week 4.

**What we checked and corrected:** `assert` checks at the end of the notebook, and every number in the text taken from a cell output. Some drafts were corrected (a wrong claim about two jitter features, graphs squashed by extreme values). The AI pointed out that the correlation filter was computed on all people, including the future test people. It was recomputed on the training people in `baseline.ipynb`, then moved inside the cross-validation in week 3 (AI_AUDIT, error 1).

## Interaction 2 – Baseline and data leakage

**Week and author:** week 2 (21-22 November), Maxence Périnel.

**Objective:** build simple reference models and a correct evaluation protocol.

**Prompt (reformulated, original not saved):**

> Add the baseline in the same style, with explanations. Split the data by person, choose metrics that suit an imbalanced dataset, test that a wrong split inflates the scores, compare a few simple models and check the calibration of the probabilities.

**AI output:** `notebooks/baseline.ipynb` and `data/processed/split_person_ids.csv` (201 training people, 51 test people). It contains a dummy model, a leakage test, a logistic regression, a decision tree and a k-NN, a calibration curve and per-person scores.

**What we checked and corrected:** the dummy model reaches 0.746 accuracy but 0.500 balanced accuracy, so accuracy alone is misleading. The leakage test is real: with a split by recording the ROC AUC goes from 0.809 to 0.896 for the logistic regression and from 0.795 to 0.926 for the k-NN. The logistic regression was kept as the baseline (balanced accuracy 0.751 ± 0.068, ROC AUC 0.809 ± 0.061), but the text was corrected: its gaps with the tree and the k-NN are smaller than the standard deviation (AI_AUDIT, error 2). The parallel option `n_jobs=-1` failed on our Windows computer and was removed.

## Interaction 3 – AutoML and model comparison

**Week and author:** week 3 (27 November to 4 December), Maxence Périnel.

**Objective:** improve the baseline with a first AutoML pipeline, under the teacher's rules on AI use.

**Prompt (reformulated, original messages in French not saved):**

> What do we have to do for week 3 of the project?

Then, after pasting the teacher's three rules:

> Take these rules into account and let's work on what has to be done in week 3.

The teacher's three rules, as written in our week 3 log: (1) never paste raw data rows into an external AI tool, only schema and summary statistics; (2) no silent data leakage, no ignored class imbalance, no raw accuracy as the only metric; (3) no invented medical thresholds, no blind `dropna()`, every preprocessing decision justified.

**AI output:** `notebooks/archive_week3/automl_v01.ipynb` (correlation filter inside the pipeline, filter, wrapper and embedded selection, nested search by person, ensemble, calibration, error analysis), then `notebooks/archive_week3/feature_reduction.ipynb` and `notebooks/archive_week3/automl_v02.ipynb`.

**What we checked and corrected:** the notebooks were run from top to bottom (twice for v0.1, with identical tables), an `assert` checks that no test person is used, and the numbers in the text come from the outputs. A deprecated scikit-learn syntax was replaced (AI_AUDIT, error 7). The limits of v0.2 led to v0.3: methods outside the course (`HistGradientBoostingClassifier`, `CalibratedClassifierCV`, bootstrap and non-inferiority tests, custom transformer, hand-made stacking), a selection rule changed after the results, and an MLP that stopped at `max_iter` in 6 of 10 outer folds.

## Interaction 4 – AutoML v0.3 with course methods

**Week and author:** week 4 (10 December), Octave Goudon (module owner).

**Objective:** redo the model part with the methods of our lessons and labs only, with one model outside the course (MLP) for comparison.

**Prompt (English summary of our requests):** restart AutoML with the course methods, even if this means going back on week 3. Keep exactly the week 2 baseline. Use a nested cross-validation by person, drop the 51 test people at loading, and put every step that learns from data inside the pipelines. Use metrics suited to the imbalance. Prefer a simpler model if complex models show no clear gain. Summarise the prompt before it is run, so that we can check it against the course.

**Exact extracts (French):**

> si on doit revenir en arriere par rapport au rendu d la semaine derneire c est pas grave on sera honnette, la il faut vrm avoir un truc parfait en utlsiant le cours et labs. un truc qui fonctionne.

> resume moi le prompt avant que je le lance, pour verifier si tu dit pas de conerie

> repond clairemeent et honnetment a mes questions et verifie si tout le reste est bien avec le sujet du projet et ce qui est demander

> reveirife tout ce qui a ete fait precedemant, reprend tes corrections et reodnne moi le bon prompt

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
- all metrics per person (mean probability of the person's recordings).

**What we checked and corrected:** all cells and outputs were re-read. No model was clearly better than the baseline (per-person ROC AUC 0.845 ± 0.055; the other models from 0.794 to 0.848). The number of repetitions was first chosen from a runtime estimate and was then fixed (AI_AUDIT, error 3).

## Interaction 5 – Final model selection and test plan

**Week and author:** week 4 (10 December), Octave Goudon (module owner).

**Objective:** fix the final model, its threshold and the test plan before any use of the test people.

**Prompt (English summary of our requests):** check the cross-validation results and choose the final model before looking at the test. Do not take the most complex model if its gain cannot be shown. Fix the model, the number of features, the hyperparameters, the preprocessing and the threshold using the training people only, and save everything in a JSON file before the evaluation. After that, nothing changes because of the test.

**Exact extract (French):**

> reverifie bien tout, , refelchi bien sur tout, pas le droit a l erreur ur la selection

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

**Prompt (English summary):** a first review was done with ChatGPT, which listed strong points and eight possible problems. We then asked Claude to check each point independently, in read-only mode: leakage, SVM calibration, model comparisons, threshold, per-recording vs per-person metrics, gender, and whether the teacher can run the project from the ZIP file without GitHub or Internet. Claude had to give us one Claude Code prompt at a time; we check and commit ourselves.

**Exact extracts (French):**

> Ne considère pas les conclusions de cette première IA comme nécessairement correctes. Vérifie-les indépendamment à partir du code, des données, des résultats et des consignes officielles.

> Ne confonds jamais absence de preuve d'une différence et preuve d'équivalence.

> Ne modifie pas le modèle final en fonction des résultats observés sur le test.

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
