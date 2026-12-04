# CONTRIBUTIONS

DRAFT to be confirmed by Maxence and Octave.

| Module | Owner | Main files | Status |
|--------|-------|------------|--------|
| 1. Data cleaning and split by person | Maxence Périnel | `notebooks/data_cleaning.ipynb`, `data/processed/` | week 2 done |
| 2. Baseline and metrics | Octave Goudon | `notebooks/baseline.ipynb` | week 2 done |
| 3. Models, hyperparameter search, ensembles, AutoML pipeline, calibration, final choice | Maxence Périnel | `notebooks/automl_v01.ipynb` (steps 4 to 6), `notebooks/automl_v02.ipynb`, `data/processed/final_config.json` | week 3 done |
| 4. Feature selection, feature reduction and error analysis | Octave Goudon | `notebooks/automl_v01.ipynb` (steps 3 and 7), `notebooks/feature_reduction.ipynb`, gender analysis of `automl_v02.ipynb` | week 3 drafted, to be reviewed by the owner; week 4: per-gender check on the test set |

Shared: report, oral defense, `PROMPT_LOG.md`, `AI_AUDIT.md`.

AI use: the notebooks were drafted with Claude (chat) and, from `automl_v02`, with Claude Code on our computer (see `PROMPT_LOG.md`). Each owner must be able to explain every cell of their module, and each member writes at least one entry in `PROMPT_LOG.md` and in `AI_AUDIT.md`.
