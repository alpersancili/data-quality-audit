# Data-quality audit before model training

A worked example of checking a labeled dataset for problems **before** training a model:
missing values, exact and near duplicates, bias by data source, and likely labeling errors.

Built by Alper Sancılı with [Claude Code](https://claude.com/claude-code).

- `data_quality_audit.ipynb`: the notebook, with outputs
- `build_notebook.py`: the script that generates the notebook

## What it shows

The Wisconsin Breast Cancer dataset bundled with scikit-learn is clean, so known problems are injected on purpose.
Because the answer key is known, each check is **measured**, not just claimed:

| Check | Result |
|---|---|
| Missing values | ~30% of `mean texture` missing at one site only, found as a non-random pipeline fault |
| Duplicates | all 10 exact and 8 near-duplicate groups found |
| Source bias | one site is mostly benign, so a model could learn the site instead of the measurements |
| Label errors | 25 rows flagged by cross-validated confidence, 20 real (80% precision, 91% recall) |

Fixing the flagged labels did not raise accuracy here (0.970 vs 0.958, within run-to-run noise); the notebook explains why.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib seaborn scikit-learn nbformat nbclient nbconvert ipykernel
.venv/bin/python build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace data_quality_audit.ipynb
```
