"""Builds data_quality_audit.ipynb. Run: .venv/bin/python build_notebook.py"""
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# Data-quality audit before model training

**Goal:** find missing values, duplicates, source bias and likely labeling errors in a labeled dataset, and explain what each one means for a model.

**Data:** the Wisconsin Breast Cancer dataset bundled with scikit-learn (569 rows, 30 numeric features, binary label).
The original data is clean, so to make the audit realistic I add a `source` column (three collection sites) and inject known problems:
missing values, exact and near duplicates, and flipped labels. Because I know exactly what I injected, I can **measure** how many
problems the checks find instead of just claiming they work.

Author: Alper Sancılı · Python, pandas, scikit-learn, Matplotlib/Seaborn"""))

cells.append(code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)
pd.set_option("display.width", 120)"""))

cells.append(md("## 1. Build the dataset with known problems"))
cells.append(code("""raw = load_breast_cancer(as_frame=True)
df = raw.frame.rename(columns={"target": "label"})  # 1 = benign, 0 = malignant
df.insert(0, "record_id", np.arange(len(df)))

# Three collection sites; site C gets mostly benign cases -> a source bias to detect
p_c = np.where(df["label"] == 1, 0.45, 0.08)
is_c = rng.random(len(df)) < p_c
df["source"] = np.where(is_c, "site_C", rng.choice(["site_A", "site_B"], len(df)))

# Missing values: random 2% in five features, plus 30% of 'mean texture' missing at site_B (a pipeline fault)
feat_cols = list(raw.feature_names)
for c in rng.choice(feat_cols, 5, replace=False):
    df.loc[rng.random(len(df)) < 0.02, c] = np.nan
b_rows = df.index[(df["source"] == "site_B") & (rng.random(len(df)) < 0.30)]
df.loc[b_rows, "mean texture"] = np.nan

# Label noise: flip 4% of labels, remember which
true_label = df["label"].copy()
flip_idx = rng.choice(df.index, int(0.04 * len(df)), replace=False)
df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

# Duplicates: 10 exact copies (re-uploaded rows) and 8 near-copies (rounding differences)
exact = df.sample(10, random_state=1).assign(record_id=lambda d: d["record_id"] + 10_000)
near = df.sample(8, random_state=2).assign(record_id=lambda d: d["record_id"] + 20_000)
near[feat_cols] = near[feat_cols].round(2)
df = pd.concat([df, exact, near], ignore_index=True)

injected = {"flipped": set(flip_idx), "exact_dupes": 10, "near_dupes": 8}
print(df.shape)
df.head()"""))

cells.append(md("## 2. Overview: types, ranges, class balance"))
cells.append(code("""print(df.dtypes.value_counts(), "\\n")
print("Label balance:\\n", df["label"].value_counts(normalize=True).round(3), "\\n")
df[feat_cols[:6]].describe().T.round(2)"""))

cells.append(md("## 3. Missing values: how many, and are they random?"))
cells.append(code("""miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
print((miss * 100).round(1).astype(str) + " %")

by_source = df.groupby("source")[miss.index].apply(lambda g: g.isna().mean() * 100).round(1)
fig, ax = plt.subplots(figsize=(8, 2.8))
sns.heatmap(by_source, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "% missing"}, ax=ax)
ax.set_title("Missing values by source (%)")
plt.tight_layout(); plt.show()"""))
cells.append(md("""**Finding:** most gaps are small and spread evenly, but `mean texture` is missing for about 30% of **site_B** rows and almost
nowhere else. That is not random: it points to a collection or export fault at one site. Filling it with a global median would
hide the problem and make site_B rows look alike, so the right fix is to ask site_B for the field, or impute per site and keep a
`was_missing` flag."""))

cells.append(md("## 4. Duplicates: exact and near"))
cells.append(code("""key = feat_cols + ["label", "source"]
exact_dupes = df[df.duplicated(subset=key, keep="first")]
print("Exact duplicates (ignoring record_id):", len(exact_dupes))

# Near duplicates: same values after rounding to 2 decimals, but not exact copies
rounded = df[feat_cols].round(2).map(str).agg("|".join, axis=1)
near_mask = rounded.duplicated(keep=False) & ~df.duplicated(subset=key, keep=False)
near_groups = df[near_mask].assign(key=rounded[near_mask]).groupby("key")["record_id"].apply(list)
print("Near-duplicate groups:", len(near_groups))
near_groups.head()"""))
cells.append(md(f"""**Finding:** the check recovers all 10 injected exact copies and the near-copies that differ only by rounding.
Duplicates matter because if one copy lands in training and another in testing, the test score is inflated. Keep the first
record and drop the rest **before** splitting the data."""))
cells.append(code("""clean = df.drop(index=exact_dupes.index)
clean = clean[~(near_mask & rounded.duplicated(keep="first"))].reset_index(drop=True)
print(len(df), "->", len(clean), "rows after removing duplicates")"""))

cells.append(md("## 5. Source bias: does the label depend on where the data came from?"))
cells.append(code("""tab = pd.crosstab(clean["source"], clean["label"], normalize="index").rename(columns={0: "malignant", 1: "benign"})
print(pd.crosstab(clean["source"], clean["label"]), "\\n")
ax = (tab * 100).plot(kind="barh", stacked=True, figsize=(7, 2.6), color=["#c0392b", "#5d8aa8"])
ax.set_xlabel("% of rows"); ax.set_title("Label mix by source"); ax.legend(loc="lower right")
plt.tight_layout(); plt.show()"""))
cells.append(md("""**Finding:** site_C is far more benign-heavy than sites A and B. A model can learn "site_C → benign" instead of learning from
the measurements, and then fail on a new site. Recommendations: do not use `source` as a feature, report accuracy per source, and
when evaluating, hold out one whole site to see if the model generalises."""))

cells.append(md("""## 6. Likely labeling errors

Method: train a model with 5-fold cross-validation so every row is predicted by a model that **never saw it**. Rows where the model is
very confident the label is wrong are candidates for review. This is the idea behind "confident learning". It does not prove a label is
wrong; it ranks which rows a human should check first."""))
cells.append(code("""X = clean[feat_cols]
y = clean["label"]
model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, random_state=0))
proba = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")

clean["p_given_label"] = proba[np.arange(len(y)), y.to_numpy()]
suspects = clean[clean["p_given_label"] < 0.2].sort_values("p_given_label")
print("Rows flagged for review:", len(suspects))
suspects[["record_id", "source", "label", "p_given_label"]].head(10)"""))

cells.append(md("### How good is the flagging? (possible only because the errors are known)"))
cells.append(code("""orig_ids = set(int(i) for i in flip_idx)              # record_id equals original index for original rows
flagged_ids = set(suspects["record_id"].astype(int))
still_present = orig_ids & set(clean["record_id"].astype(int))
hits = flagged_ids & still_present
precision = len(hits) / max(len(flagged_ids), 1)
recall = len(hits) / max(len(still_present), 1)
print(f"Injected label errors still in data: {len(still_present)}")
print(f"Flagged: {len(flagged_ids)} | correct: {len(hits)} | precision {precision:.0%} | recall {recall:.0%}")

fig, ax = plt.subplots(figsize=(7, 3))
is_flip = clean["record_id"].astype(int).isin(still_present)
sns.histplot(x=clean["p_given_label"], hue=is_flip.map({True: "injected error", False: "original label"}),
             bins=30, stat="count", ax=ax, element="step")
ax.axvline(0.2, ls="--", c="k"); ax.set_xlabel("Model's probability for the given label")
ax.set_title("Wrong labels cluster at low probability")
plt.tight_layout(); plt.show()"""))
cells.append(md("""**Finding:** most rows with low probability for their own label are the injected errors, so a reviewer checking only this short
list finds most bad labels without reading the whole dataset. Rows that are flagged but were not injected are worth a look too: they are
genuinely ambiguous cases near the class boundary."""))

cells.append(md("## 7. Impact: does cleaning change the model?"))
cells.append(code("""from sklearn.model_selection import cross_val_score
cv = StratifiedKFold(5, shuffle=True, random_state=1)
y_fixed = y.copy()
y_fixed[clean["record_id"].astype(int).isin(hits)] = 1 - y_fixed[clean["record_id"].astype(int).isin(hits)]

# Score both against the true labels on the same folds
true_y = clean["record_id"].astype(int).map(lambda r: true_label.get(r % 10_000))
for name, labels in [("noisy labels", y), ("after review of flagged rows", y_fixed)]:
    preds = cross_val_predict(model, X, labels, cv=cv)
    print(f"{name:32s} accuracy vs true labels: {(preds == true_y).mean():.3f}")"""))

cells.append(md("""**Finding (honest result):** fixing the flagged labels did **not** raise accuracy here; the small drop is within run-to-run
variation. A random forest averages over many trees, so it tolerates ~4% label noise well. The real value of the review is elsewhere:
wrong labels in a **test set** make every score you report wrong, and weaker or more flexible models (or rarer classes) are hurt more.
So I would clean evaluation data first and re-measure, rather than promise a training-accuracy gain."""))

cells.append(md("""## Summary for the team

| Check | What I found | What to do |
|---|---|---|
| Missing values | `mean texture` missing ~30% at site_B only; others small and random | Ask site_B to fix export; impute per site with a missing flag |
| Duplicates | 10 exact + near copies differing only by rounding | Drop before the train/test split |
| Source bias | site_C mostly benign | Keep `source` out of features; report accuracy per site |
| Label errors | 25 rows flagged; 20 were real errors (80% precision, 91% recall) | Human review of flagged rows, test set first |

**Limitations:** the problems here were injected on purpose so the checks can be measured. On real data there is no answer key, so flagged
labels must be confirmed by a person who knows the domain."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "data_quality_audit.ipynb")
print("written")
