"""
Risk prediction only. Runs Part E of the pipeline without retraining the
detectors or classifiers. Nature-of-injury is excluded from the features
because it encodes the target.

Run:  python run_parte.py
"""

import os, json, re
import numpy as np, pandas as pd, matplotlib.pyplot as plt

WORKDIR = os.path.abspath("./ochesaf_work")
OUT = os.path.join(WORKDIR, "paper_outputs")
os.makedirs(OUT, exist_ok=True)


# %% DATA
raw = pd.read_csv(os.path.join(WORKDIR, "incident_data.csv"), low_memory=False)
y = (raw["Amputation"].fillna(0).astype(float) > 0).astype(int)

CANDIDATE_FEATURES = ["Part of Body Title", "EventTitle", "SourceTitle",
                      "Secondary Source Title", "Primary NAICS", "State"]
FEATS = [c for c in CANDIDATE_FEATURES if c in raw.columns]

X = raw[FEATS].copy()
d = pd.to_datetime(raw["EventDate"], errors="coerce")
X["month"] = d.dt.month; X["dayofweek"] = d.dt.dayofweek

NUMERIC = {"month", "dayofweek"}
for c in X.columns:
    if c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    else:
        s = X[c].astype(str)
        top = s.value_counts().nlargest(40).index
        X[c] = s.where(s.isin(top), "OTHER").astype("category")

print("features:", list(X.columns))
print("rows:", len(X), "| positive rate:", round(y.mean(), 4))


# %% MODEL COMPARISON
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, brier_score_loss, accuracy_score,
                             precision_recall_fscore_support)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

cat = [c for c in X.columns if str(X[c].dtype) == "category"]
num = [c for c in X.columns if c not in cat]
pre = ColumnTransformer([
    ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                    ("o", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat),
    ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num)])

MODELS = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Multilayer perceptron": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                           early_stopping=True, random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                            class_weight="balanced", n_jobs=-1, random_state=0),
    "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                               random_state=0, verbose=-1),
    "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                             subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                             random_state=0, tree_method="hist"),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, clf in MODELS.items():
    accs, aucs, briers, ps, rs = [], [], [], [], []
    for tr, te in skf.split(X, y):
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        prob = pipe.predict_proba(X.iloc[te])[:, 1]
        pred = (prob > 0.5).astype(int)
        P, R, _, _ = precision_recall_fscore_support(y.iloc[te], pred,
                                                     average="binary", zero_division=0)
        accs.append(accuracy_score(y.iloc[te], pred)); aucs.append(roc_auc_score(y.iloc[te], prob))
        briers.append(brier_score_loss(y.iloc[te], prob)); ps.append(P); rs.append(R)
    rows.append({"Model": name, "Accuracy (%)": round(np.mean(accs)*100, 2),
                 "Precision (%)": round(np.mean(ps)*100, 2), "Recall (%)": round(np.mean(rs)*100, 2),
                 "ROC-AUC": round(np.mean(aucs), 4), "ROC-AUC SD": round(np.std(aucs), 4),
                 "Brier score": round(np.mean(briers), 4)})
    print(rows[-1])

t8 = pd.DataFrame(rows).sort_values("ROC-AUC")
print("\nRisk prediction")
print(t8.to_string(index=False))
t8.to_csv(os.path.join(OUT, "table8.csv"), index=False)


# %% SHAP ATTRIBUTION
import shap
best_name = t8.iloc[-1]["Model"]
print("explaining:", best_name)

pipe = Pipeline([("pre", pre), ("clf", MODELS[best_name])]).fit(X, y)
Xt = pipe.named_steps["pre"].transform(X)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
names = pipe.named_steps["pre"].get_feature_names_out()
sub = np.random.RandomState(0).choice(len(Xt), size=min(2000, len(Xt)), replace=False)
sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xt[sub])
sv = sv[1] if isinstance(sv, list) else sv

def shorten(s):
    s = re.sub(r"^[cn]__", "", s)
    s = s.replace("Part of Body Title_", "Body: ").replace("EventTitle_", "Event: ")
    s = s.replace("SourceTitle_", "Source: ").replace("Secondary Source Title_", "Src2: ")
    s = s.replace("Primary NAICS_", "NAICS ").replace("State_", "State: ")
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:45] + "\u2026") if len(s) > 46 else s

short_names = [shorten(n) for n in names]

plt.figure(figsize=(9, 6))
shap.summary_plot(sv, features=Xt[sub], feature_names=short_names,
                  max_display=12, show=False, plot_size=None)
plt.xlabel("SHAP value (impact on model output)")
plt.subplots_adjust(left=0.42, right=0.90, top=0.97, bottom=0.10)
plt.savefig(os.path.join(OUT, "fig_shap_summary.png"), dpi=200)
plt.show()

imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False).head(15)
print(imp.to_string(index=False))
imp.to_csv(os.path.join(OUT, "shap_top_features.csv"), index=False)