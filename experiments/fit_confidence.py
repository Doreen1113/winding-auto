"""Calibrate per-constraint confidence: logistic regression of P(constraint agrees with human) on local
field features (experiments/confidence_features.py output).  Grouped CV by human collection on the
development band; writes the model to configs/confidence_<name>.json."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

run, out = sys.argv[1], sys.argv[2]
model = {}
SUBSETS = {"same": None, "relative": ["misfit"]}   # relative: too few errors (16) for more than one feature
for kind, thr in (("same", 0.25), ("relative", 0.5)):
    d = np.load(f"{run}/confidence_features_{kind}.npz", allow_pickle=False)
    r, all_names, groups = d["rows"], [str(x) for x in d["names"]], d["coll"]
    names = SUBSETS[kind] or all_names
    X = r[:, [1 + all_names.index(n) for n in names]].copy()
    for n in ("radius", "length"):
        if n in names: X[:, names.index(n)] = np.log1p(X[:, names.index(n)])
    y = (np.abs(r[:, 0]) <= thr).astype(int)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Z, y, groups):
        clf = LogisticRegression(C=0.3, max_iter=2000).fit(Z[tr], y[tr]); oof[te] = clf.predict_proba(Z[te])[:, 1]
    clf = LogisticRegression(C=0.3, max_iter=2000).fit(Z, y)
    print(f"{kind}: n={len(y)} agree rate {y.mean():.3f}; grouped-CV AUC {roc_auc_score(y, oof):.3f}")
    for q in (0.5, 0.75, 0.9):
        keep = oof >= np.quantile(oof, 1 - q)
        print(f"   keep top {int(q*100)}% by confidence: agree rate {y[keep].mean():.3f}")
    print("   coefficients:", {n: round(float(c), 2) for n, c in zip(names, clf.coef_[0])})
    model[kind] = {"features": names, "log_features": [n for n in ("radius", "length") if n in names], "mean": mu.tolist(), "std": sd.tolist(),
                   "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "agree_threshold": thr,
                   "dev_band": run, "grouped_cv_auc": float(roc_auc_score(y, oof))}
json.dump(model, open(out, "w"), indent=1)
print("wrote", out)
