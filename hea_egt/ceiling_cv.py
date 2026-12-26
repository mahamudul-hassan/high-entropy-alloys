"""Exploratory (TRAINING split only): how far can a classifier get on these labels?
Repeated stratified 5-fold CV on the 168 training alloys. Feature sets:
 A: classic descriptors (VEC, delta, dH_mix, dS_mix, Omega, Tm)
 B: model outputs only (phase fractions FCC/BCC/HCP/LIQ at 0.85 Tm, threshold-0.05 family)
 C: A + B (physics-informed)
Also the fixed rules (VEC rule, model at threshold 0.05) for reference. Not a test result."""
import json, os, re, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import Data
from feasibility import descriptors, vec_rule
from calibrate6 import fam
D = Data("M1")
rows = json.load(open("results/calibration6_threshold.json"))["rows"]
def comp(n): return dict((a, float(b)) for a, b in re.findall(r"([A-Z][a-z]?)([0-9.]+)", n))
XA, XB, y, vr, mr = [], [], [], [], []
for r in rows:
    c = comp(r["name"]); el = list(c); d = descriptors(el, [c[e] for e in el], D)
    XA.append([d["VEC"], d["delta"], d["dH_mix"], d["dS_mix"], min(d["Omega"], 50), d["Tm"]])
    f = {"FCC": 0, "BCC": 0, "HCP": 0, "LIQ": 0}
    for lab, x in r["phases"]:
        k = "FCC" if lab in ("FCC", "L12") else "BCC" if lab in ("BCC", "B2") else lab
        if k in f: f[k] += x
    p = fam(r["phases"], 0.05)
    XB.append([f["FCC"], f["BCC"], f["HCP"], f["LIQ"]] + [float(p == k) for k in ("FCC", "BCC", "FCC+BCC", "HCP")])
    y.append(r["observed"]); vr.append(vec_rule(d["VEC"]) == r["observed"]); mr.append(p == r["observed"])
XA, XB, y = np.array(XA), np.array(XB), np.array(y)
print(f"n={len(y)} classes={dict(zip(*np.unique(y, return_counts=True)))}")
print(f"fixed rules:  VEC rule {np.mean(vr):.3f}   model(thr0.05) {np.mean(mr):.3f}   majority class {max(np.mean(y==k) for k in set(y)):.3f}")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)
# HCP has only 4 samples -> stratification needs >=5 per class; merge for CV feasibility is not allowed, so use 4 folds
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=2026)
models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
          "forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0)}
for name, X in (("A descriptors", XA), ("B model outputs", XB), ("C both", np.hstack([XA, XB]))):
    for mn, mk in models.items():
        s = cross_val_score(mk(), X, y, cv=cv, scoring="accuracy")
        print(f"{name:18s} {mn:7s} CV acc {s.mean():.3f} +- {s.std():.3f}")
