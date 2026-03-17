"""
train_model.py  —  Placement Eligibility Predictor
Trains LR & DT, evaluates fully, saves models + all metadata + plots.
"""
import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_curve, auc,
                              precision_score, recall_score, f1_score)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "placement_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
PLOT_DIR  = os.path.join(BASE_DIR, "static", "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  {len(df)} rows  |  Placed: {df['placed'].sum()} ({df['placed'].mean()*100:.1f}%)")

FEATURES = ["cgpa","aptitude_score","communication","programming","projects","internships"]
X = df[FEATURES].values
y = df["placed"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler    = StandardScaler()
X_tr_sc   = scaler.fit_transform(X_train)
X_te_sc   = scaler.transform(X_test)

# ── Models ────────────────────────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
lr.fit(X_tr_sc, y_train)
lr_pred  = lr.predict(X_te_sc)
lr_prob  = lr.predict_proba(X_te_sc)[:,1]
lr_acc   = accuracy_score(y_test, lr_pred)
lr_prec  = precision_score(y_test, lr_pred)
lr_rec   = recall_score(y_test, lr_pred)
lr_f1    = f1_score(y_test, lr_pred)
fpr, tpr, _ = roc_curve(y_test, lr_prob)
lr_auc   = auc(fpr, tpr)
lr_cv    = cross_val_score(lr, scaler.transform(X), y,
                           cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"  Accuracy:{lr_acc*100:.1f}%  Precision:{lr_prec*100:.1f}%  Recall:{lr_rec*100:.1f}%  F1:{lr_f1*100:.1f}%  AUC:{lr_auc:.3f}")

print("\nTraining Decision Tree...")
dt = DecisionTreeClassifier(max_depth=5, min_samples_split=20,
                             min_samples_leaf=10, random_state=42)
dt.fit(X_train, y_train)
dt_pred  = dt.predict(X_test)
dt_prob  = dt.predict_proba(X_test)[:,1]
dt_acc   = accuracy_score(y_test, dt_pred)
dt_prec  = precision_score(y_test, dt_pred)
dt_rec   = recall_score(y_test, dt_pred)
dt_f1    = f1_score(y_test, dt_pred)
fpr2, tpr2, _ = roc_curve(y_test, dt_prob)
dt_auc   = auc(fpr2, tpr2)
dt_cv    = cross_val_score(dt, X, y,
                           cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"  Accuracy:{dt_acc*100:.1f}%  Precision:{dt_prec*100:.1f}%  Recall:{dt_rec*100:.1f}%  F1:{dt_f1*100:.1f}%  AUC:{dt_auc:.3f}")

print("\nDecision Tree Rules (depth ≤ 3):\n", export_text(dt, feature_names=FEATURES, max_depth=3))

# ── Feature importance (normalised to %) ─────────────────────────────────────
lr_imp = np.abs(lr.coef_[0])
lr_imp_pct = (lr_imp / lr_imp.sum() * 100).round(1).tolist()
dt_imp = dt.feature_importances_
dt_imp_pct = (dt_imp / dt_imp.sum() * 100).round(1).tolist()
feat_importance = {f: {"lr": lr_imp_pct[i], "dt": dt_imp_pct[i]}
                   for i, f in enumerate(FEATURES)}

# ── Plots ─────────────────────────────────────────────────────────────────────
sns.set_style("whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {name}")

# Confusion matrices
for pred, title, fname in [
    (lr_pred, "Logistic Regression — Confusion Matrix", "cm_lr.png"),
    (dt_pred, "Decision Tree — Confusion Matrix",       "cm_dt.png"),
]:
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Placed","Placed"],
                yticklabels=["Not Placed","Placed"], ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    save(fname)

# ROC curves
fig, ax = plt.subplots(figsize=(6,5))
ax.plot(fpr,  tpr,  color="#185FA5", lw=2, label=f"Logistic Regression (AUC={lr_auc:.3f})")
ax.plot(fpr2, tpr2, color="#E24B4A", lw=2, label=f"Decision Tree       (AUC={dt_auc:.3f})")
ax.plot([0,1],[0,1],"--",color="gray",lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
ax.legend()
save("roc_curve.png")

# Feature importance — LR
idx = np.argsort(lr_imp)
colors = ["#185FA5" if i==idx[-1] else "#B5D4F4" for i in idx]
fig, ax = plt.subplots(figsize=(7,4))
ax.barh([FEATURES[i] for i in idx], lr_imp[idx], color=colors)
ax.set_title("Logistic Regression — |Coefficients|", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance")
save("feat_lr.png")

# Feature importance — DT
idx2 = np.argsort(dt_imp)
colors2 = ["#E24B4A" if i==idx2[-1] else "#F7C1C1" for i in idx2]
fig, ax = plt.subplots(figsize=(7,4))
ax.barh([FEATURES[i] for i in idx2], dt_imp[idx2], color=colors2)
ax.set_title("Decision Tree — Feature Importance (Gini)", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance")
save("feat_dt.png")

# Accuracy comparison bar
fig, ax = plt.subplots(figsize=(6,4))
labels = ["LR Test","LR CV","DT Test","DT CV"]
vals   = [lr_acc*100, lr_cv.mean()*100, dt_acc*100, dt_cv.mean()*100]
errs   = [0, lr_cv.std()*100, 0, dt_cv.std()*100]
bars   = ax.bar(labels, vals, color=["#185FA5","#B5D4F4","#E24B4A","#F7C1C1"],
                yerr=errs, capsize=4, error_kw={"color":"gray","lw":1.2})
ax.set_ylim(55, 100); ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison", fontsize=12, fontweight="bold")
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
save("accuracy_bar.png")

# Score distribution
all_prob = lr.predict_proba(scaler.transform(X))[:,1]*100
fig, ax  = plt.subplots(figsize=(7,4))
for lbl, color, name in [(0,"#E24B4A","Not Placed"),(1,"#185FA5","Placed")]:
    ax.hist(all_prob[y==lbl], bins=30, alpha=0.6, color=color, label=name)
ax.axvline(50, color="gray", linestyle="--", lw=1.5, label="50% threshold")
ax.set_xlabel("Predicted Probability (%)"); ax.set_ylabel("Students")
ax.set_title("Score Distribution by Outcome", fontsize=12, fontweight="bold")
ax.legend()
save("score_dist.png")

# Decision tree visualization
fig, ax = plt.subplots(figsize=(18,8))
plot_tree(dt, feature_names=FEATURES, class_names=["Not Placed","Placed"],
          filled=True, rounded=True, max_depth=3, ax=ax, fontsize=8)
ax.set_title("Decision Tree (max depth 3)", fontsize=13, fontweight="bold")
save("decision_tree.png")

# ── Save models ───────────────────────────────────────────────────────────────
print("\nSaving models...")
for obj, name in [(lr,"logistic_model.pkl"),(dt,"decision_tree_model.pkl"),(scaler,"scaler.pkl")]:
    with open(os.path.join(MODEL_DIR, name), "wb") as f: pickle.dump(obj, f)

# ── Save full metadata (all fields the frontend needs) ───────────────────────
placement_rate = round(df['placed'].mean() * 100, 1)
meta = {
    "features": FEATURES,
    "dataset_size": len(df),
    "placement_rate": placement_rate,
    "dataset": {
        "total_rows": int(len(df)),
        "placed":     int(df["placed"].sum()),
        "not_placed": int((df["placed"]==0).sum()),
    },
    "models": {
        "logistic": {
            "test_accuracy": round(lr_acc*100, 1),
            "cv_mean":       round(lr_cv.mean()*100, 1),
            "cv_std":        round(lr_cv.std()*100, 2),
        },
        "decision_tree": {
            "test_accuracy": round(dt_acc*100, 1),
            "cv_mean":       round(dt_cv.mean()*100, 1),
            "cv_std":        round(dt_cv.std()*100, 2),
        },
    },
    # Fields the JS analytics section reads directly
    "logistic_metrics": {
        "accuracy":  round(lr_acc*100,  1),
        "precision": round(lr_prec*100, 1),
        "recall":    round(lr_rec*100,  1),
        "f1_score":  round(lr_f1*100,   1),
        "roc_auc":   round(lr_auc*100,  1),
        "cv_mean":   round(lr_cv.mean()*100, 1),
        "cv_std":    round(lr_cv.std()*100,  2),
    },
    "decision_tree_metrics": {
        "accuracy":  round(dt_acc*100,  1),
        "precision": round(dt_prec*100, 1),
        "recall":    round(dt_rec*100,  1),
        "f1_score":  round(dt_f1*100,   1),
        "roc_auc":   round(dt_auc*100,  1),
        "cv_mean":   round(dt_cv.mean()*100, 1),
        "cv_std":    round(dt_cv.std()*100,  2),
    },
    "feature_importance": feat_importance,
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nAll done!")
print(f"  LR  → Acc:{lr_acc*100:.1f}%  F1:{lr_f1*100:.1f}%  AUC:{lr_auc:.3f}")
print(f"  DT  → Acc:{dt_acc*100:.1f}%  F1:{dt_f1*100:.1f}%  AUC:{dt_auc:.3f}")
print(f"  8 plots → static/plots/")
print(f"  Models + full metadata → model/")
