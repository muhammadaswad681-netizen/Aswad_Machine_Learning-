
import json, time, os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import (train_test_split, cross_val_score, cross_validate,
                                     GridSearchCV, StratifiedKFold, KFold, learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve)
warnings.filterwarnings("ignore")
STUDENT = "Muhammad Aswad Mahay - 023-64408"      # <-- type your own name and ID here
print("Unit 25 Machine Learning | Prepared by:", STUDENT, "|", time.strftime("%d %b %Y %H:%M"))
SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
RESULTS = {}

BLUE, ORANGE, TEAL, GREY = "#2f5fb3", "#d9732a", "#1f8a70", "#7a7f87"
COL = {"Linear Regression": BLUE, "Logistic Regression": ORANGE, "KNN": TEAL}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlesize": 11})

def save(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=200); plt.show(); plt.close()

# %% 2. Load the dataset
# Kaggle/sklearn copy of the Diabetes dataset: 442 patients, 10 baseline variables and
# a quantitative measure of disease progression one year after baseline.
# If you download a Kaggle CSV instead, put it next to this file as diabetes_data.csv
# with the same column names and this cell will use it automatically.
if os.path.exists("diabetes_data.csv"):
    df = pd.read_csv("diabetes_data.csv")
else:
    raw = load_diabetes(as_frame=True, scaled=False)      # scaled=False -> original units
    df = raw.frame.rename(columns={"s1": "tc", "s2": "ldl", "s3": "hdl", "s4": "tch",
                                   "s5": "ltg", "s6": "glu", "target": "progression"})
    df.to_csv("diabetes_data.csv", index=False)
print("Shape:", df.shape)
print(df.head())
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nSummary statistics:\n", df.describe().round(2).T)
RESULTS["shape"] = list(df.shape)

# %% 3. Exploratory data analysis
median_prog = df["progression"].median()
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.hist(df["progression"], bins=25, color=BLUE, edgecolor="white")
ax.axvline(median_prog, color=ORANGE, lw=2)
ax.text(median_prog + 3, ax.get_ylim()[1] * .9, f"median = {median_prog:.1f}\n(risk threshold)", color="#333")
ax.set(title="Distribution of disease progression score", xlabel="Progression (1 year after baseline)", ylabel="Patients")
save("fig01_target_distribution")

feats = [c for c in df.columns if c != "progression"]
fig, axs = plt.subplots(2, 5, figsize=(11, 4.4))
for a, c in zip(axs.ravel(), feats):
    a.hist(df[c], bins=20, color=BLUE, edgecolor="white"); a.set_title(c); a.grid(False)
save("fig02_feature_histograms")

fig, ax = plt.subplots(figsize=(7, 5.6))
sns.heatmap(df.corr().round(2), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
            linewidths=.5, cbar_kws={"label": "Pearson r"}, ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation matrix"); ax.grid(False)
save("fig03_correlation_heatmap")
corr_target = df.corr()["progression"].drop("progression").sort_values(ascending=False)
print("\nCorrelation with progression:\n", corr_target.round(3))
RESULTS["corr_with_target"] = corr_target.round(3).to_dict()

# outlier check (IQR rule)
iqr_out = {}
for c in feats:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    iqr_out[c] = int(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).sum())
print("\nIQR outliers per feature:", iqr_out)
RESULTS["iqr_outliers"] = iqr_out

# %% 4. Data preparation (P5)
df = df.copy()
df["sex"] = df["sex"].map({1: 0, 2: 1}).astype(int)       # recode 1/2 -> 0/1
df["high_risk"] = (df["progression"] > median_prog).astype(int)   # classification label
print("\nClass balance (high_risk):\n", df["high_risk"].value_counts().rename({0: "lower", 1: "higher"}))
RESULTS["class_balance"] = df["high_risk"].value_counts().to_dict()

fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
for a, c in zip(axs, ["bmi", "ltg", "bp"]):
    sns.boxplot(data=df, x="high_risk", y=c, palette=[BLUE, ORANGE], ax=a, width=.5)
    a.set_xticklabels(["Lower", "Higher"]); a.set_xlabel("Progression group"); a.set_title(c)
save("fig04_boxplots_by_group")

X = df[feats]
y_reg = df["progression"]
y_clf = df["high_risk"]
# one split used for ALL models so results are comparable; stratified on the class label
X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_clf, test_size=0.20, random_state=SEED, stratify=y_clf)
print(f"\nTrain: {X_train.shape}  Test: {X_test.shape}")
print("Train class share:", yc_train.mean().round(3), "| Test class share:", yc_test.mean().round(3))
RESULTS["split"] = {"train": len(X_train), "test": len(X_test)}

def make_pipe(model):      # imputer + scaler fitted ONLY on training folds -> no data leakage
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("model", model)])

# %% 5. Helper functions
def reg_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p)}

def clf_metrics(y, p, prob):
    return {"Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p),
            "Recall": recall_score(y, p), "F1": f1_score(y, p), "AUC": roc_auc_score(y, prob)}

def timed(pipe, Xtr, ytr, Xte, reps=30):
    t = [];
    for _ in range(reps):
        s = time.perf_counter(); pipe.fit(Xtr, ytr); t.append(time.perf_counter() - s)
    p = []
    for _ in range(reps):
        s = time.perf_counter(); pipe.predict(Xte); p.append(time.perf_counter() - s)
    return np.mean(t) * 1000, np.mean(p) * 1000     # milliseconds

# %% 6. P4 – first implementation with DEFAULT settings (efficiency demonstration)
print("\n=== P4: default-setting implementations ===")
default = {"Linear Regression": make_pipe(LinearRegression()),
           "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000)),
           "KNN": make_pipe(KNeighborsClassifier())}       # k = 5
rows = []
for name, pipe in default.items():
    ytr = yr_train if name == "Linear Regression" else yc_train
    yte = yr_test if name == "Linear Regression" else yc_test
    pipe.fit(X_train, ytr)
    ft, pt = timed(pipe, X_train, ytr, X_test)
    pipe.fit(X_train, ytr)
    if name == "Linear Regression":
        tr, te = reg_metrics(ytr, pipe.predict(X_train)), reg_metrics(yte, pipe.predict(X_test))
        rows.append({"Model": name, "Train score": tr["R2"], "Test score": te["R2"], "Metric": "R2",
                     "Test MAE": te["MAE"], "Test RMSE": te["RMSE"], "Fit ms": ft, "Predict ms": pt})
    else:
        tr = accuracy_score(ytr, pipe.predict(X_train)); te = accuracy_score(yte, pipe.predict(X_test))
        rows.append({"Model": name, "Train score": tr, "Test score": te, "Metric": "Accuracy",
                     "Fit ms": ft, "Predict ms": pt})
default_tbl = pd.DataFrame(rows).round(4)
print(default_tbl.to_string(index=False))
RESULTS["default_run"] = default_tbl.to_dict("records")

# %% 7. P6 – LINEAR REGRESSION (predict progression score)
print("\n=== P6: Linear Regression ===")
lin = make_pipe(LinearRegression()).fit(X_train, yr_train)
p_tr, p_te = lin.predict(X_train), lin.predict(X_test)
lin_tr, lin_te = reg_metrics(yr_train, p_tr), reg_metrics(yr_test, p_te)
dummy_r = DummyRegressor().fit(X_train, yr_train)
dummy_r_te = reg_metrics(yr_test, dummy_r.predict(X_test))
cv_r2 = cross_val_score(make_pipe(LinearRegression()), X_train, yr_train, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2")
print("Train:", {k: round(v, 3) for k, v in lin_tr.items()})
print("Test :", {k: round(v, 3) for k, v in lin_te.items()})
print("Baseline (predict mean) test:", {k: round(v, 3) for k, v in dummy_r_te.items()})
print("5-fold CV R2:", cv_r2.round(3), "mean", cv_r2.mean().round(3), "sd", cv_r2.std().round(3))
coef = pd.Series(lin.named_steps["model"].coef_, index=feats).sort_values()
print("\nStandardised coefficients:\n", coef.round(2))
RESULTS["linreg"] = {"train": lin_tr, "test": lin_te, "baseline_test": dummy_r_te,
                     "cv_r2_mean": cv_r2.mean(), "cv_r2_sd": cv_r2.std(), "cv_r2": cv_r2.tolist(),
                     "coef": coef.to_dict(), "intercept": float(lin.named_steps["model"].intercept_)}

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
axs[0].scatter(yr_test, p_te, color=BLUE, s=22, alpha=.8, edgecolor="white", linewidth=.5)
lims = [yr_test.min() - 5, yr_test.max() + 5]; axs[0].plot(lims, lims, color=GREY, ls="--")
axs[0].set(title="Predicted vs actual (test set)", xlabel="Actual progression", ylabel="Predicted progression")
res = yr_test - p_te
axs[1].scatter(p_te, res, color=BLUE, s=22, alpha=.8, edgecolor="white", linewidth=.5); axs[1].axhline(0, color=GREY, ls="--")
axs[1].set(title="Residuals vs predicted", xlabel="Predicted", ylabel="Residual")
axs[2].hist(res, bins=18, color=BLUE, edgecolor="white"); axs[2].set(title="Residual distribution", xlabel="Residual", ylabel="Patients")
save("fig05_linear_regression_diagnostics")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh(coef.index, coef.values, color=[BLUE if v > 0 else ORANGE for v in coef.values], height=.6)
ax.axvline(0, color="#333", lw=.8); ax.set(title="Linear regression: standardised coefficients", xlabel="Change in progression per +1 SD")
save("fig06_linear_coefficients")

# %% 8. P6 – LOGISTIC REGRESSION (classify higher vs lower progression)
print("\n=== P6: Logistic Regression ===")
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
grid_lr = GridSearchCV(make_pipe(LogisticRegression(max_iter=2000)),
                       {"model__C": np.logspace(-3, 2, 20)}, cv=skf, scoring="accuracy").fit(X_train, yc_train)
log = grid_lr.best_estimator_
print("Best C:", round(grid_lr.best_params_["model__C"], 4), "| CV accuracy:", round(grid_lr.best_score_, 3))
pr_te = log.predict_proba(X_test)[:, 1]; pd_te = log.predict(X_test)
pr_tr = log.predict_proba(X_train)[:, 1]; pd_tr = log.predict(X_train)
log_tr, log_te = clf_metrics(yc_train, pd_tr, pr_tr), clf_metrics(yc_test, pd_te, pr_te)
print("Train:", {k: round(v, 3) for k, v in log_tr.items()})
print("Test :", {k: round(v, 3) for k, v in log_te.items()})
cm_log = confusion_matrix(yc_test, pd_te); print("Confusion matrix:\n", cm_log)
odds = pd.Series(np.exp(log.named_steps["model"].coef_[0]), index=feats).sort_values()
print("\nOdds ratios per +1 SD:\n", odds.round(2))
# threshold analysis for the end-user requirement (high recall)
thr = {}
for t in (0.5, 0.4, 0.35, 0.3):
    pp = (pr_te >= t).astype(int)
    thr[str(t)] = {"Accuracy": accuracy_score(yc_test, pp), "Precision": precision_score(yc_test, pp), "Recall": recall_score(yc_test, pp)}
print("\nThreshold analysis:", {k: {m: round(v, 3) for m, v in d.items()} for k, d in thr.items()})
RESULTS["logreg"] = {"best_C": float(grid_lr.best_params_["model__C"]), "cv_acc": grid_lr.best_score_,
                     "train": log_tr, "test": log_te, "cm": cm_log.tolist(), "odds": odds.to_dict(), "threshold": thr}

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh(odds.index, odds.values, color=[BLUE if v < 1 else ORANGE for v in odds.values], height=.6)
ax.axvline(1, color="#333", lw=.8); ax.set(title="Logistic regression: odds ratios", xlabel="Odds ratio per +1 SD (1 = no effect)")
save("fig07_logistic_odds_ratios")

# %% 9. P6 – KNN (classify higher vs lower progression)
print("\n=== P6: K-Nearest Neighbours ===")
ks = list(range(1, 41))
tr_acc, cv_acc, te_acc = [], [], []
for k in ks:
    pipe = make_pipe(KNeighborsClassifier(n_neighbors=k)).fit(X_train, yc_train)
    tr_acc.append(pipe.score(X_train, yc_train)); te_acc.append(pipe.score(X_test, yc_test))
    cv_acc.append(cross_val_score(make_pipe(KNeighborsClassifier(n_neighbors=k)), X_train, yc_train, cv=skf).mean())
fig, ax = plt.subplots(figsize=(6.6, 3.8))
ax.plot(ks, tr_acc, color=BLUE, lw=2, label="Training accuracy"); ax.plot(ks, cv_acc, color=ORANGE, lw=2, label="5-fold CV accuracy")
ax.plot(ks, te_acc, color=TEAL, lw=2, ls="--", label="Test accuracy (for reference only)")
best_k_curve = ks[int(np.argmax(cv_acc))]; ax.axvline(best_k_curve, color=GREY, ls=":")
ax.set(title="KNN: effect of k on fit", xlabel="k (number of neighbours)", ylabel="Accuracy"); ax.legend(frameon=False)
save("fig08_knn_k_curve")
print("k with best CV accuracy (uniform, euclidean):", best_k_curve)

grid_knn = GridSearchCV(make_pipe(KNeighborsClassifier()),
                        {"model__n_neighbors": ks, "model__weights": ["uniform", "distance"],
                         "model__p": [1, 2]}, cv=skf, scoring="accuracy").fit(X_train, yc_train)
knn = grid_knn.best_estimator_
print("Best params:", grid_knn.best_params_, "| CV accuracy:", round(grid_knn.best_score_, 3))
kp_te = knn.predict_proba(X_test)[:, 1]; kd_te = knn.predict(X_test)
kp_tr = knn.predict_proba(X_train)[:, 1]; kd_tr = knn.predict(X_train)
knn_tr, knn_te = clf_metrics(yc_train, kd_tr, kp_tr), clf_metrics(yc_test, kd_te, kp_te)
print("Train:", {k: round(v, 3) for k, v in knn_tr.items()})
print("Test :", {k: round(v, 3) for k, v in knn_te.items()})
cm_knn = confusion_matrix(yc_test, kd_te); print("Confusion matrix:\n", cm_knn)
dummy_c = DummyClassifier(strategy="most_frequent").fit(X_train, yc_train)
dummy_c_acc = accuracy_score(yc_test, dummy_c.predict(X_test))
print("Baseline (majority class) accuracy:", round(dummy_c_acc, 3))
k1 = make_pipe(KNeighborsClassifier(n_neighbors=1)).fit(X_train, yc_train)
k1_tr, k1_te = k1.score(X_train, yc_train), k1.score(X_test, yc_test)
print(f"k=1 demonstration of overfitting -> train {k1_tr:.3f}, test {k1_te:.3f}")
RESULTS["knn"] = {"best_params": {k: (v if isinstance(v, str) else int(v)) for k, v in grid_knn.best_params_.items()},
                  "cv_acc": grid_knn.best_score_, "train": knn_tr, "test": knn_te, "cm": cm_knn.tolist(),
                  "baseline_acc": dummy_c_acc, "k1_train": k1_tr, "k1_test": k1_te, "best_k_curve": best_k_curve,
                  "k_curve": {"k": ks, "train": tr_acc, "cv": cv_acc, "test": te_acc}}

# %% 10. Confusion matrices and ROC curves
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for a, cm, nm in [(axs[0], cm_log, "Logistic Regression"), (axs[1], cm_knn, "KNN")]:
    ConfusionMatrixDisplay(cm, display_labels=["Lower", "Higher"]).plot(ax=a, cmap="Blues", colorbar=False)
    a.set_title(f"{nm}: confusion matrix"); a.grid(False)
for nm, pr in [("Logistic Regression", pr_te), ("KNN", kp_te)]:
    f, t, _ = roc_curve(yc_test, pr); axs[2].plot(f, t, lw=2, color=COL[nm], label=f"{nm} (AUC {roc_auc_score(yc_test, pr):.2f})")
axs[2].plot([0, 1], [0, 1], color=GREY, ls="--", label="Chance"); axs[2].legend(frameon=False)
axs[2].set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
save("fig09_confusion_and_roc")

# %% 11. P7 – Under/overfitting: learning curves
print("\n=== P7: learning curves ===")
def lc(pipe, y, scoring, cv):
    sz, trs, vas = learning_curve(pipe, X_train, y, cv=cv, scoring=scoring,
                                  train_sizes=np.linspace(.15, 1, 8), random_state=SEED, shuffle=True)
    return sz, trs.mean(1), trs.std(1), vas.mean(1), vas.std(1)
curves = {"Linear Regression": lc(make_pipe(LinearRegression()), yr_train, "r2", KFold(5, shuffle=True, random_state=SEED)),
          "Logistic Regression": lc(log, yc_train, "accuracy", skf), "KNN": lc(knn, yc_train, "accuracy", skf)}
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.7))
for a, (nm, (sz, tm, ts, vm, vs)) in zip(axs, curves.items()):
    a.plot(sz, tm, color=BLUE, lw=2, label="Training"); a.fill_between(sz, tm - ts, tm + ts, color=BLUE, alpha=.12)
    a.plot(sz, vm, color=ORANGE, lw=2, label="Cross-validation"); a.fill_between(sz, vm - vs, vm + vs, color=ORANGE, alpha=.12)
    a.set(title=nm, xlabel="Training examples", ylabel="R²" if nm.startswith("Linear") else "Accuracy"); a.legend(frameon=False, loc="lower right")
save("fig10_learning_curves")
RESULTS["learning_curves"] = {n: {"sizes": c[0].tolist(), "train": c[1].tolist(), "val": c[3].tolist()} for n, c in curves.items()}
for n, c in curves.items():
    print(f"{n}: final train {c[1][-1]:.3f} vs CV {c[3][-1]:.3f} (gap {c[1][-1]-c[3][-1]:.3f})")

# %% 12. M3 – Test stage 2: cross-validation on all data & stage 3: 30 repeated random splits
print("\n=== M3: range of test data ===")
rep = {"Linear Regression": [], "Logistic Regression": [], "KNN": []}
for s in range(30):
    Xa, Xb, ya, yb, ca, cb = train_test_split(X, y_reg, y_clf, test_size=.2, random_state=s, stratify=y_clf)
    m = make_pipe(LinearRegression()).fit(Xa, ya); rep["Linear Regression"].append(r2_score(yb, m.predict(Xb)))
    m = clone_l = make_pipe(LogisticRegression(max_iter=2000, C=RESULTS["logreg"]["best_C"])).fit(Xa, ca); rep["Logistic Regression"].append(m.score(Xb, cb))
    kp = RESULTS["knn"]["best_params"]
    m = make_pipe(KNeighborsClassifier(n_neighbors=kp["model__n_neighbors"], weights=kp["model__weights"], p=kp["model__p"])).fit(Xa, ca)
    rep["KNN"].append(m.score(Xb, cb))
rep_stats = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v))} for k, v in rep.items()}
for k, v in rep_stats.items(): print(f"{k}: mean {v['mean']:.3f} sd {v['sd']:.3f} min {v['min']:.3f} max {v['max']:.3f}")
RESULTS["repeated_splits"] = rep_stats
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 2]})
axs[0].boxplot([rep["Linear Regression"]], tick_labels=["Linear Regression"], widths=.5, patch_artist=True, boxprops=dict(facecolor=BLUE, alpha=.6))
axs[0].set(title="Test R² over 30 splits", ylabel="R²")
axs[1].boxplot([rep["Logistic Regression"], rep["KNN"]], tick_labels=["Logistic Regression", "KNN"], widths=.5, patch_artist=True,
               boxprops=dict(facecolor=ORANGE, alpha=.6)); axs[1].set(title="Test accuracy over 30 splits", ylabel="Accuracy")
save("fig11_repeated_split_stability")

# %% 13. M3 – Test stage 4: subgroup tests (sex and age band)
bands = pd.cut(X_test["age"], [0, 40, 55, 100], labels=["Under 40", "40-55", "Over 55"])
groups = {"Sex group A (code 1)": X_test["sex"] == 0, "Sex group B (code 2)": X_test["sex"] == 1}
for b in bands.cat.categories: groups[f"Age {b}"] = bands == b
sub = []
for g, mask in groups.items():
    mask = np.asarray(mask)
    sub.append({"Subgroup": g, "n": int(mask.sum()),
                "LinReg R2": r2_score(yr_test[mask], p_te[mask]),
                "LinReg MAE": mean_absolute_error(yr_test[mask], p_te[mask]),
                "Logistic acc": accuracy_score(yc_test[mask], pd_te[mask]),
                "KNN acc": accuracy_score(yc_test[mask], kd_te[mask])})
sub_tbl = pd.DataFrame(sub).round(3); print("\nSubgroup results:\n", sub_tbl.to_string(index=False))
RESULTS["subgroups"] = sub_tbl.to_dict("records")

# %% 14. M3 – Test stage 5: noise robustness; stage 6: missing values
rng = np.random.default_rng(SEED)
noise_rows = []
for lvl in (0, .05, .10, .20, .40):
    accs = {"lin": [], "log": [], "knn": []}
    for _ in range(50):
        Xn = X_test + rng.normal(0, 1, X_test.shape) * X_train.std().values * lvl
        accs["lin"].append(r2_score(yr_test, lin.predict(Xn)))
        accs["log"].append(log.score(Xn, yc_test)); accs["knn"].append(knn.score(Xn, yc_test))
    noise_rows.append({"Noise (x feature SD)": lvl, "LinReg R2": np.mean(accs["lin"]),
                       "Logistic acc": np.mean(accs["log"]), "KNN acc": np.mean(accs["knn"])})
noise_tbl = pd.DataFrame(noise_rows).round(3); print("\nNoise robustness:\n", noise_tbl.to_string(index=False))
RESULTS["noise"] = noise_tbl.to_dict("records")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(noise_tbl.iloc[:, 0], noise_tbl["Logistic acc"], marker="o", color=ORANGE, lw=2, label="Logistic accuracy")
ax.plot(noise_tbl.iloc[:, 0], noise_tbl["KNN acc"], marker="o", color=TEAL, lw=2, label="KNN accuracy")
ax.plot(noise_tbl.iloc[:, 0], noise_tbl["LinReg R2"], marker="o", color=BLUE, lw=2, label="Linear regression R²")
ax.set(title="Robustness to measurement noise", xlabel="Noise level (fraction of feature SD)", ylabel="Score"); ax.legend(frameon=False)
save("fig12_noise_robustness")

# missing-value test: blank 10% of cells in test set; imputer (fitted on training) fills them
Xm = X_test.copy().astype(float); mask = rng.random(Xm.shape) < .10; Xm[mask] = np.nan
miss = {"cells_blanked": int(mask.sum()), "LinReg R2": r2_score(yr_test, lin.predict(Xm)),
        "Logistic acc": log.score(Xm, yc_test), "KNN acc": knn.score(Xm, yc_test)}
print("\nMissing-value test (10% of cells blanked):", {k: round(v, 3) for k, v in miss.items()})
RESULTS["missing"] = miss

# %% 15. M3 – Test stage 7: brand-new illustrative patient records
new = pd.DataFrame([
    dict(age=28, sex=0, bmi=21.0, bp=80, tc=170, ldl=95, hdl=60, tch=2.8, ltg=4.2, glu=82),
    dict(age=48, sex=1, bmi=27.0, bp=98, tc=200, ldl=120, hdl=45, tch=4.4, ltg=4.8, glu=92),
    dict(age=62, sex=1, bmi=33.5, bp=115, tc=250, ldl=160, hdl=35, tch=7.0, ltg=5.6, glu=110)],
    index=["Patient A (low-profile)", "Patient B (borderline)", "Patient C (high-profile)"])[feats]
newp = pd.DataFrame({"LinReg predicted score": lin.predict(new),
                     "Logistic P(higher)": log.predict_proba(new)[:, 1],
                     "Logistic class": log.predict(new),
                     "KNN P(higher)": knn.predict_proba(new)[:, 1], "KNN class": knn.predict(new)}, index=new.index).round(3)
print("\nNew illustrative records:\n", newp.to_string())
RESULTS["new_patients"] = newp.reset_index().to_dict("records")

# %% 16. M4 – Bootstrap confidence intervals on the test set
B = 1000; idx = np.arange(len(X_test)); bs = {"lin_r2": [], "log_acc": [], "knn_acc": [], "log_auc": [], "knn_auc": []}
for _ in range(B):
    s = rng.choice(idx, len(idx), replace=True)
    if len(np.unique(yc_test.iloc[s])) < 2: continue
    bs["lin_r2"].append(r2_score(yr_test.iloc[s], p_te[s]))
    bs["log_acc"].append(accuracy_score(yc_test.iloc[s], pd_te[s])); bs["knn_acc"].append(accuracy_score(yc_test.iloc[s], kd_te[s]))
    bs["log_auc"].append(roc_auc_score(yc_test.iloc[s], pr_te[s])); bs["knn_auc"].append(roc_auc_score(yc_test.iloc[s], kp_te[s]))
ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
print("\n95% bootstrap CIs:", {k: [round(x, 3) for x in v] for k, v in ci.items()})
RESULTS["bootstrap_ci"] = ci

# final efficiency timing for tuned models
tm = {}
for nm, pipe, ytr in [("Linear Regression", lin, yr_train), ("Logistic Regression", log, yc_train), ("KNN", knn, yc_train)]:
    tm[nm] = dict(zip(["fit_ms", "predict_ms"], timed(pipe, X_train, ytr, X_test)))
print("\nTimings (ms):", {k: {a: round(b, 2) for a, b in v.items()} for k, v in tm.items()})
RESULTS["timing_tuned"] = tm

# %% 17. Summary figure comparing the two classifiers
fig, ax = plt.subplots(figsize=(6.6, 3.6))
metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]; w = .36; xs = np.arange(len(metrics))
ax.bar(xs - w / 2, [log_te[m] for m in metrics], w - .04, color=ORANGE, label="Logistic Regression")
ax.bar(xs + w / 2, [knn_te[m] for m in metrics], w - .04, color=TEAL, label="KNN")
for i, m in enumerate(metrics):
    ax.text(i - w / 2, log_te[m] + .01, f"{log_te[m]:.2f}", ha="center", fontsize=8)
    ax.text(i + w / 2, knn_te[m] + .01, f"{knn_te[m]:.2f}", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(metrics); ax.set(ylim=(0, 1), title="Test-set metrics: classifiers", ylabel="Score"); ax.legend(frameon=False, loc="lower right")
save("fig13_classifier_comparison")

with open("results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=float)
print("\nAll done. Figures in ./figures, numbers in results.json")
