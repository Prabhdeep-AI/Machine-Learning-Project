import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

# ----------------------------------------------------------------- settings
SPLIT_SEED = 523                      # same split as randomForestBenchmark.ipynb
RF_SEEDS = [304, 1, 2, 3, 4]          # 304 = seed used in the RF notebook
N_BOOT = 1000                         # bootstrap resamples of the test set
BOOT_SEED = 0
K_RANGE = range(1, 15)                # same k grid as the kNN notebook
EPSILON = 0.0001                      # same as the kNN notebook

STATS6 = ["hp", "attack", "defense", "special-attack", "special-defense", "speed"]
STATS8 = ["weight", "height"] + STATS6   # column order used in the RF notebook

# Final RF settings selected on the validation set in randomForestBenchmark.ipynb
RF_PARAMS = dict(n_estimators=175, max_depth=17, min_samples_leaf=1, min_samples_split=2)
RF_THRESHOLD = 0.24

ROOT = Path(__file__).resolve().parent.parent      # repo root (this file is in src/)
DATA_FILE = ROOT / "data" / "pokemon_data.json"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

import platform
import sklearn
ENV_TEXT = (f"python {platform.python_version()}\nnumpy {np.__version__}\n"
            f"pandas {pd.__version__}\nscikit-learn {sklearn.__version__}\n"
            f"platform {platform.platform()}\n")
(OUT / "environment.txt").write_text(ENV_TEXT)
print(ENV_TEXT)


# ------------------------------------------------------------------ helpers
def macro_f1(y_true, y_pred):
    """sklearn multi-label macro-F1 over the 18 types (same for every model)."""
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def top1_hit_rate(y_true, y_pred):
    """Share of Pokemon whose single predicted type is one of their true types."""
    return float((y_true & y_pred).any(axis=1).mean())


def one_hot(indices, n_classes):
    out = np.zeros((len(indices), n_classes), dtype=int)
    out[np.arange(len(indices)), indices] = 1
    return out


def knn_neighbour_order(z_train, z_eval):
    """Indices of training rows sorted by Euclidean distance (stable on ties)."""
    dists = np.sqrt(((z_eval[:, None, :] - z_train[None, :, :]) ** 2).sum(axis=2))
    return np.argsort(dists, axis=1, kind="stable")


def knn_predict_top1(order, train_labels, k):
    """Each neighbour votes with all of its types; ties go to the type seen first
    (nearest neighbour first), matching Counter.most_common in the kNN notebook."""
    preds = []
    for row in order:
        votes = [t for j in row[:k] for t in np.flatnonzero(train_labels[j])]
        preds.append(Counter(votes).most_common(1)[0][0])
    return np.array(preds)


def fit_rf(x_train, y_train, seed):
    model = OneVsRestClassifier(RandomForestClassifier(random_state=seed, **RF_PARAMS))
    model.fit(x_train, y_train)
    return model


# --------------------------------------------------------------------- data
with open(DATA_FILE, "r", encoding="utf-8") as f:
    df = pd.DataFrame(json.load(f))

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["types"])
classes = list(mlb.classes_)
n_classes = len(classes)

# Same two-step split as the RF notebook (70/15/15, seed 523).
X8 = df[STATS8]
x_tr, x_te, y_tr, y_te = train_test_split(X8, Y, test_size=0.15, random_state=SPLIT_SEED)
x_tr, x_va, y_tr, y_va = train_test_split(x_tr, y_tr, test_size=0.15 / 0.85, random_state=SPLIT_SEED)
print(f"split sizes: train {len(x_tr)}, validation {len(x_va)}, test {len(x_te)}")

log_rows = []      # experiment log (one row per run)
tuning_rows = []   # tuning record (every configuration tried here)
run_no = 0


def log_run(model, variant, params, seed, val, test, runtime, note=""):
    global run_no
    run_no += 1
    log_rows.append({
        "run_id": f"S{run_no:03d}", "date": date.today().isoformat(), "model": model,
        "variant": variant, "hyperparameters": params, "seed": seed,
        "data_split": f"70/15/15, seed {SPLIT_SEED}", "val_macro_f1": val,
        "test_macro_f1": test, "runtime_s": round(runtime, 2), "notes": note,
    })


# ----------------------------------------------------------------- majority
t0 = time.perf_counter()
majority_type = int(Y[x_tr.index.map(df.index.get_loc)].sum(axis=0).argmax())
y_va_maj = one_hot(np.full(len(x_va), majority_type), n_classes)
y_te_maj = one_hot(np.full(len(x_te), majority_type), n_classes)
maj_val, maj_test = macro_f1(y_va, y_va_maj), macro_f1(y_te, y_te_maj)
log_run("Majority class", f"always {classes[majority_type]}", "-", "-", maj_val, maj_test,
        time.perf_counter() - t0)

# ---------------------------------------------------------------------- kNN
t0 = time.perf_counter()
train_pos = [df.index.get_loc(i) for i in x_tr.index]
mean, std = df.loc[x_tr.index, STATS6].mean(), df.loc[x_tr.index, STATS6].std(ddof=0)
z = lambda idx: ((df.loc[idx, STATS6] - mean) / (std + EPSILON)).to_numpy()   # train stats only
z_tr, z_va, z_te = z(x_tr.index), z(x_va.index), z(x_te.index)
order_va = knn_neighbour_order(z_tr, z_va)
order_te = knn_neighbour_order(z_tr, z_te)

val_by_k = {}
for k in K_RANGE:
    pred = one_hot(knn_predict_top1(order_va, y_tr, k), n_classes)
    val_by_k[k] = macro_f1(y_va, pred)
    tuning_rows.append({"model": "kNN", "hyperparameter": "k", "value": k, "val_macro_f1": val_by_k[k]})
best_k = max(val_by_k, key=val_by_k.get)       # first best k wins ties
knn_pred_va = one_hot(knn_predict_top1(order_va, y_tr, best_k), n_classes)
knn_pred_te = one_hot(knn_predict_top1(order_te, y_tr, best_k), n_classes)
knn_val, knn_test = macro_f1(y_va, knn_pred_va), macro_f1(y_te, knn_pred_te)
log_run("kNN", "standardized 6 stats, top-1", f"k={best_k}", "-", knn_val, knn_test,
        time.perf_counter() - t0, "k re-tuned under the shared metric")

# ------------------------------------------------------------ Random Forest
rf_rows = []                   # per-seed results
rf_final_te_pred = None        # seed-304, 8-feature, threshold run (main RF row)
variants = {
    "8 features, threshold 0.24 (final)": (STATS8, "thr"),
    "8 features, top-1": (STATS8, "top1"),
    "6 stats, threshold 0.24": (STATS6, "thr"),
    "6 stats, top-1": (STATS6, "top1"),
}
for seed in RF_SEEDS:
    for cols, tag in ((STATS8, "8"), (STATS6, "6")):
        t0 = time.perf_counter()
        model = fit_rf(x_tr[cols], y_tr, seed)
        p_va, p_te = model.predict_proba(x_va[cols]), model.predict_proba(x_te[cols])
        runtime = time.perf_counter() - t0
        for name, (vcols, decode) in variants.items():
            if vcols is not cols:
                continue
            if decode == "thr":
                d_va, d_te = (p_va >= RF_THRESHOLD).astype(int), (p_te >= RF_THRESHOLD).astype(int)
            else:
                d_va, d_te = one_hot(p_va.argmax(1), n_classes), one_hot(p_te.argmax(1), n_classes)
            row = {"model": "Random Forest", "variant": name, "seed": seed,
                   "val_macro_f1": macro_f1(y_va, d_va), "test_macro_f1": macro_f1(y_te, d_te),
                   "test_top1_hit_rate": top1_hit_rate(y_te, d_te) if decode == "top1" else np.nan}
            rf_rows.append(row)
            log_run("Random Forest", name, str(RF_PARAMS) + f", threshold={RF_THRESHOLD}" if decode == "thr"
                    else str(RF_PARAMS), seed, row["val_macro_f1"], row["test_macro_f1"], runtime)
            if name.endswith("(final)") and seed == RF_SEEDS[0]:
                rf_final_te_pred = d_te
                rf_final_te_f1 = row["test_macro_f1"]
rf_df = pd.DataFrame(rf_rows)

# Reproduction check against randomForestBenchmark.ipynb. The notebook's saved test
# macro-F1 was 0.2569 in one run and 0.2690 in a later run of the SAME code, so the value
# depends on library versions. Record your versions in the report (see results/environment.txt).
KNOWN_NOTEBOOK_VALUES = (0.25689815585271913, 0.26899590036492677)
if any(abs(rf_final_te_f1 - v) < 1e-6 for v in KNOWN_NOTEBOOK_VALUES):
    print(f"OK: RF seed-304 test macro-F1 {rf_final_te_f1:.4f} matches a value saved in randomForestBenchmark.ipynb.")
else:
    print(f"NOTE: RF seed-304 test macro-F1 is {rf_final_te_f1:.4f}; the notebook saved 0.2569 and 0.2690. "
          "Small differences come from library versions; report the versions you used.")

# ------------------------------------------------- per-seed table + summary
knn_row = {"model": "kNN", "variant": "standardized 6 stats, top-1", "seed": "deterministic",
           "val_macro_f1": knn_val, "test_macro_f1": knn_test,
           "test_top1_hit_rate": top1_hit_rate(y_te, knn_pred_te)}
maj_row = {"model": "Majority class", "variant": f"always {classes[majority_type]}",
           "seed": "deterministic", "val_macro_f1": maj_val, "test_macro_f1": maj_test,
           "test_top1_hit_rate": top1_hit_rate(y_te, y_te_maj)}
per_seed = pd.concat([pd.DataFrame([maj_row, knn_row]), rf_df], ignore_index=True)
per_seed.to_csv(OUT / "per_seed_results.csv", index=False)

summary = (rf_df.groupby("variant")
           .agg(n_seeds=("seed", "count"),
                val_mean=("val_macro_f1", "mean"), val_sd=("val_macro_f1", "std"),
                test_mean=("test_macro_f1", "mean"), test_sd=("test_macro_f1", "std"))
           .reset_index())
summary.insert(0, "model", "Random Forest")
summary.to_csv(OUT / "rf_summary_over_seeds.csv", index=False)

# --------------------------------------------- bootstrap CIs on the test set
rng = np.random.default_rng(BOOT_SEED)
n_te = len(y_te)
preds = {"Majority class": y_te_maj, "kNN": knn_pred_te, "Random Forest (final)": rf_final_te_pred}
scores = {m: [] for m in preds}
for _ in range(N_BOOT):
    idx = rng.integers(0, n_te, n_te)                 # the SAME rows for every model (paired)
    for m, p in preds.items():
        scores[m].append(macro_f1(y_te[idx], p[idx]))
scores = {m: np.array(v) for m, v in scores.items()}
ci = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
boot_rows = []
for m, a in scores.items():
    lo, hi = ci(a)
    boot_rows.append({"comparison": m, "point_estimate": macro_f1(y_te, preds[m]),
                      "ci95_low": lo, "ci95_high": hi})
for a_name, b_name in (("Random Forest (final)", "kNN"), ("Random Forest (final)", "Majority class"),
                       ("kNN", "Majority class")):
    diff = scores[a_name] - scores[b_name]
    lo, hi = ci(diff)
    boot_rows.append({"comparison": f"{a_name} minus {b_name}",
                      "point_estimate": macro_f1(y_te, preds[a_name]) - macro_f1(y_te, preds[b_name]),
                      "ci95_low": lo, "ci95_high": hi})
boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(OUT / "bootstrap_test_macro_f1.csv", index=False)

# ------------------------------------------------ per-type F1 (error analysis)
per_type = pd.DataFrame({
    "type": classes, "test_support": y_te.sum(axis=0),
    "f1_majority": f1_score(y_te, y_te_maj, average=None, zero_division=0),
    "f1_knn": f1_score(y_te, knn_pred_te, average=None, zero_division=0),
    "f1_rf_final": f1_score(y_te, rf_final_te_pred, average=None, zero_division=0),
})
per_type.to_csv(OUT / "per_type_test_f1.csv", index=False)

pd.DataFrame(tuning_rows).to_csv(OUT / "tuning_knn_shared_metric.csv", index=False)
pd.DataFrame(log_rows).to_csv(OUT / "experiment_log_shared.csv", index=False)

# ------------------------------------------------------------------- print
pd.set_option("display.width", 160, "display.max_columns", 20)
print("\nkNN validation macro-F1 by k:", {k: round(v, 4) for k, v in val_by_k.items()}, "-> best k =", best_k)
print("\nSingle-run rows (shared split, shared metric):")
print(per_seed[per_seed["seed"].isin(["deterministic", RF_SEEDS[0]])].round(4).to_string(index=False))
print("\nRandom Forest over", len(RF_SEEDS), "seeds:")
print(summary.round(4).to_string(index=False))
print("\nBootstrap 95% CIs (test set, paired):")
print(boot_df.round(4).to_string(index=False))
print("\nFiles written to", OUT.resolve())