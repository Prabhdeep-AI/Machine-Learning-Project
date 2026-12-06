# Pokémon Type Prediction (CSCI 3052U, Group 10)

## 1. Project Summary

We predict a Pokémon's type(s) from its base stats (and, for one model, weight and height). We compare a majority-class baseline, k-nearest neighbours (kNN) and a Random Forest on one shared 70/15/15 split with one metric (multi-label macro-F1 over 18 types). Headline result: the Random Forest scores [RF test macro-F1, 95% CI] on the test set, versus [kNN value, CI] for kNN and [majority value, CI] for the majority baseline.

## 2. Environment Setup

Tested with: [Windows 11 / macOS / Linux], Python [version], CPU (Intel Core i5-9300H), GPU (Nvidia GeForce GTX 1650 (Mobile)). 

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

`requirements.txt` must list `numpy`, `pandas`, `matplotlib`, `scikit-learn` and `seaborn` with pinned versions (`seaborn` is only used by the notebooks) (`pip freeze` shows yours). The versions used for the reported results are written to `results/environment.txt` by `reproduce.py` (via `shared_evaluation.py`).

## 3. Data Setup

- **Source:** PokéAPI (https://pokeapi.co), accessed on [date]. The data are free to use; Pokémon names and characters belong to their owners and are used here for coursework only.
- **Prepared file:** `data/pokemon_data.json` is committed (1,050 Pokémon: name, types, weight, height, six base stats). Nothing needs to be downloaded to reproduce the results.
- **Optional re-download:** `python src/import_database.py` rebuilds `data/pokemon_data.json` from the live API (needs internet and takes several minutes). The API can change over time, so use the committed file to match our numbers.
- **Cleaning:** Mega Evolutions, Gigantamax, Pikachu variants, totem forms, and Legendary and Mythical Pokémon are excluded in `import_database.py`.

## 4. Main Result Regeneration

From the repository root:

python reproduce.py

This runs two scripts in order: `src/shared_evaluation.py` (all models, one split, one metric, bootstrap CIs, ablation) and `src/make_figure.py` (Figure 1). You can also run them separately in that order.

| | |
|---|---|
| Expected runtime | [about N minutes on our laptop; time one full `python reproduce.py` run] |
| Split | 70/15/15 row-level random split, seed 523 (734 train / 158 validation / 158 test) |
| Seeds | Random Forest seeds 304, 1, 2, 3, 4; bootstrap seed 0 (1,000 resamples); kNN and majority are deterministic |
| Metric | scikit-learn multi-label macro-F1 over the 18 types |

Output files (all in `results/`):

| File | Contents |
|---|---|
| `per_seed_results.csv` | Validation and test macro-F1 for every model, variant and seed |
| `rf_summary_over_seeds.csv` | Random Forest mean and SD over 5 seeds (the ablation table) |
| `bootstrap_test_macro_f1.csv` | 95% bootstrap CIs and paired differences on the test set |
| `per_type_test_f1.csv` | Per-type test F1 for all three models |
| `tuning_knn_shared_metric.csv` | Validation macro-F1 for every k tried |
| `experiment_log_shared.csv` | One row per run |
| `fig1_test_macro_f1.png` | **Figure 1:** test macro-F1 per model with 95% bootstrap CIs |
| `fig2_confusion_matrice` | **Figure 2:** per-type confusion matrix for the final Random Forest on the test set |
| `environment.txt` | Library versions used |

The tuning notebooks are `notebooks/majorityClass&KNNbenchmark.ipynb` (original kNN and majority work, lenient metric, split seed 727) and `notebooks/randomForestBenchmark.ipynb` (Random Forest tuning, seed 523). Run all cells in order. `notebooks/EDA.ipynb` has the exploratory plots.

## 5. Expected Output

A successful run prints the step progress and ends with the main table (columns: comparison, point_estimate, ci95_low, ci95_high):

[1/2] src/shared_evaluation.py: Evaluate majority, kNN and Random Forest; bootstrap CIs; ablation
      ...
      done in 161s

[2/2] src/make_figure.py: Draw Figure 1 (test macro-F1 with 95% CI)
Saved results\fig1_test_macro_f1.png
      done in 5s

Main results (test macro-F1 and 95% bootstrap CI):
                                comparison  point_estimate  ci95_low  ci95_high
                            Majority class          0.0187    0.0136     0.0238
                                       kNN          0.1542    0.1056     0.1965
                     Random Forest (final)          0.2569    0.1980     0.3010
           Random Forest (final) minus kNN          0.1027    0.0489     0.1485
Random Forest (final) minus Majority class          0.2382    0.1809     0.2836
                  kNN minus Majority class          0.1355    0.0875     0.1790

All steps finished in 167s.
```

Small differences (in the third decimal place) can come from library versions. Compare your `results/environment.txt` with ours.

## Repository layout

```text
README.md, requirements.txt, reproduce.py, make_confusion.py
data/        pokemon_data.json
notebooks/   EDA.ipynb, majorityClass&KNNbenchmark.ipynb, randomForestBenchmark.ipynb
src/         import_database.py, shared_evaluation.py, make_figure.py
results/     written by reproduce.py, make_confusion.py
```

Run every command from the repository root.