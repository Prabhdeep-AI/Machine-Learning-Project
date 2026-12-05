from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent      # repo root (this file is in src/)
RESULTS = ROOT / "results"
SRC = RESULTS / "bootstrap_test_macro_f1.csv"
OUT = RESULTS / "fig1_test_macro_f1.png"

if not SRC.exists():
    raise SystemExit(f"{SRC} not found. Run `python src/shared_evaluation.py` first.")

df = pd.read_csv(SRC)
models = ["Majority class", "kNN", "Random Forest (final)"]
rows = df.set_index("comparison").loc[models]

point = rows["point_estimate"].to_numpy()
err_low = point - rows["ci95_low"].to_numpy()
err_high = rows["ci95_high"].to_numpy() - point

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(models, point, yerr=[err_low, err_high], capsize=6,
              color=["#b0b0b0", "#6a9fd8", "#2f6db5"], edgecolor="black")
for bar, value, high in zip(bars, point, rows["ci95_high"]):
    ax.text(bar.get_x() + bar.get_width() / 2, high + 0.008, f"{value:.3f}",
            ha="center", va="bottom", fontsize=9)   # label sits above the error bar

ax.set_ylabel("Test macro-F1")
ax.set_title("Test macro-F1 with 95% bootstrap CI (158 test Pokémon)")
ax.set_ylim(0, max(rows["ci95_high"]) * 1.15)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print(f"Saved {OUT.relative_to(ROOT)}")