import runpy, io, contextlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import multilabel_confusion_matrix

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("src/shared_evaluation.py")

y_true = g["y_te"]
y_pred = g["rf_final_te_pred"]
classes = g["classes"]


matrices = multilabel_confusion_matrix(y_true, y_pred)

fig, axes = plt.subplots(3, 6, figsize=(16, 8.5))
for ax, cm, name in zip(axes.flatten(), matrices, classes):
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    tp = cm[1, 1]
    ax.set_title(f"{name}  (TP = {tp})", fontsize=10,
                 fontweight="bold" if tp == 0 else "normal")
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)

fig.suptitle("Per-type confusion matrices, final Random Forest (test set, threshold 0.24)",
             fontsize=13)
fig.tight_layout()
out = Path("results") / "fig2_confusion_matrices.png"
fig.savefig(out, dpi=200)
print(f"Saved {out}")