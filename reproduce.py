import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("src/shared_evaluation.py", "Evaluate majority, kNN and Random Forest; bootstrap CIs; ablation"),
    ("src/make_figure.py", "Draw Figure 1 (test macro-F1 with 95% CI)"),
]

start = time.perf_counter()
for i, (script, description) in enumerate(STEPS, start=1):
    print(f"[{i}/{len(STEPS)}] {script}: {description}")
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"{script} failed (exit code {result.returncode}).")
    print(f"      done in {time.perf_counter() - t0:.0f}s\n")

table = pd.read_csv(ROOT / "results" / "bootstrap_test_macro_f1.csv").round(4)
print("Main results (test macro-F1 and 95% bootstrap CI):")
print(table.to_string(index=False))
print(f"\nAll steps finished in {time.perf_counter() - start:.0f}s.")