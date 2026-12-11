"""Run the whole analysis in order:  python src/run_all.py"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_dataset.py", "02_metrics.py", "03_consistency.py", "04_statistics.py",
         "05_translation_effect.py", "06_mcdm.py", "07_sensitivity.py", "08_figures.py",
         "09_extra_checks.py"]

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    for step in STEPS:
        print(f"== {step}")
        runpy.run_path(str(HERE / step), run_name="__main__")
    print("Done. Tables in results/tables, figures in results/figures.")
