#!/usr/bin/env python3
"""
make_blackboard_packages.py - build the three Blackboard archives (livrables 1, 2, 3) from the project folder.

* raw multi-GB data files (data/raw/**/*.csv) are NOT included (see data/raw/README.md and the README for how to re-create them);
* caches / checkpoints are excluded;  * each archive is self-contained (README, environment.yml, src/, docs/, metadata, processed dataset).

Usage (from anywhere):  python -I reports/make_blackboard_packages.py [--out ../Blackboard_Submission]
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "_build"}
COMMON = ["README.md", "environment.yml", "requirements.txt", ".gitignore", "src", "docs", "data/metadata", "data/raw/README.md", "data/processed", "tests", "app"]

PACKAGES = {
    "Livrable_1_Donnees_et_Analyse.zip": COMMON + ["reports/livrable_1", "results/figures", "results/metrics"] + [f"notebooks/{n}.ipynb" for n in (
        "00_Project_Overview", "01_Data_Collection", "02_Flight_Data_Preprocessing", "03_Train_Data_Preprocessing", "04_Flight_EDA", "05_Train_EDA")],
    "Livrable_2_Modeles_et_Comparaison.zip": COMMON + ["reports/livrable_1", "reports/livrable_2", "results", "models"] + [f"notebooks/{n}.ipynb" for n in (
        "00_Project_Overview", "01_Data_Collection", "02_Flight_Data_Preprocessing", "03_Train_Data_Preprocessing", "04_Flight_EDA", "05_Train_EDA",
        "06_Flight_Model_Training", "07_Train_Model_Training", "08_Model_Comparison", "09_Final_Model_Selection")],
    "Livrable_3_Application_et_Validation.zip": COMMON + [
        "reports", "results", "models", "notebooks", "presentation", "experiments_recence",
        "Lancer_Application_Projet.bat", "Ouvrir_Notebook_Prediction.bat",
    ],
}


def files_of(entry):
    p = ROOT / entry
    if p.is_file():
        yield p
    elif p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and not (set(f.relative_to(ROOT).parts) & EXCLUDE_PARTS) and not (f.parts[-3:-1] == ("data", "raw") and f.suffix == ".csv"):
                rel = f.relative_to(ROOT).as_posix()
                if rel.startswith("data/raw/") and not rel.endswith("README.md"):
                    continue
                if rel.startswith("reports/_sections") and "livrable" in entry:
                    continue
                yield f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "Blackboard_Submission"))
    ap.add_argument("--only", choices=PACKAGES, help="Build only the selected archive.")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, entries in PACKAGES.items():
        if a.only is not None and name != a.only:
            continue
        seen, total = set(), 0
        with zipfile.ZipFile(out / name, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for e in entries:
                for f in files_of(e):
                    rel = f.relative_to(ROOT).as_posix()
                    if rel in seen:
                        continue
                    seen.add(rel)
                    zf.write(f, f"Transport_Delay_Prediction/{rel}")
                    total += f.stat().st_size
        print(f"{name:45s} {len(seen):4d} files  {total/1e6:7.1f} MB raw -> {(out / name).stat().st_size/1e6:6.1f} MB zip")


if __name__ == "__main__":
    main()
