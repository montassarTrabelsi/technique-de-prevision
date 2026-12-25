#!/usr/bin/env python3
"""
build_reports.py - assemble the French reports from reports/_sections/*.md and build DOCX + PDF.

* every table / number of the quantitative sections is generated from the result files (results/metrics, data/metadata, models)
  -> nothing is typed by hand;
* Markdown -> DOCX with pandoc; DOCX -> PDF through Microsoft Word (COM) when available (Windows).

Usage:   python -I reports/build_reports.py            (from the project root or from anywhere)
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "reports" / "_sections"
META, METRICS, EXP = ROOT / "data" / "metadata", ROOT / "results" / "metrics", ROOT / "results" / "experiments"
PANDOC = shutil.which("pandoc") or str(Path(sys.executable).parent / "Library/bin/pandoc.exe")
PAGEBREAK = '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'
MODELS = ["Dummy (prior)", "Logistic Regression", "Decision Tree", "K-Nearest Neighbors", "Random Forest", "SVM (RBF)", "Gradient Boosting (HGB)"]
FR = {"Dummy (prior)": "Dummy", "Logistic Regression": "Régression logistique", "Decision Tree": "Arbre de décision", "K-Nearest Neighbors": "k plus proches voisins",
      "Random Forest": "Forêt aléatoire", "SVM (RBF)": "SVM (RBF)", "Gradient Boosting (HGB)": "Gradient Boosting"}


def f(x, d=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    if isinstance(x, (int,)) or (isinstance(x, float) and float(x).is_integer() and abs(x) >= 100):
        return f"{int(x):,}".replace(",", " ")
    return f"{x:.{d}f}".replace(".", ",")


def md_table(df, align=None):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in r.tolist()) + " |")
    return "\n".join(lines)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ table generators
def t_dict(kind):
    d = pd.read_csv(META / f"{kind}_data_dictionary.csv", encoding="utf-8-sig")
    return md_table(d[["variable", "type", "description", "source"]].rename(columns={"variable": "Variable", "type": "Type", "description": "Description", "source": "Source"}))


def t_splits():
    fl, tr = load_json(META / "flight_cleaning_log.json"), load_json(META / "train_cleaning_log.json")
    rows = [["Vols", "2022 (8 % des vols)", "2023 (3 %)", "2024 (3 %)", " / ".join(f(fl["rows"][s]) for s in ("train", "val", "test")), " / ".join(f(fl["class_rate"][s] * 100, 1) + " %" for s in ("train", "val", "test"))],
            ["Trains", "2023 (2 % des services)", "2024 (2 %)", "janv.-août 2025 (2 %)", " / ".join(f(tr["rows"][s]) for s in ("train", "val", "test")), " / ".join(f(tr["class_rate"][s] * 100, 1) + " %" for s in ("train", "val", "test"))]]
    return md_table(pd.DataFrame(rows, columns=["Mode", "Entraînement", "Validation", "Test", "Lignes (entr. / val. / test)", "Prévalence `class = 1`"]))


def t_clean(kind):
    log = load_json(META / f"{kind}_cleaning_log.json")["cleaning_log"]
    keys = list(log["train"].keys())
    ren = {"rows_in": "Lignes en entrée", "rows_out": "Lignes après nettoyage"}
    df = pd.DataFrame({k: [f(log[s][k]) for s in ("train", "val", "test")] for k in keys}, index=["Entraînement", "Validation", "Test"]).T
    df.index = [ren.get(i, i.replace("_", " ")) for i in df.index]
    return md_table(df.reset_index().rename(columns={"index": "Opération"}))


def t_best_params():
    rows = []
    for m in MODELS[1:]:
        r = []
        for tag in ("flight", "train"):
            j = load_json(EXP / f"{tag}_{m.replace(' ', '_').replace('(', '').replace(')', '')}.json")
            r.append(", ".join(f"{k.replace('clf__', '')} = {f(v, 4) if isinstance(v, float) else v}" for k, v in j["best_params"].items()))
        rows.append([FR[m], r[0], r[1]])
    return md_table(pd.DataFrame(rows, columns=["Modèle", "Vols", "Trains"]))


def t_metrics(tag, split):
    d = pd.read_csv(METRICS / f"comparison_{tag}_{split}.csv", index_col=0).loc[MODELS]
    out = pd.DataFrame({"Modèle": [FR[m] for m in d.index], "Exactitude": [f(v) for v in d["accuracy"]], "Précision": [f(v) for v in d["precision"]], "Rappel": [f(v) for v in d["recall"]],
                        "F1": [f(v) for v in d["f1"]], "F1 macro": [f(v) for v in d["f1_macro"]], "ROC-AUC": [f(v) for v in d["roc_auc"]], "PR-AUC": [f(v) for v in d["pr_auc"]],
                        "Seuil": [f(v) for v in d["threshold"]], "Entr. (s)": [f(v, 1) for v in d["fit_s"]], "Prédic. (s/1000)": [f(v, 4) for v in d["predict_s_per_1000"]], "n": [f(v) for v in d["eval_rows"]]})
    return md_table(out)


def t_generalization():
    g = pd.read_csv(METRICS / "comparison_generalization.csv")
    out = pd.DataFrame({"Mode": g["domaine"].map({"flight": "Vols", "train": "Trains"}), "Modèle": g["modèle"], "PR-AUC entr.": [f(v) for v in g["PR-AUC train"]], "PR-AUC CV temp.": [f(v) for v in g["PR-AUC CV temporelle"]],
                        "PR-AUC val.": [f(v) for v in g["PR-AUC val"]], "PR-AUC test": [f(v) for v in g["PR-AUC test"]], "Écart entr.-val.": [f(v) for v in g["écart train-val"]],
                        "Écart val.-test": [f(v) for v in g["écart val-test"]], "ROC-AUC val.": [f(v) for v in g["ROC-AUC val"]], "ROC-AUC test": [f(v) for v in g["ROC-AUC test"]]})
    return md_table(out)


def t_grid(tag):
    g = pd.read_csv(METRICS / f"final_{tag}_decision_grid.csv", index_col=0)
    sc = [c for c in g.columns if c.startswith("SCORE")][0]
    out = pd.DataFrame({"Modèle": [FR.get(m, m) for m in g.index], "PR-AUC val.": [f(v) for v in g["PR-AUC validation"]], "F1 val.": [f(v) for v in g["F1 validation"]], "σ CV": [f(v) for v in g["stabilité (σ CV)"]],
                        "Écart entr.→val.": [f(v) for v in g["sur-apprentissage (train→val)"]],
                        "Inférence (s/1000)": [f(v, 4) for v in g["coût d'inférence"]], "Interprétabilité (1-5)": [f(v, 0) for v in g["interprétabilité"]], "SCORE (0-1)": [f(v, 2) for v in g[sc]]})
    return md_table(out)


def t_final_metrics():
    fm = load_json(METRICS / "final_models_metrics.json")
    cal = load_json(METRICS / "final_calibration.json")
    rows = []
    for tag, name in (("flight", "Vols"), ("train", "Trains")):
        for split, lab in (("validation", "validation"), ("test", "test")):
            m = fm[tag][split]
            rows.append([name, fm[tag]["model"] + (" (recalibré)" if cal[tag]["applied"] else ""), lab, f(m["threshold"]), f(m["positive_rate"]), f(m["accuracy"]), f(m["precision"]), f(m["recall"]), f(m["f1"]), f(m["roc_auc"]), f(m["pr_auc"])])
    return md_table(pd.DataFrame(rows, columns=["Mode", "Modèle final", "Jeu", "Seuil", "Prévalence", "Exactitude", "Précision", "Rappel", "F1", "ROC-AUC", "PR-AUC"]))


def t_app_examples():
    e = pd.read_csv(METRICS / "application_examples.csv", encoding="utf-8-sig")
    out = pd.DataFrame({"Mode": e["catégorie"], "Observation": e["description"], "Probabilité": [f(v * 100, 1) + " %" for v in e["probabilité"]], "Prédit": e["prédit"], "Message": e["message"],
                        "Réel (retard, min)": [f(v, 0) for v in e["réel (retard min)"]], "Réel (class)": e["réel (class)"]})
    return md_table(out)


def t_tests():
    p = subprocess.run([sys.executable, "-I", "-m", "pytest", "tests", "--collect-only", "-q", "-o", "addopts=", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    p.check_returncode()
    counts = {}
    for line in p.stdout.splitlines():
        m = re.match(r"(?:tests[\\/])?(test_\w+\.py)::", line)
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    desc = {"test_data.py": "fichiers, schémas, cible, fuite, découpage chronologique, doublons, valeurs manquantes, sélection documentée",
            "test_models.py": "chargement des modèles, prédictions valides et déterministes, cohérence métriques annoncées / recalculées, catégories inconnues",
            "test_inference.py": "prédictions de l'application = pipeline, message issu du seuil, saisies invalides, modèle absent ou corrompu",
            "test_reproducibility.py": "reproduction exacte de la préparation à partir du brut, pipeline et ré-entraînement déterministes"}
    desc["test_streamlit_app.py"] = "démarrage, météo facultative, date du service après minuit, erreurs de saisie et répétition"
    if not counts:
        raise RuntimeError("Aucun test collecté")
    rows = [[k, str(v), desc.get(k, "")] for k, v in sorted(counts.items())] + [["**Total**", f"**{sum(counts.values())}**", ""]]
    return md_table(pd.DataFrame(rows, columns=["Fichier de tests", "Nombre de tests", "Contrôles"]))


def t_selection():
    s = pd.read_csv(META / "dataset_selection.csv", encoding="utf-8-sig")
    return md_table(pd.DataFrame({"ID": s["pdf_id"], "Source": s["dataset_name"], "Auteur / fournisseur": s["provider_author"], "Téléchargement": s["download_status"], "Décision": s["décision"], "Justification": s["justification"]}))


def v_leak(which):
    v = load_json(METRICS / "validation_report.json")["leakage_demo"]
    return f(v["roc_auc_clean" if which == "clean" else "roc_auc_with_leak"], 2)


TABLES = {"flight_dict": lambda: t_dict("flight"), "train_dict": lambda: t_dict("train"), "splits": t_splits, "flight_clean": lambda: t_clean("flight"), "train_clean": lambda: t_clean("train"),
          "best_params": t_best_params, "flight_val": lambda: t_metrics("flight", "validation"), "train_val": lambda: t_metrics("train", "validation"),
          "flight_test": lambda: t_metrics("flight", "test"), "train_test": lambda: t_metrics("train", "test"), "generalization": t_generalization,
          "flight_grid": lambda: t_grid("flight"), "train_grid": lambda: t_grid("train"), "final_metrics": t_final_metrics, "app_examples": t_app_examples, "tests": t_tests, "selection": t_selection}


def fill(text):
    text = re.sub(r"\{\{T:(\w+)\}\}", lambda m: TABLES[m.group(1)](), text)
    text = re.sub(r"\{\{V:leak_(\w+)\}\}", lambda m: v_leak(m.group(1)), text)
    return text


# ------------------------------------------------------------------------------------------------ assembling
def sections():
    out = {}
    for fp in sorted(SEC.glob("s*.md")):
        parts = re.split(r"(?m)^(?=# \d+\. )", fp.read_text(encoding="utf-8"))
        for p in parts:
            m = re.match(r"# (\d+)\. ", p)
            if m:
                out[int(m.group(1))] = p.rstrip() + "\n"
    return out


def cover(title, subtitle, extra_lines):
    """Title block + abstract (= cover details) ; the table of contents and body follow (page breaks are added by finalize_word.ps1)."""
    abstract = chr(10).join("  " + l for l in extra_lines)
    lines = ["---", f'title: "{title}"', f'subtitle: "{subtitle}"', 'author: "Équipe projet — groupe de 6 étudiants (noms à compléter)"', 'date: "Novembre 2026"', "lang: fr-FR",
             'toc-title: "Table des matières"', 'abstract-title: "Informations générales"', "abstract: |", abstract, "---", ""]
    return chr(10).join(lines) + chr(10)


COVER_BLOCK = ["**Module :** Techniques de prévision — Licence Big Data & Data Analysis, 3ᵉ année, semestre S1", "",
               "**Projet :** Prévision du risque de retard des vols et des trains par apprentissage supervisé", "",
               "**Environnement :** Anaconda · Jupyter Notebook · Python", ""]

REPORTS = {
    "final_report/Rapport_final_Prevision_Retards_Vols_Trains": dict(
        title="Prédiction du risque de retard des vols et des trains par apprentissage supervisé", subtitle="Rapport final", nums=list(range(2, 21)),
        extra=COVER_BLOCK + ["**Date de soutenance :** samedi 5 décembre 2026 · **Dépôt Blackboard :** lundi 30 novembre 2026", "",
                             "*Document généré à partir des résultats exécutés du projet ; la remise sur Blackboard doit être effectuée par l'équipe.*", ""], toc=True),
    "livrable_1/Livrable_1_Donnees_et_Analyse": dict(
        title="Livrable 1 — Présentation du sujet, préparation et analyse des données", subtitle="Prévision du risque de retard des vols et des trains", nums=[4, 5, 6, 7, 8, 9],
        extra=COVER_BLOCK + ["**Livrable 1** — date limite : lundi 16 novembre 2026. *Cette date est dépassée à la date de génération du document (18 novembre 2026) ; ce document ne prétend pas qu'une remise a eu lieu.*", "",
                             "**Contenu :** présentation du sujet, jeux de données sélectionnés et décrits, préparation des données (nettoyage, valeurs manquantes, transformations), analyse exploratoire, première partie du rapport. "
                             "**Preuves exécutables :** notebooks 01 à 05 (`notebooks/`).", ""], toc=True),
    "livrable_2/Livrable_2_Modeles_et_Comparaison": dict(
        title="Livrable 2 — Modèles supervisés, évaluation et étude comparative", subtitle="Prévision du risque de retard des vols et des trains", nums=[10, 11, 12, 13],
        extra=COVER_BLOCK + ["**Livrable 2** — date limite : lundi 23 novembre 2026.", "",
                             "**Contenu :** méthodologie d'apprentissage, sept algorithmes, hyperparamètres, métriques, comparaison, analyse du sur- et du sous-apprentissage, sélection et justification des modèles finaux. "
                             "**Preuves exécutables :** notebooks 06 à 09. **Rappel des données :** vols 2022/2023/2024 (MFDD / BTS + météo), trains 2023/2024/janv.-août 2025 (Rijden de Treinen) — voir le livrable 1.", ""], toc=True),
    "livrable_3/Livrable_3_Application_et_Validation": dict(
        title="Livrable 3 — Application de prédiction, tests et rapport mis à jour", subtitle="Prévision du risque de retard des vols et des trains", nums=[14, 15, 16, 17, 18],
        extra=COVER_BLOCK + ["**Livrable 3** — date limite : lundi 30 novembre 2026.", "",
                             "**Contenu :** modèles enregistrés (`models/`), application interactive `ipywidgets`, exemples de prédiction, tests de l'application, difficultés, limites, conclusion. "
                             "Le **rapport complet mis à jour** est `reports/final_report/`. **Code source, données et instructions d'exécution :** voir le `README.md` et le guide Blackboard (`docs/`).", ""], toc=True),
}


def build():
    secs = sections()
    for rel, cfg in REPORTS.items():
        if rel.startswith("livrable_1/"):
            continue
        out_dir = ROOT / "reports" / Path(rel).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        base = ROOT / "reports" / rel
        body = "\n\n".join(secs[n] for n in cfg["nums"] if n in secs)
        text = cover(cfg["title"], cfg["subtitle"], cfg["extra"]) + fill(body)
        if rel.startswith("livrable_3"):
            text += "\n\n# Annexe — Instructions d'exécution (Windows 11)\n\n```bat\nconda env create -f environment.yml\nconda activate transport-delay\njupyter notebook\n```\n\n" \
                    "Ouvrir `notebooks/10_Prediction_Application.ipynb`, *Kernel → Restart & Run All*. Ordre d'exécution complet 00 → 11 et dépannage : `README.md`.\n"
        md = base.with_suffix(".md")
        md.write_text(text, encoding="utf-8")
        docx = base.with_suffix(".docx")
        cmd = [PANDOC, str(md), "-o", str(docx), "--from=markdown+pipe_tables+raw_attribute+implicit_figures", f"--resource-path={ROOT}", "--toc" if cfg["toc"] else "--standalone", "--toc-depth=2"]
        if not cfg["toc"]:
            cmd.remove("--toc-depth=2")
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        r.check_returncode()
        print("OK", rel)


if __name__ == "__main__":
    build()
