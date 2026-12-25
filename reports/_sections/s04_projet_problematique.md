# 4. Présentation du projet

## 4.1 Contexte académique

| | |
|---|---|
| **Module** | Techniques de prévision |
| **Parcours / niveau** | Licence Big Data & Data Analysis, 3ᵉ année, semestre S1 |
| **Sujet** | Sujet 1 : *prévision de risque de retards pour les trains et les avions* |
| **Organisation** | Projet de groupe de **6 étudiants**, réalisé en trois livrables puis présenté oralement |
| **Environnement** | Anaconda, Jupyter Notebook, Python — sans service payant, sans GPU, sans serveur web |
| **Dépôt** | Espace de soumission Blackboard (rapport, dataset, code source) |

Les documents de référence présentent une divergence : la *fiche projet* mentionne un travail individuel, alors que le *devoir surveillé* précise un groupe de six étudiants. Le projet suit la consigne **groupe de 6** (précision du demandeur) et conserve toutes les autres exigences. Les livrables suivent le calendrier ci-dessous.

| Livrable | Contenu | Date limite |
|---|---|---|
| 1 | Présentation du sujet, préparation et analyse des données | lundi 16 novembre 2026 |
| 2 | Modèles supervisés, évaluation, étude comparative | lundi 23 novembre 2026 |
| 3 | Application fonctionnelle de prédiction (+ rapport final, code, données) | lundi 30 novembre 2026 |
| Soutenance | Présentation orale et démonstration | samedi 5 décembre 2026 |

## 4.2 Organisation du travail dans Anaconda et Jupyter

Tout le travail d'analyse, de prétraitement, d'entraînement et d'évaluation est réalisé dans **douze notebooks Jupyter** (`.ipynb`) contenant du code Python exécutable, des explications en Markdown, des graphiques et des conclusions. Les fonctions réutilisables (prétraitement, entraînement, inférence) sont regroupées dans de petits modules `.py` du dossier `src/` importés par les notebooks, afin d'éviter la duplication de code tout en gardant le flux compréhensible depuis Jupyter. L'environnement est décrit par un fichier `environment.yml` (Python 3.13, pandas, NumPy, scikit-learn 1.7, Matplotlib, Seaborn, SciPy, Joblib, IPython, ipywidgets, pyarrow, pytest) et les notebooks sont lancés par Anaconda Navigator ou Anaconda Prompt (`jupyter notebook`). Toutes les expériences utilisent la graine aléatoire 42 et des chemins **relatifs**.

| Notebooks | Étape |
|---|---|
| 00 | Vue d'ensemble et état du projet |
| 01 | Collecte et sélection des données |
| 02 – 03 | Prétraitement des vols / des trains |
| 04 – 05 | Analyse exploratoire des vols / des trains |
| 06 – 07 | Entraînement et évaluation de sept algorithmes (vols / trains) |
| 08 | Comparaison des modèles |
| 09 | Sélection des modèles finaux et sauvegarde (`models/*.joblib`) |
| 10 | Application interactive de prédiction (`ipywidgets`) |
| 11 | Validation finale (tests, reproductibilité) |

## 4.3 Répartition proposée des rôles

La répartition suivante est une **proposition** d'organisation ; elle n'affirme aucune contribution réalisée. Chaque étudiant doit comprendre l'ensemble du projet.

| Membre | Responsabilité | Notebooks / fichiers |
|---|---|---|
| 1 | Acquisition et documentation des données | 01, `data/metadata/` |
| 2 | Prétraitement et ingénierie des variables | 02, 03, `src/preprocessing/` |
| 3 | Analyse exploratoire et visualisations | 04, 05 |
| 4 | Expériences d'apprentissage supervisé | 06, 07, `src/training/` |
| 5 | Évaluation et analyse comparative | 08, 09 |
| 6 | Application Jupyter et intégration | 10, 11, `src/utils/inference.py`, `tests/` |

# 5. Problématique et objectifs

## 5.1 Problématique

> **Peut-on estimer, avant le départ, la probabilité qu'un vol ou un train arrive avec un retard significatif, à partir des seules informations connues à ce moment-là (horaire, lieu, calendrier, météo prévue) ?**

Cette formulation impose deux contraintes méthodologiques. D'abord, le **moment de la prédiction** : toute variable mesurée pendant ou après le trajet (retard au départ, temps de roulage, retards des arrêts précédents) est interdite comme prédicteur. Ensuite, l'**évaluation tournée vers le futur** : un modèle prédit des trajets postérieurs à ceux de son entraînement.

## 5.2 Définition de la variable cible `class`

Le devoir surveillé impose de prédire une variable cible nommée `class`. Elle est binaire :

| Mode | `class = 1` | `class = 0` | Justification du seuil |
|---|---|---|---|
| Vols | retard à l'arrivée **≥ 15 minutes** | retard < 15 min ou avance | seuil de référence du *Bureau of Transportation Statistics* américain (colonne `ARR_DEL15`) ; prévalence ≈ 21 % |
| Trains | retard à l'arrivée à l'arrêt **≥ 5 minutes** | retard < 5 min | retard perceptible par le voyageur ; à 15 min la classe positive serait trop rare (< 1 %), à 3 min on mélangerait des écarts quasi imperceptibles ; prévalence ≈ 5 % |

Les seuils sont volontairement **différents** : les ordres de grandeur des retards diffèrent entre aviation et chemin de fer. Une analyse de sensibilité (notebook 05) montre que les conclusions qualitatives sur les trains ne dépendent pas du seuil.

## 5.3 Objectifs

1. Constituer deux jeux de données **réels** à partir de la liste de sources imposée et justifier leur choix.
2. Préparer les données (nettoyage, valeurs manquantes, anomalies, variables) **sans fuite de cible**.
3. Analyser les données et en tirer des implications pour la modélisation.
4. Entraîner et **comparer sept algorithmes** de classification avec une validation **chronologique**.
5. Choisir **séparément** un modèle final pour les vols et pour les trains sur la base d'une analyse rigoureuse.
6. Déployer ces modèles dans une **application interactive** Jupyter.
7. Valider l'ensemble par des **tests exécutés** et documenter la reproductibilité.
