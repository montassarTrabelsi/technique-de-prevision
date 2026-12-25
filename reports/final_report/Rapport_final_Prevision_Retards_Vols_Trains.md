---
title: "Prédiction du risque de retard des vols et des trains par apprentissage supervisé"
subtitle: "Rapport final"
author: "Équipe projet — groupe de 6 étudiants (noms à compléter)"
date: "Novembre 2026"
lang: fr-FR
toc-title: "Table des matières"
abstract-title: "Informations générales"
abstract: |
  **Module :** Techniques de prévision — Licence Big Data & Data Analysis, 3ᵉ année, semestre S1
  
  **Projet :** Prévision du risque de retard des vols et des trains par apprentissage supervisé
  
  **Environnement :** Anaconda · Jupyter Notebook · Python
  
  **Date de soutenance :** samedi 5 décembre 2026 · **Dépôt Blackboard :** lundi 30 novembre 2026
  
  *Document généré à partir des résultats exécutés du projet ; la remise sur Blackboard doit être effectuée par l'équipe.*
  
---

# 2. Résumé

Ce projet développe, de bout en bout, une démarche de **prévision du risque de retard** pour deux modes de transport — **les vols** (États-Unis) et **les trains** (réseau néerlandais) — par apprentissage supervisé, dans l'environnement **Anaconda / Jupyter Notebook**. Parmi les 35 sources d'une liste imposée, deux jeux de données réels et individuels (un vol ou un arrêt de train par ligne) ont été retenus après une sélection argumentée : les fichiers annuels *MFDD / BTS + météo* (vols 2022-2024) et les données ouvertes *Rijden de Treinen* (trains 2023 à août 2025). La variable cible `class` indique un retard significatif à l'arrivée (≥ 15 min pour un vol, ≥ 5 min pour un arrêt de train). Pour éviter toute **fuite de cible**, seules les informations connues avant le départ servent de prédicteurs. Sept algorithmes (classifieur de référence, régression logistique, arbre, k plus proches voisins, forêt aléatoire, SVM, gradient boosting) sont réglés par validation croisée **temporelle** et comparés sur des périodes **futures** (validation, puis test). Les deux applications du livrable utilisent un gradient boosting v3 pour les vols et une forêt aléatoire v3 calibrée pour les trains. Sur leurs tests historiques, la PR-AUC vaut 0,341 pour les vols (prévalence 0,209) et 0,139 pour les trains (prévalence 0,043). Le notebook Jupyter a été exécuté et vérifié dans la copie du livrable, dont la suite de 83 tests compte 68 réussites et 15 tests ignorés en l'absence des fichiers bruts.

**Mots-clés :** prévision de retards, classification déséquilibrée, validation chronologique, fuite de cible, forêt aléatoire, gradient boosting, calibration, Jupyter, ipywidgets.


# 3. Introduction générale

Les retards des avions et des trains pénalisent les voyageurs (correspondances manquées, perte de temps) et les opérateurs (coûts, ponctualité contractuelle). Disposer d'une **estimation du risque** avant le départ permet de prévoir une marge, de choisir un autre itinéraire ou d'allouer des ressources de rattrapage. Ce risque dépend d'effets récurrents — heure de la journée, saison, compagnie ou ligne, météo — que l'apprentissage statistique peut exploiter, et d'événements imprévisibles qu'il ne peut pas anticiper. L'enjeu n'est donc pas d'afficher le meilleur score possible, mais de construire une démarche **rigoureuse, reproductible et honnête** : données réelles, validation tournée vers le futur, absence de fuite, comparaison argumentée des modèles et déploiement d'une application réellement utilisable.

Le rapport suit le déroulement du projet : présentation (§4) et problématique (§5), jeux de données (§6), analyse exploratoire (§7), nettoyage (§8) et variables (§9), méthodologie (§10), algorithmes (§11), évaluation et comparaison (§12), sélection des modèles finaux (§13), application (§14), tests (§15), difficultés (§16), limites et perspectives (§17), conclusion (§18).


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


# 6. Présentation des datasets

## 6.1 Les sources imposées et leur acquisition

La liste `sources_retards_vol_train.pdf` comporte **35 entrées** : 25 pour les vols (données de trafic, jeux Kaggle, dépôts GitHub, portails ouverts, API) et 10 pour les trains. Un script Python reproductible (`download_all.py`) a téléchargé toutes les sources **accessibles** (≈ 77 Go) avec reprise sur erreur, limitation de débit, vérification de taille et empreinte **SHA-256** de chaque fichier, sans jamais modifier les fichiers bruts ni créer de données artificielles. Chaque entrée a reçu un statut :

![Statut de téléchargement des 35 entrées de la liste (vols / trains).](results/figures/collection_download_status.png){width=70%}

| Statut | Nombre | Entrées concernées |
|---|---|---|
| Téléchargé et vérifié | 27 | jeux Kaggle, dépôts GitHub, Mendeley, DuckDB, SNCF, TransportData.be, DatabaseSample… |
| Partiellement téléchargé | 2 | EUROCONTROL (108 fichiers sur 167 : 59 liens du site renvoient *HTTP 404*), Infrabel (6 mois les plus récents sur 154 : ≈ 45 Go au total) |
| Accès restreint | 5 | ACI (publication payante), Databricks Marketplace, Maven Analytics (compte), AirLabs (clé d'API), Row Zero (compte) |
| Échec | 1 | FRA / Amtrak : accès automatisé refusé (*HTTP 403*) ; contournement volontairement non tenté |

Les sources à accès restreint n'ont pas été contournées : aucune clé n'a été inventée, aucun formulaire n'a été rempli au nom de l'utilisateur.

## 6.2 Critères de sélection

Le projet nécessite, pour chaque mode, un jeu **réel**, au niveau du **trajet** (pas agrégé), avec une cible de retard exploitable et assez d'**historique** pour une validation chronologique. Les critères appliqués sont : authenticité et fiabilité de la source, granularité (un vol / un arrêt par ligne), présence de la cible (retard en minutes, annulations), historique et couverture temporelle, qualité des variables (connues avant le départ, peu de valeurs manquantes), taille (sans choisir le plus gros par principe) et accès / licence.

## 6.3 Décisions : acceptés, secondaires, rejetés

Les 35 entrées ont chacune une décision documentée (`data/metadata/dataset_selection.csv`, notebook 01). Le tableau en annexe A donne la liste complète ; les points saillants sont :

| Décision | Entrées | Motif principal |
|---|---|---|
| **Acceptés (2)** | F07 *MFDD / Aeolus* (vols) ; T09 *Dutch railway* (trains) | seuls jeux réels, individuels, multi-années (9 ans / 7 ans) avec cible de retard |
| Secondaires, non entraînés (2) | F22 (Mendeley, 5,6 M vols, une seule année, nombreuses colonnes post-événement) ; T05 (Infrabel, 6 mois seulement) | piste d'extension |
| Rejetés (23) | par exemple F02 (2013 seulement), F09 (un seul mois), F10 (fichier tronqué), F13/F18/T01/T04/T06/T10 (données agrégées), T08 (données **synthétiques**), T02 (profil synthétique non vérifiable) | mono-annuels, tronqués, agrégés, synthétiques ou mal étiquetés |
| Non évaluables / sans données | accès restreints, notebooks, dépôts de code | pas de fichier exploitable |

**Constat important — « Railway Delay Dataset » (T03) n'est pas un jeu ferroviaire.** Le fichier Kaggle de 189 Mo est en réalité le jeu des **vols américains de 2015** (codes de compagnies aériennes, immatriculations d'avions comme `N407AS`, trajets ANC→SEA) dont les colonnes ont été renommées « TRAIN_* ». Le rejeter évite d'entraîner un « modèle ferroviaire » sur des vols. La preuve (extrait des premières lignes) figure dans le notebook 01 et dans `data/metadata/`.

## 6.4 Dataset retenu pour les vols : MFDD / Aeolus (BTS + météo)

| | |
|---|---|
| **Fournisseur** | Kaggle `flnny123/mfddmulti-modal-flight-delay-dataset` — « Aeolus : A Multi-structural Flight Delay Dataset » (NeurIPS 2025, *Datasets & Benchmarks*) |
| **Origine des vols** | *Bureau of Transportation Statistics* (États-Unis), vols intérieurs |
| **Fichiers utilisés** | `Aeolus/Flight_Tab/flight_with_weather_{2022, 2023, 2024}.csv` (1,7 à 1,8 Go chacun ; ≈ 6 à 7 millions de vols par an) |
| **Couverture disponible** | 2016 – 2024 (≈ 54,7 millions de vols), 34 colonnes |
| **Contenu** | identifiants, horaires programmés et réels, retards, temps de roulage, durée, observations météo horaires à l'origine et à la destination, coordonnées des aéroports |
| **Licence** | Apache 2.0 (déclarée sur Kaggle) |
| **Qualité** | annulations déjà retirées par le fournisseur ; aucun doublon ; météo manquante pour ≈ 0,01 % des lignes |

Le fournisseur documente une tâche de prédiction du retard à l'arrivée dont les variables explicatives se limitent à l'horaire **programmé**, aux coordonnées et à la météo : c'est exactement la logique anti-fuite adoptée ici (notebook 01, section 7).

**Dictionnaire de données (variables du modèle).**

| Variable | Type | Description | Source |
|---|---|---|---|
| carrier | catégorielle | Compagnie exploitante (code IATA) | OP_CARRIER |
| dep_period | catégorielle | Tranche de la journée de départ programmé (nuit/matin/après-midi/soir) | CRS_DEP_TIME |
| origin | catégorielle (cardinalité élevée) | Aéroport de départ | ORIGIN |
| dest | catégorielle (cardinalité élevée) | Aéroport d'arrivée | DEST |
| route | catégorielle (cardinalité élevée) | Route ORIGIN-DEST | ORIGIN, DEST |
| month | numérique | Mois du vol (1-12) | CRS_DEP_TIME |
| day_of_week | numérique | Jour de la semaine (0 = lundi) | CRS_DEP_TIME |
| day_of_month | numérique | Jour du mois | CRS_DEP_TIME |
| is_weekend | binaire | 1 si samedi/dimanche | CRS_DEP_TIME |
| dep_hour | numérique | Heure programmée de départ (0-23) | CRS_DEP_TIME |
| dep_time_h | numérique | Heure programmée en heures décimales | CRS_DEP_TIME |
| sched_elapsed_min | numérique | Durée de vol programmée (min) | CRS_ELAPSED_TIME |
| distance_km | numérique | Distance orthodromique origine-destination (km) | coordonnées lat/lon |
| holiday_dist_days | numérique | Jours jusqu'au jour férié fédéral américain le plus proche (plafonné à 7) | FL_DATE |
| o_temp | numérique | Température horaire observée à l'origine (°C) | O_TEMP |
| o_prcp | numérique | Précipitations de l'heure à l'origine (mm) | O_PRCP |
| o_wspd | numérique | Vitesse horaire du vent à l'origine (km/h) | O_WSPD |
| d_temp | numérique | Température horaire observée à la destination (°C) | D_TEMP |
| d_prcp | numérique | Précipitations de l'heure à la destination (mm) | D_PRCP |
| d_wspd | numérique | Vitesse horaire du vent à la destination (km/h) | D_WSPD |
| class | cible binaire | 1 si ARR_DELAY ≥ 15 min, 0 sinon | ARR_DELAY (uniquement pour construire la cible) |

## 6.5 Dataset retenu pour les trains : données ouvertes Rijden de Treinen (miroir DuckDB)

| | |
|---|---|
| **Fournisseur** | *Rijden de Treinen* (<https://www.rijdendetreinen.nl/en/open-data/>), miroir `blobs.duckdb.org/nl-railway/railway-services-80-months.zip` |
| **Contenu** | une ligne = un **arrêt** d'un **service** (circulation) du réseau néerlandais : horaires programmés, retards en minutes, annulations, type de service, opérateur |
| **Fichiers utilisés** | `services-2023.csv`, `services-2024.csv` (≈ 3 Go chacun), `services-2025-01…08.csv` |
| **Couverture disponible** | 2019 – août 2025 (≈ 144,7 millions de lignes), 17 colonnes |
| **Licence** | attribution à *Rijden de Treinen* ; CC0 ou CC BY selon le jeu (voir le site) |
| **Limite** | **aucune donnée météo** dans la source |

**Dictionnaire de données (variables du modèle).**

| Variable | Type | Description | Source |
|---|---|---|---|
| service_type | catégorielle | Type de service (Intercity, Sprinter, Stoptrein…) | service_type |
| company | catégorielle | Opérateur (NS, Arriva, Blauwnet…) | company |
| station_code | catégorielle (cardinalité élevée) | Code de la gare de l'arrêt | station_code |
| train_number | catégorielle (cardinalité élevée) | Numéro de train (identifie une relation) | train_number |
| month | numérique | Mois | date |
| weekday | numérique | Jour de la semaine (0 = lundi) | date |
| is_weekend | binaire | 1 si samedi/dimanche | date |
| sched_hour | numérique | Heure locale programmée d'arrivée | arrival_time |
| sched_time_h | numérique | Heure programmée en heures décimales | arrival_time |
| rush_hour | binaire | 1 si jour ouvré et 7-9 h ou 16-18 h | date + arrival_time |
| stop_index | numérique | Rang de l'arrêt dans la course (0 = premier) | ordre des arrêts de l'horaire |
| n_stops | numérique | Nombre d'arrêts de la course | ordre des arrêts de l'horaire |
| stop_frac | numérique | Position relative de l'arrêt (0 → 1) | stop_index / n_stops |
| holiday_dist_days | numérique | Jours jusqu'au jour férié néerlandais le plus proche (plafonné à 7) | date (calcul calendaire) |
| class | cible binaire | 1 si arrival_delay ≥ 5 min | arrival_delay (uniquement pour la cible) |

## 6.6 Échantillonnage et découpage chronologique

Les fichiers annuels étant volumineux, des **échantillons** sont tirés (graine 42) : pour les vols, un échantillon aléatoire uniforme par année ; pour les trains, 2 % des **services entiers** (tous les arrêts d'un même service restent ensemble). Le découpage est **chronologique** :

| Mode | Entraînement | Validation | Test | Lignes (entr. / val. / test) | Prévalence `class = 1` |
|---|---|---|---|---|---|
| Vols | 2022 (8 % des vols) | 2023 (3 %) | 2024 (3 %) | 513 071 / 199 364 / 188 545 | 21,0 % / 20,6 % / 20,9 % |
| Trains | 2023 (2 % des services) | 2024 (2 %) | janv.-août 2025 (2 %) | 336 679 / 353 206 / 233 855 | 5,5 % / 5,8 % / 4,3 % |

Aucun vol ni service n'apparaît dans deux jeux (vérifié par le notebook et les tests). Les fichiers bruts originaux sont conservés **inchangés** dans `data/raw/` ; leur intégrité est vérifiée par SHA-256 (notebook 01, section 8).


# 7. Analyse exploratoire des données

L'analyse (notebooks 04 et 05) est menée sur le jeu d'**entraînement** uniquement ; validation et test servent seulement à comparer les distributions. Chaque graphique est interprété dans le notebook ; les enseignements principaux sont repris ici.

## 7.1 Vols : déséquilibre et effets calendaires

Environ **21 %** des vols arrivent avec ≥ 15 min de retard dans les trois jeux (20,97 % / 20,56 % / 20,95 %) : la proportion est **stable dans le temps**, mais la classe positive est minoritaire. Un modèle qui prédirait toujours « à l'heure » aurait ≈ 79 % d'*accuracy* sans aucune utilité.

![Distribution du retard à l'arrivée et répartition de la cible `class` (vols, train).](results/figures/flight_target_distribution.png){width=90%}

![Taux de retard des vols par jour de la semaine, par mois et par heure programmée de départ.](results/figures/flight_eda_calendar.png){width=100%}

L'**heure programmée** est l'effet le plus net : le taux monte presque continûment de **8 % à 5 h** à près de **30 % entre 19 h et 21 h** (effet de propagation des retards au fil de la journée). Les tranches « soir » (28,8 %) et « après-midi » (24,0 %) sont environ deux fois plus exposées que « matin » (14,5 %) et « nuit » (9,7 %). Mardi (17,5 %) et mercredi (18,3 %) sont les jours les plus fiables, vendredi (24,4 %) et dimanche (22,6 %) les plus exposés. Les mois de **décembre (26,5 %)** et de l'été (juin 23,9 %, juillet 23,6 %) sont les plus touchés, septembre-octobre (≈ 16 %) les moins.

![Taux de retard quotidien des vols (échantillons 2022-2024) : saisonnalité et pics ponctuels.](results/figures/flight_eda_time_series.png){width=100%}

Les journées les plus mauvaises de 2022 se situent entre le 22 et le 26 décembre (jusqu'à 61 % de vols en retard), période qui coïncide avec une perturbation météorologique majeure aux États-Unis (rapprochement de calendrier, non vérifié par une variable des données). Un modèle ne disposant que de variables structurelles ne peut pas anticiper de tels événements.

## 7.2 Vols : compagnies, aéroports, routes et météo

![Taux de retard par compagnie, aéroport de départ et route.](results/figures/flight_eda_carrier_airport_route.png){width=100%}

Les écarts entre entités sont importants : de **16 % (9E, DL) à 33,8 % (G4)** selon la compagnie, de **14,8 % (PDX) à 30,8 % (MDW)** selon l'aéroport de départ. La forte cardinalité (316 aéroports, 5 870 routes, ≈ 87 vols par route en moyenne) justifie un encodage par *target encoding* à validation croisée plutôt qu'un *one-hot* géant.

![Taux de retard selon la distance, les précipitations, le vent, la température et la proximité d'un jour férié.](results/figures/flight_eda_distance_weather_holiday.png){width=100%}

La **météo** est discriminante : ≈ 20 % sans précipitation contre ≈ 31 % dès qu'il pleut ou neige un peu (36 % au-delà de 5 mm) ; le taux croît avec le vent (17,8 % sous 8 km/h → 26,7 % au-delà de 24 km/h) et suit une **courbe en U** pour la température (froid ≤ −5 °C : 27,8 % ; chaleur ≥ 25 °C : 27,4 % ; creux à 5-15 °C : 17,5 %). Aucune corrélation linéaire ne dépasse 0,16 avec la cible ; plusieurs effets sont non linéaires, ce qui laisse prévoir un avantage des modèles à base d'arbres.

## 7.3 Trains : déséquilibre et saisonnalité

Seuls **5,5 %** des arrêts (train), 5,8 % (validation) et **4,3 %** (test) arrivent avec ≥ 5 min de retard : le déséquilibre est beaucoup plus fort que pour les vols. L'*accuracy* d'un modèle qui annoncerait toujours « à l'heure » serait ≈ 94,5 %.

![Retard à l'arrivée et répartition de la cible `class` (trains, train).](results/figures/train_target_distribution.png){width=90%}

![Taux de retard des trains par jour, mois et heure programmée d'arrivée.](results/figures/train_eda_calendar.png){width=100%}

![Taux de retard quotidien des trains (2023 – août 2025).](results/figures/train_eda_time_series.png){width=100%}

La saisonnalité diffère de celle des avions : taux bas de janvier à août (≈ 4-5 %), puis montée en **septembre-octobre (≈ 6 %)** et pic en **novembre (≈ 10,8 % en 2023)**. Certains jours exceptionnels dominent un mois (le 2 novembre 2023 : 28,8 % d'arrêts en retard). Le jeu de **test** (janvier-août 2025) ne contient pas la saison la plus à risque : sa prévalence (4,3 %) est donc naturellement plus basse, ce qui affecte l'interprétation des scores.

## 7.4 Trains : services, opérateurs, gares et position de l'arrêt

![Taux de retard par type de service, opérateur et gare.](results/figures/train_eda_service_company_station.png){width=100%}

Le **type de service** est très discriminant : Intercity direct (19,7 %) > Sneltrein (10,1 %) > Intercity (7,8 %) > Sprinter (4,5 %) > Stoptrein (3,6 %). Même hiérarchie pour les opérateurs (NS International et VIAS ≈ 24 % contre NS 5,6 %). Les gares vont de 1,2 % (Zuidbroek) à 11,7 % (Breda) ; les pires sont de gros nœuds (Amsterdam Centraal, Rotterdam Centraal, Eindhoven Centraal, Roosendaal).

![Taux de retard selon la position de l'arrêt dans la course, les heures de pointe et la proximité d'un jour férié.](results/figures/train_eda_position_rush_holiday.png){width=100%}

La **position de l'arrêt** compte : le taux passe de ≈ 3,6 % sur les premiers arrêts à ≈ 6,3-6,5 % sur les derniers (les retards s'accumulent). Les heures de pointe et la distance au jour férié ne dégagent pas de tendance nette. Aucune variable numérique n'a de corrélation supérieure à 0,06 avec la cible : l'information utile est surtout portée par les variables **catégorielles** (type de service, opérateur, gare, numéro de train), et le signal est faible.

## 7.5 Synthèse et implications pour la modélisation

1. **Déséquilibre** (≈ 21 % pour les vols, ≈ 5 % pour les trains) : métriques adaptées (PR-AUC, F1, rappel / précision), poids de classes et choix d'un seuil de décision sur la validation.
2. **Effets forts et connus à l'avance** : heure, jour, mois, compagnie, aéroport, météo (vols) ; type de service, opérateur, gare, position de l'arrêt (trains).
3. **Effets non linéaires et interactions** : avantage attendu des arbres, forêts et boosting.
4. **Forte cardinalité** : *target encoding* avec validation croisée interne, ajusté sur le train seulement.
5. **Événements exceptionnels** et **dérive** de prévalence : validation strictement chronologique.
6. **Signal faible** pour les trains : performances attendues modestes.


# 8. Nettoyage et prétraitement

## 8.1 Principe : ne jamais modifier le brut, journaliser chaque décision

Les fichiers de `data/raw/` ne sont jamais modifiés. Les notebooks 02 et 03 lisent un échantillon, nettoient une **copie en mémoire** et écrivent des tables propres dans `data/processed/` (format Parquet). Chaque opération est comptabilisée dans un journal (`*_cleaning_log.json`).

## 8.2 Nettoyage des données de vols

| Opération | Entraînement | Validation | Test |
|---|---|---|---|
| Lignes en entrée | 513 073 | 199 364 | 188 545 |
| duplicates removed | 0 | 0 | 0 |
| dropped missing core fields (cancelled/diverted or unparsable) | 0 | 0 | 0 |
| dropped invalid scheduled duration | 2 | 0 | 0 |
| weather values set to NaN | 0 | 0 | 0 |
| Lignes après nettoyage | 513 071 | 199 364 | 188 545 |

Le fichier source est très propre : **aucun doublon**, **aucun vol annulé ou dérouté** (déjà retirés par le fournisseur), **aucune valeur de retard manquante**. Seules deux lignes de l'échantillon d'entraînement présentent une durée programmée négative ou nulle et sont retirées ; la météo n'est manquante que pour ≈ 0,01 % des lignes (45 lignes sur 513 073) et sera **imputée par la médiane du jeu d'entraînement** (dans le pipeline, donc sans fuite). Les retards extrêmes (jusqu'à plusieurs dizaines d'heures) sont des observations réelles : ils sont conservés (ils ne perturbent pas une cible binaire).

## 8.3 Nettoyage des données de trains

| Opération | Entraînement | Validation | Test |
|---|---|---|---|
| Lignes en entrée | 424 555 | 437 213 | 295 086 |
| duplicate stops removed | 0 | 0 | 0 |
| rows of cancelled services removed | 14 842 | 7 213 | 6 406 |
| cancelled arrivals removed | 11 689 | 11 352 | 10 602 |
| rows without arrival info removed (first stops, missing) | 44 644 | 47 561 | 31 778 |
| extreme arrival delays removed (<-30 or >600 min) | 0 | 14 | 5 |
| service type labels before | 22 | 19 | 17 |
| service type labels after | 18 | 19 | 17 |
| non rail replacement services removed (bus / tram / metro ipv trein) | 9 595 | 10 566 | 7 506 |
| rows of operators without measured delays removed (DB) | 7 106 | 7 301 | 4 934 |
| Lignes après nettoyage | 336 679 | 353 206 | 233 855 |

Plusieurs **anomalies** ont été détectées et traitées explicitement :

* **Arrêts sans arrivée** (≈ 11 % des lignes) : ce sont surtout les premiers arrêts d'une course (pas d'arrivée) et des arrêts supprimés. Ce ne sont pas des « trous » à imputer : ils sont **retirés**, sans fabriquer de retard.
* **Services annulés** et arrivées annulées : filtrés (le retard n'existe pas) ; ces informations ne sont pas des prédicteurs (elles ne sont connues qu'au moment de l'annulation).
* **Graphies incohérentes de `service_type`** (`Stoptrein` / `stoptrein`, `Stopbus ipv trein` / `Stopbus i.p.v. trein`) : harmonisées (22 → 18 libellés).
* **Services de remplacement** (bus, tram, métro « ipv trein ») : retirés, ce ne sont pas des trains (retard quasi toujours nul).
* **Opérateur DB** : 100 % de ses arrivées ont un retard **exactement égal à 0** sur plus de 7 000 arrêts, alors que les autres opérateurs ont 56 à 78 % d'arrivées à retard nul. Il s'agit très probablement d'une **absence de mesure** plutôt que d'une ponctualité parfaite ; la règle d'exclusion a été fixée sur les données d'entraînement (sans regarder la validation ni le test).
* Les retards sont consignés en minutes entières, **jamais négatifs** (une arrivée en avance est notée 0).

## 8.4 Anomalies de sélection des sources (rappel)

Le jeu « Railway Delay Dataset » (T03) étant en réalité un jeu de vols américains, et le jeu « DatabaseSample » (T08) étant explicitement synthétique, ils ont été exclus (§6).

## 8.5 Cible, seuils et déséquilibre

La cible `class` est construite à partir du retard à l'arrivée (§5.2). Le **déséquilibre** (≈ 21 % / ≈ 5 %) est traité par (i) des métriques adaptées (PR-AUC, F1 de la classe retard, rappel, précision) ; (ii) des poids de classes pour la régression logistique, l'arbre, la forêt et le SVM ; (iii) le choix d'un **seuil de décision** sur la validation pour tous les modèles. Le ré-échantillonnage (SMOTE) n'a pas été jugé nécessaire : les poids de classes et le seuil suffisent, et il aurait compliqué les probabilités affichées.

## 8.6 Prévention de la fuite de cible (*data leakage*)

| Information | Connue avant le départ ? | Décision |
|---|---|---|
| Horaire **programmé** (date, heure, durée), compagnie / opérateur, lieux, calendrier | oui | prédicteur |
| Météo horaire (vols) | observations rétrospectives dans Aeolus, prévisions archivées pour le modèle livré | prédicteur (voir le contrôle §14.9) |
| Retard au départ, temps de roulage, heure réelle, durée réelle | **non** | exclu (`LEAKY_COLUMNS`) |
| Retard maximal de la course, retards d'arrêts précédents, annulations | **non** | exclu |

Un garde-fou `assert` vérifie à chaque exécution qu'aucune colonne post-événement n'est dans la liste des variables ; la suite de tests le contrôle aussi. Une **démonstration chiffrée** (notebook 11) montre l'effet de la fuite : en ajoutant une seule colonne postérieure au départ (`DEP_DELAY`), la ROC-AUC d'un petit modèle de vols passe de 0,65 à 0,93, un « gain » inutilisable avant le départ.

## 8.7 Gestion des valeurs manquantes et des valeurs aberrantes

Les valeurs manquantes résiduelles (météo) et toute valeur physiquement impossible (température hors de [−60 ; 60] °C, précipitations négatives…) sont mises à `NaN` puis imputées par la **médiane du jeu d'entraînement** à l'intérieur du pipeline. Aucune valeur n'est imputée avec des statistiques de validation ou de test.


# 9. Feature engineering

## 9.1 Variables construites

**Vols (20 variables)** : calendrier (`month`, `day_of_week`, `day_of_month`, `is_weekend`, `dep_hour`, `dep_time_h`, `dep_period`, `holiday_dist_days` = jours jusqu'au jour férié fédéral américain le plus proche), géographie (`distance_km` calculée par la formule de Haversine à partir des coordonnées, `origin`, `dest`, `route`), horaire (`sched_elapsed_min`), compagnie (`carrier`) et météo (`o_temp`, `o_prcp`, `o_wspd`, `d_temp`, `d_prcp`, `d_wspd`).

**Trains (14 variables)** : `service_type`, `company`, `station_code`, `train_number`, calendrier (`month`, `weekday`, `is_weekend`, `sched_hour`, `sched_time_h`, `rush_hour`, `holiday_dist_days` = jours jusqu'au jour férié néerlandais le plus proche, calculés par arithmétique calendaire, Pâques comprise) et position dans la course (`stop_index`, `n_stops`, `stop_frac`, issues de l'**horaire** donc connues à l'avance).

## 9.2 Pipeline de transformation (`ColumnTransformer`)

| Type de variable | Transformation | Ajustée sur |
|---|---|---|
| Catégorielles à faible cardinalité (`carrier`, `dep_period` ; `service_type`, `company`) | *one-hot* (catégories < 0,5 % regroupées, inconnues ignorées) | train |
| Catégorielles à forte cardinalité (`origin`, `dest`, `route` ; `station_code`, `train_number`) | ***target encoding*** lissé avec validation croisée interne (5 plis) | train |
| Numériques | imputation par la médiane puis standardisation | train |

Le **target encoding** remplace une catégorie par sa fréquence de retard observée (lissée vers la moyenne globale pour les catégories rares) ; l'ajustement par validation croisée interne évite que la cible d'une ligne participe à son propre encodage. Les catégories **jamais vues** reçoivent la moyenne globale. Le pipeline complet (prétraitement + modèle) est une unité unique (`sklearn.pipeline.Pipeline`) : il est ré-ajusté dans chaque pli de validation croisée et enregistré tel quel dans `models/*.joblib`, de sorte que l'**inférence** (application) applique exactement les mêmes transformations, sans rien ré-ajuster.

*Limite connue :* lorsqu'un modèle est évalué sur ses propres données d'entraînement, l'encodage cible utilise les encodages complets (non « cross-fittés ») : les scores d'entraînement sont alors **optimistes**. C'est pourquoi la comparaison honnête repose sur la validation croisée temporelle, la validation et le test (§12).


# 10. Méthodologie de Machine Learning

## 10.1 Protocole d'évaluation (identique pour tous les modèles)

1. **Découpage chronologique, sans mélange.** Vols : entraînement 2022, validation 2023, test 2024 ; trains : entraînement 2023, validation 2024, test janvier-août 2025. Le test imite une utilisation réelle (prédire des périodes **futures**).
2. **Hyperparamètres** : recherche aléatoire (`RandomizedSearchCV`) avec `TimeSeriesSplit` à 3 plis (chaque pli d'évaluation est **postérieur** à son pli d'apprentissage) sur un sous-échantillon chronologique de 120 000 lignes du jeu d'entraînement ; critère : **PR-AUC** (précision moyenne), adaptée aux classes déséquilibrées et indépendante du seuil.
3. **Prétraitement dans le pipeline** : imputation, mise à l'échelle et *target encoding* sont ré-ajustés sur les données d'entraînement de chaque pli : aucune fuite.
4. **Seuil de décision** : le seuil par défaut 0,5 est mal adapté à une classe rare. Chaque modèle est évalué (a) au seuil par défaut, (b) au **seuil maximisant le F1 de la classe retard sur la validation** ; ce seuil, fixé sur la validation, est appliqué **tel quel** au test.
5. **Jeu de test** : jamais utilisé pour choisir hyperparamètres, modèle ni seuil.
6. **Métriques** : accuracy, précision, rappel, F1 (classe retard), F1 macro, F1 pondéré, ROC-AUC, PR-AUC, matrice de confusion, temps d'entraînement et de prédiction. La PR-AUC d'un modèle sans pouvoir prédictif est égale à la **prévalence** (≈ 0,21 pour les vols, ≈ 0,058 pour les trains en validation).
7. **Sur-apprentissage** : comparaison des scores entraînement / validation / test et de la validation croisée temporelle ; **robustesse** : intervalles de confiance par *bootstrap* (200 rééchantillonnages).

Les modèles très coûteux sont entraînés sur des sous-échantillons **documentés** : k plus proches voisins (60 000 lignes, évalué sur 50 000), SVM (20 000 lignes, évalué sur 40 000) ; les autres utilisent toutes les données d'entraînement (513 071 lignes pour les vols, 336 679 pour les trains).

## 10.2 Mise en œuvre dans Jupyter

Les notebooks 06 (vols) et 07 (trains) appliquent ce protocole via `src/training/experiments.py` ; les résultats (JSON + scores) sont **mis en cache** dans `results/experiments/`, ce qui permet de relancer les notebooks 08 et 09 sans ré-entraîner. Les temps mesurés (PC à 16 threads, 31 Go de RAM) sont d'environ 6 min (vols) et 4,5 min (trains) pour l'ensemble des sept modèles.


# 11. Algorithmes implémentés

Pour chaque algorithme, les notebooks 06 et 07 détaillent le principe, la préparation, les hyperparamètres explorés, les résultats et leur interprétation. Résumé :

| Algorithme | Principe | Hyperparamètres explorés | Préparation / adaptation |
|---|---|---|---|
| **Dummy** (référence) | prédit la fréquence a priori de la classe positive | aucun | aucune ; fixe le plancher (PR-AUC = prévalence) |
| **Régression logistique** | modèle linéaire $P(y=1\mid x)=\sigma(w^\top x+b)$, pénalisation L2 | `C` ∈ [10⁻³ ; 10] (log-uniforme) | standardisation ; `class_weight='balanced'` |
| **Arbre de décision** | partitions récursives réduisant l'impureté de Gini | `max_depth` {4…14}, `min_samples_leaf` {20…500} | `class_weight='balanced'` |
| **k plus proches voisins** | vote des $k$ observations les plus proches (distance euclidienne) | `n_neighbors` {15, 31, 51, 101}, `weights` {uniform, distance} | standardisation obligatoire ; sous-échantillon de 60 000 lignes |
| **Forêt aléatoire** | 100 arbres sur échantillons *bootstrap*, sous-ensembles aléatoires de variables | `max_depth` {10, 14, 18}, `min_samples_leaf` {50, 100, 200}, `max_features` {sqrt, 0,5} | `class_weight='balanced_subsample'` |
| **SVM (noyau RBF)** | hyperplan de marge maximale dans l'espace du noyau gaussien | `C` {0,5 ; 1 ; 2}, `gamma` {scale, 0,02} | standardisation ; sous-échantillon de 20 000 lignes ; score = distance à la frontière |
| **Gradient Boosting** (`HistGradientBoosting`) | arbres peu profonds ajoutés séquentiellement pour corriger les erreurs (descente de gradient sur la *log-loss*) | `learning_rate` {0,05…0,2}, `max_leaf_nodes` {15, 31, 63}, `max_iter` {150, 250}, `l2_regularization`, `min_samples_leaf` | pas de poids de classes (probabilités calibrées) ; seuil réglé sur la validation |

**Hyperparamètres retenus** (validation croisée temporelle) :

| Modèle | Vols | Trains |
|---|---|---|
| Régression logistique | C = 0,8472 | C = 0,0042 |
| Arbre de décision | min_samples_leaf = 200, max_depth = 14 | min_samples_leaf = 200, max_depth = 8 |
| k plus proches voisins | weights = distance, n_neighbors = 101 | weights = distance, n_neighbors = 51 |
| Forêt aléatoire | min_samples_leaf = 50, max_features = sqrt, max_depth = 10 | min_samples_leaf = 50, max_features = sqrt, max_depth = 10 |
| SVM (RBF) | gamma = 0,0200, C = 0,5000 | gamma = 0,0200, C = 0,5000 |
| Gradient Boosting | min_samples_leaf = 50, max_leaf_nodes = 15, max_iter = 150, learning_rate = 0,0500, l2_regularization = 0,0000 | min_samples_leaf = 50, max_leaf_nodes = 15, max_iter = 150, learning_rate = 0,0500, l2_regularization = 0,0000 |


# 12. Évaluation et comparaison

## 12.1 Résultats sur la validation (seuil optimisé sur la validation)

**Vols (retard ≥ 15 min ; prévalence 0,206).**

| Modèle | Exactitude | Précision | Rappel | F1 | F1 macro | ROC-AUC | PR-AUC | Seuil | Entr. (s) | Prédic. (s/1000) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,794 | 0,000 | 0,000 | 0,000 | 0,443 | 0,500 | 0,206 | 0,500 | 0,2 | 0,0017 | 199 364 |
| Régression logistique | 0,593 | 0,281 | 0,630 | 0,389 | 0,542 | 0,643 | 0,314 | 0,497 | 5,2 | 0,0015 | 199 364 |
| Arbre de décision | 0,583 | 0,278 | 0,642 | 0,388 | 0,536 | 0,645 | 0,315 | 0,476 | 7,4 | 0,0015 | 199 364 |
| k plus proches voisins | 0,565 | 0,270 | 0,651 | 0,382 | 0,523 | 0,635 | 0,304 | 0,190 | 0,3 | 0,0566 | 50 000 |
| Forêt aléatoire | 0,621 | 0,297 | 0,616 | 0,400 | 0,561 | 0,662 | 0,338 | 0,498 | 16,9 | 0,0022 | 199 364 |
| SVM (RBF) | 0,599 | 0,288 | 0,643 | 0,398 | 0,549 | 0,654 | 0,322 | -0,064 | 23,1 | 1,1529 | 40 000 |
| Gradient Boosting | 0,630 | 0,302 | 0,613 | 0,405 | 0,568 | 0,669 | 0,342 | 0,205 | 5,8 | 0,0046 | 199 364 |

**Trains (retard ≥ 5 min ; prévalence 0,058).**

| Modèle | Exactitude | Précision | Rappel | F1 | F1 macro | ROC-AUC | PR-AUC | Seuil | Entr. (s) | Prédic. (s/1000) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,942 | 0,000 | 0,000 | 0,000 | 0,485 | 0,500 | 0,058 | 0,500 | 0,2 | 0,0013 | 353 206 |
| Régression logistique | 0,830 | 0,120 | 0,309 | 0,173 | 0,539 | 0,657 | 0,117 | 0,568 | 2,0 | 0,0013 | 353 206 |
| Arbre de décision | 0,873 | 0,133 | 0,220 | 0,166 | 0,548 | 0,636 | 0,106 | 0,736 | 2,5 | 0,0014 | 353 206 |
| k plus proches voisins | 0,838 | 0,112 | 0,267 | 0,158 | 0,534 | 0,622 | 0,101 | 0,094 | 0,2 | 0,0470 | 50 000 |
| Forêt aléatoire | 0,868 | 0,144 | 0,261 | 0,185 | 0,557 | 0,657 | 0,141 | 0,669 | 8,2 | 0,0021 | 353 206 |
| SVM (RBF) | 0,879 | 0,150 | 0,241 | 0,185 | 0,560 | 0,657 | 0,112 | 0,810 | 16,2 | 0,8250 | 40 000 |
| Gradient Boosting | 0,866 | 0,134 | 0,244 | 0,173 | 0,550 | 0,644 | 0,115 | 0,134 | 3,1 | 0,0039 | 353 206 |

## 12.2 Résultats sur le test (seuil de la validation appliqué tel quel)

**Vols (2024 ; prévalence 0,210).**

| Modèle | Exactitude | Précision | Rappel | F1 | F1 macro | ROC-AUC | PR-AUC | Seuil | Entr. (s) | Prédic. (s/1000) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,791 | 0,000 | 0,000 | 0,000 | 0,441 | 0,500 | 0,209 | 0,500 | 0,2 | 0,0017 | 188 545 |
| Régression logistique | 0,593 | 0,280 | 0,602 | 0,383 | 0,540 | 0,628 | 0,298 | 0,497 | 5,2 | 0,0015 | 188 545 |
| Arbre de décision | 0,584 | 0,280 | 0,625 | 0,386 | 0,536 | 0,637 | 0,309 | 0,476 | 7,4 | 0,0015 | 188 545 |
| k plus proches voisins | 0,564 | 0,277 | 0,657 | 0,389 | 0,525 | 0,636 | 0,310 | 0,190 | 0,3 | 0,0566 | 50 000 |
| Forêt aléatoire | 0,619 | 0,296 | 0,596 | 0,396 | 0,559 | 0,653 | 0,324 | 0,498 | 16,9 | 0,0022 | 188 545 |
| SVM (RBF) | 0,598 | 0,293 | 0,636 | 0,401 | 0,549 | 0,651 | 0,327 | -0,064 | 23,1 | 1,1529 | 40 000 |
| Gradient Boosting | 0,630 | 0,303 | 0,592 | 0,401 | 0,567 | 0,661 | 0,334 | 0,205 | 5,8 | 0,0046 | 188 545 |

**Trains (janvier-août 2025 ; prévalence 0,043).**

| Modèle | Exactitude | Précision | Rappel | F1 | F1 macro | ROC-AUC | PR-AUC | Seuil | Entr. (s) | Prédic. (s/1000) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,957 | 0,000 | 0,000 | 0,000 | 0,489 | 0,500 | 0,043 | 0,500 | 0,2 | 0,0013 | 233 855 |
| Régression logistique | 0,874 | 0,096 | 0,225 | 0,134 | 0,533 | 0,655 | 0,087 | 0,568 | 2,0 | 0,0013 | 233 855 |
| Arbre de décision | 0,911 | 0,111 | 0,148 | 0,127 | 0,540 | 0,629 | 0,078 | 0,736 | 2,5 | 0,0014 | 233 855 |
| k plus proches voisins | 0,892 | 0,094 | 0,175 | 0,123 | 0,532 | 0,615 | 0,074 | 0,094 | 0,2 | 0,0470 | 50 000 |
| Forêt aléatoire | 0,919 | 0,140 | 0,168 | 0,153 | 0,555 | 0,655 | 0,106 | 0,669 | 8,2 | 0,0021 | 233 855 |
| SVM (RBF) | 0,939 | 0,189 | 0,114 | 0,142 | 0,555 | 0,662 | 0,103 | 0,810 | 16,2 | 0,8250 | 40 000 |
| Gradient Boosting | 0,910 | 0,114 | 0,159 | 0,132 | 0,542 | 0,640 | 0,085 | 0,134 | 3,1 | 0,0039 | 233 855 |

*Remarque :* le SVM et le k-NN sont évalués sur 40 000 / 50 000 lignes (colonne `n`), les autres sur le jeu complet. Au seuil par défaut 0,5, plusieurs modèles non pondérés (boosting, k-NN) ne détectent presque aucun retard (rappel ≤ 0,05) et leur *accuracy* est celle du Dummy : le seuil optimisé est indispensable.

![Comparaison des métriques (PR-AUC, ROC-AUC, F1, F1 macro) sur la validation et le test.](results/figures/compare_metrics_bars.png){width=100%}

## 12.3 Analyse comparative

**Niveau de performance.** Tous les modèles réels dépassent nettement le hasard (vols : PR-AUC 0,30-0,34 contre une prévalence de 0,21, ROC-AUC 0,63-0,67 ; trains : PR-AUC 0,10-0,14 contre 0,058, ROC-AUC 0,62-0,66) mais restent **modestes**. Le F1 d'un classifieur qui prédirait « retard » pour tous les vols serait déjà de 0,34 (2p/(1+p)) ; les meilleurs modèles obtiennent 0,40. **Hiérarchie des vols :** boosting (0,342) > forêt (0,338) > SVM (0,322) ≈ arbre (0,316) ≈ régression logistique (0,314) > k-NN (0,304). **Hiérarchie des trains :** forêt (0,141) > régression logistique (0,117) ≈ boosting (0,115) ≈ SVM (0,112) > arbre (0,106) > k-NN (0,101).

![Matrices de confusion des sept modèles sur la validation (vols).](results/figures/compare_confusion_flight.png){width=100%}

![Matrices de confusion des sept modèles sur la validation (trains).](results/figures/compare_confusion_train.png){width=100%}

**Types d'erreurs.** Pour les vols, tous les modèles détectent 61-65 % des retards avec une précision de 27-30 % : **2,3 à 2,7 fausses alertes par retard détecté**. Pour les trains, le rappel est de 0,22-0,31 pour une précision de 0,11-0,15 : **5,7 à 7,3 fausses alertes par retard détecté**.

![Courbes ROC et précision-rappel (validation).](results/figures/compare_roc_pr_curves.png){width=100%}

Pour les vols, les courbes ROC sont presque superposées ; le boosting domine pour les rappels moyens et la forêt pour les rappels les plus faibles. Pour les trains, la **forêt aléatoire se détache nettement** aux faibles rappels (précision ≈ 0,6 pour un rappel proche de 0, ≈ 0,4 à 0,1 de rappel) : le modèle sait identifier un petit sous-ensemble d'arrêts à très haut risque, mais pas prédire l'ensemble des retards.

## 12.4 Coût de calcul et complexité

![Performance (PR-AUC de validation) en fonction du temps d'entraînement.](results/figures/compare_performance_vs_cost.png){width=100%}

Le boosting est entraîné en ≈ 6 s (vols) et 3 s (trains), la forêt en 17 s et 8 s, pour 0,002-0,005 s par 1 000 prédictions. Le **SVM** demande 16 à 23 s pour 20 000 lignes seulement et **0,8 à 1,2 s pour 1 000 prédictions** (200 à 250 fois le boosting) sans gain de performance ; le **k-NN** coûte 12 fois le boosting à l'inférence et est le moins performant. Sur ce problème, la complexité du boosting ou de la forêt est donc **rentable**, celle du SVM ne l'est pas.

## 12.5 Robustesse statistique (bootstrap)

![PR-AUC de validation avec intervalle de confiance à 95 % (bootstrap).](results/figures/compare_bootstrap_ci.png){width=100%}

Pour les vols, les intervalles du boosting [0,338 ; 0,346] et de la forêt [0,333 ; 0,343] **se chevauchent** : leur écart n'est pas séparable statistiquement ; les deux sont nettement au-dessus de la régression logistique et de l'arbre. Pour les trains, la forêt [0,138 ; 0,146] est **clairement au-dessus** des autres (le suivant, le SVM, atteint 0,122). *Réserve :* le bootstrap traite les lignes comme indépendantes alors que les vols d'un même jour ou les arrêts d'une même course sont corrélés ; les intervalles réels sont plus larges.

## 12.6 Sur-apprentissage, sous-apprentissage, généralisation

| Mode | Modèle | PR-AUC entr. | PR-AUC CV temp. | PR-AUC val. | PR-AUC test | Écart entr.-val. | Écart val.-test | ROC-AUC val. | ROC-AUC test |
|---|---|---|---|---|---|---|---|---|---|
| Vols | LogReg | 0,343 | 0,304 | 0,314 | 0,298 | 0,030 | 0,016 | 0,643 | 0,628 |
| Vols | Tree | 0,393 | 0,298 | 0,315 | 0,309 | 0,077 | 0,007 | 0,645 | 0,637 |
| Vols | KNN | 0,982 | 0,295 | 0,304 | 0,310 | 0,678 | -0,005 | 0,635 | 0,636 |
| Vols | RF | 0,398 | 0,333 | 0,338 | 0,324 | 0,060 | 0,014 | 0,662 | 0,653 |
| Vols | SVM | 0,380 | 0,310 | 0,322 | 0,327 | 0,058 | -0,005 | 0,654 | 0,651 |
| Vols | GB (HGB) | 0,415 | 0,343 | 0,342 | 0,334 | 0,073 | 0,008 | 0,669 | 0,661 |
| Trains | LogReg | 0,333 | 0,130 | 0,117 | 0,087 | 0,217 | 0,030 | 0,657 | 0,655 |
| Trains | Tree | 0,349 | 0,099 | 0,106 | 0,078 | 0,243 | 0,029 | 0,636 | 0,629 |
| Trains | KNN | 0,978 | 0,080 | 0,101 | 0,074 | 0,878 | 0,027 | 0,622 | 0,615 |
| Trains | RF | 0,356 | 0,129 | 0,141 | 0,106 | 0,215 | 0,036 | 0,657 | 0,655 |
| Trains | SVM | 0,252 | 0,098 | 0,112 | 0,103 | 0,140 | 0,009 | 0,657 | 0,662 |
| Trains | GB (HGB) | 0,399 | 0,113 | 0,115 | 0,085 | 0,284 | 0,030 | 0,644 | 0,640 |

**Vols :** de la validation au test, la PR-AUC baisse de 0,007 à 0,016 pour les modèles entraînés sur toutes les données ; l'écart entraînement → validation est modéré (0,03 pour la régression logistique, 0,06-0,08 pour l'arbre, la forêt, le boosting, écart qui inclut la dérive temporelle). La « PR-AUC d'entraînement » du k-NN (0,98) est un **artefact** de la pondération par distance (chaque point est son propre voisin). Les modèles les plus simples (régression logistique, arbre) sont ≈ 0,04 de PR-AUC derrière le boosting en validation croisée : la complexité apporte un gain réel mais borné. **Trains :** les écarts entraînement → validation (0,14 à 0,28) sont **surestimés** par l'encodage cible calculé sur les mêmes lignes ; la dérive validation → test (−0,009 à −0,036) provient surtout de la **baisse de prévalence** (5,8 % → 4,3 %) : la ROC-AUC, qui n'en dépend pas, reste stable (0,615-0,662 au test contre 0,622-0,657 en validation). Le **classement** des modèles est donc robuste à la période, pas les niveaux de PR-AUC et de précision.

## 12.7 Conséquences pratiques des faux positifs et des faux négatifs

| | Vols (≥ 15 min) | Trains (≥ 5 min) |
|---|---|---|
| **Faux positif** | marge ou alternative inutile ; coût faible à modéré, mais trop d'alertes ruine la crédibilité | même effet ; la prévalence étant ≈ 5 %, la plupart des alertes sont de fausses alertes |
| **Faux négatif** | correspondance ratée, rendez-vous manqué : coût individuel élevé | correspondance manquée, ponctualité perçue dégradée |

Pour une **aide à la décision individuelle**, le **rappel** compte davantage que la précision (on accepte plus de fausses alertes) ; pour l'**allocation de ressources** limitées d'un opérateur, la **précision** devient prioritaire. Le seuil retenu maximise le F1 (compromis) ; un curseur de seuil pourrait être proposé à l'utilisateur (perspective).


# 13. Sélection des familles et des modèles v3

## 13.1 Grille de décision multicritères

La grille des modèles v1 utilise la PR-AUC et le F1 de validation, la stabilité en validation croisée, l'écart entraînement–validation, le coût d'inférence et l'interprétabilité. Les poids de ces critères sont respectivement 40, 10, 10, 10, 10 et 5 avant normalisation. Les mesures de test figurent dans les sections d'évaluation.

**Vols.**

| Modèle | PR-AUC val. | F1 val. | σ CV | Écart entr.→val. | Inférence (s/1000) | Interprétabilité (1-5) | SCORE (0-1) |
|---|---|---|---|---|---|---|---|
| Gradient Boosting | 0,342 | 0,405 | 0,015 | 0,073 | 0,0046 | 5 | 0,82 |
| Forêt aléatoire | 0,338 | 0,400 | 0,025 | 0,060 | 0,0022 | 4 | 0,69 |
| Régression logistique | 0,314 | 0,389 | 0,013 | 0,030 | 0,0015 | 1 | 0,56 |
| Arbre de décision | 0,315 | 0,388 | 0,016 | 0,077 | 0,0015 | 2 | 0,42 |
| SVM (RBF) | 0,322 | 0,398 | 0,020 | 0,058 | 1,1529 | 5 | 0,40 |
| k plus proches voisins | 0,304 | 0,382 | 0,023 | 0,678 | 0,0566 | 3 | 0,16 |

**Trains.**

| Modèle | PR-AUC val. | F1 val. | σ CV | Écart entr.→val. | Inférence (s/1000) | Interprétabilité (1-5) | SCORE (0-1) |
|---|---|---|---|---|---|---|---|
| Forêt aléatoire | 0,141 | 0,185 | 0,035 | 0,215 | 0,0021 | 4 | 0,78 |
| Régression logistique | 0,117 | 0,173 | 0,031 | 0,217 | 0,0013 | 1 | 0,53 |
| SVM (RBF) | 0,112 | 0,185 | 0,028 | 0,140 | 0,8250 | 5 | 0,44 |
| Gradient Boosting | 0,115 | 0,173 | 0,034 | 0,284 | 0,0039 | 5 | 0,36 |
| Arbre de décision | 0,106 | 0,166 | 0,033 | 0,243 | 0,0014 | 2 | 0,32 |
| k plus proches voisins | 0,101 | 0,158 | 0,024 | 0,878 | 0,0470 | 3 | 0,26 |

**Sensibilité aux poids.** Sur 5 000 tirages, la régression logistique arrive première dans 64,5 % des cas pour les vols, le gradient boosting dans 34,4 %. Pour les trains, la forêt et la régression logistique arrivent premières dans 39,0 % et 37,6 % des cas. Les choix retenus privilégient la performance sur validation.

## 13.2 Calibration, seuil et évaluation finale

Les probabilités affichées par l'application doivent être **fiables**. Le boosting des vols est déjà bien calibré (ECE de validation 0,006). La forêt des trains, à cause de `class_weight='balanced_subsample'`, annonçait de l'ordre de 50-70 % de risque là où la fréquence réelle est de 5-10 % (ECE 0,279) : un **recalibrage sigmoïde** a été appliqué (ajusté sur la validation seulement ; la sigmoïde préserve exactement l'ordre des scores, donc ROC-AUC et PR-AUC). L'ECE sur le test vaut ensuite 0,010 (vols) et 0,015 (trains).

![Choix du seuil de décision sur la validation (précision, rappel, F1).](results/figures/final_threshold_selection.png){width=100%}

| Mode | Modèle final | Jeu | Seuil | Prévalence | Exactitude | Précision | Rappel | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Vols | Gradient Boosting (HGB) | validation | 0,205 | 0,206 | 0,630 | 0,302 | 0,613 | 0,405 | 0,669 | 0,342 |
| Vols | Gradient Boosting (HGB) | test | 0,205 | 0,209 | 0,630 | 0,303 | 0,592 | 0,401 | 0,661 | 0,334 |
| Trains | Random Forest (recalibré) | validation | 0,101 | 0,058 | 0,868 | 0,144 | 0,261 | 0,185 | 0,657 | 0,141 |
| Trains | Random Forest (recalibré) | test | 0,101 | 0,043 | 0,919 | 0,140 | 0,168 | 0,153 | 0,655 | 0,106 |

![Matrices de confusion finales (test) et courbes de calibration.](results/figures/final_confusion_calibration.png){width=85%}

Pour 1 000 vols du test : ≈ 285 fausses alertes, ≈ 85 retards manqués, ≈ 124 retards détectés (2,3 fausses alertes par retard détecté). Pour 1 000 arrêts de train : ≈ 45 fausses alertes, ≈ 36 retards manqués, ≈ 7 retards détectés (≈ 6 fausses alertes par retard détecté). Le score de Brier (0,1567 contre 0,1656 pour la prévalence constante pour les vols ; 0,0411 contre 0,0416 pour les trains) montre que l'apport probabiliste global est réel pour les vols mais **très faible** pour les trains, dont la valeur réside surtout dans le **classement** des arrêts les plus risqués.

## 13.3 Stabilité dans le temps et interprétabilité

![Performance mensuelle sur le jeu de test.](results/figures/final_monthly_stability.png){width=100%}

La ROC-AUC mensuelle reste dans une bande étroite (vols 0,606-0,677 ; trains 0,628-0,679) tandis que la PR-AUC et le F1 suivent la prévalence mensuelle : le pouvoir de **classement** est stable, la précision dépend de la période.

![Importance des variables par permutation (test).](results/figures/final_permutation_importance.png){width=100%}

Pour les vols, l'**heure programmée de départ** domine largement (Δ PR-AUC ≈ 0,068), suivie du mois, des précipitations et de la température à l'origine, de la compagnie : c'est cohérent avec l'analyse exploratoire. Pour les trains, le **numéro de train** est la variable la plus importante (≈ 0,040 — il identifie une relation précise), puis la gare, le type de service et l'opérateur ; la position de l'arrêt vient ensuite. Les variables de calendrier ont une importance quasi nulle. *Limite :* la forte dépendance au numéro de train signifie que le modèle généralise mal à un numéro jamais vu (traité comme la moyenne globale).

## 13.4 Justification des choix finaux

**Vols — Gradient Boosting (HGB).** Meilleur PR-AUC de validation (0,342), meilleur ROC-AUC (0,669) et meilleur F1 (0,405), meilleur résultat au test (0,334 / 0,661 / 0,401) ; stabilité (σ CV 0,015), baisse validation → test de 0,008 ; 6 s d'entraînement, 0,005 s pour 1 000 prédictions, fichier de 0,2 Mo, probabilités déjà calibrées. *Alternatives écartées :* forêt (statistiquement non séparable en PR-AUC mais inférieure sur toutes les mesures) ; régression logistique (la plus simple mais 0,03 de PR-AUC derrière, intervalles disjoints) ; SVM et k-NN (coût d'inférence, sous-échantillons).

**Trains — Random Forest recalibrée.** PR-AUC de validation 0,141 contre ≤ 0,117 pour tous les autres (intervalles de confiance disjoints), F1 le plus élevé (0,185, ex æquo avec le SVM), meilleure précision aux faibles rappels, meilleur résultat au test en PR-AUC et F1 (0,106 / 0,153) ; ROC-AUC quasi identique entre validation et test (0,657 → 0,655). *Alternatives écartées :* régression logistique (plus simple et plus stable, mais PR-AUC inférieure de 17 % avec intervalles disjoints) ; SVM (20 000 lignes d'entraînement, 200 fois plus lent à l'inférence) ; boosting (sur-apprend le bruit).

**Points de vigilance.** (a) La sélection dépend des priorités (sensibilité aux poids). (b) Le niveau de performance reste **modeste** : PR-AUC égale à 1,6 fois la prévalence pour les vols, 2,4 fois pour les trains, avec beaucoup de fausses alertes : ces modèles sont des **aides à l'estimation d'un risque**, pas des oracles. (c) Les trains n'ont pas de météo dans la source.

Les deux pipelines complets (prétraitement + modèle + seuil + tables de correspondance) sont enregistrés avec Joblib dans `models/flight_model.joblib` (0,2 Mo) et `models/train_model.joblib` (3 Mo) et rechargés avec succès (prédictions identiques).

## 13.5 Passage des modèles de référence à la v3

L'étude v1 établit le choix des familles. Les vols v3 utilisent les vols de 2022 et de janvier à juin 2023, avec un poids doublé pour les observations de 2023. Les trains v3 utilisent un tiers des services de 2023 et de janvier à juin 2024. Les variables de volume sont calculées à l'entraînement. Le modèle ferroviaire est calibré par sigmoïde sur validation.

| Domaine | Période de validation | Référence | PR-AUC de référence | PR-AUC v3 | IC 95 % du gain |
|---|---|---|---:|---:|---:|
| Vols | Juillet à décembre 2023 | F_A, 2022 | 0,3241 | 0,3311 | +0,0051 à +0,0086 |
| Trains | Juillet à décembre 2024 | T_A, 2023 | 0,1728 | 0,1899 | +0,0153 à +0,0198 |

Les scores sont comparés sur les mêmes observations dans chaque domaine. Les dates diffèrent de celles de l'étude v1. Le bootstrap par jours tient compte d'une partie de la dépendance entre trajets. La forêt ferroviaire a été retenue pour le livrable. La section 14.9 présente la nouvelle évaluation du modèle de vols.


# 14. Architecture et fonctionnement de l'application Jupyter

## 14.1 Principe

L'application (notebook `10_Prediction_Application.ipynb`) est entièrement réalisée avec **`ipywidgets`**, `IPython.display`, pandas, scikit-learn et Joblib : elle fonctionne **dans Jupyter Notebook, sans serveur web** (ni Streamlit, ni Flask ; Voilà est proposé en option mais n'est pas nécessaire). Elle répond aux trois exigences du devoir surveillé : l'utilisateur **saisit** les caractéristiques d'une observation, elles sont **transmises au modèle final**, et l'application **affiche la classe prédite et la probabilité associée**.

## 14.2 Architecture

```
 Formulaire ipywidgets (2 onglets : Vol / Train)
        │  clic sur « Prédire »
        ▼
 src/utils/inference.py  ── validation des saisies (plages, valeurs inconnues, aéroports identiques…)
        │                    → InputError (message lisible) en cas d'erreur
        ▼
 src/preprocessing/{flights,trains}.py  ── mêmes fonctions de construction des variables qu'à l'entraînement
        │                                   (distance, calendrier, jour férié, position dans la course…)
        ▼
 models/final/flight_model.joblib, models/v3/train_model.joblib
        │   pipeline enregistré avec son prétraitement et son modèle
        │   predict_proba  (aucun ré-ajustement)
        ▼
 seuil de décision enregistré avec le modèle  →  classe prédite (0/1), message, probabilité, explication
        ▼
 Carte de résultat (vert = risque faible, rouge = risque élevé) dans la zone de sortie du formulaire
```

## 14.3 Champs du formulaire et variables du modèle

**Mode A — Vol.** La compagnie, les aéroports, la date et l'heure de départ et la durée programmée servent à calculer les variables de trajet et de calendrier. Les températures horaires prévues au départ et à l'arrivée sont facultatives. Le pipeline applique les médianes d'entraînement lorsque les prévisions manquent.

**Mode B — Train.** Le modèle utilise le type de service, l'opérateur, la gare, le numéro, la date du service, l'heure locale programmée à l'arrêt, le rang de l'arrêt et le nombre total d'arrêts. Pour un service du dimanche qui arrive lundi à 00 h 15, sélectionner le dimanche et saisir 00 h 15.

Seuls figurent les champs **réellement utilisés** par le modèle et **connus avant le départ**. Un bouton *Charger un vol / un arrêt réel du jeu de test* remplit le formulaire avec une observation réelle (le retard réellement observé est rappelé après la prédiction, à titre pédagogique, mais n'est jamais fourni au modèle).

## 14.4 Résultat affiché

La carte de résultat indique : **catégorie** (Vol / Train), **modèle** utilisé, **classe prédite** (0 ou 1), **message** (« Risque ÉLEVÉ de retard » ou « Risque FAIBLE de retard »), **probabilité** de retard avec barre graphique et marque du seuil, et une **explication** en langage clair (probabilité, seuil, comparaison avec la fréquence moyenne de retard). Le message découle du **seuil enregistré avec le modèle** : il n'est jamais codé en dur (un test le vérifie en modifiant artificiellement le seuil).

## 14.5 Robustesse et gestion des erreurs

* L'interface contrôle l'heure, la durée (20 à 1 500 min), la température (−60 à 60 °C), les codes connus, le rang d'arrêt et la plage des dates. Une saisie invalide affiche une explication et laisse le formulaire utilisable.
* Un modèle manquant ou illisible déclenche un message pour le mode concerné. L'autre mode reste disponible.
* **Prédictions répétées** : les modèles ne sont chargés qu'une fois ; on peut enchaîner les prédictions sans relancer le notebook ni ré-entraîner.
* **Catégories jamais vues** (gare, numéro de train, route) : traitées par le *target encoding* avec la moyenne globale, sans erreur.

## 14.6 Exemples de prédiction sur des observations réelles

Quatre observations réelles du jeu de test par mode (deux retards significatifs, deux non, graine fixe) traversent exactement le même chemin que l'application ; la colonne « réel » n'est pas fournie au modèle.

| Mode | Observation | Probabilité | Prédit | Message | Réel (retard, min) | Réel (class) |
|---|---|---|---|---|---|---|
| Vol | AA MCO→PHL le 12/09/2024 14:48 | 29,4 % | 1 | Risque ÉLEVÉ de retard | 49 | 1 |
| Vol | AA ORD→LAX le 18/08/2024 17:07 | 35,5 % | 1 | Risque ÉLEVÉ de retard | 17 | 1 |
| Vol | OO LCH→DFW le 01/11/2024 12:08 | 19,1 % | 0 | Risque FAIBLE de retard | 0 | 0 |
| Vol | 9E ATL→MLI le 22/11/2024 21:20 | 15,9 % | 0 | Risque FAIBLE de retard | -4 | 0 |
| Train | Intercity NS n°2295 à Kapelle-Biezelinge le 05/08/2025 23:18 | 6,9 % | 0 | Risque FAIBLE de retard | 5 | 1 |
| Train | Intercity NS n°2942 à Amsterdam Sloterdijk le 28/03/2025 13:56 | 12,3 % | 0 | Risque FAIBLE de retard | 9 | 1 |
| Train | Stoptrein NMBS n°2566 à Antwerpen-Centraal le 21/01/2025 16:47 | 22,4 % | 1 | Risque ÉLEVÉ de retard | 0 | 0 |
| Train | Stoptrein Arriva n°32254 à Venray le 04/02/2025 16:14 | 3,2 % | 0 | Risque FAIBLE de retard | 1 | 0 |

Ces huit exemples illustrent le fonctionnement (probabilité → classe → message) mais **ne constituent pas une évaluation** : sur quelques cas des erreurs sont normales ; la performance est mesurée sur les périodes historiques de l'étude v3.

## 14.7 Test automatique de l'interface

Le notebook 10 simule des **clics** sur les boutons (`button.click()`), lit la zone de résultat et affiche les sorties : prédiction à partir d'un exemple réel (vol et train), message d'erreur pour « aéroports identiques », « température de 150 °C » et « rang 20 pour une course de 10 arrêts », puis nouvelle prédiction après correction. Le notebook 11 ré-exécute le notebook 10 dans un noyau propre et vérifie ces comportements (§15).

## 14.8 Modèles de référence v3

| Domaine | Période | Seuil | Prévalence | PR-AUC | ROC-AUC | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vols | 2024 | 0,210 | 0,209 | 0,341 | 0,674 | 0,318 | 0,581 | 0,411 |
| Trains | Janv.–août 2025 | 0,140 | 0,043 | 0,139 | 0,700 | 0,204 | 0,162 | 0,181 |

Ces métriques décrivent les modèles v3 de l'étude de récence. La forêt ferroviaire de ce tableau est celle du livrable. Le modèle de vols utilisé dans les interfaces est évalué ci-dessous sur sa propre fenêtre de validation.

## 14.9 Validation du prétraitement final

Les deux nouvelles variantes ont appris sur les mêmes 3 millions de vols de 2022 et de janvier à juin 2023. La v3 de référence avait appris sur 9,64 millions de vols. La température GFS archivée est une prévision émise environ 24 heures avant l'heure visée. Les horaires programmés sont convertis en UTC avant la jointure. Les seuils sont choisis en juillet–août, la comparaison est vérifiée en septembre–octobre puis en novembre–décembre 2023.

| Vols en novembre–décembre 2023 | PR-AUC | Brier |
|---|---:|---:|
| Sans météo | 0,2227 | 0,1363 |
| Températures horaires prévues (retenu) | 0,2281 | 0,1319 |
| V3 de référence avec météo observée | 0,2475 | 0,1297 |

Sur 240 000 vols, l'écart de PR-AUC de la variante horaire face à la variante sans météo est de +0,0054 (IC à 95 % par jours [+0,0028 ; +0,0083]). La prévalence est de 14,6 %. Les deux températures sont disponibles pour 58,1 % des 720 000 vols des six mois de validation. Si les deux valeurs sont masquées sur toute la confirmation, la PR-AUC vaut 0,2265 et le Brier 0,1317. Les observations météo de référence sont connues rétrospectivement. Une simulation journalière avec des prévisions archivées assemblées au fil de la journée classe mieux les risques sur son sous-échantillon (PR-AUC 0,2675 contre 0,2394), avec un Brier de 0,1373 contre 0,1336. Cette simulation ne reproduit pas une prévision figée avant le départ. Le choix du livrable privilégie la disponibilité vérifiable de l'entrée.

Pour les trains, la forêt v3 utilise la date du service. Sur 19 207 arrêts après minuit, la PR-AUC vaut 0,2157 avec cette date et 0,2020 avec la date du lendemain (IC à 95 % de l'écart [+0,0006 ; +0,0275]). Les deux réentraînements appariés sur 1,7 million d'arrêts donnent des résultats proches sur ce sous-groupe. Le formulaire conserve donc la date attendue par la v3.

Résultats détaillés dans `experiments_recence/results/preprocessing_*.json`. Le choix repose sur la validation chronologique. Archive météo consultée : [Open-Meteo, prévisions à échéance fixe](https://open-meteo.com/en/docs/previous-runs-api).


# 15. Tests et validation

## 15.1 Suite de tests automatisés

Le dossier `tests/` contient la suite `pytest`. Les résultats de la dernière exécution figurent dans `results/metrics/pytest_report.txt`.

| Fichier de tests | Nombre de tests | Contrôles |
|---|---|---|
| test_data.py | 30 | fichiers, schémas, cible, fuite, découpage chronologique, doublons, valeurs manquantes, sélection documentée |
| test_inference.py | 34 | prédictions de l'application = pipeline, message issu du seuil, saisies invalides, modèle absent ou corrompu |
| test_models.py | 9 | chargement des modèles, prédictions valides et déterministes, cohérence métriques annoncées / recalculées, catégories inconnues |
| test_reproducibility.py | 4 | reproduction exacte de la préparation à partir du brut, pipeline et ré-entraînement déterministes |
| test_streamlit_app.py | 8 | démarrage, météo facultative, date du service après minuit, erreurs de saisie et répétition |
| **Total** | **85** |  |

Les tests portent sur : la **disponibilité des fichiers** (bruts et traités), les **colonnes et types attendus**, la **cohérence de la cible** (`class` = seuil appliqué au retard), l'**absence de variables post-événement**, le **découpage chronologique** et l'absence de doublons entre jeux, la **gestion des valeurs manquantes**, le **chargement des modèles**, la compatibilité des entrées, des **prédictions valides et déterministes** pour les vols et les trains, la **cohérence entre les métriques annoncées et recalculées** (PR-AUC et ROC-AUC de test recalculées à partir des modèles enregistrés, écart < 10⁻⁶), le **rejet des saisies invalides**, la gestion d'un **modèle absent ou corrompu**, et la **reproductibilité** (la préparation refaite à partir des fichiers bruts redonne exactement les tables traitées ; un ré-entraînement est identique).

## 15.2 Validation par le notebook 11

La suite contrôle les modèles v1 de référence et l'interface Streamlit. Le notebook 11 exécute cette suite, mesure l'effet de la fuite de cible, rejoue un entraînement léger et réexécute l'application Jupyter dans un noyau propre. Il vérifie le chargement des modèles du livrable, les prédictions, les erreurs de saisie et la structure des douze notebooks. Il enregistre le résultat dans `results/metrics/validation_report.json`.

## 15.3 Limites de la validation

Les tests attestent de la **cohérence technique** et de la **reproductibilité** ; ils ne garantissent pas la performance prédictive hors de la période et des réseaux étudiés. Les tests qui lisent les fichiers bruts volumineux sont *ignorés* (et signalés comme tels) sur une machine qui n'a pas ces fichiers.


# 16. Difficultés rencontrées

| Difficulté | Cause | Solution apportée |
|---|---|---|
| **Jeu « Railway Delay Dataset » mal étiqueté** | fichier Kaggle de 189 Mo qui est en réalité un jeu de vols américains 2015 aux colonnes renommées | détecté en inspectant les valeurs (immatriculations d'avions, codes de compagnies) ; rejeté et documenté |
| **Sources inaccessibles ou restreintes** | paiement (ACI), comptes (Maven, Databricks, Row Zero), clé d'API (AirLabs), accès automatisé refusé (FRA) | aucun contournement ; statuts *ACCESS RESTRICTED* / *FAILED* documentés avec l'URL vérifiée et les conditions d'accès |
| **Volume des données (≈ 77 Go téléchargés)** | fichiers annuels de 1,7 à 3 Go | téléchargements résumables, échantillonnage reproductible, Parquet, liens physiques pour éviter de dupliquer les fichiers bruts |
| **Fuite de cible** | les colonnes de retard au départ, de temps de roulage, etc. rendent la prédiction « trop facile » | tableau de décision « connu avant / après », garde-fous `assert`, tests, démonstration chiffrée (notebook 11) |
| **Qualité des données de trains** | graphies incohérentes, services de remplacement, opérateur DB à retard toujours nul | détection par contrôles de plausibilité, règles fixées sur le train, journal de nettoyage |
| **Déséquilibre des classes** | 21 % (vols), 5 % (trains) | métriques adaptées, poids de classes, choix du seuil sur la validation |
| **Coût de calcul du SVM et du k-NN** | complexité O(n²) / coût d'inférence | entraînement sur des sous-échantillons documentés (20 000 / 60 000 lignes), évaluation sur des sous-échantillons de validation / test |
| **Scores d'entraînement trompeurs** | *target encoding* appliqué aux données d'entraînement (optimisme) ; pondération par distance du k-NN | identifiés et expliqués ; la comparaison repose sur la validation croisée temporelle, la validation et le test |
| **Probabilités de la forêt mal calibrées** | `class_weight='balanced_subsample'` gonfle les probabilités (ECE 0,279) | recalibrage sigmoïde sur la validation ; vérification sur le test (ECE 0,015) |
| **Choix du modèle dépendant des poids** | une grille par rangs favorisait la régression logistique malgré un écart de PR-AUC net | normalisation min-max qui respecte l'ampleur des écarts, analyse de sensibilité aux poids |
| **Variables météo absentes pour les trains** | source ferroviaire sans météo | limite assumée ; signal plus faible, performances plus modestes |
| **Non-déterminisme numérique de la forêt** | sommation multi-threads des arbres (écarts ≈ 10⁻¹⁶) | tests avec tolérance numérique documentée |


# 17. Limites et perspectives

## 17.1 Limites

* La précision des alertes est de 20,7 % en validation pour le modèle de vols du livrable et de 20,4 % sur le test historique pour la forêt ferroviaire. Les périodes et les taux de retard diffèrent.
* Le modèle de vols accepte deux températures horaires prévues facultatives. Le vent, les précipitations et les perturbations en cours de trajet peuvent influencer les retards.
* **Généralisation** : les modèles sont entraînés sur des périodes précises (2022 à juin 2023 pour les vols et 2023 à juin 2024 pour les trains) et des réseaux précis (États-Unis ; Pays-Bas et lignes frontalières). Le numéro de train est la variable la plus importante pour les trains : un numéro jamais vu est traité comme la moyenne globale.
* **Dérive** : la prévalence varie dans le temps (trains : 5,8 % en 2024, 4,3 % en 2025) ; le test (janvier-août 2025) ne contient pas la saison la plus à risque.
* **Échantillonnage** : dans l'étude initiale v1, seuls 8 % (vols 2022) et 3 % (vols 2023-2024) des vols, et 2 % des services de trains sont utilisés ; k-NN et SVM n'apprennent que sur 60 000 et 20 000 lignes.
* **Intervalles de confiance** par bootstrap optimistes (corrélation intra-jour ignorée).
* **Sources** : seuls 6 mois du réseau belge (Infrabel) ont été téléchargés ; les sources à accès restreint n'ont pas été utilisées.
* **Cible binaire** : elle regroupe tous les retards au-dessus du seuil ; la **durée** du retard n'est pas prédite.

## 17.2 Perspectives

1. Étudier l'apport de prévisions horaires de précipitations et de vent figées avant le départ, ainsi que celui d'indicateurs de trafic.
2. Exploiter la **propagation des retards** (vols enchaînés d'un même appareil, trains successifs) dans un cadre de prévision *en cours de trajet* (hors du périmètre « avant le départ » de ce projet).
3. Étendre la couverture (années supplémentaires, réseau belge Infrabel complet, autres pays) et tester la **généralisation inter-réseaux**.
4. Prévoir la **durée** du retard (régression, régression quantile) et fournir des **intervalles** de prédiction.
5. Proposer un **curseur de seuil** dans l'application (rappel vs précision) et suivre la **dérive** des performances.
6. Essayer d'autres familles (LightGBM / XGBoost, réseaux pour données tabulaires, modèles graphes sur la structure de réseau du jeu MFDD).


# 18. Conclusion

Ce projet a mené une démarche complète de prévision du risque de retard — du choix des données à une application utilisable — dans l'environnement Anaconda / Jupyter. Sur les 35 sources imposées, deux jeux **réels** et au niveau du trajet ont été retenus après une sélection argumentée (qui a notamment révélé qu'un jeu présenté comme ferroviaire était en réalité un jeu de vols). La cible `class` a été construite avec des seuils justifiés et propres à chaque mode ; la **fuite de cible** a été évitée par construction et vérifiée. Sept algorithmes ont été réglés et comparés selon un protocole **chronologique** rigoureux ; le choix des modèles finaux — **gradient boosting** pour les vols, **forêt aléatoire recalibrée** pour les trains — repose sur une analyse multicritères, des intervalles de confiance, la calibration, la stabilité et le coût, et non sur une seule métrique.

Les modèles classent les risques au-dessus de la prévalence de leurs périodes d'évaluation. La PR-AUC vaut 0,228 pour 0,146 de prévalence en validation pour les vols, et 0,139 pour 0,043 sur le test historique pour les trains. Les prédictions alimentent les interfaces Jupyter et Streamlit. Les notebooks 10 et 11 réunissent les exemples, les vérifications des formulaires et les résultats des tests automatisés.


# 19. Bibliographie

* Bureau of Transportation Statistics (États-Unis), *Airline On-Time Performance Data* (colonnes `ARR_DELAY`, `ARR_DEL15`) — <https://www.transtats.bts.gov>.
* « Aeolus : A Multi-structural Flight Delay Dataset », NeurIPS 2025, *Datasets & Benchmarks* — jeu Kaggle `flnny123/mfddmulti-modal-flight-delay-dataset` et dépôt compagnon `github.com/Flnny/Delay-data`.
* Rijden de Treinen, *Open data* — <https://www.rijdendetreinen.nl/en/open-data/> ; miroir DuckDB : <https://duckdb.org/docs/2.0/guides/snippets/dutch_railway_datasets>.
* Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
* Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5-32.
* Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics, 29(5), 1189-1232.
* Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS (inspiration de `HistGradientBoosting`).
* Cortes, C. et Vapnik, V. (1995). *Support-Vector Networks*. Machine Learning, 20(3), 273-297.
* Hastie, T., Tibshirani, R. et Friedman, J. (2009). *The Elements of Statistical Learning* (2ᵉ éd.). Springer.
* Saito, T. et Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLoS ONE, 10(3).
* Niculescu-Mizil, A. et Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML.
* Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers.
* Micci-Barreca, D. (2001). *A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems*. SIGKDD Explorations, 3(1).
* Documentation officielle : Anaconda (<https://docs.anaconda.com>), Jupyter (<https://jupyter.org>), `ipywidgets` (<https://ipywidgets.readthedocs.io>), pandas, scikit-learn (<https://scikit-learn.org>).


# 20. Annexes

## Annexe A — Décision pour chacune des 35 sources de la liste

| ID | Source | Auteur / fournisseur | Téléchargement | Décision | Justification |
|---|---|---|---|---|---|
| F01 | ACI - World Airport Traffic Forecasts 2025-2054 | ACI World | ACCESS RESTRICTED | NON ÉVALUABLE | Prévisions de trafic payantes (store ACI) : jeu agrégé de passagers, pas de retards ; accès restreint. |
| F02 | Flights | mahoora00135 | DOWNLOADED | REJETÉ | nycflights13 : une seule année (2013) et 3 aéroports de départ → pas de découpage chronologique sur plusieurs années ; ancien. |
| F03 | Air-line | ahmed4mostafa | DOWNLOADED | REJETÉ | Le « dataset » Kaggle ne contient qu'un notebook (`airline_feature.ipynb`, 53 Ko), aucun fichier de données. |
| F04 | Flight Delay Analysis | nikhilvarmakandula | DOWNLOADED | REJETÉ | Mêmes 32 colonnes que F05 (même compilation BTS 2019-2023, échantillon de 3 M) : redondant, sans météo ; licence CC BY-NC-SA. |
| F05 | Flight Delay and Cancellation Dataset 2019-2023 | patrickzel | DOWNLOADED | REJETÉ (alternative) | BTS 2019-2023 (3 M lignes) : réel et propre, mais **sans météo** ni variables de trafic ; licence « autre (voir description) ». Couverture plus courte que F07. |
| F06 | Flight Delay and Cancellation Data 2019-2023 v2 | patrickzel | DOWNLOADED | REJETÉ | Sous-échantillons de F05 (2,1 M lignes) : redondant. |
| F07 | MFDD - Multi-Modal Flight Delay Dataset | flnny123 | DOWNLOADED | ACCEPTÉ | MFDD/Aeolus (NeurIPS 2025) : **BTS réel**, 2016-2024 (≈ 54,7 M vols), annulations déjà retirées, **météo origine/destination** et coordonnées, jeu publié avec *prévention de fuite* et découpes temporelles ; licence Apache 2.0 (déclarée). Seul jeu de vols réunissant 9 années + météo. |
| F08 | Flight Delay and Causes | undersc0re | DOWNLOADED | REJETÉ | Une seule année (2019) ; colonnes de causes de retard (post-événement → fuite) ; pas de météo. |
| F09 | US Flight Delay Dataset Jan 2025 | rahul7055 | DOWNLOADED | REJETÉ | Un seul mois (janvier 2025) : aucune validation chronologique possible. |
| F10 | Airline Flight Delay Dataset 100k Records | kesinisoujanya | DOWNLOADED | REJETÉ | Annoncé « 100 k enregistrements » mais le fichier contient 1 048 575 lignes (limite d'Excel) et s'arrête le 2 déc. 2018 : fichier **tronqué**, provenance peu claire. |
| F11 | US Flight Delays 2025 - BTS On-Time Performance | a7madmostafa | DOWNLOADED | REJETÉ (test futur possible) | BTS 2025 (7 M lignes) : réel mais une seule année et sans météo ; non nécessaire puisque F07 couvre 2016-2024. |
| F12 | Flight Delays | usdot | DOWNLOADED | REJETÉ | BTS 2015 (5,8 M lignes), une seule année, ancien, sans météo. |
| F13 | Airline Delay | sriharshaeedala | DOWNLOADED | REJETÉ | Données **agrégées** (compagnie × aéroport × mois) : pas de vol individuel. |
| F14 | Flight Delay Detection | souhagaa | DOWNLOADED | NON APPLICABLE | Notebook Kaggle (code) ; il s'appuie sur un jeu externe non listé dans le PDF. |
| F15 | Predicting-Flight-Delays (final_data.csv, travel_data.csv) | adinas94 | DOWNLOADED | REJETÉ | Échantillon de 10 000 lignes de 2015, déjà encodé en one-hot, sans licence. |
| F16 | Delay-data / Datasets | Flnny | DOWNLOADED | NON APPLICABLE | Dépôt de code compagnon de F07 : sert de **documentation** (fichiers YAML copiés dans `data/metadata/provider_documentation/`). |
| F17 | US-Airlines-Flight-Delays-and-Cancellations-Analysis (data.txt) | Saba-Gul | DOWNLOADED | REJETÉ | `data.txt` (68 octets) ne contient qu'un lien vers Kaggle `usdot/flight-delays` (voir F12). |
| F18 | Airline Delay.csv | ApnaClassroom | DOWNLOADED | REJETÉ | 3 351 lignes **agrégées** (2019-2020), pas de vol individuel. |
| F19 | FlightDelays.csv | gchoi | DOWNLOADED | REJETÉ | 2 201 vols de janvier 2004 (Washington → New York) : trop petit et ancien. |
| F20 | Databricks Marketplace - Airport Flight Delay & Schedule Change Dataset | GroupBWT | ACCESS RESTRICTED | NON ÉVALUABLE | Databricks Marketplace : accès via un espace de travail Databricks (compte requis) ; aucun fichier téléchargeable anonymement. |
| F21 | Maven Analytics - Data Playground (Airline Flight Delays) | Maven Analytics | ACCESS RESTRICTED | NON ÉVALUABLE | Maven : compte obligatoire ; le jeu proposé provient de usdot/flight-delays (F12), déjà évalué. |
| F22 | Mendeley Data - Dataset for Flight Departure Delay Prediction (j3zfnxk56h) | Lu, Tan, Wang | DOWNLOADED | SECONDAIRE (non entraîné) | Mendeley (Lu, Tan, Wang) : 5,6 M vols, riche (météo, congestion aéroportuaire, temps de rotation des avions) mais **une seule année (2023)** et de nombreuses colonnes post-événement (risque de fuite) ; gardé comme piste d'extension. |
| F23 | EUROCONTROL - ANS Performance (CSV) | EUROCONTROL Performance Review Unit | PARTIALLY DOWNLOADED | REJETÉ | EUROCONTROL : indicateurs **agrégés** de performance du contrôle aérien européen, pas de vols individuels (utile pour des séries temporelles agrégées). |
| F24 | AirLabs - API Delays | AirLabs | ACCESS RESTRICTED | NON ÉVALUABLE | API temps réel nécessitant une clé personnelle ; pas d'historique. |
| F25 | Row Zero - US Flights Dataset | Row Zero | ACCESS RESTRICTED | NON ÉVALUABLE | Classeur cloud Row Zero (compte requis), dérivé de BTS. |
| T01 | SNCF TGV International Travels Delay | rodrigoccfernandes | DOWNLOADED | REJETÉ | 226 lignes agrégées (gare × mois, 2022-2024) : trop petit, pas de trajet individuel. |
| T02 | Train Delay Dataset | ravisingh0399 | DOWNLOADED | REJETÉ | 2 878 lignes, **sans date** ni provenance ; 422 lignes dupliquées, météo répartie en 3 catégories quasi égales (971/959/948) et retard moyen de 93 min : profil de jeu **synthétique** non vérifiable. |
| T03 | Railway Delay Dataset | anuragraturi | DOWNLOADED | REJETÉ (mal étiqueté) | **Ce n'est pas un jeu ferroviaire** : le fichier est le jeu de vols américains 2015 (codes compagnies, immatriculations `N407AS`, trajet ANC→SEA) dont les colonnes ont été renommées « TRAIN_* » (preuve ci-dessous). |
| T04 | SNCF - Ponctualite mensuelle Transilien | SNCF (Open Data) | DOWNLOADED | REJETÉ | Taux de ponctualité **mensuels** par ligne (2 100 lignes) : agrégé ; utile pour de la prévision de séries temporelles, pas pour la prédiction d'un trajet. |
| T05 | Infrabel (Belgium) - Monthly punctuality files | Infrabel | PARTIALLY DOWNLOADED | SECONDAIRE (non entraîné) | Infrabel : retards bruts par train et par arrêt, réseau belge, très bon jeu (12,2 M lignes) mais seuls **6 mois** ont été téléchargés (la série complète = ≈ 45 Go) : trop court pour une validation chronologique multi-saisons. |
| T06 | TransportData.be - Long-distance rail | Belgian National Access Point (transportdata.be) | DOWNLOADED | REJETÉ | Tableaux **agrégés** (ponctualité par type de train / par mois) du portail belge ; pas de trajet individuel. |
| T07 | FRA (USA) - Amtrak intercity passenger rail service quality and performance | US Federal Railroad Administration | FAILED | NON ÉVALUABLE | FRA / Amtrak : accès automatisé refusé (HTTP 403) ; la page publie des rapports trimestriels (non récupérés). |
| T08 | DatabaseSample - Train Punctuality and Delay Causes Log | Database Sample | DOWNLOADED | REJETÉ (synthétique) | DatabaseSample : la source indique elle-même des **gares inventées** écrites à la main ; 80 courses fictives. Non réel → exclu. |
| T09 | DuckDB - Dutch Railway Datasets | DuckDB / Rijden de Treinen | DOWNLOADED | ACCEPTÉ | Rijden de Treinen (miroir DuckDB) : **retards réels par arrêt**, réseau néerlandais, 2019-août 2025 (≈ 145 M lignes), annulations, type de service et opérateur ; réseau dense et bien documenté. Seul jeu ferroviaire réel, individuel, multi-années. |
| T10 | Indian Railway Train Delay Datasets | ankitaanand28 | DOWNLOADED | REJETÉ | 42 trains indiens : statistiques **agrégées** par gare (retard moyen, part à l'heure) ; pas de trajets individuels. |

## Annexe B — Journal de nettoyage et paramètres d'échantillonnage

Les journaux complets sont dans `data/metadata/flight_cleaning_log.json` et `data/metadata/train_cleaning_log.json` (graine 42, fractions d'échantillonnage, modulo de service 50, listes de variables, colonnes exclues).

## Annexe C — Structure des fichiers livrés

```
Transport_Delay_Prediction/
├── notebooks/ 00 … 11        ├── models/ flight_model.joblib, train_model.joblib
├── src/ preprocessing, training, utils     ├── results/ figures, metrics, experiments
├── data/ raw, processed, metadata          ├── reports/ livrables 1-3, rapport final
├── tests/ (83 tests)                       ├── presentation/ docs/
└── environment.yml, requirements.txt, README.md
```

## Annexe D — Commandes d'installation et d'exécution (Windows 11)

```bat
cd /d C:\Projets\Transport_Delay_Prediction
conda env create -f environment.yml
conda activate transport-delay
python -m ipykernel install --user --name transport-delay --display-name "Python (transport-delay)"
jupyter notebook
python -m pytest tests -q
```

## Annexe E — Résultats de validation des fichiers téléchargés

Sur 3 603 fichiers téléchargés et lus, 1 seul problème a été signalé : un fichier vide `__init__.py` d'un dépôt GitHub (sans conséquence). Voir `Transport_Delay_Datasets/Metadata/download_report.md`.
