---
title: "Livrable 1 — Présentation du sujet, préparation et analyse des données"
subtitle: "Prévision du risque de retard des vols et des trains"
author: "Équipe projet — groupe de 6 étudiants (noms à compléter)"
date: "Novembre 2026"
lang: fr-FR
toc-title: "Table des matières"
abstract-title: "Informations générales"
abstract: |
  **Module :** Techniques de prévision — Licence Big Data & Data Analysis, 3ᵉ année, semestre S1
  
  **Projet :** Prévision du risque de retard des vols et des trains par apprentissage supervisé
  
  **Environnement :** Anaconda · Jupyter Notebook · Python
  
  **Livrable 1** — date limite : lundi 16 novembre 2026. *Cette date est dépassée à la date de génération du document (18 novembre 2026) ; ce document ne prétend pas qu'une remise a eu lieu.*
  
  **Contenu :** présentation du sujet, jeux de données sélectionnés et décrits, préparation des données (nettoyage, valeurs manquantes, transformations), analyse exploratoire, première partie du rapport. **Preuves exécutables :** notebooks 01 à 05 (`notebooks/`).
  
---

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
| **Contenu** | identifiants du vol, horaires programmés et réels, retards (minutes), temps de roulage, durée, météo journalière (température, précipitations, vent) à l'origine et à la destination, coordonnées des aéroports |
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
| o_temp | numérique | Température journalière à l'origine (unité supposée °C, non précisée par la source) | O_TEMP |
| o_prcp | numérique | Précipitations journalières à l'origine (unité supposée mm) | O_PRCP |
| o_wspd | numérique | Vitesse du vent à l'origine (unité supposée km/h) | O_WSPD |
| d_temp | numérique | Température journalière à la destination | D_TEMP |
| d_prcp | numérique | Précipitations journalières à la destination | D_PRCP |
| d_wspd | numérique | Vitesse du vent à la destination | D_WSPD |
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
| Météo journalière (vols) | prévision disponible ; ici valeur journalière observée utilisée comme approximation | prédicteur (limite documentée) |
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
