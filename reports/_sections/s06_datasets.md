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

{{T:flight_dict}}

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

{{T:train_dict}}

## 6.6 Échantillonnage et découpage chronologique

Les fichiers annuels étant volumineux, des **échantillons** sont tirés (graine 42) : pour les vols, un échantillon aléatoire uniforme par année ; pour les trains, 2 % des **services entiers** (tous les arrêts d'un même service restent ensemble). Le découpage est **chronologique** :

{{T:splits}}

Aucun vol ni service n'apparaît dans deux jeux (vérifié par le notebook et les tests). Les fichiers bruts originaux sont conservés **inchangés** dans `data/raw/` ; leur intégrité est vérifiée par SHA-256 (notebook 01, section 8).
