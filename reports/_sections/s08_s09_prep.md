# 8. Nettoyage et prétraitement

## 8.1 Principe : ne jamais modifier le brut, journaliser chaque décision

Les fichiers de `data/raw/` ne sont jamais modifiés. Les notebooks 02 et 03 lisent un échantillon, nettoient une **copie en mémoire** et écrivent des tables propres dans `data/processed/` (format Parquet). Chaque opération est comptabilisée dans un journal (`*_cleaning_log.json`).

## 8.2 Nettoyage des données de vols

{{T:flight_clean}}

Le fichier source est très propre : **aucun doublon**, **aucun vol annulé ou dérouté** (déjà retirés par le fournisseur), **aucune valeur de retard manquante**. Seules deux lignes de l'échantillon d'entraînement présentent une durée programmée négative ou nulle et sont retirées ; la météo n'est manquante que pour ≈ 0,01 % des lignes (45 lignes sur 513 073) et sera **imputée par la médiane du jeu d'entraînement** (dans le pipeline, donc sans fuite). Les retards extrêmes (jusqu'à plusieurs dizaines d'heures) sont des observations réelles : ils sont conservés (ils ne perturbent pas une cible binaire).

## 8.3 Nettoyage des données de trains

{{T:train_clean}}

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

Un garde-fou `assert` vérifie à chaque exécution qu'aucune colonne post-événement n'est dans la liste des variables ; la suite de tests le contrôle aussi. Une **démonstration chiffrée** (notebook 11) montre l'effet de la fuite : en ajoutant une seule colonne postérieure au départ (`DEP_DELAY`), la ROC-AUC d'un petit modèle de vols passe de {{V:leak_clean}} à {{V:leak_leak}}, un « gain » inutilisable avant le départ.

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
