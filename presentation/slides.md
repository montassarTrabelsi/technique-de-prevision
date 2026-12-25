---
title: "Prévision du risque de retard des vols et des trains"
subtitle: "Techniques de prévision — Licence Big Data, 3ᵉ année — Soutenance du 5 décembre 2026"
author: "Équipe projet (6 étudiants) — noms à compléter"
lang: fr-FR
---

## Plan de la présentation

1. Problème et objectifs
2. Données : sources, sélection, prétraitement
3. Analyse exploratoire
4. Algorithmes, évaluation et comparaison
5. Choix des modèles finaux
6. Application Jupyter et **démonstration en direct**
7. Tests, difficultés, limites, perspectives

::: notes
**Répartition de la parole (≈ 20 min + démo + questions) :** Membre 1 (diapos 1-7 et 26), Membre 2 (8-10), Membre 3 (11-13), Membre 4 (14-15), Membre 5 (16-20), Membre 6 (21-23). Difficultés / limites : tour de table (24-25).
:::

## 1. Le problème

- Retards d'avions et de trains : coûts pour les voyageurs et les opérateurs.
- **Question :** peut-on estimer, *avant le départ*, la probabilité d'un retard significatif ?
- **Cible `class`** (binaire) :
    - vols : retard à l'arrivée **≥ 15 min** (seuil BTS) — 21 % des vols ;
    - trains : retard à l'arrivée **≥ 5 min** — 5 % des arrêts.
- Contrainte clé : **aucune information postérieure au départ** (pas de fuite de cible).

::: notes
Membre 1. Insister : deux seuils différents car les ordres de grandeur diffèrent ; la prévalence conditionne tout (accuracy trompeuse).
:::

## Objectifs et organisation

- Données **réelles** → préparation → EDA → **7 algorithmes** → comparaison → choix → **application** → tests.
- Environnement **Anaconda + Jupyter** : 12 notebooks exécutés, `environment.yml`, graine 42, chemins relatifs.
- Groupe de 6 : acquisition · prétraitement · EDA · apprentissage · évaluation · application/intégration.

::: notes
Membre 1. Montrer rapidement le notebook 00 (carte du projet).
:::

## 2. Les sources : 35 entrées, toutes traitées

![27 sources téléchargées, 2 partielles, 5 à accès restreint et 1 refusée.](results/figures/collection_download_status.png){width=76%}

::: notes
Membre 1. Accès restreints : ACI (payant), Maven/Databricks/Row Zero (compte), AirLabs (clé d'API).
:::

## Sélection argumentée des datasets

- ⚠ **« Railway Delay Dataset » = vols américains 2015** aux colonnes renommées « TRAIN_* » → rejeté.
- On ne prend pas « le plus gros » : on prend le plus **pertinent**.

| | Décision | Motif |
|---|---|---|
| Vols | **MFDD / BTS + météo** (2016-2024) | réel, individuel, 9 ans, météo |
| Trains | **Rijden de Treinen** (2019-2025) | réel, retards par arrêt, 7 ans |
| Rejetés | 23 sources | mono-annuels, tronqués, agrégés, synthétiques… |

::: notes
Membre 1. Montrer la preuve (notebook 01 §4) : immatriculations d'avions, codes ANC→SEA.
:::

## Datasets retenus et découpage

- Découpage **chronologique** (prédire le futur), échantillons reproductibles, fichiers bruts **intacts**.
- Trains : on échantillonne des **services entiers** (pas de mélange entre jeux).

| | Entraînement | Validation | Test |
|---|---|---|---|
| **Vols** | 2022 (513 071) | 2023 (199 364) | 2024 (188 545) |
| **Trains** | 2023 (336 679) | 2024 (353 206) | janv.–août 2025 (233 855) |

## 3. Cible et prévention de la fuite

- Démonstration (notebook 11) : en ajoutant **une seule** colonne postérieure (`DEP_DELAY`), la ROC-AUC passe de **0,65 à 0,93**.
- Garde-fous : `assert`, tests, `LEAKY_COLUMNS`.

| Connu avant le départ | Interdit (post-événement) |
|---|---|
| horaire programmé, compagnie/opérateur, lieux, calendrier, météo prévue | retard au départ, temps de roulage, heure réelle, retards des arrêts précédents |

::: notes
Membre 2. C'est le point méthodologique le plus important du projet.
:::

## Nettoyage : anomalies réelles détectées

- Vols : aucun doublon, annulations déjà retirées ; météo manquante ≈ 0,01 % → imputation par la médiane du **train**.
- Trains : arrêts sans arrivée retirés ; annulations filtrées ; libellés `service_type` harmonisés (22 → 18) ; **bus de remplacement** retirés ; **opérateur DB** exclu (retard *toujours* exactement 0 = non mesuré).
- Toutes les opérations sont **comptabilisées** (journaux JSON).

## Variables et pipeline

- Vols (20) : calendrier, distance (Haversine), compagnie, aéroports/route, durée, météo.
- Trains (14) : type de service, opérateur, gare, n° de train, calendrier, position de l'arrêt.
- `ColumnTransformer` : *one-hot* · ***target encoding* à validation croisée interne** · imputation + standardisation — **ajusté sur le train uniquement**, enregistré avec le modèle.

## 4. EDA vols : quand les vols sont-ils en retard ?

![Heure : 8 % à 5 h → 30 % à 20 h (propagation). Décembre et été : pics. · Compagnies de 16 % à 34 % ; aéroports de 15 % à 31 %.](results/figures/flight_eda_calendar.png){width=95%}

::: notes
Membre 3. Mentionner le pic de fin décembre 2022 (jusqu'à 61 % de retards) : événement non prévisible.
:::

## EDA vols : météo

![Précipitations : 20 % → 31-36 % ; vent croissant ; température en U. Effets non linéaires.](results/figures/flight_eda_distance_weather_holiday.png){width=95%}

## EDA trains

![Les retards varient selon le service, la gare et le mois.](results/figures/train_eda_service_company_station.png){width=76%}

## 5. Protocole d'apprentissage

- Validation croisée **temporelle** (`TimeSeriesSplit`), critère **PR-AUC** ; seuil choisi sur la **validation** ; **le test n'est jamais utilisé pour décider**.
- Métriques : accuracy, précision, rappel, F1, F1 macro/pondéré, ROC-AUC, PR-AUC, matrices de confusion, temps.
- Pourquoi pas l'accuracy ? Un modèle « toujours à l'heure » fait **79 %** (vols) et **94 %** (trains).

## Les 7 algorithmes

- k-NN et SVM : sous-échantillons **documentés** (coût de calcul).
- Chaque algorithme : principe, hyperparamètres, résultats et limites dans les notebooks 06 et 07.

| Dummy | Rég. logistique | Arbre | k-NN | Forêt | SVM RBF | Boosting |
|---|---|---|---|---|---|---|
| plancher | linéaire | règles | voisins | 100 arbres | marge max. | arbres séquentiels |

## 6. Résultats : comparaison

![Validation v1. Meilleure PR-AUC : boosting 0,342 (vols), forêt 0,141 (trains).](results/figures/compare_metrics_bars.png){width=76%}

::: notes
Membre 5. Les intervalles de confiance bootstrap : boosting/forêt non séparables pour les vols ; forêt clairement devant pour les trains.
:::

## Comparaison : ROC et précision-rappel

![En v1, la forêt repère un petit groupe d’arrêts à très haut risque.](results/figures/compare_roc_pr_curves.png){width=76%}

## 7. Choix des modèles finaux

- Grille **multicritères** (performance, stabilité, sur-apprentissage, coût, interprétabilité) + sensibilité aux poids.
- **Vols → Gradient Boosting**, **Trains → Forêt aléatoire recalibrée**.
- Calibration : la forêt « annonçait 50-70 % » là où la fréquence réelle est de 5-10 % (ECE 0,28) → **recalibrage sigmoïde** (ECE test v3 0,002).

## Résultats historiques des modèles v3

- Performances **modestes** mais supérieures au hasard ; beaucoup de fausses alertes.

| | Vols (2024) | Trains (janv.–août 2025) |
|---|---|---|
| Prévalence | 0,210 | 0,043 |
| **PR-AUC** | **0,341** | **0,139** |
| ROC-AUC | 0,674 | 0,700 |
| F1 / précision / rappel | 0,411 / 0,318 / 0,581 | 0,181 / 0,204 / 0,162 |

## Variables importantes dans l’étude v1

![Vols : heure programmée ≫ mois, précipitations, température. Trains : numéro de train, gare, type de service, opérateur.](results/figures/final_permutation_importance.png){width=95%}

## 8. L'application Jupyter

- `ipywidgets` dans Jupyter — **sans serveur web**. Deux onglets : ✈ Vol · 🚆 Train.
- Chaîne : saisie → **validation** → mêmes variables qu'à l'entraînement → **pipeline enregistré** (`.joblib`) → seuil → classe + probabilité + explication.
- Erreurs gérées : saisie invalide, modèle absent ; prédictions répétables sans relancer.

::: notes
Membre 6. Architecture : src/utils/inference.py (validation + prédiction) ; notebook 10 (interface).
:::

## Démonstration en direct (3 min)

1. Notebook 10 → *Restart & Run All*.
2. Onglet **Vol** → *Charger un vol réel du jeu de test* → **Prédire** → lire probabilité et seuil.
3. Saisir **origine = destination** → message d'erreur clair.
4. Onglet **Train** → *Charger un arrêt réel* → **Prédire**.

::: notes
Membre 6. Plan B si le noyau plante : ouvrir les sorties déjà enregistrées du notebook 10 (§5 test des boutons) et `results/metrics/application_examples.csv`.
:::

## 9. Tests et reproductibilité

- **83 tests** (68 réussis et 15 ignorés sans les fichiers bruts) `pytest` exécutés : schémas, cible, fuite, découpage, valeurs manquantes, modèles, saisies invalides, reproductibilité.
- Les métriques v1 sont recalculées par la suite de tests. Les métriques v3 sont reprises de l’étude de récence.
- Préparation refaite depuis le brut = tables identiques. Notebooks 10 et 11 exécutés dans la copie du livrable.

## 10. Difficultés rencontrées et solutions

- Dataset ferroviaire **mal étiqueté** → détecté et rejeté · sources restreintes → documentées, jamais contournées.
- **Fuite de cible** → garde-fous + démonstration · déséquilibre → PR-AUC, seuil.
- Scores d'entraînement **trompeurs** (target encoding, k-NN) → comparaison sur validation/test.
- Probabilités de la forêt **gonflées** → recalibrage · choix dépendant des poids → normalisation + sensibilité.

## 11. Limites et perspectives

- Limites : performances modestes · météo journalière (vols), **aucune météo** (trains) · généralisation à d'autres réseaux/périodes non garantie · intervalles bootstrap optimistes.
- Perspectives : météo horaire et trafic · propagation des retards en cours de trajet · réseau belge complet · prédiction de la **durée** · curseur de seuil dans l'application.

## Conclusion

- Démarche complète, **reproductible et honnête** : données réelles, validation chronologique, absence de fuite, comparaison multicritères.
- Vols : **gradient boosting** · Trains : **forêt aléatoire recalibrée** · application Jupyter vérifiée avec les modèles v3.
- Des **aides à l'estimation d'un risque**, pas des oracles.

**Merci — questions ?**

