---
title: "Livrable 3 — Application de prédiction, tests et rapport mis à jour"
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
  
  **Livrable 3** — date limite : lundi 30 novembre 2026.
  
  **Contenu :** modèles enregistrés (`models/`), application interactive `ipywidgets`, exemples de prédiction, tests de l'application, difficultés, limites, conclusion. Le **rapport complet mis à jour** est `reports/final_report/`. **Code source, données et instructions d'exécution :** voir le `README.md` et le guide Blackboard (`docs/`).
  
---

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


# Annexe — Instructions d'exécution (Windows 11)

```bat
conda env create -f environment.yml
conda activate transport-delay
jupyter notebook
```

Ouvrir `notebooks/10_Prediction_Application.ipynb`, *Kernel → Restart & Run All*. Ordre d'exécution complet 00 → 11 et dépannage : `README.md`.
