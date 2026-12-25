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

{{T:app_examples}}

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

{{T:tests}}

Les tests portent sur : la **disponibilité des fichiers** (bruts et traités), les **colonnes et types attendus**, la **cohérence de la cible** (`class` = seuil appliqué au retard), l'**absence de variables post-événement**, le **découpage chronologique** et l'absence de doublons entre jeux, la **gestion des valeurs manquantes**, le **chargement des modèles**, la compatibilité des entrées, des **prédictions valides et déterministes** pour les vols et les trains, la **cohérence entre les métriques annoncées et recalculées** (PR-AUC et ROC-AUC de test recalculées à partir des modèles enregistrés, écart < 10⁻⁶), le **rejet des saisies invalides**, la gestion d'un **modèle absent ou corrompu**, et la **reproductibilité** (la préparation refaite à partir des fichiers bruts redonne exactement les tables traitées ; un ré-entraînement est identique).

## 15.2 Validation par le notebook 11

La suite contrôle les modèles v1 de référence et l'interface Streamlit. Le notebook 11 exécute cette suite, mesure l'effet de la fuite de cible, rejoue un entraînement léger et réexécute l'application Jupyter dans un noyau propre. Il vérifie le chargement des modèles du livrable, les prédictions, les erreurs de saisie et la structure des douze notebooks. Il enregistre le résultat dans `results/metrics/validation_report.json`.

## 15.3 Limites de la validation

Les tests attestent de la **cohérence technique** et de la **reproductibilité** ; ils ne garantissent pas la performance prédictive hors de la période et des réseaux étudiés. Les tests qui lisent les fichiers bruts volumineux sont *ignorés* (et signalés comme tels) sur une machine qui n'a pas ces fichiers.
