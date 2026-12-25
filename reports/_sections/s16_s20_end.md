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

{{T:selection}}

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
