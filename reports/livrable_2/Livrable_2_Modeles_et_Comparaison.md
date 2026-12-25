---
title: "Livrable 2 — Modèles supervisés, évaluation et étude comparative"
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
  
  **Livrable 2** — date limite : lundi 23 novembre 2026.
  
  **Contenu :** méthodologie d'apprentissage, sept algorithmes, hyperparamètres, métriques, comparaison, analyse du sur- et du sous-apprentissage, sélection et justification des modèles finaux. **Preuves exécutables :** notebooks 06 à 09. **Rappel des données :** vols 2022/2023/2024 (MFDD / BTS + météo), trains 2023/2024/janv.-août 2025 (Rijden de Treinen) — voir le livrable 1.
  
---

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

Les scores sont comparés sur les mêmes observations à l'intérieur de chaque domaine. Les dates diffèrent de celles de l'étude v1. Le bootstrap par jours tient compte d'une partie de la dépendance entre trajets. Les deux applications du livrable 3 utilisent les fichiers de models/v3/.
