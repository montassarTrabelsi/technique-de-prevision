# Plan de la soutenance orale — samedi 5 décembre 2026

> La fiche projet exige que **chaque étudiant** présente sa contribution, explique quelques parties du code, réponde aux questions et que le groupe réalise une démonstration. Ce plan est une **proposition** de répartition de la parole : les noms et les contributions réelles sont à renseigner par l'équipe.

## 1. Déroulé (≈ 25 minutes + questions)

| Ordre | Intervenant | Durée | Diapositives | Contenu | Code / notebook à savoir expliquer |
|---|---|---|---|---|---|
| 1 | **Mohamed Riahi** | 4 min | 1-7 | problème, cible `class`, objectifs, 35 sources, sélection et rejets (dont T03), datasets retenus | notebook 01 : tableau de décisions, preuve T03, SHA-256 |
| 2 | **Aziz Talbi** | 3 min | 8-10 | fuite de cible, nettoyage et anomalies, variables, pipeline | `src/preprocessing/*.py` (`clean_*`, `engineer`, `make_preprocessor`), notebooks 02-03 |
| 3 | **Montassar Trabelsi** | 3 min | 11-13 | EDA vols et trains : heure, saison, météo, gares, déséquilibre | notebooks 04-05, `src/utils/plots.py` |
| 4 | **Nathaniel Cheva** | 3 min | 14-15 | protocole chronologique, 7 algorithmes, hyperparamètres | `src/training/experiments.py` (`run_model`), `models.py`, notebooks 06-07 |
| 5 | **Dany Apossaba** | 5 min | 16-20 | comparaison, bootstrap, calibration, choix final, résultats finaux, importance | notebooks 08-09, `src/utils/metrics.py` |
| 6 | **Rami Haj Ammar** | 5 min | 21-23 | application, **démonstration en direct**, tests | `src/utils/inference.py`, notebook 10, `tests/`, notebook 11 |
| 7 | Tous | 2 min | 24-26 | difficultés, limites, perspectives, conclusion | — |

**Règles de soutenance :** chaque membre peut être interrogé sur **n'importe quelle** partie ; garder le notebook 10 ouvert (Kernel → Restart & Run All avant de commencer) ; avoir `results/metrics/application_examples.csv` en secours si le noyau plante.

## 2. Démonstration (3 minutes)

1. Notebook 10 → *Restart & Run All*. Montrer le chargement du modèle de vols à température horaire et de la forêt v3 pour les trains.
2. Onglet **Vol** : *Charger un vol réel du jeu de test* → **Prédire** → lire la probabilité, le seuil, l'explication ; comparer avec le retard réel affiché.
3. Provoquer une **erreur** (aéroports identiques) → message clair ; corriger → nouvelle prédiction (sans relancer).
4. Onglet **Train** : *Charger un arrêt réel* → **Prédire**.
5. (Si le temps le permet) exécuter notebook 11 §1 : 83 tests (68 réussis dans l’archive, 15 ignorés sans le brut).

## 3. Questions probables et éléments de réponse

| # | Question | Réponse courte (preuve) | Membre |
|---|---|---|---|
| 1 | Pourquoi ces deux datasets et pas les 33 autres ? | critères : réel, individuel, multi-années, cible ; 23 rejets argumentés (notebook 01) | 1 |
| 2 | Que faire du « Railway Delay Dataset » ? | c'est un jeu de **vols** 2015 aux colonnes renommées (immatriculations d'avions) → rejeté | 1 |
| 3 | Comment définissez-vous `class` ? Pourquoi 15 min et 5 min ? | seuil BTS 15 min ; 5 min = retard perceptible, 15 min trop rare (< 1 %) pour les trains ; sensibilité (05 §6) | 2 |
| 4 | Qu'est-ce que la fuite de cible ? Comment l'évitez-vous ? | utiliser une info postérieure au départ ; liste `LEAKY_COLUMNS`, `assert`, test, démonstration 0,65 → 0,93 | 2 |
| 5 | Pourquoi un découpage chronologique et pas un découpage aléatoire ? | on prédit le futur ; un découpage aléatoire mélange les périodes et surestime la performance | 4 |
| 6 | Qu'est-ce que le *target encoding* ? Quel risque ? | remplace une catégorie par sa fréquence de retard ; risque de fuite → validation croisée interne, ajusté sur le train | 2 |
| 7 | Pourquoi l'accuracy est-elle trompeuse ? | Dummy : 79 % (vols) et 94 % (trains) sans rien prédire ; on utilise PR-AUC, F1, rappel, précision | 3 / 5 |
| 8 | Expliquez la forêt aléatoire / le boosting / le SVM. | notebook 06 sections 5, 7, 6 : bagging d'arbres décorrélés ; arbres séquentiels corrigeant les erreurs ; marge maximale avec noyau | 4 |
| 9 | Pourquoi k-NN et SVM sur des sous-échantillons ? | coût O(n²) / inférence O(n) ; sous-échantillons documentés (20 000 / 60 000), évaluation sur 40 000 / 50 000 | 4 |
| 10 | Pourquoi le boosting pour les vols et la forêt pour les trains ? | PR-AUC, F1, stabilité, coût, intervalles de confiance ; le boosting sur-apprend le bruit des trains (09 §9) | 5 |
| 11 | Pourquoi ne pas choisir seulement le meilleur F1 ? | grille multicritères + sensibilité aux poids ; le choix dépend des priorités (09 §1) | 5 |
| 12 | Comment choisissez-vous le seuil ? | maximum de F1 **sur la validation**, appliqué tel quel au test (09 §4) | 5 |
| 13 | Les probabilités sont-elles fiables ? | vols : oui (ECE 0,010) ; trains : forêt recalibrée (ECE 0,28 → 0,015) ; Brier peu meilleur que la prévalence pour les trains | 5 |
| 14 | Que faire pour une gare ou un numéro de train inconnu ? | moyenne globale du *target encoding* ; test `test_unseen_categories_do_not_crash` | 6 |
| 15 | Comment prouvez-vous que l'application fonctionne ? | clics simulés (10 §5), exécution propre par le notebook 11 §4, 83 tests (68 réussis dans l’archive, 15 ignorés sans le brut) dont « message issu du seuil » | 6 |
| 16 | Peut-on reproduire vos résultats ? | graine 42, versions épinglées, SHA-256 des fichiers bruts, test de reproduction depuis le brut | 6 |
| 17 | Quelles sont les limites ? | températures facultatives pour les vols, scores historiques modestes, dérive, généralisation à d'autres réseaux | tous |
| 18 | Qu'amélioreriez-vous ? | prévisions de vent et de pluie figées avant départ, trafic, propagation des retards, réseau belge, durée du retard | tous |
| 19 | Avez-vous utilisé l'IA ? | outils d'assistance autorisés par la fiche ; tout le code a été relu, exécuté et testé et doit être expliqué par les étudiants | tous |

## 4. Check-list du jour J

- [ ] Portable chargé, Anaconda lancé, environnement `transport-delay` activé, projet ouvert.
- [ ] Notebook 10 exécuté une première fois (modèles chargés) ; onglet navigateur de secours avec les sorties enregistrées.
- [ ] Diaporama (`presentation/Soutenance_Prevision_Retards.pptx` ou PDF) ouvert sur la première diapositive.
- [ ] Rapport final (PDF) accessible ; `README.md` ouvert pour répondre aux questions de reproduction.
- [ ] Répartition de la parole répétée au moins une fois, chronométrée.
