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
