# Test prospectif du prototype vols

Mise à jour UTC : 2026-11-24 07:41

Vols enregistrés : **58**. en attente : 13 · landed : 45

Le retard est calculé à partir des heures locales prévues et réelles au même aéroport d’arrivée.
Les résultats manquants, annulations et déroutements sont comptés à part.
L’échantillon porte sur les départs suivis par l’étude. Les conclusions restent exploratoires.

Contrôle des horaires : 50/58 arrivées prévues ont un écart UTC/local non entier en heures.
Cette anomalie du flux doit être vérifiée. Le calcul du retard utilise les heures locales conservées.

Sources des résultats : AirLabs/flight (45).

## Modèle 12381ad9eea2

- 45 arrivées mesurées, 6 retards et 21 alertes.
- Vrais positifs 4, fausses alertes 17, retards manqués 2, vrais négatifs 22.
- Précision 19.0%. Rappel 66.7%.
- Taux observé de retard 13.3%. Probabilité moyenne prédite 27.6%.
- Score de Brier 0.1666.
- PR-AUC 0.176. ROC-AUC 0.573.
