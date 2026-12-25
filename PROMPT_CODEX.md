# Brief de reprise du projet

Le fichier de suivi était absent au contrôle du 25 novembre 2026. Ce brief réunit les informations vérifiées pour la reprise.

````text
Le projet prévoit le risque de retard des vols américains et des trains néerlandais. Répondre en français. Travailler sous Windows avec le Python de C:\Users\momor\anaconda3\python.exe et scikit-learn 1.7.2.

Transport_Delay_Livrable_3 contient la version finale. Le lanceur projet ouvre Streamlit sur 8504 et le lanceur Jupyter ouvre les notebooks du livrable. Les deux chargent models/final/flight_model.joblib, un HGB à températures horaires facultatives, et models/v3/train_model.joblib, la forêt calibrée avec date du service. Les résultats de validation sont dans experiments_recence/results/ et dans la section 14.9 du rapport. Le ZIP de remise est dans Blackboard_Submission/.

Transport_Delay_Live est le prototype sur 8502. Il charge sa propre paire v3 dans models/v3/. L'étude prospective des vols est dans logs/etude_vols/bilan.md. Un branchement de modèle exige l'accord de l'utilisateur. Les clés AirLabs et NS proviennent des variables d'environnement AIRLABS_API_KEY et NS_API_KEY. Préserver les clés hors des fichiers et journaux.

Transport_Delay_Prediction est le projet de référence. Ses 13 CSV dans data/raw sont des liens NTFS vers la collection Transport_Delay_Datasets. Préserver les deux dossiers conformément à AGENTS.md. Le nettoyage autorisé le 25 novembre a porté uniquement sur les doublons listés dans le journal. Les ZIP des fournisseurs restent sous _original_download. Flight_Tab conserve ses neuf CSV.

Les décisions sur les modèles se prennent sur validation chronologique ou croisée. Le jeu de test est réservé aux évaluations déjà consignées. Mettre à jour ce brief et le journal après chaque étape importante.
````

## Journal

- **25/11/2026** — Sur demande explicite, suppression de huit ZIP de regroupement de données et des dossiers extraits `Flight_chain` et `Flight_network`, après comparaison des tailles et CRC avec les originaux. Environ 38,7 Go libérés. Conservation de `part00_Metadata_Scripts.zip` car deux documents y ont un contenu différent. Les ZIP fournisseurs, les 13 CSV bruts et les fichiers des applications ont été vérifiés après le nettoyage.
