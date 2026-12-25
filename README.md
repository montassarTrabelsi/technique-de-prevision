# Prochains départs — risque de retard des vols et trains à venir

Le prototype Streamlit utilise les mêmes modèles v3 que le livrable 3. Il charge les pipelines entraînés depuis `models/v3/` avec scikit-learn 1.7.2.

## Sources de données

| Besoin | Source | Clé |
|---|---|---|
| Vols à venir (États-Unis, environ 10 h à l'avance) | AirLabs `schedules` | variable `AIRLABS_API_KEY` |
| Trains à venir (Pays-Bas) | NS Reisinformatie (`departures`, `journey`, `stations`) | variable `NS_API_KEY` |
| Météo prévue (vols) | Open-Meteo | aucune |

Les clés sont des **variables d'environnement utilisateur Windows** : elles ne sont écrites dans aucun fichier du projet.
Après leur création, ouvrez un **nouveau** terminal (les terminaux déjà ouverts ne les voient pas ; l'application sait
aussi les relire dans le registre Windows).

## Lancer

```bat
conda activate base
cd /d "C:\Users\momor\Documents\DSPrévison\Transport_Delay_Live"
python -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Le lanceur `Lancer_Application_Live.bat` ouvre le prototype sur <http://127.0.0.1:8502>.

## Ce que fait chaque onglet

* **Vols** : choisir un aéroport de départ + une compagnie et/ou une destination → vols à venir, météo prévue aux deux aéroports,
  probabilité de retard ≥ 15 min et classe « risque élevé / faible ».
* **Trains** : choisir une gare → prochains passages, risque d'arriver en retard (≥ 5 min) dans cette gare (ou à son terminus
  si le train y commence) ; puis détail du risque sur le reste du parcours d'un train.

## Limites

* **AirLabs gratuit** : 1 000 requêtes par mois, 50 vols par recherche (la pagination ne donne rien de plus). Sur un grand
  aéroport il faut filtrer par compagnie ou destination, sinon on ne reçoit que des vols déjà partis. Les résultats sont gardés
  10 minutes en mémoire pour économiser le quota.
* **NS** : 300 requêtes par 5 minutes (offre gratuite). Chaque départ évalué demande un appel « parcours » ; le tableau en fait
  jusqu'à 30 d'un coup (mis en cache 2 minutes).
* **Périodes d'entraînement** : vols de 2022 à juin 2023 et trains de 2023 à juin 2024. Les performances historiques peuvent différer de celles sur les horaires actuels.
* **Météo prévue ≠ observée** : le modèle a appris avec la météo observée.
* Le retard déjà annoncé (compagnie ou NS) est affiché pour information mais **jamais donné au modèle**.

## Modèles utilisés

| Domaine | Modèle | Détails |
|---|---|---|
| Vols | **v3** | HistGradientBoosting, 9 643 263 vols, seuil 0,2103. PR-AUC historique 0,341 (test 2024). |
| Trains | **v3** | Forêt aléatoire calibrée, 8 517 247 arrêts, seuil 0,1403. PR-AUC historique 0,139 (test 2025). |

La paire précédente (vols v1, trains v2) est conservée dans `models/`. Pour y revenir, régler `MODELS_DIR` sur `PROJECT_ROOT / "models"` dans `src/utils/paths.py`, puis relancer le prototype.

## Fichiers

* `app.py` : interface Streamlit.
* `live_data.py` : appels aux API, construction des variables, notation par les modèles.
* `src/`, `models/v3/` : code d'inférence et modèles utilisés par le prototype.
* `tools/` : scripts de diagnostic et de suivi ; `PROMPT_CODEX.md` : prompt de reprise pour Codex.

## Étude des vols avant et après l’arrivée

Depuis `Transport_Delay_Live/`, avec l’environnement Anaconda du prototype :

```powershell
python -B tools/flight_study.py capture
python -B tools/flight_study.py collect
python -B tools/flight_study.py report
```

`capture` ajoute les départs programmés à au moins 15 minutes. Il conserve la première prédiction et son horaire, le seuil et la version du modèle, les entrées météo et les horaires prévus. On peut relancer cette commande pour couvrir un autre créneau. Les prédictions sont calculées par le même code que le prototype.

`collect` consulte la fiche individuelle AirLabs à partir de 75 minutes après l’arrivée prévue. Il rapproche le numéro de vol, la route et l’heure de départ programmée. Le retard est calculé en minutes entre les heures locales réelles et prévues au même aéroport d’arrivée. Une arrivée manquante reste en attente. Le seuil de retard est de 15 minutes. Pour consulter l’autre source AirLabs, ajouter `--source historical`. Sur le premier lot, cette source a renvoyé des occurrences anciennes.

`follow` attend la dernière arrivée prévue plus 75 minutes, puis effectue un relevé limité. Le PC doit rester allumé. Si le processus est interrompu, `collect` reprend sur les vols dont le résultat manque.

Le dossier local `logs/etude_vols/` contient la base, le tableau `vols.csv` et le `bilan.md` avec les taux d’alertes correctes, les retards manqués et la couverture. Les annulations, déroutements et correspondances non établies restent hors des métriques de classification. L’arrivée réelle suit la définition du fournisseur. Les résultats sont à interpréter à l’échelle de l’échantillon suivi. [Fiche individuelle AirLabs](https://airlabs.co/docs/flight) · [Historique AirLabs](https://airlabs.co/docs/historical)
