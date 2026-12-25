"""Variables de volume « statiques » de la v2 (déployables).

Parts de trafic mesurées sur l'ANNÉE D'ENTRAÎNEMENT uniquement, puis figées dans le modèle. Ce sont des informations d'horaire
connues à l'avance (taille de l'aéroport / de la gare, trafic à cette heure, fréquence de la ligne) : elles n'utilisent AUCUN retard
observé. La classe vit dans le package `src` pour que les modèles sauvegardés (joblib) se rechargent depuis n'importe quel projet
qui contient ce fichier (ex. Transport_Delay_Live).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

STATIC_SPECS = {
    "flights": [("orig_share", ["origin"]), ("dest_share", ["dest"]), ("route_share", ["route"]),
                ("carrier_share", ["carrier"]), ("carrier_at_origin_share", ["carrier", "origin"]),
                ("orig_hour_share", ["origin", "dep_hour"]), ("dest_arr_hour_share", ["dest", "dep_hour"])],
    "trains": [("station_share", ["station_code"]), ("station_hour_share", ["station_code", "sched_hour", "is_weekend"]),
               ("train_share", ["train_number"]), ("type_hour_share", ["service_type", "sched_hour"]),
               ("station_type_share", ["station_code", "service_type"])],
}


class StaticFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, domain="flights"):
        self.domain = domain

    @property
    def new_columns(self):
        return [n for n, _ in STATIC_SPECS[self.domain]]

    def fit(self, X, y=None):
        n = float(len(X))
        self.tables_ = []
        for name, cols in STATIC_SPECS[self.domain]:
            t = X.groupby(cols, observed=True).size().rename(name).reset_index()
            t[name] = np.log(t[name] / n)
            self.tables_.append((cols, t))
        return self

    def transform(self, X):
        out = X.copy()
        for cols, t in self.tables_:
            out[t.columns[-1]] = X[cols].merge(t, on=cols, how="left")[t.columns[-1]].to_numpy()
        return out
