"""Model zoo: the seven supervised algorithms compared for flights and trains.

Every model is a scikit-learn Pipeline [preprocessor -> classifier]; the preprocessor (one-hot / target encoding /
imputation / scaling) is therefore fitted on training data only, including inside cross-validation folds.
"""
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.utils.paths import RANDOM_STATE as RS

# (display name) -> dict(estimator, params, fit_rows, eval_rows, tune)
#   fit_rows  : max number of (chronologically spread) training rows used for the final fit (None = all)
#   eval_rows : max number of validation/test rows scored (None = all) - SVM / KNN are too slow on the full sets
#   tune      : number of random hyper-parameter draws evaluated with time-aware cross-validation


def model_zoo(make_preprocessor):
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor()), ("clf", clf)])

    return {
        "Dummy (prior)": dict(
            estimator=pipe(DummyClassifier(strategy="prior")), params={}, fit_rows=50_000, eval_rows=None, tune=0),
        "Logistic Regression": dict(
            estimator=pipe(LogisticRegression(max_iter=300, class_weight="balanced", random_state=RS)),
            params={"clf__C": loguniform(1e-3, 1e1)}, fit_rows=None, eval_rows=None, tune=5),
        "Decision Tree": dict(
            estimator=pipe(DecisionTreeClassifier(class_weight="balanced", random_state=RS)),
            params={"clf__max_depth": [4, 6, 8, 10, 14], "clf__min_samples_leaf": [20, 50, 100, 200, 500]},
            fit_rows=None, eval_rows=None, tune=8),
        "K-Nearest Neighbors": dict(
            estimator=pipe(KNeighborsClassifier(n_jobs=-1)),
            params={"clf__n_neighbors": [15, 31, 51, 101], "clf__weights": ["uniform", "distance"]},
            fit_rows=60_000, eval_rows=50_000, tune=4),
        "Random Forest": dict(
            estimator=pipe(RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=RS)),
            params={"clf__max_depth": [10, 14, 18], "clf__min_samples_leaf": [50, 100, 200], "clf__max_features": ["sqrt", 0.5]},
            fit_rows=None, eval_rows=None, tune=5),
        "SVM (RBF)": dict(
            estimator=pipe(SVC(kernel="rbf", class_weight="balanced", cache_size=1000, random_state=RS)),
            params={"clf__C": [0.5, 1.0, 2.0], "clf__gamma": ["scale", 0.02]},
            fit_rows=20_000, eval_rows=40_000, tune=3),
        "Gradient Boosting (HGB)": dict(
            estimator=pipe(HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=RS)),
            params={"clf__learning_rate": [0.05, 0.1, 0.2], "clf__max_leaf_nodes": [15, 31, 63],
                    "clf__max_iter": [150, 250], "clf__l2_regularization": [0.0, 1.0], "clf__min_samples_leaf": [50, 200]},
            fit_rows=None, eval_rows=None, tune=8),
    }
