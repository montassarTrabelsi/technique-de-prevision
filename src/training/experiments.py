"""Training / tuning / evaluation protocol shared by notebooks 06 and 07 (flights and trains).

Protocol
--------
* chronological split  train < validation < test (see src.utils.paths); the test set is never used for tuning;
* hyper-parameters: RandomizedSearchCV with TimeSeriesSplit (3 folds, no shuffling) on a chronologically ordered
  subsample of the training set, scoring = average precision (PR-AUC, threshold independent);
* the decision threshold is chosen on the VALIDATION set only (max F1) and then applied unchanged to the test set;
* results are cached (JSON + scores) so notebooks can be re-run quickly; `force=True` retrains everything.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.utils.metrics import best_f1_threshold, evaluate, get_scores
from src.utils.paths import EXPERIMENTS, RANDOM_STATE

warnings.filterwarnings("ignore")


def _spread(n_total, n_keep):
    """Indices of n_keep rows evenly spread over a chronologically sorted frame (keeps the time order)."""
    if n_keep is None or n_keep >= n_total:
        return np.arange(n_total)
    return np.linspace(0, n_total - 1, n_keep).astype(int)


def _random(n_total, n_keep, seed):
    if n_keep is None or n_keep >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n_keep, replace=False))


def run_model(tag, name, spec, data, tune_rows=120_000, force=False, verbose=True):
    """data = dict(Xtr, ytr, Xva, yva, Xte, yte) (DataFrames/Series, train sorted chronologically)."""
    key = f"{tag}_{name.replace(' ', '_').replace('(', '').replace(')', '')}"
    res_file = EXPERIMENTS / f"{key}.json"
    if res_file.exists() and not force:
        if verbose:
            print(f"[cache] {name}")
        return json.loads(res_file.read_text(encoding="utf-8"))
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    est = clone(spec["estimator"])
    out = {"model": name, "tag": tag}

    # ---- 1. time-aware hyper-parameter search -----------------------------------------------------------------
    best, cv_mean, cv_std, t_search = {}, float("nan"), float("nan"), 0.0
    if spec["tune"] and spec["params"]:
        idx = _spread(len(Xtr), min(tune_rows, spec["fit_rows"] or tune_rows))
        t0 = time.time()
        search = RandomizedSearchCV(est, spec["params"], n_iter=spec["tune"], cv=TimeSeriesSplit(n_splits=3),
                                    scoring="average_precision", random_state=RANDOM_STATE, n_jobs=1, refit=False)
        search.fit(Xtr.iloc[idx], ytr.iloc[idx])
        t_search = time.time() - t0
        best = search.best_params_
        cv_mean = float(search.cv_results_["mean_test_score"][search.best_index_])
        cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
        cv_table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
        out["cv_results"] = [{"params": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in p.items()},
                              "mean": float(m), "std": float(s)} for p, m, s in cv_table.itertuples(index=False)]
        est.set_params(**best)
    out.update(best_params={k: (v.item() if isinstance(v, np.generic) else v) for k, v in best.items()},
               cv_pr_auc_mean=cv_mean, cv_pr_auc_std=cv_std, search_seconds=t_search)

    # ---- 2. final fit on the training data ------------------------------------------------------------------
    fi = _spread(len(Xtr), spec["fit_rows"])
    t0 = time.time()
    est.fit(Xtr.iloc[fi], ytr.iloc[fi])
    out["fit_seconds"] = time.time() - t0
    out["fit_rows"] = int(len(fi))

    # ---- 3. scoring (validation / test / a training subsample to diagnose over-fitting) -----------------------
    vi = _random(len(Xva), spec["eval_rows"], RANDOM_STATE)
    ti = _random(len(Xte), spec["eval_rows"], RANDOM_STATE + 1)
    t0 = time.time()
    s_va = get_scores(est, Xva.iloc[vi])
    pred_secs = time.time() - t0
    out["predict_seconds_per_1000_rows"] = 1000 * pred_secs / len(vi)
    s_te = get_scores(est, Xte.iloc[ti])
    tri = _random(len(fi), min(60_000, len(fi)), RANDOM_STATE + 2)
    s_tr = get_scores(est, Xtr.iloc[fi].iloc[tri])
    y_va, y_te, y_trs = yva.iloc[vi].to_numpy(), yte.iloc[ti].to_numpy(), ytr.iloc[fi].iloc[tri].to_numpy()

    default_thr = 0.0 if not hasattr(est, "predict_proba") else 0.5
    thr, f1_opt = best_f1_threshold(y_va, s_va) if len(np.unique(s_va)) > 1 else (default_thr, float("nan"))
    out["eval_rows_val"], out["eval_rows_test"] = int(len(vi)), int(len(ti))
    out["val_default"] = evaluate(y_va, s_va, default_thr)
    out["val_tuned"] = evaluate(y_va, s_va, thr)          # threshold optimised on validation (optimistic by construction)
    out["test_default"] = evaluate(y_te, s_te, default_thr)
    out["test_tuned"] = evaluate(y_te, s_te, thr)         # validation threshold applied to the untouched test set
    out["train_default"] = evaluate(y_trs, s_tr, default_thr)
    out["train_tuned"] = evaluate(y_trs, s_tr, thr)
    out["threshold_val_best_f1"] = thr
    np.savez_compressed(EXPERIMENTS / f"{key}_scores.npz", y_val=y_va, s_val=s_va, y_test=y_te, s_test=s_te)
    res_file.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if verbose:
        v = out["val_tuned"]
        print(f"[done]  {name:26s} fit {out['fit_seconds']:6.1f}s | val PR-AUC {v['pr_auc']:.3f} ROC-AUC {v['roc_auc']:.3f} "
              f"F1@thr {v['f1']:.3f} | cv {cv_mean:.3f}±{cv_std:.3f}")
    return out


def results_table(results, split="val", tuned=True):
    """One row per model: all requested metrics + cost columns."""
    rows = []
    for r in results:
        m = r[f"{split}_{'tuned' if tuned else 'default'}"]
        rows.append({"model": r["model"], "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "f1_macro": m["f1_macro"], "f1_weighted": m["f1_weighted"], "roc_auc": m["roc_auc"],
                     "pr_auc": m["pr_auc"], "threshold": m["threshold"], "fit_s": r["fit_seconds"],
                     "predict_s_per_1000": r["predict_seconds_per_1000_rows"], "eval_rows": m["n"]})
    return pd.DataFrame(rows).set_index("model")
