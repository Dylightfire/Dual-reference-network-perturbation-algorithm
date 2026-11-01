"""Leave-one-out IGT classification on 476 genes, [zH | zHd]. Checks Table 1 and Fig. 6c."""

from __future__ import annotations

import os
import warnings
from multiprocessing import Pool, cpu_count

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from xgboost import XGBClassifier

RANDOM_STATE = 39
PATTERN_KEEP = ("igt_peak", "t2d_onset", "progressive")
PATTERN_COUNTS = {"igt_peak": 177, "t2d_onset": 268, "progressive": 31}
OFFICIAL_XGB = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
N_PROC = min(8, max(1, (cpu_count() or 1) - 1))
ABS_TOL = 1e-6

_DEMO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FEATURE_PATH = os.path.join(_DEMO_ROOT, "features", "data", "refnull_robustz_features.csv")
_GENE_PATH = os.path.join(_DEMO_ROOT, "features", "data", "pattern_genes.csv")
_LABEL_PATH = os.path.join(_DEMO_ROOT, "GGHF", "data", "label.csv")
_NETWORK_PATH = os.path.join(_DEMO_ROOT, "GGHF", "data", "cor_network.csv")
_RESULT_DIR = os.path.join(_DEMO_ROOT, "ml", "results")

FAMILY_DISPLAY = {
    "majority": "Majority",
    "knn": "kNN",
    "logreg": "L2 Logistic",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF SVM",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "hist_gbdt": "Hist. GBDT",
    "xgboost": "XGBoost",
}
REPORT_ORDER = [
    "hist_gbdt",
    "xgboost",
    "linear_svm",
    "logreg",
    "random_forest",
    "extra_trees",
    "rbf_svm",
    "knn",
    "majority",
]
# Unrounded AUC and accuracy for Table 1 and Fig. 6c
PAPER_EXACT = {
    ("majority", "default"): (0.5, 0.5256410256410257),
    ("logreg", "default"): (0.877389584706658, 0.782051282051282),
    ("linear_svm", "default"): (0.842452208305867, 0.7435897435897436),
    ("rbf_svm", "default"): (0.8174027686222808, 0.7435897435897436),
    ("knn", "default"): (0.7841133816743573, 0.717948717948718),
    ("random_forest", "default"): (0.8526697429136454, 0.8205128205128205),
    ("extra_trees", "default"): (0.8546473302570863, 0.8205128205128205),
    ("hist_gbdt", "default"): (0.9709953856295319, 0.9102564102564102),
    ("xgboost", "default"): (0.9215557020435069, 0.8461538461538461),
    ("hist_gbdt", "nested"): (0.954515491100857, 0.9102564102564102),
    ("xgboost", "nested"): (0.9195781147000659, 0.8333333333333334),
    ("linear_svm", "nested"): (0.8806855636123929, 0.7435897435897436),
    ("logreg", "nested"): (0.8793671720500988, 0.8205128205128205),
    ("random_forest", "nested"): (0.8477257745550428, 0.782051282051282),
    ("extra_trees", "nested"): (0.8431114040870138, 0.7948717948717948),
    ("rbf_svm", "nested"): (0.8094924192485169, 0.7564102564102564),
    ("knn", "nested"): (0.7732366512854317, 0.7564102564102564),
}
PAPER_ROUNDED = {
    ("hist_gbdt", "nested"): ("0.955", "0.910"),
    ("xgboost", "nested"): ("0.920", "0.833"),
    ("linear_svm", "nested"): ("0.881", "0.744"),
    ("logreg", "nested"): ("0.879", "0.821"),
    ("random_forest", "nested"): ("0.848", "0.782"),
    ("extra_trees", "nested"): ("0.843", "0.795"),
    ("rbf_svm", "nested"): ("0.809", "0.756"),
    ("knn", "nested"): ("0.773", "0.756"),
    ("majority", "default"): ("0.500", "0.526"),
    ("hist_gbdt", "default"): ("0.971", "0.910"),
    ("xgboost", "default"): ("0.922", "0.846"),
    ("logreg", "default"): ("0.877", "0.782"),
}

_X = None
_Y = None
_SPLITS = None
_SPECS = None
_NESTED = None


def feature_gene(column: str) -> str:
    name = str(column)
    if name.startswith("zHd_"):
        gene = name[4:]
    elif name.startswith("zH_"):
        gene = name[3:]
    else:
        gene = name
    return gene[:-4] if gene.endswith("_DNB") else gene


def make_estimator(family: str, params: dict):
    kwargs = dict(params)
    if family == "majority":
        return DummyClassifier(strategy="most_frequent")
    if family == "logreg":
        return LogisticRegression(
            penalty="l2",
            solver="liblinear",
            max_iter=2000,
            random_state=RANDOM_STATE,
            **kwargs,
        )
    if family == "linear_svm":
        return LinearSVC(
            dual="auto",
            max_iter=8000,
            random_state=RANDOM_STATE,
            **kwargs,
        )
    if family == "rbf_svm":
        return SVC(kernel="rbf", random_state=RANDOM_STATE, **kwargs)
    if family == "knn":
        return KNeighborsClassifier(**kwargs)
    if family == "random_forest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **kwargs)
    if family == "extra_trees":
        return ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1, **kwargs)
    if family == "hist_gbdt":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **kwargs)
    if family == "xgboost":
        return XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            **kwargs,
        )
    raise ValueError(f"Unknown model: {family}")


def predict_score(model, x_test: np.ndarray) -> tuple[float, int]:
    pred = int(model.predict(x_test)[0])
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_test)
        if proba.shape[1] == 1:
            return float(pred), pred
        classes = list(model.classes_)
        score = float(proba[0, classes.index(1)]) if 1 in classes else 0.0
        return score, pred
    if hasattr(model, "decision_function"):
        value = np.asarray(model.decision_function(x_test), dtype=float).reshape(-1)[0]
        return float(value), pred
    return float(pred), pred


def load_matrix() -> tuple[np.ndarray, np.ndarray, pd.Index]:
    if not os.path.exists(_FEATURE_PATH):
        raise FileNotFoundError(f"Precomputed features not found: {_FEATURE_PATH}")
    features = pd.read_csv(_FEATURE_PATH, index_col=0)
    labels = pd.read_csv(_LABEL_PATH, index_col=0)
    genes = pd.read_csv(_GENE_PATH, dtype={"gene": str})
    features.index = features.index.astype(str)
    labels.index = labels.index.astype(str)
    common = features.index.intersection(labels.index)
    labels = labels.loc[common].sort_index()
    features = features.loc[labels.index]
    y = (labels["label"].astype(int) == 1).to_numpy(dtype=int)

    counts = genes.loc[genes["pattern"].isin(PATTERN_KEEP), "pattern"].value_counts().to_dict()
    if counts != PATTERN_COUNTS:
        raise ValueError(f"Pattern gene counts should be {PATTERN_COUNTS}; got {counts}")
    wanted = genes.loc[genes["pattern"].isin(PATTERN_KEEP), "gene"].astype(str)
    if wanted.nunique() != 476 or len(wanted) != 476:
        raise ValueError(f"Expected 476 pattern genes, got {len(wanted)}")

    network_genes = set(pd.read_csv(_NETWORK_PATH, index_col=0, nrows=0).columns.astype(str))
    missing_from_network = [gene for gene in wanted if gene not in network_genes]
    if missing_from_network:
        raise ValueError(f"Pattern genes missing from the hybrid network, e.g. {missing_from_network[:8]}")

    columns = [column for column in features.columns if feature_gene(column) in set(wanted)]
    matrix = features.loc[:, columns].to_numpy(dtype=float)
    if matrix.shape != (78, 952):
        raise ValueError(f"Both-channel matrix should be 78 x 952, got {matrix.shape}")
    if int(y.sum()) != 41:
        raise ValueError(f"Expected 41 IGT samples, got {int(y.sum())}")
    print(
        f"Matrix: {matrix.shape[0]} test samples, {matrix.shape[1]} [zH | zHd] features, "
        f"{int(y.sum())} positive, 476 genes",
        flush=True,
    )
    return matrix, y, labels.index


def build_default_specs() -> list[dict]:
    return [
        {"family": "majority", "scale": False, "params": {}},
        {"family": "logreg", "scale": True, "params": {"C": 1.0, "class_weight": None}},
        {"family": "linear_svm", "scale": True, "params": {"C": 1.0, "class_weight": None}},
        {"family": "rbf_svm", "scale": True, "params": {"C": 1.0, "gamma": "scale"}},
        {"family": "knn", "scale": True, "params": {"n_neighbors": 5, "weights": "distance"}},
        {
            "family": "random_forest",
            "scale": False,
            "params": {"n_estimators": 200, "max_depth": None, "max_features": "sqrt"},
        },
        {
            "family": "extra_trees",
            "scale": False,
            "params": {"n_estimators": 200, "max_depth": None, "max_features": "sqrt"},
        },
        {
            "family": "hist_gbdt",
            "scale": False,
            "params": {"max_iter": 200, "learning_rate": 0.1, "max_depth": 6},
        },
        {"family": "xgboost", "scale": False, "params": dict(OFFICIAL_XGB)},
    ]


def nested_search_space() -> dict[str, dict]:
    return {
        "logreg": {
            "scale": True,
            "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0], "clf__class_weight": [None, "balanced"]},
            "base": {"C": 1.0},
        },
        "linear_svm": {
            "scale": True,
            "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0], "clf__class_weight": [None, "balanced"]},
            "base": {"C": 1.0},
        },
        "rbf_svm": {
            "scale": True,
            "grid": {"clf__C": [0.1, 1.0, 10.0, 100.0], "clf__gamma": ["scale", 0.001, 0.01]},
            "base": {"C": 1.0, "gamma": "scale"},
        },
        "knn": {
            "scale": True,
            "grid": {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__weights": ["uniform", "distance"]},
            "base": {"n_neighbors": 5, "weights": "distance"},
        },
        "random_forest": {
            "scale": False,
            "grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [4, 6, None],
                "clf__min_samples_leaf": [1, 3],
            },
            "base": {"n_estimators": 200, "max_features": "sqrt"},
        },
        "extra_trees": {
            "scale": False,
            "grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [4, 6, None],
                "clf__min_samples_leaf": [1, 3],
            },
            "base": {"n_estimators": 200, "max_features": "sqrt"},
        },
        "hist_gbdt": {
            "scale": False,
            "grid": {
                "clf__max_iter": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 6, None],
            },
            "base": {"max_iter": 200, "learning_rate": 0.1, "max_depth": 6},
        },
        "xgboost": {
            "scale": False,
            "grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 6],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.8],
            },
            "base": dict(OFFICIAL_XGB),
        },
    }


def _init_grid(X: np.ndarray, y: np.ndarray, specs: list[dict]) -> None:
    global _X, _Y, _SPLITS, _SPECS
    _X = X
    _Y = y
    _SPECS = specs
    _SPLITS = list(LeaveOneOut().split(X, y))


def _grid_fold(task: tuple[int, int]) -> tuple[int, int, float, int]:
    spec_idx, fold_idx = task
    spec = _SPECS[spec_idx]
    train_idx, test_idx = _SPLITS[fold_idx]
    x_train = _X[train_idx]
    x_test = _X[test_idx]
    if spec["scale"]:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
    model = make_estimator(spec["family"], spec["params"])
    model.fit(x_train, _Y[train_idx])
    score, pred = predict_score(model, x_test)
    return spec_idx, fold_idx, score, pred


def _init_nested(X: np.ndarray, y: np.ndarray, nested: dict) -> None:
    global _X, _Y, _SPLITS, _NESTED
    _X = X
    _Y = y
    _NESTED = nested
    _SPLITS = list(LeaveOneOut().split(X, y))


def _nested_fold(task: tuple[str, int]) -> tuple[str, int, float, int]:
    family, fold_idx = task
    spec = _NESTED[family]
    train_idx, test_idx = _SPLITS[fold_idx]
    x_train = _X[train_idx]
    x_test = _X[test_idx]
    y_train = _Y[train_idx]
    steps = [("scale", StandardScaler() if spec["scale"] else "passthrough")]
    steps.append(("clf", make_estimator(family, spec["base"])))
    inner = StratifiedKFold(
        n_splits=min(5, max(2, int(np.min(np.bincount(y_train))))),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    search = GridSearchCV(
        Pipeline(steps),
        spec["grid"],
        scoring="roc_auc",
        cv=inner,
        n_jobs=1,
        refit=True,
    )
    search.fit(x_train, y_train)
    score, pred = predict_score(search.best_estimator_, x_test)
    return family, fold_idx, score, pred


def run_default(X: np.ndarray, y: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, float, float]]:
    specs = build_default_specs()
    tasks = [(spec_idx, fold_idx) for spec_idx in range(len(specs)) for fold_idx in range(len(y))]
    print(f"Default LOO: {len(specs)} models x {len(y)} folds = {len(tasks)} fits", flush=True)
    packed = []
    with Pool(processes=N_PROC, initializer=_init_grid, initargs=(X, y, specs)) as pool:
        for done, row in enumerate(pool.imap_unordered(_grid_fold, tasks, chunksize=4), start=1):
            packed.append(row)
            if done % 100 == 0 or done == len(tasks):
                print(f"    {done}/{len(tasks)}", flush=True)
    packed.sort()
    out = {}
    for spec_idx, spec in enumerate(specs):
        scores = np.zeros(len(y))
        preds = np.zeros(len(y), dtype=int)
        for found_idx, fold_idx, score, pred in packed:
            if found_idx == spec_idx:
                scores[fold_idx] = score
                preds[fold_idx] = pred
        auc = float(roc_auc_score(y, scores))
        acc = float(accuracy_score(y, preds))
        out[spec["family"]] = (scores, preds, auc, acc)
        print(f"    {FAMILY_DISPLAY[spec['family']]:<14} AUC={auc:.4f}  Acc={acc:.4f}", flush=True)
    return out


def run_nested(X: np.ndarray, y: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, float, float]]:
    nested = nested_search_space()
    families = list(nested)
    tasks = [(family, fold_idx) for family in families for fold_idx in range(len(y))]
    print(
        f"Nested LOO: {len(families)} models x {len(y)} folds = {len(tasks)} inner searches",
        flush=True,
    )
    packed = []
    with Pool(processes=N_PROC, initializer=_init_nested, initargs=(X, y, nested)) as pool:
        for done, row in enumerate(pool.imap_unordered(_nested_fold, tasks, chunksize=1), start=1):
            packed.append(row)
            if done % 20 == 0 or done == len(tasks):
                print(f"    {done}/{len(tasks)}", flush=True)
    out = {}
    for family in families:
        scores = np.zeros(len(y))
        preds = np.zeros(len(y), dtype=int)
        for found_family, fold_idx, score, pred in packed:
            if found_family == family:
                scores[fold_idx] = score
                preds[fold_idx] = pred
        auc = float(roc_auc_score(y, scores))
        acc = float(accuracy_score(y, preds))
        out[family] = (scores, preds, auc, acc)
        print(f"    {FAMILY_DISPLAY[family]:<14} AUC={auc:.4f}  Acc={acc:.4f}", flush=True)
    return out


def _paper_text(family: str, evaluation: str, auc: float, acc: float) -> str:
    rounded = PAPER_ROUNDED.get((family, evaluation))
    if rounded is None:
        return ""
    return f"paper {rounded[0]} / {rounded[1]}"


def compare_and_write(
    y: np.ndarray,
    sample_ids: pd.Index,
    default: dict[str, tuple[np.ndarray, np.ndarray, float, float]],
    nested: dict[str, tuple[np.ndarray, np.ndarray, float, float]],
) -> None:
    rows = []
    mismatches = []

    print(flush=True)
    print(f"{'Model':<14} {'Setting':<12} {'AUC':>10} {'Accuracy':>10}  Paper", flush=True)
    seen = set()
    for evaluation, block in (("nested", nested), ("default", default)):
        families = REPORT_ORDER if evaluation == "nested" else list(default)
        if evaluation == "nested":
            families = [family for family in REPORT_ORDER if family in block]
        for family in families:
            if family not in block:
                continue
            key = (family, evaluation)
            if key in seen:
                continue
            seen.add(key)
            _, _, auc, acc = block[family]
            expected = PAPER_EXACT[key]
            matched = abs(auc - expected[0]) <= ABS_TOL and abs(acc - expected[1]) <= ABS_TOL
            if not matched:
                mismatches.append((family, evaluation, auc, acc, expected))
            rows.append(
                {
                    "family": family,
                    "display": FAMILY_DISPLAY[family],
                    "evaluation": "nested_loo" if evaluation == "nested" else "default_loo",
                    "AUC": auc,
                    "Accuracy": acc,
                    "paper_AUC": expected[0],
                    "paper_Accuracy": expected[1],
                    "match": matched,
                }
            )
            label = "nested LOO" if evaluation == "nested" else "default LOO"
            paper = _paper_text(family, evaluation, auc, acc)
            flag = "match" if matched else "mismatch"
            print(
                f"{FAMILY_DISPLAY[family]:<14} {label:<12} {auc:10.6f} {acc:10.6f}  {paper}  {flag}",
                flush=True,
            )

    os.makedirs(_RESULT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(_RESULT_DIR, "loo_metrics.csv"), index=False)

    predictions = pd.DataFrame({"id": sample_ids.astype(str), "y_true": y})
    for family, (scores, preds, _, _) in default.items():
        predictions[f"{family}_default_score"] = scores
        predictions[f"{family}_default_pred"] = preds
    for family, (scores, preds, _, _) in nested.items():
        predictions[f"{family}_nested_score"] = scores
        predictions[f"{family}_nested_pred"] = preds
    predictions.to_csv(os.path.join(_RESULT_DIR, "loo_predictions.csv"), index=False)
    print(f"Wrote: {os.path.join(_RESULT_DIR, 'loo_metrics.csv')}", flush=True)

    if mismatches:
        print("Mismatch with the paper:", flush=True)
        for family, evaluation, auc, acc, expected in mismatches:
            print(
                f"  {family} {evaluation}: AUC {auc} vs {expected[0]}, Acc {acc} vs {expected[1]}",
                flush=True,
            )
        raise SystemExit(1)
    print("LOO results match Table 1 and Fig. 6c.", flush=True)


def main() -> None:
    matrix, y, sample_ids = load_matrix()
    default = run_default(matrix, y)
    nested = run_nested(matrix, y)
    compare_and_write(y, sample_ids, default, nested)


if __name__ == "__main__":
    main()
