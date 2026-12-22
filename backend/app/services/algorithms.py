"""Candidate algorithm catalogue, search spaces and compute budgets (blueprint 6.7)."""
from __future__ import annotations

from typing import Any

PRESET_BUDGETS: dict[str, dict[str, int]] = {
    "quick": {"time_cap_seconds": 120, "max_candidates": 4, "trials": 5, "cv_folds": 3},
    "balanced": {"time_cap_seconds": 600, "max_candidates": 6, "trials": 20, "cv_folds": 5},
    "thorough": {"time_cap_seconds": 1800, "max_candidates": 8, "trials": 50, "cv_folds": 5},
}

SIMPLICITY_RANK = {
    "dummy_most_frequent": 0,
    "dummy_stratified": 0,
    "dummy_mean": 0,
    "dummy_median": 0,
    "logistic_regression": 1,
    "linear_regression": 1,
    "ridge_regression": 1,
    "knn": 2,
    "svm": 3,
    "decision_tree": 3,
    "decision_tree_regressor": 3,
    "random_forest": 4,
    "random_forest_regressor": 4,
    "extra_trees": 4,
    "extra_trees_regressor": 4,
    "hist_gradient_boosting": 5,
    "hist_gradient_boosting_regressor": 5,
    "xgboost": 6,
    "xgboost_regressor": 6,
    "lightgbm": 6,
    "lightgbm_regressor": 6,
}

DISPLAY_NAMES = {
    "dummy_most_frequent": "Dummy baseline (most frequent)",
    "dummy_stratified": "Dummy baseline (stratified)",
    "dummy_mean": "Dummy baseline (mean)",
    "dummy_median": "Dummy baseline (median)",
    "logistic_regression": "Logistic Regression",
    "linear_regression": "Linear Regression",
    "ridge_regression": "Ridge Regression",
    "decision_tree": "Decision Tree",
    "decision_tree_regressor": "Decision Tree Regressor",
    "random_forest": "Random Forest",
    "random_forest_regressor": "Random Forest Regressor",
    "extra_trees": "Extra Trees",
    "extra_trees_regressor": "Extra Trees Regressor",
    "hist_gradient_boosting": "Gradient Boosting (HistGB)",
    "hist_gradient_boosting_regressor": "Gradient Boosting Regressor (HistGB)",
    "xgboost": "XGBoost",
    "xgboost_regressor": "XGBoost Regressor",
    "lightgbm": "LightGBM",
    "lightgbm_regressor": "LightGBM Regressor",
    "svm": "Support Vector Machine (RBF)",
    "knn": "K-Nearest Neighbours",
}

FAMILY = {
    "dummy_most_frequent": "dummy",
    "dummy_stratified": "dummy",
    "dummy_mean": "dummy",
    "dummy_median": "dummy",
    "logistic_regression": "linear",
    "linear_regression": "linear",
    "ridge_regression": "linear",
    "decision_tree": "tree",
    "decision_tree_regressor": "tree",
    "random_forest": "forest",
    "random_forest_regressor": "forest",
    "extra_trees": "forest",
    "extra_trees_regressor": "forest",
    "hist_gradient_boosting": "boosting",
    "hist_gradient_boosting_regressor": "boosting",
    "xgboost": "boosting",
    "xgboost_regressor": "boosting",
    "lightgbm": "boosting",
    "lightgbm_regressor": "boosting",
    "svm": "svm",
    "knn": "knn",
}

CLASSIFICATION_ORDER = {
    "quick": ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"],
    "balanced": ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting", "xgboost", "lightgbm"],
    "thorough": [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
        "lightgbm",
        "extra_trees",
        "knn",
    ],
}
REGRESSION_ORDER = {
    "quick": ["ridge_regression", "decision_tree_regressor", "random_forest_regressor", "hist_gradient_boosting_regressor"],
    "balanced": [
        "linear_regression",
        "ridge_regression",
        "random_forest_regressor",
        "hist_gradient_boosting_regressor",
        "xgboost_regressor",
        "lightgbm_regressor",
    ],
    "thorough": [
        "linear_regression",
        "ridge_regression",
        "decision_tree_regressor",
        "random_forest_regressor",
        "hist_gradient_boosting_regressor",
        "xgboost_regressor",
        "lightgbm_regressor",
        "extra_trees_regressor",
    ],
}


def _suggest(trial, name: str, spec: tuple) -> Any:
    kind = spec[0]
    if kind == "float":
        lo, hi, log = spec[1], spec[2], (len(spec) > 3 and spec[3])
        return trial.suggest_float(name, lo, hi, log=log)
    if kind == "int":
        return trial.suggest_int(name, spec[1], spec[2])
    if kind == "cat":
        return trial.suggest_categorical(name, spec[1])
    raise ValueError(kind)


SPACES: dict[str, dict[str, tuple]] = {
    "logistic_regression": {"C": ("float", 1e-3, 1e2, True)},
    "decision_tree": {
        "criterion": ("cat", ["gini", "entropy"]),
        "max_depth": ("int", 2, 20),
        "min_samples_leaf": ("int", 1, 20),
    },
    "random_forest": {
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16, 24]),
        "min_samples_leaf": ("int", 1, 10),
        "max_features": ("cat", ["sqrt", "log2", None]),
    },
    "extra_trees": {
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16, 24]),
        "min_samples_leaf": ("int", 1, 10),
        "max_features": ("cat", ["sqrt", "log2", None]),
    },
    "hist_gradient_boosting": {
        "learning_rate": ("float", 0.01, 0.3, True),
        "max_iter": ("int", 80, 300),
        "max_leaf_nodes": ("int", 15, 63),
        "min_samples_leaf": ("int", 10, 40),
        "l2_regularization": ("float", 0.0, 5.0),
    },
    "xgboost": {
        "max_depth": ("int", 3, 8),
        "learning_rate": ("float", 0.01, 0.3, True),
        "subsample": ("float", 0.6, 1.0),
        "colsample_bytree": ("float", 0.6, 1.0),
        "reg_lambda": ("float", 0.0, 5.0),
        "min_child_weight": ("int", 1, 10),
    },
    "lightgbm": {
        "num_leaves": ("int", 15, 63),
        "learning_rate": ("float", 0.01, 0.3, True),
        "subsample": ("float", 0.6, 1.0),
        "colsample_bytree": ("float", 0.6, 1.0),
        "reg_lambda": ("float", 0.0, 5.0),
        "min_child_samples": ("int", 5, 40),
    },
    "svm": {
        "C": ("float", 0.1, 100.0, True),
        "gamma": ("cat", ["scale", 1e-3, 1e-2, 1e-1]),
    },
    "knn": {"n_neighbors": ("int", 3, 15), "weights": ("cat", ["uniform", "distance"])},
    "ridge_regression": {"alpha": ("float", 1e-3, 1e3, True)},
    "decision_tree_regressor": {
        "criterion": ("cat", ["squared_error", "friedman_mse", "absolute_error"]),
        "max_depth": ("int", 2, 20),
        "min_samples_leaf": ("int", 1, 20),
    },
    "random_forest_regressor": {
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16, 24]),
        "min_samples_leaf": ("int", 1, 10),
        "max_features": ("cat", ["sqrt", "log2", None]),
    },
    "extra_trees_regressor": {
        "max_depth": ("cat", [None, 4, 6, 8, 12, 16, 24]),
        "min_samples_leaf": ("int", 1, 10),
        "max_features": ("cat", ["sqrt", "log2", None]),
    },
    "hist_gradient_boosting_regressor": {
        "learning_rate": ("float", 0.01, 0.3, True),
        "max_iter": ("int", 80, 300),
        "max_leaf_nodes": ("int", 15, 63),
        "min_samples_leaf": ("int", 10, 40),
        "l2_regularization": ("float", 0.0, 5.0),
    },
    "xgboost_regressor": {
        "max_depth": ("int", 3, 8),
        "learning_rate": ("float", 0.01, 0.3, True),
        "subsample": ("float", 0.6, 1.0),
        "colsample_bytree": ("float", 0.6, 1.0),
        "reg_lambda": ("float", 0.0, 5.0),
        "min_child_weight": ("int", 1, 10),
    },
    "lightgbm_regressor": {
        "num_leaves": ("int", 15, 63),
        "learning_rate": ("float", 0.01, 0.3, True),
        "subsample": ("float", 0.6, 1.0),
        "colsample_bytree": ("float", 0.6, 1.0),
        "reg_lambda": ("float", 0.0, 5.0),
        "min_child_samples": ("int", 5, 40),
    },
}


def sample_params(key: str, trial, fixed: dict[str, Any] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in SPACES.get(key, {}).items():
        params[name] = _suggest(trial, name, spec)
    if fixed:
        params.update(fixed)
    return params


def default_params(key: str) -> dict[str, Any]:
    """Reasonable defaults used when tuning cannot run (e.g. budget exhausted)."""
    defaults = {
        "logistic_regression": {"C": 1.0},
        "decision_tree": {"criterion": "gini", "max_depth": 8, "min_samples_leaf": 2},
        "random_forest": {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        "extra_trees": {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        "hist_gradient_boosting": {"learning_rate": 0.08, "max_iter": 150, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
        "xgboost": {"max_depth": 5, "learning_rate": 0.08, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "min_child_weight": 1},
        "lightgbm": {"num_leaves": 31, "learning_rate": 0.08, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "min_child_samples": 20},
        "svm": {"C": 1.0, "gamma": "scale"},
        "knn": {"n_neighbors": 5, "weights": "distance"},
        "ridge_regression": {"alpha": 1.0},
        "decision_tree_regressor": {"criterion": "squared_error", "max_depth": 8, "min_samples_leaf": 2},
        "random_forest_regressor": {"max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        "extra_trees_regressor": {"max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        "hist_gradient_boosting_regressor": {"learning_rate": 0.08, "max_iter": 150, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
        "xgboost_regressor": {"max_depth": 5, "learning_rate": 0.08, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "min_child_weight": 1},
        "lightgbm_regressor": {"num_leaves": 31, "learning_rate": 0.08, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "min_child_samples": 20},
    }
    return dict(defaults.get(key, {}))


def build_estimator(key: str, params: dict[str, Any], ctx: dict[str, Any]):
    task_type = ctx["task_type"]
    seed = int(ctx.get("seed", 42))
    imbalance = bool(ctx.get("imbalance", False))
    n_classes = int(ctx.get("n_classes", 2))
    n_jobs = 2
    p = dict(default_params(key))
    p.update(params or {})
    class_weight = "balanced" if imbalance else None

    if key == "dummy_most_frequent":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="most_frequent")
    if key == "dummy_stratified":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="stratified", random_state=seed)
    if key == "dummy_mean":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")
    if key == "dummy_median":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="median")
    if key == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=float(p["C"]), max_iter=2000, class_weight=class_weight, random_state=seed)
    if key == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(
            criterion=p["criterion"], max_depth=p["max_depth"], min_samples_leaf=int(p["min_samples_leaf"]), class_weight=class_weight, random_state=seed
        )
    if key in ("random_forest", "extra_trees"):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

        cls = RandomForestClassifier if key == "random_forest" else ExtraTreesClassifier
        return cls(
            n_estimators=150,
            max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p["max_features"],
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=seed,
        )
    if key == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            learning_rate=float(p["learning_rate"]),
            max_iter=int(p["max_iter"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            l2_regularization=float(p["l2_regularization"]),
            class_weight=class_weight,
            early_stopping=False,
            random_state=seed,
        )
    if key == "xgboost":
        from xgboost import XGBClassifier

        kwargs: dict[str, Any] = {}
        if n_classes == 2 and imbalance:
            kwargs["scale_pos_weight"] = float(ctx.get("scale_pos_weight", 1.0))
        return XGBClassifier(
            n_estimators=200,
            max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]),
            subsample=float(p["subsample"]),
            colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_weight=float(p["min_child_weight"]),
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
            **kwargs,
        )
    if key == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            num_leaves=int(p["num_leaves"]),
            learning_rate=float(p["learning_rate"]),
            subsample=float(p["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_samples=int(p["min_child_samples"]),
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    if key == "svm":
        from sklearn.svm import SVC

        gamma = p["gamma"]
        return SVC(C=float(p["C"]), gamma=gamma, kernel="rbf", probability=True, class_weight=class_weight, random_state=seed, cache_size=500)
    if key == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), weights=p["weights"], n_jobs=n_jobs)
    if key == "linear_regression":
        from sklearn.linear_model import LinearRegression

        return LinearRegression()
    if key == "ridge_regression":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=float(p["alpha"]), random_state=seed)
    if key == "decision_tree_regressor":
        from sklearn.tree import DecisionTreeRegressor

        return DecisionTreeRegressor(
            criterion=p["criterion"], max_depth=p["max_depth"], min_samples_leaf=int(p["min_samples_leaf"]), random_state=seed
        )
    if key in ("random_forest_regressor", "extra_trees_regressor"):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

        cls = RandomForestRegressor if key == "random_forest_regressor" else ExtraTreesRegressor
        return cls(
            n_estimators=150,
            max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p["max_features"],
            n_jobs=n_jobs,
            random_state=seed,
        )
    if key == "hist_gradient_boosting_regressor":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            learning_rate=float(p["learning_rate"]),
            max_iter=int(p["max_iter"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            l2_regularization=float(p["l2_regularization"]),
            early_stopping=False,
            random_state=seed,
        )
    if key == "xgboost_regressor":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=200,
            max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]),
            subsample=float(p["subsample"]),
            colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_weight=float(p["min_child_weight"]),
            tree_method="hist",
            eval_metric="rmse",
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
        )
    if key == "lightgbm_regressor":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=200,
            num_leaves=int(p["num_leaves"]),
            learning_rate=float(p["learning_rate"]),
            subsample=float(p["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_samples=int(p["min_child_samples"]),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Algorithm '{key}' is not in the allow-list.")


def is_baseline_algorithm(key: str) -> bool:
    return key.startswith("dummy_")


def get_candidate_specs(task_type: str, preset: str, n_rows: int, n_classes: int) -> dict[str, Any]:
    """Select suitable candidates for the task, data size and budget preset."""
    if preset not in PRESET_BUDGETS:
        preset = "balanced"
    budget = PRESET_BUDGETS[preset]
    if task_type == "classification":
        baselines = ["dummy_most_frequent", "dummy_stratified"]
        order = list(CLASSIFICATION_ORDER[preset])
    else:
        baselines = ["dummy_mean", "dummy_median"]
        order = list(REGRESSION_ORDER[preset])

    selected: list[str] = []
    for key in order:
        if key in ("svm", "knn") and (n_rows > 5000 or n_classes > 20):
            # SVM and KNN are only suitable for small datasets. Fall back to Extra Trees.
            fallback = "extra_trees" if task_type == "classification" else "extra_trees_regressor"
            if fallback not in selected and fallback not in order[: len(selected) + 1]:
                selected.append(fallback)
            continue
        if key not in selected:
            selected.append(key)
        if len(selected) >= budget["max_candidates"]:
            break
    selected = selected[: budget["max_candidates"]]
    specs: list[dict[str, Any]] = []
    for key in baselines:
        specs.append({"key": key, "display_name": DISPLAY_NAMES[key], "family": "dummy", "is_baseline": True, "simplicity": SIMPLICITY_RANK[key]})
    for key in selected:
        specs.append(
            {
                "key": key,
                "display_name": DISPLAY_NAMES[key],
                "family": FAMILY[key],
                "is_baseline": False,
                "simplicity": SIMPLICITY_RANK[key],
            }
        )
    return {"specs": specs, "budget": budget, "preset": preset, "n_candidates": len(selected)}
