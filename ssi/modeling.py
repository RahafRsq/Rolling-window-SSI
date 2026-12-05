from collections.abc import Callable

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


def xgboost_model(**overrides):
    params = dict(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, n_jobs=2,
    )
    return XGBRegressor(**(params | overrides))


def lightgbm_model():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, min_child_samples=20, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, verbosity=-1, n_jobs=2,
    )


def random_forest_model():
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                 max_features=0.33, random_state=42, n_jobs=2)


def mlp_model():
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(64, 32), alpha=.001, learning_rate_init=.001,
        max_iter=500, early_stopping=True, random_state=42,
    ))


def fitted_windows(
    panel: pd.DataFrame, features: list[str], target: str, width: int,
    make_model: Callable, year_order=None,
):
    years = sorted(panel["YEAR"].unique()) if year_order is None else year_order
    for index in range(width, len(years)):
        year = years[index]
        train_years = years[index - width:index]
        train = panel.loc[panel["YEAR"].isin(train_years)].dropna(subset=[target])
        test = panel.loc[panel["YEAR"].eq(year)].dropna(subset=[target])
        if train.empty or test.empty:
            continue

        # Impute missing values using training medians, then explain predictions for the test year.
        medians = train[features].median().fillna(0.0)
        x_train = train[features].fillna(medians)
        x_test = test[features].fillna(medians)
        model = make_model()
        model.fit(x_train, train[target])
        yield int(year), train_years, model, medians, x_train, x_test, test[target]


def attribution_function(model, x_train, mode):
    if mode == "path":
        return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values
    background = x_train.sample(n=min(100, len(x_train)), random_state=42)
    if mode == "interventional":
        return shap.TreeExplainer(
            model, data=background, feature_perturbation="interventional",
        ).shap_values
    explainer = shap.PermutationExplainer(model.predict, background, seed=42)
    max_evals = 2 * x_train.shape[1] + 1
    return lambda x: explainer(x, max_evals=max_evals, silent=True).values


def explain_windows(
    panel: pd.DataFrame, features: list[str], target: str, width: int,
    make_model: Callable, year_order=None, *, mode="path",
) -> tuple[list, pd.DataFrame]:
    explanations, metrics = [], []
    for year, train_years, model, _, x_train, x_test, y_test in fitted_windows(
        panel, features, target, width, make_model, year_order,
    ):
        predicted = model.predict(x_test)
        shap_values = attribution_function(model, x_train, mode)(x_test)
        importance = pd.Series(np.abs(shap_values).mean(axis=0), index=features)
        metrics.append({
            "year": int(year), "training_years": ",".join(map(str, train_years)),
            "target_realization_year": int(year) + 1,
            "rmse": np.sqrt(mean_squared_error(y_test, predicted)),
            "mae": mean_absolute_error(y_test, predicted),
            "r2": r2_score(y_test, predicted) if len(y_test) > 1 else np.nan,
        })
        explanations.append((int(year), importance))
    return explanations, pd.DataFrame(metrics)
