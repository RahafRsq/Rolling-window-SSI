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


def explain_windows(
    panel: pd.DataFrame, features: list[str], target: str, width: int,
    make_model: Callable, year_order=None,
) -> tuple[list, pd.DataFrame]:
    explanations, metrics = [], []
    years = sorted(panel["YEAR"].unique()) if year_order is None else year_order
    for index in range(width, len(years)):
        year = years[index]
        train_years = years[index - width:index]
        train = panel.loc[panel["YEAR"].isin(train_years)].dropna(subset=[target])
        test = panel.loc[panel["YEAR"].eq(year)].dropna(subset=[target])
        if train.empty or test.empty:
            continue

        # Impute missing values using training medians, then explain predictions for the test year.
        medians = train[features].median()
        x_train = train[features].fillna(medians)
        x_test = test[features].fillna(medians)
        model = make_model()
        model.fit(x_train, train[target])
        predicted = model.predict(x_test)
        shap_values = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values(x_test)
        importance = pd.Series(np.abs(shap_values).mean(axis=0), index=features)
        metrics.append({
            "year": int(year), "training_years": ",".join(map(str, train_years)),
            "target_realization_year": int(year) + 1,
            "rmse": np.sqrt(mean_squared_error(test[target], predicted)),
            "mae": mean_absolute_error(test[target], predicted),
            "r2": r2_score(test[target], predicted) if len(test) > 1 else np.nan,
        })
        explanations.append((int(year), importance))
    return explanations, pd.DataFrame(metrics)
