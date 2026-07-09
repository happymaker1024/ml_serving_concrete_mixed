"""concrete_regression_rf_gb_tuning_only.ipynb 의 학습 파이프라인을 그대로 실행해
models/best_concrete_rf_gb_model.pkl 을 생성한다.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from ml_predict import add_concrete_features, FEATURE_COLUMNS, TARGET_COL, MODEL_PATH

RANDOM_STATE = 42
N_JOBS = -1
N_ITER = 15


def evaluate_regression(y_true, y_pred):
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    data_path = Path("data") / "concrete_data.csv"
    df = pd.read_csv(data_path)
    print("데이터 크기:", df.shape)

    X_raw = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].copy()

    X = add_concrete_features(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rf_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=N_JOBS)),
    ])
    rf_param_dist = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.7, 1.0],
        "model__bootstrap": [True, False],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=rf_param_dist,
        n_iter=N_ITER,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=1,
        return_train_score=True,
    )
    rf_search.fit(X_train, y_train)
    print("RandomForest 최적 파라미터:", rf_search.best_params_)

    gb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    gb_param_dist = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4, 5],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [None, "sqrt", "log2", 0.8],
    }
    gb_search = RandomizedSearchCV(
        estimator=gb_pipeline,
        param_distributions=gb_param_dist,
        n_iter=N_ITER,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=1,
        return_train_score=True,
    )
    gb_search.fit(X_train, y_train)
    print("GradientBoosting 최적 파라미터:", gb_search.best_params_)

    models = {
        "RandomForest_Tuned": rf_search.best_estimator_,
        "GradientBoosting_Tuned": gb_search.best_estimator_,
    }

    test_results = []
    for model_name, model in models.items():
        metrics = evaluate_regression(y_test, model.predict(X_test))
        metrics["Model"] = model_name
        test_results.append(metrics)

    test_result_df = (
        pd.DataFrame(test_results)
        .loc[:, ["Model", "RMSE", "MAE", "R2"]]
        .sort_values("RMSE")
        .reset_index(drop=True)
    )
    print(test_result_df.round(4))

    best_model_name = test_result_df.loc[0, "Model"]
    best_model = models[best_model_name]
    print("최종 선택 모델:", best_model_name)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print("모델 저장 완료:", MODEL_PATH)


if __name__ == "__main__":
    main()
