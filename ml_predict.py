"""concrete_regression_rf_gb_tuning_only.ipynb 의 전처리/예측 로직 모듈화.

학습된 모델(models/best_concrete_rf_gb_model.pkl)을 불러와
원본 8개 입력 컬럼만 가진 데이터프레임으로부터 압축강도를 예측한다.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "best_concrete_rf_gb_model.pkl"

TARGET_COL = "concrete_compressive_strength"

FEATURE_COLUMNS = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]


def add_concrete_features(X: pd.DataFrame) -> pd.DataFrame:
    """콘크리트 배합비 기반 파생변수를 추가한다 (노트북 4번 셀과 동일)."""
    X = X.copy()
    eps = 1e-6

    cement = X["cement"]
    slag = X["blast_furnace_slag"]
    fly_ash = X["fly_ash"]
    water = X["water"]
    superplasticizer = X["superplasticizer"]
    coarse = X["coarse_aggregate"]
    fine = X["fine_aggregate"]
    age = X["age"]

    binder_total = cement + slag + fly_ash
    aggregate_total = coarse + fine

    X["binder_total"] = binder_total
    X["water_binder_ratio"] = water / (binder_total + eps)
    X["cement_binder_ratio"] = cement / (binder_total + eps)
    X["slag_binder_ratio"] = slag / (binder_total + eps)
    X["flyash_binder_ratio"] = fly_ash / (binder_total + eps)
    X["aggregate_total"] = aggregate_total
    X["aggregate_binder_ratio"] = aggregate_total / (binder_total + eps)
    X["fine_coarse_ratio"] = fine / (coarse + eps)
    X["sp_binder_ratio"] = superplasticizer / (binder_total + eps)
    X["log_age"] = np.log1p(age)

    return X


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {model_path}\n"
            "먼저 train_model.py 를 실행해 모델을 생성하세요."
        )
    return joblib.load(model_path)


def predict_from_raw(raw_df: pd.DataFrame, model=None) -> pd.DataFrame:
    """원본 입력 컬럼(8개)만 가진 데이터프레임을 받아 예측 결과 컬럼을 추가해 반환한다."""
    missing_columns = [col for col in FEATURE_COLUMNS if col not in raw_df.columns]
    if missing_columns:
        raise ValueError(f"필수 입력 컬럼이 누락되었습니다: {missing_columns}")

    raw_features = raw_df[FEATURE_COLUMNS].copy()

    if model is None:
        model = load_model()

    X = add_concrete_features(raw_features)
    predictions = model.predict(X)

    result = raw_df.copy()
    result["predicted_concrete_compressive_strength"] = predictions
    return result

if __name__ == "__main__":
    # 테스트용 코드
    test_data_path = Path("data") / "concrete_data.csv"
    df = pd.read_csv(test_data_path)
    print("원본 데이터 크기:", df.shape)

    result_df = predict_from_raw(df)
    print("예측 결과 크기:", result_df.shape)
    print(result_df.head())