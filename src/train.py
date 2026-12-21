# PORTFOLIO_REFACTORED_VERSION
# Public reproducibility refactor; not the competition-final or Public-best model.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from feature_builder import (
    KEY_COLS,
    build_feature_table,
    find_missing_feature_keys,
    get_data_paths,
    load_config,
    override_data_dir,
    standardize_key_frame,
)


sys.modules.setdefault("train", sys.modules[__name__])


class IdentityCalibrator:
    """보정이 꺼져 있거나 학습 불가능할 때 확률을 그대로 반환합니다."""

    def fit(self, pred: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        """인터페이스 통일을 위한 no-op 학습 함수입니다."""
        return self

    def predict(self, pred: np.ndarray) -> np.ndarray:
        """입력 확률을 clipping만 적용해 반환합니다."""
        return np.clip(pred, 1e-6, 1 - 1e-6)


class SigmoidCalibrator:
    """validation 예측 확률 위에 로지스틱 회귀 기반 sigmoid 보정을 학습합니다."""

    def __init__(self, seed: int = 42) -> None:
        """재현 가능한 sigmoid calibrator를 초기화합니다."""
        self.seed = seed
        self.model = LogisticRegression(random_state=seed, solver="lbfgs")

    def fit(self, pred: np.ndarray, y: np.ndarray) -> "SigmoidCalibrator":
        """1차원 예측 확률과 정답으로 보정 모델을 학습합니다."""
        self.model.fit(pred.reshape(-1, 1), y)
        return self

    def predict(self, pred: np.ndarray) -> np.ndarray:
        """학습된 sigmoid 보정 모델로 확률을 변환합니다."""
        return np.clip(self.model.predict_proba(pred.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)


class IsotonicCalibrator:
    """validation 예측 확률 위에 isotonic regression 보정을 학습합니다."""

    def __init__(self) -> None:
        """isotonic calibrator를 초기화합니다."""
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, pred: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        """1차원 예측 확률과 정답으로 isotonic 함수를 학습합니다."""
        self.model.fit(pred, y)
        return self

    def predict(self, pred: np.ndarray) -> np.ndarray:
        """학습된 isotonic 함수로 확률을 변환합니다."""
        return np.clip(self.model.predict(pred), 1e-6, 1 - 1e-6)


class ConstantProbabilityModel:
    """타깃 학습 데이터가 단일 클래스일 때 사용할 상수 확률 모델입니다."""

    def __init__(self, probability: float) -> None:
        """양성 클래스 확률을 저장합니다."""
        self.probability = float(np.clip(probability, 1e-6, 1 - 1e-6))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """LightGBM과 같은 형태의 predict_proba 결과를 반환합니다."""
        p1 = np.full(x.shape[0], self.probability)
        return np.column_stack([1 - p1, p1])


for _pickle_safe_class in [IdentityCalibrator, SigmoidCalibrator, IsotonicCalibrator, ConstantProbabilityModel]:
    _pickle_safe_class.__module__ = "train"


def seed_everything(seed: int) -> None:
    """numpy 난수 seed를 고정해 재현성을 높입니다."""
    np.random.seed(seed)


def load_or_build_features(config: dict, keys: pd.DataFrame, force_rebuild: bool = False) -> pd.DataFrame:
    """요청 key를 모두 포함한 cache만 재사용하고, 아니면 새로 생성합니다."""
    cache_path = Path(config["paths"]["feature_cache"])
    if cache_path.exists() and not force_rebuild:
        cached = standardize_key_frame(pd.read_parquet(cache_path))
        if find_missing_feature_keys(cached, keys).empty:
            return cached
    features = build_feature_table(keys, config)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(cache_path, index=False)
    return features


def make_forward_split(df: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """subject별 날짜순으로 뒤쪽 날짜를 validation으로 떼어 누수를 막습니다."""
    split_cfg = config["split"]
    valid_ratio = float(split_cfg.get("valid_ratio", 0.2))
    min_valid = int(split_cfg.get("min_valid_rows_per_subject", 1))
    df = df.reset_index(drop=True).copy()
    df["_date"] = pd.to_datetime(df["lifelog_date"], errors="coerce")

    valid_indices: list[int] = []
    for _, group in df.sort_values(["subject_id", "_date"]).groupby("subject_id", sort=False):
        n_valid = max(min_valid, int(np.ceil(len(group) * valid_ratio)))
        n_valid = min(n_valid, max(1, len(group) - 1))
        valid_indices.extend(group.tail(n_valid).index.tolist())

    valid_mask = df.index.isin(valid_indices)
    train_idx = df.index[~valid_mask].to_numpy()
    valid_idx = df.index[valid_mask].to_numpy()
    return train_idx, valid_idx


def get_feature_columns(df: pd.DataFrame, target_cols: list[str]) -> list[str]:
    """모델 입력에 사용할 feature 컬럼 목록을 계산합니다."""
    excluded = set(KEY_COLS + ["sleep_date"] + target_cols)
    return [c for c in df.columns if c not in excluded]


def make_lgbm_model(config: dict):
    """설정값으로 LightGBM binary classifier를 생성합니다."""
    from lightgbm import LGBMClassifier

    params = dict(config["model"]["lightgbm_params"])
    params["random_state"] = int(config["model"].get("seed", 42))
    return LGBMClassifier(**params)


def raw_predict_proba(model, x: np.ndarray) -> np.ndarray:
    """모델별 predict_proba 결과에서 양성 클래스 확률만 추출합니다."""
    pred = model.predict_proba(x)
    return np.clip(pred[:, 1], 1e-6, 1 - 1e-6)


def make_calibrator(config: dict, y_valid: np.ndarray) -> IdentityCalibrator:
    """검증 라벨을 재사용하는 보정을 차단하고 기본적으로 identity를 반환합니다."""
    calib_cfg = config.get("calibration", {})
    if not calib_cfg.get("enabled", False):
        return IdentityCalibrator()
    raise ValueError(
        "calibration.enabled=true is blocked in this portfolio refactor: "
        "the previous path fitted a calibrator on validation labels and scored "
        "those same rows. Enable calibration only after training-only out-of-fold "
        "or a separate chronological calibration holdout is implemented."
    )


def fit_one_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    config: dict,
) -> tuple[dict, np.ndarray]:
    """한 개 타깃에 대해 imputer, LightGBM, 안전한 calibration 설정을 처리합니다."""
    # 검증 라벨 재사용 가능성은 모델 학습 이전에 fail closed로 차단합니다.
    calibrator = make_calibrator(config, y_valid.to_numpy())
    imputer = SimpleImputer(strategy="median")
    x_train_imp = imputer.fit_transform(x_train)
    x_valid_imp = imputer.transform(x_valid)

    if len(np.unique(y_train)) < 2:
        model = ConstantProbabilityModel(float(np.mean(y_train)))
    else:
        model = make_lgbm_model(config)
        model.fit(x_train_imp, y_train)

    valid_pred = raw_predict_proba(model, x_valid_imp)
    calibrator.fit(valid_pred, y_valid.to_numpy())
    valid_pred = calibrator.predict(valid_pred)
    return {"imputer": imputer, "model": model, "calibrator": calibrator}, valid_pred


def fit_final_uncalibrated_model(x: pd.DataFrame, y: pd.Series, config: dict) -> dict:
    """보정이 꺼져 있을 때 전체 train 데이터로 최종 모델을 다시 학습합니다."""
    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(x)
    if len(np.unique(y)) < 2:
        model = ConstantProbabilityModel(float(np.mean(y)))
    else:
        model = make_lgbm_model(config)
        model.fit(x_imp, y)
    return {"imputer": imputer, "model": model, "calibrator": IdentityCalibrator()}


def train_all(config: dict, force_rebuild_features: bool = False) -> dict:
    """7개 타깃 모델을 학습하고 평균 log-loss 및 모델 파일을 저장합니다."""
    seed_everything(int(config["model"].get("seed", 42)))
    paths = get_data_paths(config)
    target_cols = list(config["data"]["target_cols"])
    train = standardize_key_frame(pd.read_csv(paths["train"]))
    features = load_or_build_features(config, train[KEY_COLS], force_rebuild_features)
    data = train.merge(features, on=KEY_COLS, how="left")

    feature_cols = get_feature_columns(data, target_cols)
    train_idx, valid_idx = make_forward_split(data, config)
    x_all = data[feature_cols]
    x_train = x_all.iloc[train_idx]
    x_valid = x_all.iloc[valid_idx]

    models: dict[str, dict] = {}
    scores: dict[str, float] = {}
    valid_predictions = pd.DataFrame(data.loc[valid_idx, KEY_COLS].reset_index(drop=True))

    use_full_final = (
        bool(config["model"].get("final_train_full_when_uncalibrated", True))
        and not bool(config.get("calibration", {}).get("enabled", False))
    )

    for target in target_cols:
        y_train = data[target].iloc[train_idx].astype(int)
        y_valid = data[target].iloc[valid_idx].astype(int)
        split_package, valid_pred = fit_one_model(x_train, y_train, x_valid, y_valid, config)
        score = log_loss(y_valid, valid_pred, labels=[0, 1])
        scores[target] = float(score)
        valid_predictions[target] = valid_pred
        if use_full_final:
            models[target] = fit_final_uncalibrated_model(x_all, data[target].astype(int), config)
        else:
            models[target] = split_package

    avg_score = float(np.mean(list(scores.values())))
    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    package = {
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "models": models,
        "config": config,
        "scores": scores,
        "average_log_loss": avg_score,
    }
    joblib.dump(package, model_dir / "model_package.pkl")
    valid_predictions.to_csv(model_dir / "valid_predictions.csv", index=False)
    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"scores": scores, "average_log_loss": avg_score}, f, indent=2, ensure_ascii=False)
    return {"scores": scores, "average_log_loss": avg_score, "model_path": str(model_dir / "model_package.pkl")}


def main() -> None:
    """CLI 인자를 받아 학습을 실행합니다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()

    config = override_data_dir(load_config(args.config), args.data_dir)
    result = train_all(config, force_rebuild_features=args.rebuild_features)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
