# PORTFOLIO_REFACTORED_VERSION
# Public reproducibility refactor; not the competition-final or Public-best model.

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feature_builder import (
    KEY_COLS,
    build_feature_table,
    find_missing_feature_keys,
    get_data_paths,
    load_config,
    override_data_dir,
    save_feature_table,
    standardize_key_frame,
)


def load_or_build_inference_features(config: dict, sample: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    """sample key를 모두 포함한 cache만 재사용하고 누락 시 다시 생성합니다."""
    cache_path = Path(config["paths"]["feature_cache"])
    cached: pd.DataFrame | None = None
    if cache_path.exists() and not rebuild:
        cached = standardize_key_frame(pd.read_parquet(cache_path))
        if find_missing_feature_keys(cached, sample[KEY_COLS]).empty:
            return sample[KEY_COLS].merge(cached, on=KEY_COLS, how="left")

    features = build_feature_table(sample[KEY_COLS], config)
    if cached is not None:
        features = (
            pd.concat([cached, features], axis=0, ignore_index=True, sort=False)
            .drop_duplicates(KEY_COLS, keep="last")
            .reset_index(drop=True)
        )
    save_feature_table(features, cache_path)
    return sample[KEY_COLS].merge(features, on=KEY_COLS, how="left")


def align_features(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """학습 때 사용한 feature 컬럼 순서로 inference 입력을 맞춥니다."""
    out = features.copy()
    for col in feature_cols:
        if col not in out.columns:
            out[col] = np.nan
    return out[feature_cols]


def predict_target(package: dict, target: str, x: pd.DataFrame) -> np.ndarray:
    """저장된 단일 타깃 모델 패키지로 양성 클래스 확률을 예측합니다."""
    target_package = package["models"][target]
    imputer = target_package["imputer"]
    model = target_package["model"]
    calibrator = target_package["calibrator"]
    x_imp = imputer.transform(x)
    pred = model.predict_proba(x_imp)[:, 1]
    pred = calibrator.predict(pred)
    return np.clip(pred, 1e-6, 1 - 1e-6)


def run_inference(config: dict, model_path: str | Path | None = None, rebuild_features: bool = False) -> pd.DataFrame:
    """학습된 7개 모델로 sample submission 형식의 제출 파일을 생성합니다."""
    paths = get_data_paths(config)
    sample = standardize_key_frame(pd.read_csv(paths["sample"]))
    model_path = Path(model_path or Path(config["paths"]["model_dir"]) / "model_package.pkl")
    package = joblib.load(model_path)

    features = load_or_build_inference_features(config, sample, rebuild_features)
    x = align_features(features, package["feature_cols"])

    submission = sample.copy()
    for target in package["target_cols"]:
        submission[target] = predict_target(package, target, x)

    out_path = Path(config["paths"]["submission_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    return submission


def main() -> None:
    """CLI 인자를 받아 inference를 실행합니다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()

    config = override_data_dir(load_config(args.config), args.data_dir)
    submission = run_inference(config, args.model_path, args.rebuild_features)
    print(f"saved {config['paths']['submission_file']} shape={submission.shape}")


if __name__ == "__main__":
    main()
