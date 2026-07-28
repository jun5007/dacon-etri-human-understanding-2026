# PORTFOLIO_REFACTORED_VERSION
# Public reproducibility refactor; not the competition-final or Public-best model.

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from feature_builder import (
    KEY_COLS,
    build_feature_table,
    get_data_paths,
    load_config,
    override_data_dir,
    save_feature_table,
    standardize_key_frame,
)


def load_train_and_sample(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """train csv와 sample submission csv를 읽고 key 컬럼 타입을 표준화합니다."""
    paths = get_data_paths(config)
    train = standardize_key_frame(pd.read_csv(paths["train"]))
    sample = standardize_key_frame(pd.read_csv(paths["sample"]))
    return train, sample


def make_key_table(train: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """train/test에 필요한 subject_id/lifelog_date 목록만 중복 없이 만듭니다."""
    keys = pd.concat([train[KEY_COLS], sample[KEY_COLS]], axis=0, ignore_index=True)
    return keys.drop_duplicates().reset_index(drop=True)


def run_preprocess(config: dict) -> pd.DataFrame:
    """전체 parquet를 하루 단위 feature table로 변환하고 cache 파일로 저장합니다."""
    train, sample = load_train_and_sample(config)
    keys = make_key_table(train, sample)
    features = build_feature_table(keys, config)
    save_feature_table(features, config["paths"]["feature_cache"])
    return features


def main() -> None:
    """CLI 인자를 받아 preprocess를 실행합니다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    config = override_data_dir(load_config(args.config), args.data_dir)
    features = run_preprocess(config)
    out_path = Path(config["paths"]["feature_cache"])
    print(f"saved {out_path} shape={features.shape}")


if __name__ == "__main__":
    main()
