# PORTFOLIO_REFACTORED_VERSION
# Public reproducibility refactor; not the competition-final or Public-best model.

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml


KEY_COLS = ["subject_id", "lifelog_date"]
PARQUET_FILES = {
    "mACStatus": "ch2025_mACStatus.parquet",
    "mActivity": "ch2025_mActivity.parquet",
    "mAmbience": "ch2025_mAmbience.parquet",
    "mBle": "ch2025_mBle.parquet",
    "mGps": "ch2025_mGps.parquet",
    "mLight": "ch2025_mLight.parquet",
    "mScreenStatus": "ch2025_mScreenStatus.parquet",
    "mUsageStats": "ch2025_mUsageStats.parquet",
    "mWifi": "ch2025_mWifi.parquet",
    "wHr": "ch2025_wHr.parquet",
    "wLight": "ch2025_wLight.parquet",
    "wPedo": "ch2025_wPedo.parquet",
}

SUBJECT_CANDIDATES = ["subject_id", "subject", "user_id", "uid", "pid"]
DATE_CANDIDATES = ["lifelog_date", "date", "day", "log_date"]
TIME_CANDIDATES = [
    "timestamp",
    "time",
    "datetime",
    "created_at",
    "start_time",
    "end_time",
    "ts",
]


def load_config(config_path: str | Path) -> dict:
    """YAML 설정 파일을 읽어 파이썬 dict로 반환합니다."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def override_data_dir(config: dict, data_dir: str | None) -> dict:
    """CLI에서 받은 data_dir가 있으면 설정값을 덮어씁니다."""
    if data_dir:
        config = dict(config)
        config["paths"] = dict(config["paths"])
        config["paths"]["data_dir"] = data_dir
    return config


def resolve_data_dir(config: dict) -> Path:
    """설정된 데이터 폴더를 찾고, 없으면 /data 폴더를 fallback으로 사용합니다."""
    data_dir = Path(config["paths"]["data_dir"])
    if data_dir.exists():
        return data_dir
    docker_data_dir = Path("/data")
    if docker_data_dir.exists():
        return docker_data_dir
    return data_dir


def get_data_paths(config: dict) -> dict[str, Path]:
    """train, sample, parquet 폴더 경로를 한 곳에서 계산합니다."""
    data_dir = resolve_data_dir(config)
    return {
        "data_dir": data_dir,
        "item_dir": data_dir / config["paths"]["item_dir"],
        "train": data_dir / config["paths"]["train_file"],
        "sample": data_dir / config["paths"]["sample_submission_file"],
    }


def clean_feature_name(name: object) -> str:
    """모델이 안전하게 읽을 수 있도록 feature 이름을 정리합니다."""
    text = str(name)
    text = re.sub(r"[^0-9a-zA-Z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:180] or "feature"


def make_unique_names(names: list[str]) -> list[str]:
    """중복 컬럼명이 생기지 않도록 뒤에 번호 suffix를 붙입니다."""
    used: set[str] = set()
    next_suffix: dict[str, int] = {}
    unique: list[str] = []
    for name in names:
        base = clean_feature_name(name)
        candidate = base
        count = next_suffix.get(base, 1)
        while candidate in used:
            candidate = f"{base}_{count}"
            count += 1
        next_suffix[base] = count
        used.add(candidate)
        unique.append(candidate)
    return unique


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼명 앞뒤 공백을 제거해 병합 오류를 줄입니다."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column name after normalization")
    return df


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    """후보 이름 목록에서 실제 존재하는 컬럼을 대소문자 무시 방식으로 찾습니다."""
    lower_map = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    for col in columns:
        lower_col = col.lower()
        if any(candidate.lower() in lower_col for candidate in candidates):
            return col
    return None


def standardize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """parquet별 subject/date 컬럼을 subject_id/lifelog_date로 표준화합니다."""
    df = normalize_columns(df)
    subject_col = find_col(list(df.columns), SUBJECT_CANDIDATES)
    if subject_col is None:
        raise ValueError("subject_id에 해당하는 컬럼을 찾지 못했습니다.")
    if subject_col != "subject_id":
        df = df.rename(columns={subject_col: "subject_id"})

    date_col = find_col(list(df.columns), DATE_CANDIDATES)
    if date_col is None:
        time_col = find_col(list(df.columns), TIME_CANDIDATES)
        if time_col is None:
            raise ValueError("lifelog_date를 만들 날짜/시간 컬럼을 찾지 못했습니다.")
        df["lifelog_date"] = pd.to_datetime(df[time_col], errors="coerce").dt.date.astype("string")
    elif date_col != "lifelog_date":
        df = df.rename(columns={date_col: "lifelog_date"})

    df["lifelog_date"] = pd.to_datetime(df["lifelog_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["subject_id"] = df["subject_id"].astype("string")
    return df.dropna(subset=KEY_COLS)


def standardize_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """train/sample의 key 컬럼을 병합 가능한 타입으로 표준화합니다."""
    df = normalize_columns(df)
    df["subject_id"] = df["subject_id"].astype("string")
    df["lifelog_date"] = pd.to_datetime(df["lifelog_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if df[KEY_COLS].isna().any().any() or df["subject_id"].str.strip().eq("").any():
        raise ValueError("Invalid or missing subject/date key in requested rows")
    return df


def find_missing_feature_keys(features: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """요청 key 중 feature cache에 없는 행을 반환합니다."""
    requested = (
        standardize_key_frame(keys)[KEY_COLS]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    available = (
        standardize_key_frame(features)[KEY_COLS]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    coverage = requested.merge(
        available,
        on=KEY_COLS,
        how="left",
        indicator=True,
    )
    return coverage.loc[coverage["_merge"] == "left_only", KEY_COLS].reset_index(drop=True)


def is_date_like_column(name: str) -> bool:
    """feature 집계에서 제외할 날짜/시간 계열 컬럼인지 판단합니다."""
    lower_name = name.lower()
    hints = ["date", "time", "timestamp", "datetime", "created_at", "start", "end"]
    return any(hint in lower_name for hint in hints)


def add_calendar_features(keys: pd.DataFrame) -> pd.DataFrame:
    """lifelog_date 자체에서 요일/월 같은 누수 없는 달력 feature를 만듭니다."""
    out = keys[KEY_COLS].drop_duplicates().copy()
    dt = pd.to_datetime(out["lifelog_date"], errors="coerce")
    out["cal_dayofweek"] = dt.dt.dayofweek
    out["cal_day"] = dt.dt.day
    out["cal_month"] = dt.dt.month
    out["cal_is_weekend"] = (dt.dt.dayofweek >= 5).astype("int8")
    return out


def add_time_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame | None:
    """원천 로그의 시간 컬럼이 있으면 하루 내 사용 시간 분포 feature를 만듭니다."""
    time_col = find_col(list(df.columns), TIME_CANDIDATES)
    if time_col is None:
        return None
    ts = pd.to_datetime(df[time_col], errors="coerce")
    if ts.notna().sum() == 0:
        return None

    temp = df[KEY_COLS].copy()
    temp["_hour"] = ts.dt.hour
    temp["_minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    grouped = temp.dropna(subset=["_hour"]).groupby(KEY_COLS, observed=True)
    agg = grouped.agg(
        **{
            f"{prefix}_hour_mean": ("_hour", "mean"),
            f"{prefix}_hour_std": ("_hour", "std"),
            f"{prefix}_hour_min": ("_hour", "min"),
            f"{prefix}_hour_max": ("_hour", "max"),
            f"{prefix}_hour_nunique": ("_hour", "nunique"),
            f"{prefix}_active_span_min": ("_minute_of_day", lambda x: float(x.max() - x.min())),
        }
    )
    return agg.reset_index()


def aggregate_numeric(df: pd.DataFrame, prefix: str, numeric_aggs: list[str]) -> pd.DataFrame | None:
    """숫자형 컬럼에 대해 하루 단위 통계량을 계산합니다."""
    exclude = set(KEY_COLS)
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number, "bool"]).columns
        if c not in exclude and not is_date_like_column(c)
    ]
    if not numeric_cols:
        return None

    agg = df.groupby(KEY_COLS, observed=True)[numeric_cols].agg(numeric_aggs)
    agg.columns = [clean_feature_name(f"{prefix}_{col}_{stat}") for col, stat in agg.columns]
    return agg.reset_index()


def aggregate_categorical(
    df: pd.DataFrame,
    prefix: str,
    top_k: int,
    max_category_values: int,
) -> pd.DataFrame | None:
    """범주형 컬럼의 고유값 수, 최빈 빈도, 상위 카테고리 비율을 계산합니다."""
    exclude = set(KEY_COLS)

    def is_scalar_category(col: str) -> bool:
        """list/dict 같은 복합 객체 컬럼은 범주형 one-hot 집계에서 제외합니다."""
        sample = df[col].dropna().head(30)
        return not sample.map(lambda x: isinstance(x, (list, tuple, dict, np.ndarray))).any()

    cat_cols = [
        c
        for c in df.columns
        if c not in exclude
        and not is_date_like_column(c)
        and not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and is_scalar_category(c)
    ]
    if not cat_cols:
        return None

    features: list[pd.DataFrame] = []
    for col in cat_cols:
        series = df[col].astype("string").fillna("__MISSING__")
        nunique = (
            df.assign(_cat_value=series)
            .groupby(KEY_COLS, observed=True)["_cat_value"]
            .nunique()
            .rename(clean_feature_name(f"{prefix}_{col}_nunique"))
            .reset_index()
        )
        features.append(nunique)

        global_counts = series.value_counts(dropna=False)
        if len(global_counts) > max_category_values:
            top_values = list(global_counts.head(top_k).index)
        else:
            top_values = list(global_counts.head(min(top_k, len(global_counts))).index)

        temp = df[KEY_COLS].copy()
        temp["_cat_value"] = series.where(series.isin(top_values), "__OTHER__")
        cross = pd.crosstab([temp["subject_id"], temp["lifelog_date"]], temp["_cat_value"])
        cross.index.names = KEY_COLS
        row_sum = cross.sum(axis=1).replace(0, np.nan)
        cross = cross.div(row_sum, axis=0)
        cross.columns = make_unique_names([f"{prefix}_{col}_rate_{v}" for v in cross.columns])
        features.append(cross.reset_index())

    out = features[0]
    for feat in features[1:]:
        out = out.merge(feat, on=KEY_COLS, how="outer")
    return out


def merge_feature_parts(parts: list[pd.DataFrame | None]) -> pd.DataFrame:
    """여러 feature 조각을 key 기준 outer merge로 합칩니다."""
    valid_parts = [part for part in parts if part is not None]
    out = valid_parts[0]
    for part in valid_parts[1:]:
        out = out.merge(part, on=KEY_COLS, how="outer")
    return out


def add_list_length_features(df: pd.DataFrame, list_col: str, prefix: str) -> pd.DataFrame:
    """list 컬럼의 하루별 개수 합/평균/최댓값을 계산합니다."""
    temp = df[KEY_COLS].copy()
    temp["_list_len"] = df[list_col].map(lambda x: len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0)
    out = temp.groupby(KEY_COLS, observed=True)["_list_len"].agg(["sum", "mean", "max"]).reset_index()
    out = out.rename(
        columns={
            "sum": f"{prefix}_{list_col}_item_count_sum",
            "mean": f"{prefix}_{list_col}_item_count_mean",
            "max": f"{prefix}_{list_col}_item_count_max",
        }
    )
    return out


def explode_list_column(df: pd.DataFrame, list_col: str) -> pd.DataFrame:
    """list 컬럼을 explode해서 원소 단위 DataFrame으로 바꿉니다."""
    exploded = df[KEY_COLS + [list_col]].explode(list_col).dropna(subset=[list_col]).reset_index(drop=True)
    return exploded


def dict_items_to_frame(exploded: pd.DataFrame, list_col: str) -> pd.DataFrame:
    """dict 원소 list를 컬럼 DataFrame으로 펼칩니다."""
    records = pd.json_normalize(exploded[list_col])
    out = pd.concat([exploded[KEY_COLS].reset_index(drop=True), records.reset_index(drop=True)], axis=1)
    return out


def aggregate_exploded_numeric(
    exploded: pd.DataFrame,
    prefix: str,
    numeric_cols: list[str],
    numeric_aggs: list[str],
) -> pd.DataFrame | None:
    """explode된 원소 단위 숫자 컬럼의 하루별 통계를 계산합니다."""
    cols = [col for col in numeric_cols if col in exploded.columns]
    if not cols:
        return None
    temp = exploded[KEY_COLS + cols].copy()
    for col in cols:
        temp[col] = pd.to_numeric(temp[col], errors="coerce")
    agg = temp.groupby(KEY_COLS, observed=True)[cols].agg(numeric_aggs)
    agg.columns = [clean_feature_name(f"{prefix}_{col}_{stat}") for col, stat in agg.columns]
    return agg.reset_index()


def aggregate_top_category_rate(
    exploded: pd.DataFrame,
    prefix: str,
    col: str,
    top_k: int,
) -> pd.DataFrame | None:
    """explode된 범주 컬럼의 상위값 비율 feature를 만듭니다."""
    if col not in exploded.columns:
        return None
    temp = exploded[KEY_COLS + [col]].copy()
    temp[col] = temp[col].astype("string").fillna("__MISSING__")
    top_values = temp[col].value_counts().head(top_k).index
    temp[col] = temp[col].where(temp[col].isin(top_values), "__OTHER__")
    cross = pd.crosstab([temp["subject_id"], temp["lifelog_date"]], temp[col])
    cross.index.names = KEY_COLS
    row_sum = cross.sum(axis=1).replace(0, np.nan)
    cross = cross.div(row_sum, axis=0)
    cross.columns = make_unique_names([f"{prefix}_{col}_rate_{value}" for value in cross.columns])
    return cross.reset_index()


def aggregate_nested_dict_list(
    path: Path,
    prefix: str,
    list_col: str,
    numeric_cols: list[str],
    category_cols: list[str],
    config: dict,
) -> pd.DataFrame:
    """list<dict> 형태 센서 컬럼을 explode 후 하루 단위로 집계합니다."""
    df = standardize_key_columns(pd.read_parquet(path))
    feature_cfg = config.get("features", {})
    numeric_aggs = feature_cfg.get("numeric_aggs", ["mean", "std", "min", "max", "median", "sum"])
    top_k = int(feature_cfg.get("top_k_categories", 12))
    base = df.groupby(KEY_COLS, observed=True).size().rename(f"{prefix}_row_count").reset_index()
    length_part = add_list_length_features(df, list_col, prefix)
    time_part = add_time_features(df, prefix)

    exploded = explode_list_column(df, list_col)
    if exploded.empty:
        return merge_feature_parts([base, length_part, time_part])
    item_df = dict_items_to_frame(exploded, list_col)
    parts: list[pd.DataFrame | None] = [
        base,
        length_part,
        time_part,
        aggregate_exploded_numeric(item_df, prefix, numeric_cols, numeric_aggs),
    ]
    for col in category_cols:
        if col in item_df.columns:
            nunique = (
                item_df.groupby(KEY_COLS, observed=True)[col]
                .nunique()
                .rename(clean_feature_name(f"{prefix}_{col}_nunique"))
                .reset_index()
            )
            parts.append(nunique)
            parts.append(aggregate_top_category_rate(item_df, prefix, col, top_k))
    return merge_feature_parts(parts)


def aggregate_ambience_list(path: Path, config: dict) -> pd.DataFrame:
    """mAmbience의 [[label, score], ...] 구조를 label/score feature로 집계합니다."""
    df = standardize_key_columns(pd.read_parquet(path))
    feature_cfg = config.get("features", {})
    numeric_aggs = feature_cfg.get("numeric_aggs", ["mean", "std", "min", "max", "median", "sum"])
    top_k = int(feature_cfg.get("top_k_categories", 12))
    prefix = "mAmbience"
    list_col = "m_ambience"
    base = df.groupby(KEY_COLS, observed=True).size().rename(f"{prefix}_row_count").reset_index()
    length_part = add_list_length_features(df, list_col, prefix)
    time_part = add_time_features(df, prefix)
    exploded = explode_list_column(df, list_col)
    if exploded.empty:
        return merge_feature_parts([base, length_part, time_part])

    item = exploded[KEY_COLS].copy()
    item["label"] = exploded[list_col].map(
        lambda x: x[0] if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 1 else np.nan
    )
    item["score"] = exploded[list_col].map(
        lambda x: x[1] if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 2 else np.nan
    )
    parts: list[pd.DataFrame | None] = [
        base,
        length_part,
        time_part,
        aggregate_exploded_numeric(item, prefix, ["score"], numeric_aggs),
        item.groupby(KEY_COLS, observed=True)["label"]
        .nunique()
        .rename(f"{prefix}_label_nunique")
        .reset_index(),
        aggregate_top_category_rate(item, prefix, "label", top_k),
    ]
    return merge_feature_parts(parts)


def aggregate_hr_list(path: Path, config: dict) -> pd.DataFrame:
    """wHr의 heart_rate list를 심박 원소 단위 숫자 통계로 집계합니다."""
    df = standardize_key_columns(pd.read_parquet(path))
    feature_cfg = config.get("features", {})
    numeric_aggs = feature_cfg.get("numeric_aggs", ["mean", "std", "min", "max", "median", "sum"])
    prefix = "wHr"
    list_col = "heart_rate"
    base = df.groupby(KEY_COLS, observed=True).size().rename(f"{prefix}_row_count").reset_index()
    length_part = add_list_length_features(df, list_col, prefix)
    time_part = add_time_features(df, prefix)
    exploded = explode_list_column(df, list_col)
    if exploded.empty:
        return merge_feature_parts([base, length_part, time_part])
    item = exploded.rename(columns={list_col: "heart_rate_value"})
    item["heart_rate_value"] = pd.to_numeric(item["heart_rate_value"], errors="coerce")
    return merge_feature_parts(
        [
            base,
            length_part,
            time_part,
            aggregate_exploded_numeric(item, prefix, ["heart_rate_value"], numeric_aggs),
        ]
    )


def aggregate_generic(path: Path, prefix: str, config: dict) -> pd.DataFrame:
    """공통 로직으로 parquet 하나를 하루 요약 feature table로 변환합니다."""
    df = pd.read_parquet(path)
    df = standardize_key_columns(df)
    feature_cfg = config.get("features", {})
    numeric_aggs = feature_cfg.get("numeric_aggs", ["mean", "std", "min", "max", "median", "sum"])
    top_k = int(feature_cfg.get("top_k_categories", 12))
    max_category_values = int(feature_cfg.get("max_category_values", 80))

    base = df.groupby(KEY_COLS, observed=True).size().rename(f"{prefix}_row_count").reset_index()
    parts = [
        base,
        aggregate_numeric(df, prefix, numeric_aggs),
        aggregate_categorical(df, prefix, top_k, max_category_values),
        add_time_features(df, prefix),
    ]
    out = base
    for part in parts[1:]:
        if part is not None:
            out = out.merge(part, on=KEY_COLS, how="outer")
    return out


def aggregate_mACStatus(path: Path, config: dict) -> pd.DataFrame:
    """mACStatus parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "mACStatus", config)


def aggregate_mActivity(path: Path, config: dict) -> pd.DataFrame:
    """mActivity parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "mActivity", config)


def aggregate_mAmbience(path: Path, config: dict) -> pd.DataFrame:
    """mAmbience parquet 전용 집계 함수입니다."""
    return aggregate_ambience_list(path, config)


def aggregate_mBle(path: Path, config: dict) -> pd.DataFrame:
    """mBle parquet 전용 집계 함수입니다."""
    return aggregate_nested_dict_list(
        path,
        prefix="mBle",
        list_col="m_ble",
        numeric_cols=["rssi"],
        category_cols=["address", "device_class"],
        config=config,
    )


def aggregate_mGps(path: Path, config: dict) -> pd.DataFrame:
    """mGps parquet 전용 집계 함수입니다."""
    return aggregate_nested_dict_list(
        path,
        prefix="mGps",
        list_col="m_gps",
        numeric_cols=["altitude", "latitude", "longitude", "speed"],
        category_cols=[],
        config=config,
    )


def aggregate_mLight(path: Path, config: dict) -> pd.DataFrame:
    """mLight parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "mLight", config)


def aggregate_mScreenStatus(path: Path, config: dict) -> pd.DataFrame:
    """mScreenStatus parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "mScreenStatus", config)


def aggregate_mUsageStats(path: Path, config: dict) -> pd.DataFrame:
    """mUsageStats parquet 전용 집계 함수입니다."""
    return aggregate_nested_dict_list(
        path,
        prefix="mUsageStats",
        list_col="m_usage_stats",
        numeric_cols=["total_time"],
        category_cols=["app_name"],
        config=config,
    )


def aggregate_mWifi(path: Path, config: dict) -> pd.DataFrame:
    """mWifi parquet 전용 집계 함수입니다."""
    return aggregate_nested_dict_list(
        path,
        prefix="mWifi",
        list_col="m_wifi",
        numeric_cols=["rssi"],
        category_cols=["bssid"],
        config=config,
    )


def aggregate_wHr(path: Path, config: dict) -> pd.DataFrame:
    """wHr parquet 전용 집계 함수입니다."""
    return aggregate_hr_list(path, config)


def aggregate_wLight(path: Path, config: dict) -> pd.DataFrame:
    """wLight parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "wLight", config)


def aggregate_wPedo(path: Path, config: dict) -> pd.DataFrame:
    """wPedo parquet 전용 집계 함수입니다."""
    return aggregate_generic(path, "wPedo", config)


AGGREGATORS: dict[str, Callable[[Path, dict], pd.DataFrame]] = {
    "mACStatus": aggregate_mACStatus,
    "mActivity": aggregate_mActivity,
    "mAmbience": aggregate_mAmbience,
    "mBle": aggregate_mBle,
    "mGps": aggregate_mGps,
    "mLight": aggregate_mLight,
    "mScreenStatus": aggregate_mScreenStatus,
    "mUsageStats": aggregate_mUsageStats,
    "mWifi": aggregate_mWifi,
    "wHr": aggregate_wHr,
    "wLight": aggregate_wLight,
    "wPedo": aggregate_wPedo,
}


def build_feature_table(keys: pd.DataFrame, config: dict) -> pd.DataFrame:
    """요청된 subject_id/lifelog_date 목록에 대해 전체 lifelog feature를 병합합니다."""
    paths = get_data_paths(config)
    item_dir = paths["item_dir"]
    base_keys = standardize_key_frame(keys)[KEY_COLS].drop_duplicates().reset_index(drop=True)
    features = add_calendar_features(base_keys)

    for item_name, file_name in PARQUET_FILES.items():
        path = item_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"필수 parquet 파일이 없습니다: {path}")
        part = AGGREGATORS[item_name](path, config)
        features = features.merge(part, on=KEY_COLS, how="left")

    if config.get("features", {}).get("fill_missing_with_zero", False):
        feature_cols = [c for c in features.columns if c not in KEY_COLS]
        features[feature_cols] = features[feature_cols].fillna(0)
    features.columns = make_unique_names(list(features.columns))
    return features


def save_feature_table(features: pd.DataFrame, path: str | Path) -> None:
    """생성된 feature table을 parquet로 저장합니다."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features = features.copy()
    features.columns = make_unique_names(list(features.columns))
    features.to_parquet(out_path, index=False)


def main() -> None:
    """CLI에서 feature_builder.py를 직접 실행할 때 feature cache를 생성합니다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    config = override_data_dir(load_config(args.config), args.data_dir)
    paths = get_data_paths(config)
    train = pd.read_csv(paths["train"])
    sample = pd.read_csv(paths["sample"])
    keys = pd.concat([train[KEY_COLS], sample[KEY_COLS]], axis=0, ignore_index=True)
    features = build_feature_table(keys, config)
    save_feature_table(features, config["paths"]["feature_cache"])
    print(f"feature table saved: {config['paths']['feature_cache']} {features.shape}")


if __name__ == "__main__":
    main()
