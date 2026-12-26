[English](./README.md) | **한국어**

# 데이터 접근

공식 페이지: [데이터](https://dacon.io/competitions/official/236690/data) · [평가 기준](https://dacon.io/competitions/official/236690/overview/evaluation) · [리더보드](https://dacon.io/competitions/official/236690/leaderboard)

대회: **DACON ETRI 휴먼이해 챌린지**

상태: `SCHEMA_ONLY`, `COMPETITION_DATA_NOT_INCLUDED`

공개 파이프라인은 다음 DACON 공식 데이터 구조를 기대합니다.

```text
data/
  ch2026_metrics_train.csv
  ch2026_submission_sample.csv
  ch2025_data_items/
```

파이프라인은 `ch2025_data_items/`에서 다음 공식 item 파일 12개를 찾습니다.

```text
ch2025_mACStatus.parquet
ch2025_mActivity.parquet
ch2025_mAmbience.parquet
ch2025_mBle.parquet
ch2025_mGps.parquet
ch2025_mLight.parquet
ch2025_mScreenStatus.parquet
ch2025_mUsageStats.parquet
ch2025_mWifi.parquet
ch2025_wHr.parquet
ch2025_wLight.parquet
ch2025_wPedo.parquet
```

확인된 키 필드는 `subject_id`와 `lifelog_date`입니다. 타깃 컬럼은 `Q1`,
`Q2`, `Q3`, `S1`, `S2`, `S3`, `S4`입니다. Lifelog item 파일에는
카테고리별 필드가 포함될 수 있으므로 전체 스키마를 임의로 단정하지 않습니다.

이용 약관에 동의한 뒤 DACON 공식 대회 페이지에서 데이터를 내려받아야 합니다.
원본 데이터, 제출 파일, 모델 바이너리와 대회 문서는 이 저장소에 재배포하지
않습니다.
