**English** | [한국어](./README.ko.md)

# Data access

Official pages: [data](https://dacon.io/competitions/official/236690/data) · [evaluation](https://dacon.io/competitions/official/236690/overview/evaluation) · [leaderboard](https://dacon.io/competitions/official/236690/leaderboard)

Competition: **DACON ETRI Human Understanding Challenge**

Status: `SCHEMA_ONLY`, `COMPETITION_DATA_NOT_INCLUDED`

The public pipeline expects the official competition directory structure:

```text
data/
  ch2026_metrics_train.csv
  ch2026_submission_sample.csv
  ch2025_data_items/
```

The pipeline looks for these 12 official item files inside
`ch2025_data_items/`:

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

Observed key fields are `subject_id` and `lifelog_date`. Target columns are
`Q1`, `Q2`, `Q3`, `S1`, `S2`, `S3`, and `S4`. Lifelog item files may contain
category-specific fields, so their complete schema is not asserted here.

Download the data from the official DACON competition page after accepting its
terms. Do not redistribute the original dataset, submissions, model binaries,
or competition documents through this repository.
