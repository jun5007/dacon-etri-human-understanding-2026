# DACON ETRI Human Understanding Challenge

**English** | [한국어](./README.ko.md)

> **PORTFOLIO_REFACTORED_VERSION** — This repository is a
> reproducibility-oriented refactor of preserved project files. It may differ
> from the actual competition submission and is not evidence that it generated
> either leaderboard score.

## Project overview

- **Project type:** Individual competition project
- **Project status:** Leaderboard completed
- **Public Leaderboard:** 1st / 0.50143
- **Final Private Leaderboard:** 118th / 0.59183

This is a competition project, not a publication. Public and Final Private records are
reported separately.

## Data source

Official DACON competition data. Original data, submissions, model binaries, and
competition documents are excluded.

## Methodology

The public code is a modular LightGBM pipeline with feature construction,
preprocessing, subject-aware forward validation, per-target training, optional
calibration, and inference. It was selected as the most reproducible public
candidate after reviewing the preserved project files.

## My contribution

Individual participation. Model experiments, validation choices, submission selection,
and post-competition analysis were conducted by Seokjun Lee.

## Public materials

- Modular source (`feature_builder.py`, `preprocess.py`, `train.py`,
  `inference.py`)
- Configuration and an import-based environment list
- Data schema, experiment summary, and retrospective

## Run order

Python **3.10 or newer** is required. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python src/preprocess.py --config config.yaml --data-dir data
python src/train.py --config config.yaml --data-dir data
python src/inference.py --config config.yaml --data-dir data
```

Run preprocessing first so the feature cache covers both training and sample
keys. Training and inference also verify cache-key coverage before reuse.

## Reproduction status

`PARTIAL_REPRODUCTION`. The competition data are not included, and the modular
code has not been shown to reproduce either leaderboard score. The files pass
syntax checks, but an end-to-end clean run with the official data has not been
completed for this public version.

## Limitations

The Public-best candidate, actual final submission, and public reproducibility candidate
may be different. The Public–Private gap cannot be attributed to one confirmed cause.
Repeated Public feedback and local-validation mismatch are plausible explanations only.

## Lessons learned

Public rank and generalization are different objectives. Future competitions
will start with a fixed validation protocol, preserve fold/seed variation and
experiment history, compare local and Public scores, and select final
submissions from predefined criteria instead of leaderboard feedback alone.
The full reflection is in
[`reports/retrospective.md`](./reports/retrospective.md).

## Presentation

No verified final presentation was located. No paper exists for this competition project.

## Repository structure

```text
README.md
README.ko.md
src/                     # modular reproducibility candidate
config.yaml
data/README.md
data/README.ko.md         # official-data access only
reports/experiment_summary.md
reports/retrospective.md
requirements.txt
```
