# DACON ETRI Human Understanding Challenge

[Portfolio / 포트폴리오](https://jun5007.github.io/ko/) · [GitHub profile](https://github.com/jun5007) · [DACON 대회](https://dacon.io/competitions/official/236690/overview/) · [데이터](https://dacon.io/competitions/official/236690/data) · [평가 기준](https://dacon.io/competitions/official/236690/overview/evaluation) · [공식 리더보드](https://dacon.io/competitions/official/236690/leaderboard) · [DACON 프로필](https://dacon.io/myprofile/538894/competition)

**Quick links / 빠른 탐색:** [Evidence](#evidence-at-a-glance) · [Method](#methodology) · [Run](#run-order) · [Limitations](#limitations)

**English** | [한국어](./README.ko.md)

> **PORTFOLIO_REFACTORED_VERSION** — This repository is a
> reproducibility-oriented refactor of preserved project files. It may differ
> from the actual competition submission and is not evidence that it generated
> either leaderboard score.

> **Validation retrospective:** Records document candidate selection using Public scores and an attempted label-inference experiment. Historical ranks are retained for transparency, not as evidence of generalization, an award, or compliance. No organizer determination has been verified. See the [competition rules](https://dacon.io/competitions/official/236690/overview/rules).

## Evidence at a Glance

| Claim | Evidence and boundary |
|---|---|
| Competition outcome | Public 1st / 0.50143; Final Private 118th / 409 · 0.59183 (historical records, not achievements) on the [official leaderboard](https://www.dacon.io/competitions/official/236690/leaderboard) |
| Public code | A reviewed, modular **portfolio refactor**, not the confirmed final-submission code |
| Repeatable here | Syntax, imports, configuration loading, and structural smoke checks |
| Not established here | An end-to-end official-data run or reproduction of either leaderboard score |
| How Public 1st was reached | The best candidate blended 33 earlier submissions, using their Public scores to choose the direction. It is leaderboard feedback, not a better single model |
| Main lesson | Public rank alone did not establish unseen-split generalization |

Start with the [experiment summary](./reports/experiment_summary.md) and [retrospective](./reports/retrospective.md) to see what was tested and what remains uncertain.

## Project overview

- **Official competition name:** 제 5회 ETRI 휴먼이해 인공지능 논문경진대회 (DACON, 2026.04.20 ~ 2026.06.26)
- **Metric:** Average Log-Loss, lower is better; Public uses 44% of the test data and Private uses all of it ([official evaluation page](https://dacon.io/competitions/official/236690/overview/evaluation))
- **Project type:** Individual competition project
- **Project status:** Leaderboard completed
- **Public Leaderboard:** 1st / 0.50143
- **Final Private Leaderboard:** 118th / 409 · 0.59183
- **Submission records:** 195 (official account records, checked 2026-12-25)

This is a competition project, not a publication. Public and Final Private records are
reported separately.

## Data source

Official DACON competition data. Original data, submissions, model binaries, and
competition documents are excluded. See [`data/README.md`](./data/README.md) for
the expected local-only file structure and access conditions.

## Methodology

```mermaid
flowchart LR
  A["12 sensor logs<br/>parquet"] --> B["Features per<br/>subject and day"]
  B --> C["Hold out the last 20%<br/>of days per subject"]
  C --> D["One LightGBM<br/>per target, 7 targets"]
  D --> E["Refit on all<br/>training data"]
  E --> F["Probabilities and<br/>submission file"]
```

The public code is a modular LightGBM pipeline with feature construction,
preprocessing, subject-aware forward validation, per-target training, and
inference. Probability calibration is currently disabled because the previous
implementation fitted the calibrator on validation labels and then scored those
same rows. Setting `calibration.enabled: true` now fails explicitly to prevent
validation leakage. Calibration should remain disabled until a training-only
out-of-fold or separate chronological calibration holdout is implemented.

## My contribution

Individual participation. Model experiments, validation choices, submission selection,
and post-competition analysis were conducted by Seokjun Lee.

Codex was used during the competition to write and revise code, help run experiments,
combine candidates, interpret results, and draft documents. Goals, experiment direction,
and submission choices were decided by the author. Claude was also used to organize the
repository afterwards.

## Public materials

- Modular source (`feature_builder.py`, `preprocess.py`, `train.py`,
  `inference.py`)
- Configuration and an import-based environment list
- Data schema, experiment summary, and retrospective
- Third-party and publication-scope notice

No Notebook was selected for publication. The modular source under `src/` is
the reviewed public candidate.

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

- `STATICALLY_VALIDATED`: Python syntax, imports, configuration loading, and
  structure-level smoke checks passed.
- `CONDITIONAL_REPRODUCIBILITY`: the user must obtain the official competition
  data and place it in the documented local-only paths.
- `FULL_RUN_NOT_VERIFIED`: this public version has not completed an end-to-end
  clean run with the official data and is not verified to reproduce either
  leaderboard score.

## Limitations

The `test684` chain is the verified Public-best candidate. The exact final
submission selection between the remaining historical candidates (`test683`
and `test684`) has not been conclusively verified.

The Public-best candidate, actual final submission, and public reproducibility
candidate may be different. The Public–Private gap cannot be attributed to one
confirmed cause. Repeated Public feedback and local-validation mismatch are
plausible explanations only. The preserved scripts show how strong that feedback
was: the Public-best candidate weighted earlier submissions by their Public
scores, and one experiment tried to estimate the Public labels from those scores.

## Lessons learned

Public rank and generalization are different objectives. Future competitions
will start with a fixed validation protocol, preserve fold/seed variation and
experiment history, compare local and Public scores, and select final
submissions from predefined criteria instead of leaderboard feedback alone.
The full reflection is in
[`reports/retrospective.md`](./reports/retrospective.md).

## Presentation

No verified final presentation was located. No paper exists for this competition project.

## License and reuse

No open-source license is assigned. Please ask before reusing the code. Rights to the
competition materials and third-party libraries are described in
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Repository structure

```text
README.md
README.ko.md
src/                     # modular reproducibility candidate
config.yaml
notebooks/README.md       # no Notebook selected for publication
data/README.md
data/README.ko.md         # official-data access only
reports/experiment_summary.md
reports/retrospective.md
requirements.txt
THIRD_PARTY_NOTICES.md
```

### 입력 무결성 / Input integrity

정규화한 특성명이 이미 존재하는 접미사와 충돌해도 고유한 이름을 만들고, 중복 열 이름과 잘못된 학습·제출 key를 거부합니다. 합성 테스트이며 실제 순위나 성능을 재측정하지 않습니다.
