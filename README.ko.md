# DACON ETRI 휴먼이해 챌린지

[English](./README.md) | **한국어**

> **PORTFOLIO_REFACTORED_VERSION** — 남아 있는 프로젝트 파일을 바탕으로
> 공개와 재현성 검토를 위해 정리한 버전입니다. 실제 대회 제출 코드와 다를
> 수 있으며, 두 리더보드 점수를 생성한 코드라는 증거는 아닙니다.

> **검증 회고:** Public 점수에 의존한 후보 선택과 정답 추정 시도가 기록되어 있습니다. 순위는 과거 기록 보존용이며 모델의 일반화 성능이나 수상·규정 적합성을 증명하지 않습니다. 운영기관의 별도 판정 여부는 확인하지 않았습니다. [대회 규정](https://dacon.io/competitions/official/236690/overview/rules).

## 근거 한눈에 보기

| 주장 | 근거와 한계 |
|---|---|
| 대회 결과 | [공식 리더보드](https://www.dacon.io/competitions/official/236690/leaderboard)의 Public 1위 / 0.50143, Final Private 118위 / 409 · 0.59183 (성과가 아닌 과거 기록) |
| 공개 코드 | 검토 후 정리한 **포트폴리오용 리팩터링본**이며 실제 최종 제출 코드로 확정되지 않음 |
| 이 저장소의 검증 | 문법·import·설정 로딩과 구조 수준 smoke check |
| 아직 입증하지 못한 것 | 공식 데이터 전체 실행과 두 리더보드 점수의 재현 |
| Public 1위의 방법 | 최고 후보는 이전 제출 33개를 Public 점수로 방향을 정해 섞은 앙상블. 단일 모델의 개선이 아니라 리더보드 피드백의 결과 |
| 핵심 교훈 | Public 순위만으로 미공개 구간 일반화 성능을 판단할 수 없음 |

[실험 요약](./reports/experiment_summary.md)과 [회고](./reports/retrospective.md)에서 실험 범위와 불확실성을 먼저 확인할 수 있습니다.

## 프로젝트 개요

- **공식 대회명:** [제 5회 ETRI 휴먼이해 인공지능 논문경진대회](https://dacon.io/competitions/official/236690/overview/) (DACON, 2026.04.20 ~ 2026.06.26)
- **평가 기준:** Average Log-Loss(낮을수록 좋음). Public은 테스트 데이터의 44%, Private은 전체로 계산 ([공식 설명](https://dacon.io/competitions/official/236690/overview/evaluation), [데이터](https://dacon.io/competitions/official/236690/data))
- **프로젝트 유형:** 개인 참가 대회 프로젝트
- **상태:** Leaderboard completed
- **Public Leaderboard:** 1st / 0.50143
- **Final Private Leaderboard:** 118th / 409 · 0.59183
- **제출 기록:** 195회 (2026-12-25 공식 계정에서 확인)

대회 프로젝트이며 논문이 아닙니다. Public과 Final Private 기록을 분리해
표시합니다.

## 데이터 출처

DACON 공식 대회 데이터입니다. 원본 데이터, 제출 파일, 모델 바이너리와 대회
문서는 포함하지 않습니다. 공식 데이터의 로컬 전용 배치 구조와 이용 조건은
[`data/README.ko.md`](./data/README.ko.md)에 정리했습니다.

## 방법론

```mermaid
flowchart LR
  A["센서 기록 12종<br/>parquet"] --> B["사람·날짜별<br/>특성 집계"]
  B --> C["사람마다 뒤쪽 날짜<br/>20%로 검증"]
  C --> D["타깃 7개별<br/>LightGBM"]
  D --> E["전체 학습 자료로<br/>재학습"]
  E --> F["확률 예측과<br/>제출 파일"]
```

공개 코드는 feature 생성, 전처리, subject-aware forward validation, target별
LightGBM 학습과 inference를 나눈 모듈형 파이프라인입니다. 확률 calibration은
과거 구현이 validation 정답을 보정기 학습과 성능 계산에 함께 사용했기 때문에
현재 기본적으로 비활성화되어 있으며, `calibration.enabled: true` 설정은
누수 방지를 위해 명시적으로 차단됩니다. Training-only out-of-fold 또는 별도
시간 순서 calibration holdout이 구현되기 전에는 활성화하지 않습니다.

## 나의 기여

개인 참가 프로젝트로 모델 실험, 검증 방식 선택, 제출 모델 선택과 대회 후 분석을
이석준이 수행했습니다.

대회 중 Codex를 코드 작성과 수정, 실행 보조, 후보 결합, 결과 해석과 문서 초안에 사용했습니다.
목표 설정, 실험 방향 변경, 제출 선택은 직접 했습니다. 대회가 끝난 뒤 저장소 정리에는
Claude도 사용했습니다.

## 공개 자료

- 모듈형 코드 (`feature_builder.py`, `preprocess.py`, `train.py`,
  `inference.py`)
- 설정 파일과 import 기반 환경 목록
- 데이터 스키마, 실험 요약, 회고
- 제3자 자료와 공개 범위 안내

공개 대상으로 선정한 Notebook은 없습니다. 검토된 공개 후보는 `src/`의
모듈형 코드입니다.

## 실행 순서

Python **3.10 이상**이 필요합니다. 저장소 루트에서 다음 명령을 실행합니다.

```bash
python -m pip install -r requirements.txt
python src/preprocess.py --config config.yaml --data-dir data
python src/train.py --config config.yaml --data-dir data
python src/inference.py --config config.yaml --data-dir data
```

학습·제출 key가 모두 feature cache에 포함되도록 전처리를 먼저 실행합니다.
학습과 추론 코드도 cache를 재사용하기 전에 key 포함 여부를 확인합니다.

## 재현 상태

- `STATICALLY_VALIDATED`: Python 문법, Import, 설정 로딩과 구조 수준
  Smoke Check를 통과했습니다.
- `CONDITIONAL_REPRODUCIBILITY`: 사용자가 공식 대회 데이터를 직접 확보하여
  문서화된 로컬 전용 경로에 배치해야 합니다.
- `FULL_RUN_NOT_VERIFIED`: 공식 데이터로 공개 버전을 처음부터 끝까지
  clean run하지 않았고 두 리더보드 점수를 재현하는지도 검증되지 않았습니다.

## 한계

`test684` 계열은 확인된 Public 최고 후보입니다. 남아 있는 과거 후보
(`test683`, `test684`) 중 실제 최종 제출 선택은 현재 기록만으로 확정되지
않았습니다.

Public 최고 모델, 실제 최종 제출 모델, 공개 재현용 코드는 서로 다를 수 있습니다.
Public–Private 차이의 원인을 하나로 확정할 수 없습니다. Public 피드백에 간접적으로
맞춰졌을 가능성과 로컬 검증 불일치는 가능한 설명일 뿐입니다. 다만 보관한 스크립트를 보면
Public 피드백의 비중이 컸습니다. 최고 후보는 이전 제출을 Public 점수에 따라 가중했고,
Public 점수에서 정답을 거꾸로 추정하는 실험도 있었습니다.

## 배운 점

Public 순위와 일반화 성능은 다른 목표임을 배웠습니다. 다음 대회에서는 처음부터
검증 방식을 고정하고 fold·seed별 변동, 실험 이력, Local–Public 차이를 기록하며,
리더보드 피드백만이 아니라 사전에 정한 기준으로 최종 제출을 선택할 계획입니다.
전체 회고는 [`reports/retrospective.md`](./reports/retrospective.md)에 정리했습니다.

## 발표자료

확인된 최종 발표자료는 없습니다. 이 대회에서 논문을 작성하거나 제출하지
않았습니다.

## 이용 조건

별도의 오픈소스 라이선스를 지정하지 않았습니다. 코드를 다시 쓰려면 먼저 문의해 주세요.
대회 자료와 외부 라이브러리의 권리는 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)를
따릅니다.

## 저장소 구조

```text
README.md
README.ko.md
src/                     # 모듈형 재현 후보
config.yaml
notebooks/README.md       # 공개 Notebook 미선정
data/README.md
data/README.ko.md         # 공식 데이터 접근 설명
reports/experiment_summary.md
reports/retrospective.md
requirements.txt
THIRD_PARTY_NOTICES.md
```
