# 2-1 시뮬레이터 보정

공개 실주행 기록 12개로 무인 수상정 동역학 시뮬레이터를 적합한다.
점수는 공개되지 않은 기록을 120초 동안 재생한 오차로 매긴다.
최종 모델은 `submission_v25_sch`이고 리더보드 점수는 81.41이다.
진행 과정과 원인 분석은 [상위 README](../README.md)에 있다.

## 버전 기록

만든 버전 전체의 변경 내용과 점수다.
폴더로 남긴 것은 단계가 바뀐 버전뿐이고, 나머지는 이 표에만 기록했다.
로컬 검증 열은 버전마다 기준이 다르므로 행끼리 직접 비교하지 않는다.

| 버전 | 변경 내용 | 로컬 검증 | 리더보드 |
|---|---|---|---|
| [submission](submission/README.md) | 3자유도 조종 모델과 구동부 지연 | replay-eval 46.63, LORO 45.62 | 40.49 |
| [submission_v2](submission_v2/README.md) | 후진 전용 감쇠 A2와 8초 창 | replay-eval 50.85, LORO 48.17 | 38.44 |
| submission_diag_H160 | v1에 8초 창만 적용 | replay-eval 50.38, LORO 47.10 | 38.50 |
| submission_diag_a2H40 | v1에 후진 감쇠 A2 추가 | replay-eval 48.28, LORO 46.65 | 40.63 |
| submission_diag_a2H20 | A2와 1초 창 | replay-eval 47.34 | 40.05 |
| submission_diag_a123H40 | 후진 항 A1·A2·A3 추가 | replay-eval 48.30 | 41.40 |
| submission_diag_a123H60 | A1·A2·A3와 3초 창 | replay-eval 48.61 | 41.21 |
| [submission_diag_freea123H40](submission_diag_freea123H40/README.md) | A1·A2·A3와 구심 계수 분리 | replay-eval 48.63 | 41.45 |
| submission_ens3 | 상위 단일 모델 3개 결합 | replay-eval 48.36, 속도 외삽 54초 | 41.35 |
| submission_bag12 | LORO 12개 모델 결합 | replay-eval 48.34, 속도 외삽 181초 | 41.38 |
| submission_v4_reg400 | ridge 정규화 | replay-eval 48.47 | 41.35 |
| submission_v4_sl1 | 강건 손실 | replay-eval 48.14 | 없음 |
| submission_v4_gw | 기동 그룹 균형 가중 | replay-eval 48.63 | 없음 |
| [submission_v10_s3](submission_v10_s3/README.md) | 방위각 백래시, 추력 데드존, 유체 항 | replay-eval 65.96, gate 9/9 PASS | 73.61 |
| submission_diag_s1 | S3에서 액추에이터 3항만 유지 | replay-eval 62.19 | 71.81 |
| submission_diag_rt | RT 응답 지연 구조 | LOGO proxy 변화 −1.91 | 72.72 |
| submission_diag_h80 | 4초 창 | LOGO proxy 변화 −3.18 | 68.30 |
| [submission_diag_lat](submission_diag_lat/README.md) | 창 시작 속도 잠재화 | replay-eval 67.90, LOGO proxy 변화 +2.70 | 80.27 |
| [submission_diag_latsc](submission_diag_latsc/README.md) | LAT에 추력 포화 SC 결합 | replay-eval 68.20, LOGO proxy 변화 +1.44 (LAT 대비) | 81.22 |
| submission_diag_latrt | LAT 적합에 RT 응답 지연 구조 | replay-eval 68.36, LOGO proxy 변화 +1.16 (LAT 대비) | 없음 |
| submission_diag_latsc_p40n | 위치·잡음 목적과 해류 nuisance | replay-eval 67.54, LOGO proxy 변화 −0.16 (L_SC 대비) | 80.72 |
| [submission_v25_sch](submission_v25_sch/README.md) | 창 시작 heading 잠재화 | LOGO proxy 변화 +1.78, 120초 100개 시나리오 유한 | 81.41 |
| submission_diag_hmc | L_SC_H에 MC 추가 | replay-eval 68.41, LOGO proxy 변화 +0.76 | 81.34 |
| submission_diag_hst5 | stride 5 적용 | LOGO proxy 변화 −0.35 | 80.97 |

## 폴더

| 경로 | 내용 |
|---|---|
| `fit.py` | 다중 슈팅 적합. 모델 변형과 창 길이를 옵션으로 고른다 |
| `ens_check.py` | 120초 안정성 검사 |
| `submission*/` | 단계별 모델. `sim.py`, `params.json`, `manifest.json` |
| `_workspace/analysis_v9/` | 빠진 구조 탐색. 영역별 재적합, 입력 이득 회귀, 구조 비교 |
| `_workspace/v10/` | S3 모델과 판정. 교차 검증 적합과 9개 항목 판정 |
| `_workspace/v13/` | 추력 포화(SC) 등 구동부 구조를 포함한 적합 코드 |
| `_workspace/v16/` | 창 시작 속도 잠재화 적합과 합성 데이터 검정 |
| `_workspace/v25/` | 최종 모델. 창 시작 heading 잠재화 적합과 판정 |
| `_workspace/analysis_v5/`, `_workspace/v7/` | 점수 계산과 판정에 쓰는 공통 코드 |

`GATE_*_PREREG.md`는 계산 전에 고정한 판정 기준이다.
`_workspace/v22/baseline_logo.json`은 최종 판정에서 비교 기준으로 쓴 점수다.

## 실행

[환경 설정](../environment/setup.md)을 마치고 이 폴더에서 실행한다.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python fit.py --variant tied_krev --H 40 --out _workspace/params_reproduced.json
python _workspace/v25/run25.py
```

첫 명령은 v1 모델을 다시 적합한다. 둘째 명령은 최종 모델의 교차 검증 적합과 판정을 실행한다.
저장소를 정리하면서 중간 산출물을 뺐기 때문에 이 상태에서 다시 실행해 보지는 않았다.
