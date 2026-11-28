# 2-2 주행 데이터셋 설계

고정 학습기가 학습할 주행 데이터를 설계한다.
레코드 18,000개 이하로 안내선 추종 정책을 학습시킨다.
최종 데이터는 `submission_noisy_k010_f050`이고 리더보드 점수는 78.52다.
진행 과정과 원인 분석은 [상위 README](../README.md)에 있다.

## 버전 기록

만든 데이터셋 전체의 변경 내용과 점수다.
폴더로 남긴 것은 기준 데이터(v3)와 잡음 실행 데이터 두 개뿐이고, 나머지는 이 표에만 기록했다.
리더보드 점수가 없는 후보는 로컬 판정에서 걸러진 것이다.

| 버전 | 변경 내용 | 로컬 검증 | 리더보드 |
|---|---|---|---|
| submission_v1 | 전문가 주행 데이터 초안 | dev 94.4, final 93.9 | 없음 |
| submission_v2 | mixed 기동과 카메라 등 5건 수정 | dev 92.8, final 91.3 | 없음 |
| [submission](submission/README.md) | mixed 실행 길이 제한 | dev 92.5, final 91.2 | 72.86 |
| submission_v4a | 넓은 동역학 랜덤화 | dev 87.0, final 86.6, public 82.4 | 71.35 |
| submission_v4c | 근접·복구 비중과 장면 변경 | dev 90.2, final 89.5, public 75.2 | 없음 |
| submission_dagger1 | 학습 정책 방문 상태에 재라벨 | dev 91.8, final 87.5, public 85.5 | 70.79 |
| submission_regen_s5 | 기준 데이터 재생성 | final 80.9, 쌍 비교 Δ −10.38 | 없음 |
| submission_regen_s6 | 기준 데이터 재생성 | dev 89.4, final 89.4, 쌍 비교 Δ −2.48 | 없음 |
| [submission_noisy_k010](submission_noisy_k010/README.md) | NoisyExec k=0.10, 교체 30% | 6런 Δ +0.652, 95% CI [−0.043, +1.339] | 76.53 |
| submission_noisy_k020 | NoisyExec k=0.20 | dev 89.5, final 87.5, 3런 Δ −3.39 | 없음 |
| [submission_noisy_k010_f050](submission_noisy_k010_f050/README.md) | NoisyExec 교체 비율 50% | 6런 Δ +1.166, 95% CI [+0.233, +2.069] | 78.52 |
| submission_noisy_k010_cb | 교체 블록 순서 변경 | 6런 Δ +0.567, 95% CI [−0.513, +1.590] | 없음 |
| submission_noisy_f050_s3 | 교체분에 S3 플랜트 적용 | sim21 6런 92.1212, f050 대비 Δ −0.9129 | 없음 |
| submission_noisy_f050_s3r | S3와 랜덤화 적용 | sim21 6런 92.2911, f050 대비 Δ −0.7429 | 없음 |
| submission_noisy_f050_s3full | 171편 전체에 S3 적용 | 6런 f050 대비 Δ −1.76, CI [−3.10, −0.65] | 없음 |
| submission_noisy_k0075 | NoisyExec 설정 변경(k=0.075, 교체 비율 0.3, 블록 B·C) | 3런 Δ +0.337, 95% CI [−0.644, +1.243] | 없음 |
| submission_noisy_k010_abc | NoisyExec 설정 변경(k=0.1, 교체 비율 0.3, 블록 B·C·A) | 3런 Δ +0.130, 95% CI [−1.241, +1.388] | 없음 |
| submission_noisy_k005 | NoisyExec 설정 변경(k=0.05, 교체 비율 0.3, 블록 B·C) | 3런 Δ +1.180, 95% CI [+0.411, +1.956], 근거리 조기 종료 초과 | 없음 |
| submission_noisy_k015 | NoisyExec 설정 변경(k=0.15, 교체 비율 0.3, 블록 B·C) | 3런 Δ −0.266, 95% CI [−1.715, +1.075] | 없음 |

## 폴더

| 경로 | 내용 |
|---|---|
| `t22/` | 장면, 카메라, 전문가 컨트롤러, 데이터 생성, 잡음 실행, 로컬 평가 코드 |
| `configs/` | 버전별 생성 설정 |
| `tune_expert.py` | 전문가 컨트롤러 게인 조정 |
| `submission*/` | 데이터셋의 `manifest.json`과 통계. 에피소드 파일은 용량 때문에 뺐다 |
| `_workspace/checks/` | 잡음 실행 데이터 검사, 6런 쌍 부트스트랩 비교 |
| `_workspace/plan_v7/` | 계산 전에 고정한 적격 규칙과 최종 판정 |
| `_workspace/run_v7.sh` | 6런 학습과 평가 실행 순서 |

## 데이터 재생성

[환경 설정](../environment/setup.md)을 마치고 이 폴더에서 실행한다.
잡음 실행 생성기는 기준 데이터의 에피소드를 읽으므로 기준 데이터부터 만든다.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python -m t22.generate --config configs/base.json --out submission --workers 8
python -m t22.noisy --config configs/noisy_k010_f050.json --out submission_noisy_k010_f050 --trace _workspace/noisy_k010_f050 --workers 8
usvsim validate-dataset submission_noisy_k010_f050
```

생성은 seed로 결정되어 같은 설정이면 같은 데이터가 나온다.
위 명령은 `submission*/`의 manifest와 통계를 덮어쓴다.
저장소를 정리한 뒤에는 다시 실행해 보지 않았다.
