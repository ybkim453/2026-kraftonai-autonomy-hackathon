# 환경과 재실행 준비

원래 가상환경은 Python 3.10이었다. [requirements.txt](requirements.txt)는 당시 패키지 목록에서 CUDA 휠을 필터링한 파일이다. GPU 드라이버와 CUDA 실행 환경까지 고정하는 파일은 아니다. PyTorch와 ONNX Runtime의 GPU 실행에는 해당 패키지와 호환되는 환경을 별도로 준비해야 한다.

## 필요한 자료

| 자료 | `wam-model` 기준 위치 | 저장소 포함 여부 |
|---|---|---|
| 주최 측 킷과 `wam` 모듈 | `track3-kit/` | 미포함 |
| 주최 측 영상·행동 데이터 | `track3-kit/dataset/` | 미포함 |
| 프레임·인덱스 | `work/frames.npy`, `work/frames_index.npz` | 미포함 |
| 배경·잠재·행동 추정·분할 | `work/backgrounds.npy`, `work/latents_f16.npy`, `work/actions_pseudo.npy`, `work/split.json` | 미포함 |
| 상태 라벨 | `work/states.npy`, `work/states_episodes.npz` | 미포함 |
| 학습 체크포인트·추가 표본 및 프로토콜 자료 | `work/` 아래 원래 스크립트가 요구하는 파일 | 미포함 |
| 제출 ONNX와 manifest | `v1/`, `v2-bc/`, `final/` | 포함 |

프레임·잠재 데이터 규모는 약 100 GB다. 원본 데이터만이 아니라 선택된 stem, 분할, 가짜 행동, 학습 체크포인트와 실행 설정도 필요하다. 이 저장소만으로 전체 재학습을 재현할 수 없다. 코드는 종료 시점의 단일 스냅샷이므로 각 제출 당시의 정확한 실행 코드를 보장하지 않는다.

## 준비 순서

저장소의 `track3` 폴더에서 다음과 같이 환경을 만들 수 있다.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r eval/environment/requirements.txt
cd wam-model
mkdir -p work
```

`src/data.py`는 파일 위치를 기준으로 `track3-kit/`를 찾는다. 킷 안의 데이터와 모듈 배치를 유지한다. 스크립트 실행 위치는 `wam-model`로 맞추고, `work/`는 `src/` 옆에 둔다. 일부 코드는 `work/` 상대 경로와 후보 이름을 직접 사용하므로 `--work`만으로 모든 경로가 바뀌지는 않는다.

[데이터 코드](../../wam-model/src/data.py)의 전처리 명령으로 프레임, 배경, 분할, 잠재, 상태, 가짜 행동 자료를 준비한다. 잠재 사전계산에는 선택한 stem이 필요하다. 기존 진단 결과만으로 학습 입력을 복원할 수는 없다.

제출 폴더를 받는 명령에는 `--sub` 또는 `--subs`를 사용한다. 옛 이름이 고정된 코드에는 `v1`을 `submission_v1`, `v2-bc`를 `submission_v2_bc`, `final`을 `cand_L2_C3r`로 복사해 대응할 수 있다. 미포함 후보와 체크포인트까지 생기는 것은 아니다.

자료 준비 후의 예시는 다음과 같다.

```sh
python src/evaluate.py pred --sub final --provider cpu
python src/evaluate.py bench --sub final --provider cuda
```

첫 명령은 로컬 영상 예측을 평가한다. 두 번째 명령은 실행 성능을 측정한다. 실제 폐루프 S_ctrl을 재현하는 명령은 아니다. 예측·제어·관문별 차이는 [평가 안내](../README.md)에 있다.
