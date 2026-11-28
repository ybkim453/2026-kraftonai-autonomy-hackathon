# 실행 환경

Python 3.10, numpy 1.21.5, scipy 1.8.0, pillow 12.1.0, torch 2.8.0에서 실행했다.
torch는 2-2의 학습기 재현에만 쓰며 CUDA 빌드는 설치 환경에 맞춰 고른다.

대회 킷은 포함하지 않았다.
킷과 공개 데이터를 `track2/kit/track2-kit/`에 직접 둔다.

다음 명령은 `track2/`에서 실행한다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python -m pip install -r environment/requirements.txt
python -m pip install -e 'kit/track2-kit[learner]'
```

스크립트는 `sim-calibration/` 또는 `driving-dataset/`에서 실행한다.
두 위치에서 킷 경로는 `../kit/track2-kit`이다.

2-2의 에피소드 파일과 학습된 모델은 포함하지 않았다. 설정과 seed로 다시 생성한다.
