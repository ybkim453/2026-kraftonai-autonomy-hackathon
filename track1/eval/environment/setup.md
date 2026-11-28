# 평가 환경 설치

원본 가상환경에서 확인한 인터프리터는 Python 3.13.17이다.
패키지 버전은 해당 인터프리터를 지정한 uv pip freeze와 설치 메타데이터로 확인했다.
평가 코드와 에이전트의 외부 의존성은 numpy 2.5.3과 usvnav 0.1.0이다.
requirements.txt에는 배포 패키지 numpy만 고정하고 usvnav는 킷에서 설치한다.

usvnav는 Track 1 과제 킷에 들어 있는 패키지이며 이 저장소에는 킷 코드와 연습 코스를 포함하지 않았다.
킷은 [문제 페이지](https://kraftonai-autonomy-hackathon.com/problems/)의 안내에 따라 별도로 준비하고 usvnav 0.1.0을 사용한다.

아래 명령의 시작 위치는 이 문서가 있는 environment 폴더다.
USVNAV_KIT은 사용자가 별도로 받은 track1-kit 폴더의 위치로 설정하는 환경변수다.
설치 후에는 usvnav 패키지를 직접 import한다.
연습 코스 파일을 사용하는 E 전체 재생성과 P 전체 빌드에는 USVNAV_KIT도 필요하다.

```sh
conda env create -f environment.yml
conda activate usvnav-eval
: "${USVNAV_KIT:?Set USVNAV_KIT to the extracted track1-kit directory}"
python -m pip install --no-deps -e "$USVNAV_KIT"
python -c "import sys, numpy, importlib.metadata as m; print(sys.version); print(numpy.__version__); print(m.version('usvnav'))"
```

이미 Python 3.13 환경이 있으면 아래처럼 설치한다.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps -e "$USVNAV_KIT"
```

실행 결과는 저장소 밖에 둔다. 한 셸에서 아래 환경변수를 설정하고 세트별 README를 따른다.
USVNAV_EVAL_OUT은 생성 코스, 로그, 주행 결과와 새 동결 메타데이터가 저장될 디렉터리다.
이 변수의 상대 경로는 eval 폴더 기준이며 mktemp 예시는 시스템 임시 디렉터리를 사용한다.
USVNAV_KIT은 경로 해석이 바뀌지 않도록 설정한 위치를 realpath로 정규화해 사용한다.

```sh
export USVNAV_KIT="$(realpath "$USVNAV_KIT")"
export USVNAV_EVAL_OUT="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
```

각 스크립트의 직접 경로 인자는 해당 스크립트가 있는 폴더를 기준으로 해석한다.
메타데이터 안의 경로는 메타데이터 위치 또는 같은 구조의 출력 세트 폴더 기준이다.
재생성 코스와 주행 기록에는 상대 경로를 저장한다. 에이전트 소스는 읽기만 한다.
일괄 실행은 순차 처리하므로 Python 스케줄러와 에피소드 자식 프로세스만 동시에 실행된다.

에이전트와 평가 코드는 ONNX를 사용하지 않아 설치 목록에 넣지 않았다.
