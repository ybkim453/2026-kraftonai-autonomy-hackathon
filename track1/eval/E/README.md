# E 평가 세트

공개 규칙을 만족하는 합성 코스에서 완주 실패와 연료·여유거리·시간 손실을 분해하기 위한 세트다.
기본 생성에 부표 밀도, 교통·혼잡, 웨이포인트 옆 항로를 차례로 보강했다.
최종 86코스는 E1 38개, 대체 E1r 2개, E2 15개, E3 16개, E4 11개, 킷 연습 4개다.
생성 master seed는 20261028이다. manifest.json에는 채택된 생성 시드와 에피소드 시드를 보존했다.
생성기는 strict_sizes 검증을 사용하며 모든 경로가 좁았던 e09와 e14는 대체 코스를 사용했다.
ref.py는 정적 기하에서 경로 길이, 시간, 병목 여유를 계산한다. 이 값은 실제 경쟁 팀의 기준값이 아니다.
score_E.py는 합성 REF와 WORST를 킷의 점수 계산 함수에 넣고 버전별 상대값도 계산한다.

보정 당시 1-1과 1-3은 86코스, 카메라 조건의 초기 비교는 8코스였다.
1-1 v3b는 E +0.07, 리더보드 -1.21로 방향이 달랐다.
1-1 v4b는 v3 대비 E +1.49, 리더보드 +1.58이었다.
1-3 v2에서 v3의 변화는 E +8.86, 리더보드 +10.73이었다. 차분은 새 버전에서 이전 버전을 뺀 값이다.
v4는 v3와 E 점수가 같았고 리더보드 변화도 작았다.
후속 v5는 E가 1-1 +3.26을 예상했으나 리더보드는 -8.88이었다. 1-3은 E +1.92, 리더보드 +6.84였다.
정적 기준값과 개발 중 보강한 코스 분포로는 비공개 실패 유형과 상대평가 수준을 설명하지 못했다.

composition.json 75건과 courses.txt 44건은 중간 단계 자료이며 최종 목록이 아니다.
ref.json은 제외 코스도 포함한 89개 기준값이다. 재생성·실행의 최종 목록은 manifest.json 86건을 사용한다.
rebuild.py는 원본 메타데이터의 채택 시드와 묶음별 환경 설정으로 생성하고 코스 SHA-256을 검사한다.
킷 연습 파일은 USVNAV_KIT에서 읽는다. 새 기하를 임의로 추가하거나 제외 코스를 최종 목록에 합치지 않는다.

[환경 설치](../environment/setup.md) 후 이 폴더에서 전체 평가를 실행하는 명령이다.

```sh
python rebuild.py
python run.py v2 v3 v3b v4 v4b v5 v5c v6 --conditions 1-1 1-3
python run.py v3 v4 v5 v6 --conditions 1-2 1-4 --courses e00-e-along e03-m-outback e07-h-along e11-e-along e18-h-along e22-e-along e25-m-outback practice-01
python score_E.py 0.03
python score_E.py report 0.03
python score_v5.py v4 v5 1-3
```

기존 gen_E.py의 직접 생성 인자는 출력 디렉터리, 코스 수, master seed 순서다.
regen.py의 인자는 출력 디렉터리와 대체할 인덱스다. 최종 목록을 정확히 복원할 때는 rebuild.py를 사용한다.
job.sh는 버전, 조건, 코스 이름을 받아 run.py로 실행한다. mkvar.sh는 이름과 config 경로로 v5 설정 변형을 만든다.
obs_ep.py는 v5 계열의 탈출 분기를 기록하고 act_time.py는 Agent.act 가드를 유지한 실행 시간을 측정한다.
run_ep.py, obs_ep.py의 인자는 에이전트 디렉터리, 조건, 코스 파일, 시드, 출력 파일 순서다.

이번 짧은 재현 검사는 같은 환경변수를 유지한 채 다음 명령으로 실행했다.

```sh
python rebuild.py e01-e-along e02-e-zigzag
python run.py v3 --conditions 1-1 --courses e02-e-zigzag
python score_E.py 0.03
```

재현 확인: 두 생성 코스가 원본 바이트 해시와 일치했다.
v3, 1-1, e02-e-zigzag, seed 1496935704는 원본과 같이 goal 605틱이었다.
trace SHA-256은 c9f0e6b6516b9aec39add8ce7acaf1189bd08539be31098bce15a4499ab6de01로 일치했다.
전체 86코스의 과거 점수표를 이번 작업에서 재실행한 것은 아니다.
score_v5.py는 1-1·1-3 86쌍, 카메라 8쌍을 요구한다. 부분 실행은 score_E.py로 확인한다.
짧은 검사와 전체 평가를 섞지 않으려면 USVNAV_EVAL_OUT을 새 임시 디렉터리로 설정한다.
