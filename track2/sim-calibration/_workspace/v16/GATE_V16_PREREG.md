# v16 후보1 사전등록 : 2026-10-29 KST

이 파일은 첫 수치 계산 전에 고정하며 이후 변경하지 않는다. 근거는 RESEARCH_PLAN.md 4-A와 5절이다. 기준은 submission_v10_s3 (S3); 후보는 LAT 하나뿐이다. 실패·시한 초과·수렴예산 소진을 승격으로 처리하지 않는다.

## 학습 계약

- S3 구조·bounds·dt=.05 그대로. H40, stride10, velocity-only, linear loss. sigma=(.02,.02,.00872665), prior weight=1.
- 기존 fit.windows의 starts j=0,10,...,570 유지: 관측시간 .1,1.1,...57.1초. 여기서 관측 u/v/r에 창별 delta 3개를 더한다. 실제 t=0에 해당하는 창은 기존 배치에 없으며 t=0 상태/actuator는 rollout/reset에서 정확히0, latent 변수가 아니다. k=0 측정잔차는 넣지 않는다.
- 목적은 모든 예측 velocity residual/sigma 제곱합 + 모든 delta/sigma 제곱합. heading/position/current/residual term 추가 없음. 모든 theta+delta를 joint sparse scipy least_squares(method=trf,x_scale=jac,jac_sparsity)로 추정. delta는 sigma 단위의 무경계 변수, 초기0. ftol=xtol=gtol=1e-8, max_nfev=400. status<=0이면 미완/실패, 예산 증액 없음.
- theta 초기값: 합성은 v14 fits.json의 같은 seed, scheme, train, start=default S3. 실제는 v10 fits10.json의 같은 train/scheme/outer_group S3. full theta를 fold에 재사용하지 않는다. 저장 baseline을 동일 데이터·코드로 재평가하며 baseline fit 재사용을 공개한다.
- 기존 fit.py 옵션 실행 경로와 결과 형식은 바꾸지 않는다. 새 latent 옵션의 경로만 추가한다. 배포 sim.py는 submission_v10_s3/sim.py와 byte-identical, params.json만 학습 결과. nuisance는 배포하지 않는다.

## 합성 선행 (35 fit, 5 seed)

v14 fake_logs_seed0..4.npz를 read-only로 사용한다. 각 seed full1+LOGO6. LOGO는 accel_decel/brake/lowspeed/scurve/straight/turn의 두 replay를 각각 holdout. train은 그 여집합. 저장 truth_zero_current에 대한 zero-start 60초 open-loop 비교이며 새 training simulation 생성 없음.

- P1: clean LOGO heading wrapped MAE(12 replay×600 sample 평균)가 S3보다 엄격히 작은 seed >=4/5.
- P2: seed별 clean LOGO normalized velocity RMSE = sqrt(mean(((prediction[...,3:6]-truth[...,3:6])/sigma)^2)). seed별 감소율 1-RMSE_LAT/RMSE_S3의 중앙값 >=.10.
- P3: 어느 seed도 heading MAE_LAT/MAE_S3 >1.10 금지.
- P4: full fit의 mass/tau_T/dz_B/Y_uv에 대해 abs((estimate-truth)/truth)를 계산. 각 방법의 5seed×4계수 20값 중앙값을 M으로 정의, 1-M_LAT/M_S3 >=.10. 계수별 중앙값도 공개한다. truth는 submission_v10_s3/params.json. m_ay는 포함하지 않는다.
- P0: 35 fit 전부 완료·status>0·유한값, baseline manifest/수치 일치. 하나라도 미달이면 실제 OOF 시작 금지, exit1. 21:45 KST까지 선행 판정 완료하지 못하면 미완 종료.

## 실제 9항 (모두 PASS 필요)

기존 gate7.py의 fixed ZB, capped four-channel skill과 gate10.py의 집계 정의 사용. 모든 delta는 같은 split S3 대비 점수차. held-out current 추정/보정 금지. 실제 LAT full1+LORO12+LOGO6+명령seed2+inner60=81 fit. inner는 outer LOGO를 제외한 10개 중 하나씩 holdout(train9). 이름/순서 및 folds는 v10 folds10.jobs의 S3 부분 그대로.

1. G1: 동일자료 S3 baseline 재현(기존 옵션 결과 byte-identical); train/vector/evaluation/export max state diff<=1e-9; latent off는 기존 S3; sim.py byte-identical. 저장 S3와 재평가 metric 차이<=.01점.
2. G2 LOGO: delta proxy>=2.5, late40–60>=2.5, position>=1, released60>=2.5.
3. G3 LORO: delta proxy>=2, late>=2, position>=1.
4. G4 seed: 합산 OOF delta proxy>=1.5, late>=1.5. train suffix1000/1001 각 방향 별도 공개.
5. G5: LOGO 각 그룹 delta proxy>=-2; LORO replay E 증가>10% 최대1개, 최대증가<=20%.
6. G6 nested: outer별 inner OOF 10개에서 각 남은 5그룹 동일 가중으로 J=(released60 skill+late40–60 skill)/2 계산. LAT J-S3 J>=.5이고 모든 inner그룹 proxy skill 하락<=2일 때 LAT, 아니면 S3. 선택된 outer LOGO policy의 proxy>=S3+2. full 최종 선택도 LORO OOF J와 6그룹 proxy 하락으로 같은 규칙 적용하며 LAT 선택이 아니면 승격 금지. 단기 SSE를 선택에 사용하지 않는다.
7. G7: 기존 gate7.on_track 정의를 S3 full에 적용한 고정 mask, straight/turnfast 각각 abs(yaw bias LAT)<=abs(S3)+.005 rad/s.
8. G8: gate10.scenarios(seed20261028)의 100×120초, nonfinite=0, max abs(u)<=3, abs(v)<=1.2, abs(r)<=1.4, reverse 시나리오 abs(u)<=1.9.
9. G9: staging package kit validate accepted, speed-check exit0 및 1core 외삽<=600초(300초는 참고 목표만), numpy+stdlib, reset 완전성(diff<=1e-9). 실제 9항 FAIL시 exit1.

## 무결성·자원·종료

보호 대상 submission*/ 및 _workspace/v5–v15·analysis_v9·kit은 수정 금지. SHA256 manifest로 전후 확인. 수정 허용: fit.py의 신규 옵션 및 _workspace/v16. submission_v16_lat는 전부 통과한 후에만 생성. submit.sh 실행 금지.

모든 계산 nice19, BLAS/OMP/MKL/NUMEXPR 1 thread. tmux t21v16에서 실행. 21:30 KST 이전 pool<=4, 이후<=12(4 유지 가능). 합성 시한 21:45, 최종 시한22:50 KST(2026-10-29). 시한 초과는 미완, 부분결과 승격 금지. REPORT에 이 파일 SHA256과 항목별 PASS/FAIL 또는 미실행/미완 사유를 기록한다. 실제 OOF는 선행 PASS 후만 실행.
