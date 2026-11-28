# 2-1 v10 사전 등록 gate (2026-10-28 23:xx KST 작성, 실행 전 확정, 이후 변경 금지)
후보: S3 구조(bl_d 백래시, dz_T·dz_B 명령 데드존, X_dd, Y_uv; a1–a3 제거; m_ay 하한 0). 비교 기준 freeA(submission_diag_freea123H40, LB 41.45). 모든 수치는 제출용 fit.py·sim.py 파이프라인에서 같은 실행으로 재계산. 외부(held-out) 정답 해류 사용 금지.

통과 조건(전부 충족):
1. 재현: 제출 sim.py가 analysis_v9 xsim과 공개 replay 12개 max diff ≤ 1e-9, 새 항 0일 때 freeA sim.py와 diff 0.
2. LORO 12-fold OOF: S_proxy120 ≥ freeA+6, S_win40-60 ≥ freeA+8, S_position ≥ freeA+3.
3. LOGO 6-fold(maneuver 그룹 통째 제외) OOF: S_proxy120 ≥ freeA+5, S_win40-60 ≥ freeA+5, S_position ≥ freeA+2, S_released ≥ freeA+5.
4. seed 제외 2-fold OOF: S_proxy120·S_win40-60 각 ≥ freeA+5.
5. 국소 손실: LOGO 그룹별 S_proxy120 하락 ≤ 3점; LORO 개별 replay E 악화 ≤ 10 % (최대 1개까지 ≤ 20 % 허용, 보고).
6. 선택 낙관 점검(nested): 외부 LOGO 6-fold 각 fold 안에서 {freeA, S1, S2, S3}를 내부 LORO 2 s held-out cost로 고른 뒤 외부 점수 계산. nested S_proxy120 ≥ freeA+5.
7. 편향: |b_str|, |b_tfast| ≤ freeA값 + 0.005.
8. 안정성: 120 s 시나리오 100개(상수·반전·미소명령 왕복·무작위 전환·지속 후진) 20 Hz 비유한 0건, |u|≤3, |v|≤1.2, |r|≤1.4, 지속 후진 |u|≤1.9.
9. 킷 validate-submission, speed-check 통과.
눈에 띄는 목표(LB): 43.45 이상(+2.0). 미달 시 원인 재분석.
