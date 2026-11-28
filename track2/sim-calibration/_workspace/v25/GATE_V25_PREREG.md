# 2-1 v25 사전 등록 (2026-10-29 23:03 KST, 계산 전 확정, 변경 금지)
근거: LOGO S_proxy120이 LB 방향 5/5 일치. L_SC의 남은 손실 = scurve·straight heading 누적(v23 CAUSE.md). LAT는 창 시작 속도(u,v,r)만 잠재화; heading 초기 오차는 미처리 ; 창 시작 heading도 잠재화(v16 RESEARCH_PLAN 후보2의 latent heading 부분만, curriculum 없음).
기준선: L_SC (LB 81.22, v22 baseline LOGO S_proxy120 60.6235).
후보(고정): L_SC_H = L_SC와 같은 구조·적합(SC, prior 1, H40, stride10) + 창 시작 heading 잠재 변수(prior σ_ψ = 관측 heading 잡음 σ, 0.00872665 rad) + 적합 잔차에 heading 채널 추가(σ 동일).
제출 조건: LOGO S_proxy120 ≥ L_SC+1.0 ∧ LAT 대비 그룹 하락 ≤ 3 ∧ 120 s 비유한 0 ∧ 킷 validate·speed.
