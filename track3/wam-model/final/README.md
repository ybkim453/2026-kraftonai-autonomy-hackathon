# 최종 제출본 C3

제출일은 2026-10-29이다. 원래 폴더 이름은 `cand_L2_C3r`였다.

미제출 후보 v5의 예측기에서 출발해 직립 유지와 일반 장면을 학습 배치에 다시 넣고, 가중치별 중요도를 곱한 벌점으로 v5에서 멀어지지 않게 했다. 중요도는 보존할 표본의 손실 기울기 제곱으로 추정했고 EWC의 Fisher 정보를 정확히 계산한 것은 아니다. v5에서 `predict_step`만 바꿨고 나머지 그래프는 그대로다.

| 항목 | 값 |
|---|---:|
| 공식 점수 | 41.09 |
| S_pred | 64.68 |
| S_ctrl | 0.59 |
| 파라미터 | 2,519,905 |
| 크기 기여 `10 b_size` | 약 8.51 |

파라미터와 크기 기여는 v5와 구조가 같은 데 따른 값이다.

## 이전 제출본과의 차이

저장된 ONNX 파일을 바이트 단위로 비교했다. 이전 제출본은 v2-bc이며, 학습의 기준 후보였던 v5와 구분한다.

| v2-bc와의 비교 | 그래프·내용 |
|---|---|
| 변경 | `predict_step.onnx`: C3 예측기 |
| 변경 | `act.onnx`: 낙하 재학습 시뮬레이터 안에서 학습한 제어기 |
| 동일 | `visual_encode.onnx`, `visual_decode.onnx`, `encode.onnx`, `update.onnx`, `observe.onnx` |

## 공식 예측 구간별 점수

| 구간 | S_pred |
|---|---:|
| 매달린 채 약하게 구동 | 77.49 |
| 매달린 채 에너지를 높임 | 81.66 |
| 직립에서 넘어짐 | 26.73 |
| 흔들어 올려 받아내기 | 68.80 |
| 크게 흔들림 | 68.71 |

v1 대비 최종 점수는 0.70, S_pred는 1.89 높아졌다. 직립 낙하는 개선됐지만 크게 흔들림과 제어 점수는 낮아졌다. 로컬 구간 평균 +11.45는 v5 대비 값이므로 v1 대비 공식 개선과 같은 기준으로 비교할 수 없다.

힘을 주지 않았을 때 넘어지기까지의 중앙값이 14스텝으로 사전 기준 10스텝을 넘었다. 사전에 정한 채택 기준을 모두 통과한 모델은 아니며, 나머지 지표의 개선을 근거로 제출했다.

## 파일

[manifest.json](manifest.json)에 배포 구성이 있다. opset 17의 그래프는 다음과 같다.

- [visual_encode.onnx](graphs/visual_encode.onnx)
- [visual_decode.onnx](graphs/visual_decode.onnx)
- [encode.onnx](graphs/encode.onnx)
- [predict_step.onnx](graphs/predict_step.onnx)
- [update.onnx](graphs/update.onnx)
- [observe.onnx](graphs/observe.onnx)
- [act.onnx](graphs/act.onnx)

제출 이력과 실행 방법은 [모델 안내](../README.md)에 있다.
