# v1 제출본

제출일은 2026-10-26이다. 첫 제출본으로, 재학습한 시각 stem, 문맥 인코더와 작은 잔차 잠재 예측기, 영상 행동 모방 정책을 사용했다. 전체 데이터로 재학습한 S5를 제출했다. 원래 폴더 이름은 `submission_v1`이었다.

| 항목 | 값 |
|---|---:|
| 공식 점수 | 40.39 |
| S_pred | 62.79 |
| S_ctrl | 0.83 |
| 파라미터 | 2,291,363 |
| 크기 기여 `10 b_size` | 약 8.67 |
| ctx | 442,652 B |

## 그래프 변경

첫 제출이므로 비교할 이전 제출본은 없다. `visual_encode`, `visual_decode`, `encode`, `predict_step`, `update`, `observe`, `act`가 이 버전의 기준 그래프다.

## 공식 예측 구간별 점수

| 구간 | S_pred |
|---|---:|
| 매달린 채 약하게 구동 | 76.59 |
| 매달린 채 에너지를 높임 | 79.30 |
| 직립에서 넘어짐 | 19.86 |
| 흔들어 올려 받아내기 | 66.87 |
| 크게 흔들림 | 71.32 |

직립 낙하 예측과 실제 폐루프 제어가 약했다. 로컬 S5 예측 84.74는 전체 재학습에 포함된 표본의 회귀 점검이었다. 공식 성능의 독립 검증값으로 볼 수 없다.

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
