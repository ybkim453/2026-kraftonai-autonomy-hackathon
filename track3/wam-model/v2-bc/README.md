# v2-bc 제출본

제출일은 2026-10-27이다. v1의 영상 행동 모방 정책을 상태 헤드와 상태 기반 BC 제어기로 교체했다. 상태 라벨을 평활화하고 헤드 오차를 반영한 입력 잡음을 사용했다. 시뮬레이터 안에서 폐루프 미세조정을 하기 전의 중간 후보다. 원래 폴더 이름은 `submission_v2_bc`였다.

| 항목 | 값 |
|---|---:|
| 공식 점수 | 40.15 |
| S_pred | 62.79 |
| S_ctrl | 0.61 |
| 파라미터 | 2,519,905 |
| act 파라미터 | 491,381 |
| 크기 기여 `10 b_size` | 약 8.51 |

## 이전 제출본과의 차이

저장된 ONNX 파일을 바이트 단위로 비교했다.

| v1과의 비교 | 그래프 |
|---|---|
| 변경 | `act.onnx` |
| 동일 | `visual_encode.onnx`, `visual_decode.onnx`, `encode.onnx`, `predict_step.onnx`, `update.onnx`, `observe.onnx` |

예측 그래프가 같아 공식 S_pred도 v1과 같았다. S_ctrl은 0.83에서 0.61로 낮아졌다. 상태 입력으로 바꾸는 것만으로 실제 균형 유지가 개선되지는 않았다.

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
