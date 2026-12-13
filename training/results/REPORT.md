# VisionAssist v2 Evaluation Report

## 1. Dataset & Schema Summary
- **Dataset splits:** Train = `9136` images, Val = `1978` images, Test = `1937` images (held-out, scene-group split, zero leakage verified).
- **Schema change:** Merged `stairs_up` and `stairs_down` into a single `stairs` class (18 classes total) because public datasets (ROD-Dataset, Open Images V7) do not provide directional up/down labels.
- **Baseline (`yolov8m.pt`) on test set:** mAP@0.5 = `42.0%`, avg latency = `82.86 ms`

## 2. Held-Out Test Set Summary (Measured on RTX 4060)
- **Overall mAP@0.5:** `50.28%` (Target: `>= 90%`)
- **Overall mAP@0.5:0.95:** `36.65%`
- **Single-frame inference latency (measured on RTX 4060):** `13.03 ms` mean (`18.34 ms` p95)
- **Confusion Matrix:** ![Confusion Matrix](confusion_matrix.png)
- **ONNX Export:** `training/results/visionassist_v2.onnx`

## 3. Per-Class Test Metrics (Val-Tuned Confidence Thresholds)
| ID | Class | Test GT Boxes | Val Threshold | Precision | Recall | mAP@0.5 |
|---:|:---|---:|---:|---:|---:|---:|
| 0 | `stairs` | 91 | 0.50 | 98.4% | 69.2% | 79.1% |
| 1 | `door` | 102 | 0.15 | 30.0% | 29.4% | 22.4% |
| 2 | `open_doorway` | 0 | 0.30 | 0.0% | 0.0% | 0.0% |
| 3 | `pole` | 103 | 0.10 | 47.8% | 53.4% | 49.2% |
| 4 | `curb` | 0 | 0.30 | 0.0% | 0.0% | 0.0% |
| 5 | `person` | 618 | 0.25 | 50.8% | 30.4% | 31.1% |
| 6 | `chair` | 660 | 0.25 | 53.6% | 43.6% | 43.8% |
| 7 | `couch` | 172 | 0.40 | 66.1% | 46.5% | 51.6% |
| 8 | `table` | 320 | 0.20 | 48.2% | 41.9% | 37.6% |
| 9 | `car` | 428 | 0.55 | 88.2% | 49.1% | 69.9% |
| 10 | `bus` | 180 | 0.40 | 87.8% | 67.8% | 76.4% |
| 11 | `truck` | 241 | 0.45 | 63.8% | 46.9% | 51.2% |
| 12 | `motorcycle` | 466 | 0.60 | 88.9% | 53.4% | 67.4% |
| 13 | `bottle` | 421 | 0.30 | 55.3% | 40.9% | 39.8% |
| 14 | `cup` | 332 | 0.35 | 57.5% | 37.0% | 42.2% |
| 15 | `laptop` | 119 | 0.60 | 76.8% | 63.9% | 71.3% |
| 16 | `book` | 909 | 0.15 | 30.2% | 28.2% | 17.8% |
| 17 | `cell phone` | 176 | 0.50 | 81.2% | 46.6% | 53.4% |

## 4. Failure Cases & Gaps
- `stairs` (critical): recall `69.2%` (< 95% target; TP=63, FN=28 at conf=0.50).
- `door`: precision `30.0%` (< 85% target; TP=30, FP=70 at conf=0.15).
- `open_doorway`: 0 test instances (no public labeled dataset available without API key; requires dedicated data collection).
- `pole`: precision `47.8%` (< 85% target; TP=55, FP=60 at conf=0.10).
- `curb`: 0 test instances (no public labeled dataset available without API key; requires dedicated data collection).
- `person`: precision `50.8%` (< 85% target; TP=188, FP=182 at conf=0.25).
- `chair`: precision `53.6%` (< 85% target; TP=288, FP=249 at conf=0.25).
- `couch`: precision `66.1%` (< 85% target; TP=80, FP=41 at conf=0.40).
- `table`: precision `48.2%` (< 85% target; TP=134, FP=144 at conf=0.20).
- `car` (critical): recall `49.1%` (< 95% target; TP=210, FN=218 at conf=0.55).
- `bus` (critical): recall `67.8%` (< 95% target; TP=122, FN=58 at conf=0.40).
- `truck` (critical): recall `46.9%` (< 95% target; TP=113, FN=128 at conf=0.45).
- `truck`: precision `63.8%` (< 85% target; TP=113, FP=64 at conf=0.45).
- `motorcycle` (critical): recall `53.4%` (< 95% target; TP=249, FN=217 at conf=0.60).
- `bottle`: precision `55.3%` (< 85% target; TP=172, FP=139 at conf=0.30).
- `cup`: precision `57.5%` (< 85% target; TP=123, FP=91 at conf=0.35).
- `laptop`: precision `76.8%` (< 85% target; TP=76, FP=23 at conf=0.60).
- `book`: precision `30.2%` (< 85% target; TP=256, FP=592 at conf=0.15).
- `cell phone`: precision `81.2%` (< 85% target; TP=82, FP=19 at conf=0.50).