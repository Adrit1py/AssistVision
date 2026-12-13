"""
VisionAssist Model Evaluation & ONNX Export (Step 4)
====================================================
1. Tunes per-class confidence thresholds on the VALIDATION set.
2. Evaluates ONCE on the held-out TEST set (exact per-class Precision, Recall,
   mAP@0.5, overall mAP@0.5:0.95, and confusion matrix).
3. Measures single-frame inference latency on RTX 4060.
4. Exports final weights to ONNX and writes training/results/REPORT.md.
"""

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Dict, List, Tuple

import numpy as np
from ultralytics import YOLO
import yaml

from eval_baseline import compute_iou

TRAINING_DIR = Path(__file__).resolve().parent
YAML_PATH = TRAINING_DIR / "visionassist.yaml"
RESULTS_DIR = TRAINING_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def collect_predictions(model: YOLO, img_dir: Path, lbl_dir: Path, names: Dict[int, str], conf_min: float = 0.05):
    img_files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    gt_by_cls: Dict[int, Dict[str, List[np.ndarray]]] = {cid: {} for cid in names}
    pred_by_cls: Dict[int, List[Tuple[str, float, np.ndarray]]] = {cid: [] for cid in names}
    latencies_ms: List[float] = []

    # Warmup
    if img_files:
        for _ in range(min(10, len(img_files))):
            model(str(img_files[0]), imgsz=640, conf=conf_min, verbose=False, device=0)

    for img_path in img_files:
        t0 = time.perf_counter()
        res = model(str(img_path), imgsz=640, conf=conf_min, verbose=False, device=0)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        h, w = res.orig_shape

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:])
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                x2 = (cx + bw / 2.0) * w
                y2 = (cy + bh / 2.0) * h
                if cid in gt_by_cls:
                    gt_by_cls[cid].setdefault(img_path.name, []).append(np.array([x1, y1, x2, y2]))

        for box in res.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy()
            if cid in pred_by_cls:
                pred_by_cls[cid].append((img_path.name, conf, xyxy))

    return len(img_files), gt_by_cls, pred_by_cls, latencies_ms


def eval_at_threshold(gts: Dict[str, List[np.ndarray]], preds: List[Tuple[str, float, np.ndarray]], thresh: float) -> Tuple[float, float, int, int, int]:
    filtered = sorted([p for p in preds if p[1] >= thresh], key=lambda x: -x[1])
    total_gt = sum(len(v) for v in gts.values())
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    tp = 0
    fp = 0
    for img_name, conf, pbox in filtered:
        gt_boxes = gts.get(img_name, [])
        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(gt_boxes):
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= 0.5 and best_j >= 0 and not matched[img_name][best_j]:
            tp += 1
            matched[img_name][best_j] = True
        else:
            fp += 1
    fn = total_gt - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / total_gt if total_gt > 0 else 0.0
    return prec, rec, tp, fp, fn


def tune_thresholds_on_val(model: YOLO, ds_root: Path, names: Dict[int, str]) -> Dict[str, float]:
    """Tune per-class confidence thresholds strictly on the validation set."""
    print("Tuning per-class confidence thresholds on VALIDATION set...")
    _, gt_by_cls, pred_by_cls, _ = collect_predictions(
        model, ds_root / "images" / "val", ds_root / "labels" / "val", names, conf_min=0.05
    )
    thresholds: Dict[str, float] = {}
    cand_t = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    critical = {"stairs", "car", "bus", "truck", "motorcycle"}

    for cid, cname in names.items():
        gts = gt_by_cls[cid]
        preds = pred_by_cls[cid]
        if sum(len(v) for v in gts.values()) == 0:
            thresholds[cname] = 0.25 if cname in critical else 0.30
            continue

        best_t = 0.25
        best_score = -1.0
        for t in cand_t:
            p, r, _, _, _ = eval_at_threshold(gts, preds, t)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            # Favor recall >= 0.95 for critical classes while keeping precision >= 0.85
            bonus = 0.0
            if cname in critical and r >= 0.95:
                bonus += 0.5
            if p >= 0.85:
                bonus += 0.3
            score = f1 + bonus
            if score > best_score:
                best_score = score
                best_t = t
        thresholds[cname] = best_t

    (RESULTS_DIR / "val_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VisionAssist v2 on held-out test set")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(TRAINING_DIR / "runs" / "stage2_unfrozen" / "weights" / "best.pt"),
        help="Path to best trained weights",
    )
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}")

    cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    names: Dict[int, str] = {int(k): v for k, v in cfg["names"].items()}
    ds_root = Path(cfg["path"])
    if not ds_root.is_absolute():
        ds_root = TRAINING_DIR.parent / ds_root

    model = YOLO(str(weights_path))

    # 1. Tune thresholds on VALIDATION set
    val_thresholds = tune_thresholds_on_val(model, ds_root, names)

    # 2. Official Ultralytics evaluation ONCE on HELD-OUT TEST set
    print("Running official Ultralytics evaluation on HELD-OUT TEST set...")
    test_metrics = model.val(
        data=str(YAML_PATH),
        split="test",
        imgsz=640,
        device=0,
        project=str(TRAINING_DIR / "runs"),
        name="test_eval",
        exist_ok=True,
        plots=True,
    )

    cm_src = TRAINING_DIR / "runs" / "test_eval" / "confusion_matrix.png"
    cm_dst = RESULTS_DIR / "confusion_matrix.png"
    if cm_src.exists():
        shutil.copy2(cm_src, cm_dst)

    # 3. Per-class Precision/Recall at val-tuned thresholds + latency on RTX 4060
    n_test, gt_by_cls, pred_by_cls, latencies_ms = collect_predictions(
        model, ds_root / "images" / "test", ds_root / "labels" / "test", names, conf_min=0.05
    )
    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    # 4. Export ONNX
    print("Exporting final model to ONNX...")
    onnx_path = model.export(format="onnx", imgsz=640)
    if onnx_path and Path(onnx_path).exists():
        shutil.copy2(onnx_path, RESULTS_DIR / "visionassist_v2.onnx")

    # 5. Build REPORT.md
    train_n = len(list((ds_root / "images" / "train").glob("*")))
    val_n = len(list((ds_root / "images" / "val").glob("*")))
    test_n = len(list((ds_root / "images" / "test").glob("*")))

    overall_map50 = float(test_metrics.box.map50)
    overall_map50_95 = float(test_metrics.box.map)

    ap50_per_idx = {}
    for idx_pos, cls_idx in enumerate(test_metrics.box.ap_class_index):
        ap50_per_idx[int(cls_idx)] = float(test_metrics.box.ap50[idx_pos])

    rows = []
    failures = []
    critical_set = {"stairs", "car", "bus", "truck", "motorcycle"}

    for cid, cname in names.items():
        gts = gt_by_cls[cid]
        total_gt = sum(len(v) for v in gts.values())
        thresh = val_thresholds.get(cname, 0.25)
        prec, rec, tp, fp, fn = eval_at_threshold(gts, pred_by_cls[cid], thresh)
        map50 = ap50_per_idx.get(cid, 0.0)

        rows.append(
            f"| {cid} | `{cname}` | {total_gt} | {thresh:.2f} | {prec*100:.1f}% | {rec*100:.1f}% | {map50*100:.1f}% |"
        )
        if total_gt == 0:
            failures.append(f"- `{cname}`: 0 test instances (no public labeled dataset available without API key; requires dedicated data collection).")
        else:
            if cname in critical_set and rec < 0.95:
                failures.append(f"- `{cname}` (critical): recall `{rec*100:.1f}%` (< 95% target; TP={tp}, FN={fn} at conf={thresh:.2f}).")
            if prec < 0.85:
                failures.append(f"- `{cname}`: precision `{prec*100:.1f}%` (< 85% target; TP={tp}, FP={fp} at conf={thresh:.2f}).")

    baseline_path = RESULTS_DIR / "baseline.json"
    baseline_note = ""
    if baseline_path.exists():
        bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_note = (
            f"- **Baseline (`{bdata.get('model')}`) on test set:** "
            f"mAP@0.5 = `{bdata.get('overall_mAP50', 0.0)*100:.1f}%`, "
            f"avg latency = `{bdata.get('avg_latency_ms', 0.0)} ms`"
        )

    report = f"""# VisionAssist v2 Evaluation Report

## 1. Dataset & Schema Summary
- **Dataset splits:** Train = `{train_n}` images, Val = `{val_n}` images, Test = `{test_n}` images (held-out, scene-group split, zero leakage verified).
- **Schema change:** Merged `stairs_up` and `stairs_down` into a single `stairs` class (18 classes total) because public datasets (ROD-Dataset, Open Images V7) do not provide directional up/down labels.
{baseline_note}

## 2. Held-Out Test Set Summary (Measured on RTX 4060)
- **Overall mAP@0.5:** `{overall_map50*100:.2f}%` (Target: `>= 90%`)
- **Overall mAP@0.5:0.95:** `{overall_map50_95*100:.2f}%`
- **Single-frame inference latency (measured on RTX 4060):** `{avg_lat:.2f} ms` mean (`{p95_lat:.2f} ms` p95)
- **Confusion Matrix:** ![Confusion Matrix](confusion_matrix.png)
- **ONNX Export:** `training/results/visionassist_v2.onnx`

## 3. Per-Class Test Metrics (Val-Tuned Confidence Thresholds)
| ID | Class | Test GT Boxes | Val Threshold | Precision | Recall | mAP@0.5 |
|---:|:---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + "\n\n## 4. Failure Cases & Gaps\n" + ("\n".join(failures) if failures else "- All classes met targets.\n")

    (RESULTS_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    summary_json = {
        "overall_mAP50": overall_map50,
        "overall_mAP50_95": overall_map50_95,
        "avg_latency_ms_rtx4060": avg_lat,
        "p95_latency_ms_rtx4060": p95_lat,
        "val_thresholds": val_thresholds,
    }
    (RESULTS_DIR / "test_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"Report written to {RESULTS_DIR / 'REPORT.md'}")


if __name__ == "__main__":
    main()
