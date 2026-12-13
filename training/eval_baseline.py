"""
Baseline Evaluator (Step 3)
===========================
Evaluates pretrained COCO weights (yolov8m.pt) on the held-out VisionAssist test set
by mapping COCO predictions to the 18-class VisionAssist schema and computing
per-class Precision, Recall, AP@0.5, and overall mAP@0.5.
Saves exact numbers to training/results/baseline.json.
"""

import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
from ultralytics import YOLO
import yaml

TRAINING_DIR = Path(__file__).resolve().parent
YAML_PATH = TRAINING_DIR / "visionassist.yaml"
RESULTS_DIR = TRAINING_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

COCO_TO_VA = {
    "person": "person",
    "chair": "chair",
    "couch": "couch",
    "dining table": "table",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bottle": "bottle",
    "cup": "cup",
    "laptop": "laptop",
    "book": "book",
    "cell phone": "cell phone",
}


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main() -> None:
    cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    names: Dict[int, str] = {int(k): v for k, v in cfg["names"].items()}
    name_to_id = {v: k for k, v in names.items()}

    ds_root = Path(cfg["path"])
    if not ds_root.is_absolute():
        ds_root = TRAINING_DIR.parent / ds_root
    test_img_dir = ds_root / cfg["test"]
    test_lbl_dir = ds_root / "labels" / "test"

    weights_path = TRAINING_DIR.parent / "yolov8m.pt"
    if not weights_path.exists():
        weights_path = Path("yolov8m.pt")

    print(f"Evaluating baseline {weights_path.name} on {test_img_dir}...")
    model = YOLO(str(weights_path))

    img_files = sorted(
        p for p in test_img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )

    gt_by_cls: Dict[int, Dict[str, List[np.ndarray]]] = {cid: {} for cid in names}
    pred_by_cls: Dict[int, List[Tuple[str, float, np.ndarray]]] = {cid: [] for cid in names}
    latencies_ms: List[float] = []

    for img_path in img_files:
        t0 = time.perf_counter()
        res = model(str(img_path), imgsz=640, conf=0.20, verbose=False, device=0)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        h, w = res.orig_shape

        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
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
                gt_by_cls[cid].setdefault(img_path.name, []).append(np.array([x1, y1, x2, y2]))

        for box in res.boxes:
            coco_id = int(box.cls[0].item())
            coco_name = res.names[coco_id].lower()
            if coco_name not in COCO_TO_VA:
                continue
            va_id = name_to_id[COCO_TO_VA[coco_name]]
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy()
            pred_by_cls[va_id].append((img_path.name, conf, xyxy))

    per_class = {}
    aps = []
    for cid, cname in names.items():
        gts = gt_by_cls[cid]
        total_gt = sum(len(v) for v in gts.values())
        preds = sorted(pred_by_cls[cid], key=lambda x: -x[1])
        matched = {img_name: np.zeros(len(boxes), dtype=bool) for img_name, boxes in gts.items()}

        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        for i, (img_name, conf, pbox) in enumerate(preds):
            gt_boxes = gts.get(img_name, [])
            best_iou = 0.0
            best_j = -1
            for j, gbox in enumerate(gt_boxes):
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= 0.5 and best_j >= 0 and not matched[img_name][best_j]:
                tp[i] = 1.0
                matched[img_name][best_j] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall_curve = tp_cum / max(1, total_gt)
        prec_curve = tp_cum / np.maximum(1, tp_cum + fp_cum)
        ap50 = compute_ap(recall_curve, prec_curve) if total_gt > 0 and len(preds) > 0 else 0.0
        final_prec = float(tp_cum[-1] / (tp_cum[-1] + fp_cum[-1])) if len(preds) > 0 else 0.0
        final_rec = float(tp_cum[-1] / total_gt) if (total_gt > 0 and len(preds) > 0) else 0.0

        per_class[cname] = {
            "gt_instances": total_gt,
            "predictions": len(preds),
            "precision": round(final_prec, 4),
            "recall": round(final_rec, 4),
            "mAP50": round(ap50, 4),
        }
        if total_gt > 0:
            aps.append(ap50)

    out = {
        "model": weights_path.name,
        "test_images": len(img_files),
        "overall_mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "per_class": per_class,
    }
    (RESULTS_DIR / "baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Baseline overall mAP@0.5: {out['overall_mAP50']:.4f} | Avg latency: {out['avg_latency_ms']} ms")
    print(f"Saved to {RESULTS_DIR / 'baseline.json'}")


if __name__ == "__main__":
    main()
