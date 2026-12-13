"""
VisionAssist YOLOv8 Fine-Tuning Pipeline (Step 3)
=================================================
Tuned for local RTX 4060 (8 GB VRAM) on Windows:
- Stage 1: yolov8s, freeze=10, batch=16 (fallback 8 -> -1 on OOM), amp=True, cos_lr=True
- Stage 2: unfreeze (freeze=0) with lower lr0=0.002, cos_lr=True, patience=20
- Augmentations for low-light/glare/blur: hsv_v=0.5, mosaic=1.0, scale=0.5, fliplr=0.5
- Checkpoints saved every epoch (save_period=1) with resume support
- Background GPU temperature monitor (logs max temp, warns/pauses if > 85C)
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Optional

import torch
from ultralytics import YOLO

TRAINING_DIR = Path(__file__).resolve().parent
YAML_PATH = TRAINING_DIR / "visionassist.yaml"
RESULTS_DIR = TRAINING_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def query_gpu_temp() -> Optional[int]:
    """Return current GPU temperature in Celsius via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


class GpuTempMonitor:
    """Monitors GPU temperature in a background thread during training."""

    def __init__(self, threshold_c: int = 85, interval_s: int = 15):
        self.threshold_c = threshold_c
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.max_temp = 0
        self.over_temp = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self) -> None:
        consec_high = 0
        while not self._stop.is_set():
            t = query_gpu_temp()
            if t is not None:
                if t > self.max_temp:
                    self.max_temp = t
                if t >= self.threshold_c:
                    consec_high += 1
                    print(f"[GPU TEMP WARNING] RTX 4060 at {t}C (threshold {self.threshold_c}C)")
                    if consec_high >= 2:
                        self.over_temp = True
                else:
                    consec_high = 0
            self._stop.wait(self.interval_s)


def run_with_oom_fallback(model_path: str, train_kwargs: dict):
    """Run model.train with automatic batch=16 -> 8 -> -1 OOM fallback and workers=4 -> 0 fallback."""
    batch_candidates = [train_kwargs.get("batch", 16), 8, -1]
    seen = []
    for b in batch_candidates:
        if b not in seen:
            seen.append(b)

    last_err = None
    for b in seen:
        for w in (train_kwargs.get("workers", 4), 0):
            try:
                kw = dict(train_kwargs, batch=b, workers=w)
                model = YOLO(model_path)
                return model.train(**kw)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[OOM] CUDA OOM at batch={b}, freeing cache and retrying...")
                torch.cuda.empty_cache()
                last_err = e
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"[OOM] Runtime OOM at batch={b}, freeing cache and retrying...")
                    torch.cuda.empty_cache()
                    last_err = e
                    break
                if w != 0:
                    print(f"[Dataloader] RuntimeError with workers={w} ({e}); retrying with workers=0...")
                    last_err = e
                    continue
                raise
    raise last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VisionAssist YOLOv8 on RTX 4060")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Base model (yolov8s.pt or yolov8m.pt)")
    parser.add_argument("--freeze-epochs", type=int, default=25, help="Stage 1 frozen-backbone epochs")
    parser.add_argument("--epochs", type=int, default=75, help="Stage 2 unfrozen epochs")
    parser.add_argument("--batch", type=int, default=16, help="Initial batch size (8 for yolov8m)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")

    if args.model.endswith("yolov8m.pt") and args.batch > 8:
        args.batch = 8

    # Estimate training time based on dataset size and RTX 4060 throughput
    train_imgs = len(list((TRAINING_DIR / "datasets" / "visionassist_v2" / "images" / "train").glob("*")))
    est_sec_per_epoch = max(6.0, (train_imgs / 1000.0) * (10.0 if "yolov8s" in args.model else 18.0))
    total_est_min = (args.freeze_epochs + args.epochs) * est_sec_per_epoch / 60.0
    print(f"Dataset train images: {train_imgs} | Model: {args.model} | Batch: {args.batch}")
    print(f"Estimated total training time on RTX 4060: ~{total_est_min:.1f} minutes")

    temp_mon = GpuTempMonitor(threshold_c=85, interval_s=15)
    temp_mon.start()
    run_log = {"model": args.model, "train_images": train_imgs, "stages": []}

    try:
        project_dir = str(TRAINING_DIR / "runs")

        # Stage 1: Frozen backbone
        s1_name = "stage1_frozen"
        s1_last = Path(project_dir) / s1_name / "weights" / "last.pt"
        if not (Path(project_dir) / s1_name / "weights" / "best.pt").exists() or args.resume:
            t0 = time.time()
            print(f"\n=== Stage 1: {args.model} (freeze=10, epochs={args.freeze_epochs}) ===")
            s1_kw = {
                "data": str(YAML_PATH),
                "epochs": args.freeze_epochs,
                "imgsz": 640,
                "batch": args.batch,
                "amp": True,
                "patience": 20,
                "cos_lr": True,
                "lr0": 0.01,
                "freeze": 10,
                "hsv_v": 0.5,
                "mosaic": 1.0,
                "scale": 0.5,
                "fliplr": 0.5,
                "workers": 4,
                "cache": False,
                "save_period": 1,
                "project": project_dir,
                "name": s1_name,
                "exist_ok": True,
                "device": 0,
            }
            if args.resume and s1_last.exists():
                s1_kw["resume"] = True
                run_with_oom_fallback(str(s1_last), s1_kw)
            else:
                run_with_oom_fallback(args.model, s1_kw)
            run_log["stages"].append({"stage": 1, "duration_s": round(time.time() - t0, 1)})

        if temp_mon.over_temp:
            print("[PAUSED] GPU exceeded 85C during Stage 1. Stopping before Stage 2.")
            return

        # Stage 2: Unfreeze all layers with lower lr
        s1_best = Path(project_dir) / s1_name / "weights" / "best.pt"
        s2_name = "stage2_unfrozen"
        s2_last = Path(project_dir) / s2_name / "weights" / "last.pt"
        t1 = time.time()
        print(f"\n=== Stage 2: Unfrozen fine-tuning (epochs={args.epochs}, lr0=0.002) ===")
        s2_kw = {
            "data": str(YAML_PATH),
            "epochs": args.epochs,
            "imgsz": 640,
            "batch": args.batch,
            "amp": True,
            "patience": 20,
            "cos_lr": True,
            "lr0": 0.002,
            "freeze": 0,
            "hsv_v": 0.5,
            "mosaic": 1.0,
            "scale": 0.5,
            "fliplr": 0.5,
            "workers": 4,
            "cache": False,
            "save_period": 1,
            "project": project_dir,
            "name": s2_name,
            "exist_ok": True,
            "device": 0,
        }
        if args.resume and s2_last.exists():
            s2_kw["resume"] = True
            run_with_oom_fallback(str(s2_last), s2_kw)
        else:
            run_with_oom_fallback(str(s1_best), s2_kw)
        run_log["stages"].append({"stage": 2, "duration_s": round(time.time() - t1, 1)})
    finally:
        temp_mon.stop()
        run_log["max_gpu_temp_c"] = temp_mon.max_temp
        (RESULTS_DIR / "train_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")
        print(f"Training finished. Max GPU temp observed: {temp_mon.max_temp}C")


if __name__ == "__main__":
    main()
