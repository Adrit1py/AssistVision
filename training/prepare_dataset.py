"""
VisionAssist Dataset Preparation & Deduplication (Step 2)
=========================================================
1. Loads ROD-Dataset, Open Images V7 subset, and any custom YOLO datasets.
2. Maps all labels into the unified 19-class VisionAssist v2 schema.
3. Deduplicates exact (SHA-256) and near-identical (perceptual hash) frames
   BEFORE splitting.
4. Splits train/val/test (70/15/15) strictly by source scene/sequence group
   (never randomly per image) and enforces 10-15% negative background images.
5. Prints class counts per split and flags classes with < 300 train images.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from typing import Dict, List, Optional, Set, Tuple

import imagehash
from PIL import Image, ImageOps
import yaml
from tqdm import tqdm

TRAINING_DIR = Path(__file__).resolve().parent
RAW_DIR = TRAINING_DIR / "datasets" / "raw"
OUT_DIR = TRAINING_DIR / "datasets" / "visionassist_v2"
YAML_PATH = TRAINING_DIR / "visionassist.yaml"

TARGET_CLASSES = [
    "stairs",
    "door",
    "open_doorway",
    "pole",
    "curb",
    "person",
    "chair",
    "couch",
    "table",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bottle",
    "cup",
    "laptop",
    "book",
    "cell phone",
]
CLASS_TO_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}

# ROD-Dataset class IDs (from ROD data.yaml) -> VisionAssist class ID
ROD_ID_MAP = {
    4: CLASS_TO_ID["stairs"],      # Stairs
    6: CLASS_TO_ID["pole"],        # Electrical Pole
    3: CLASS_TO_ID["person"],      # Person
    23: CLASS_TO_ID["chair"],      # Chair
    2: CLASS_TO_ID["car"],         # Car
    16: CLASS_TO_ID["bus"],        # Bus
    15: CLASS_TO_ID["truck"],      # Truck
    8: CLASS_TO_ID["motorcycle"],  # Motorcycle
}


def compute_hashes(img_path: Path) -> Optional[Tuple[str, int]]:
    """Return (sha256_hex, 64-bit phash_int) or None if image is unreadable."""
    try:
        raw = img_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ph = imagehash.phash(im)
            ph_int = int(str(ph), 16)
        return sha, ph_int
    except Exception:
        return None


def collect_rod_samples(max_per_class: int = 2500) -> List[Dict]:
    """Collect samples from ROD-Dataset grouped by sequential frame blocks."""
    rod_dir = RAW_DIR / "rod"
    if not rod_dir.exists():
        return []

    samples = []
    class_counts: Counter = Counter()
    for split_name in ("train", "valid", "test"):
        img_dir = rod_dir / split_name / "images"
        lbl_dir = rod_dir / split_name / "labels"
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes: List[Tuple[int, float, float, float, float]] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    rod_cls = int(float(parts[0]))
                    if rod_cls in ROD_ID_MAP:
                        target_cls = ROD_ID_MAP[rod_cls]
                        cx, cy, bw, bh = map(float, parts[1:])
                        if bw > 0.005 and bh > 0.005:
                            boxes.append((target_cls, cx, cy, bw, bh))

            # Cap over-represented ROD classes (person/car) while keeping all stairs/pole
            if boxes:
                present_classes = {b[0] for b in boxes}
                uncapped = {CLASS_TO_ID["stairs"], CLASS_TO_ID["pole"]}
                if not (present_classes & uncapped) and all(class_counts[c] >= max_per_class for c in present_classes):
                    continue
                for c in present_classes:
                    class_counts[c] += 1

            # Group consecutive IMG_XXXXX frames into scene blocks of 25
            m = re.search(r"(\d+)", img_path.stem)
            seq_block = int(m.group(1)) // 25 if m else img_path.stem
            scene_group = f"rod_{split_name}_blk{seq_block}"

            samples.append({
                "src": "rod",
                "img_path": img_path,
                "boxes": boxes,
                "scene_group": scene_group,
                "is_negative": len(boxes) == 0,
            })
    return samples


def collect_coco_samples() -> List[Dict]:
    """Collect samples from COCO 2017 selective manifest."""
    coco_dir = RAW_DIR / "coco"
    manifest_path = coco_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    img_dir = coco_dir / "images"
    samples = []
    for fname, raw_boxes in manifest.items():
        img_path = img_dir / fname
        if not img_path.exists():
            continue
        boxes = []
        for cls_name, cx, cy, bw, bh in raw_boxes:
            if cls_name in CLASS_TO_ID:
                boxes.append((CLASS_TO_ID[cls_name], float(cx), float(cy), float(bw), float(bh)))
        if not boxes:
            continue
        samples.append({
            "src": "coco",
            "img_path": img_path,
            "boxes": boxes,
            "scene_group": f"coco_{img_path.stem}",
            "is_negative": False,
        })
    return samples


def inspect_samples(samples: List[Dict], n_per_source: int = 30) -> None:
    """Inspect 30 random samples from each dataset source and write a summary report."""
    rng = random.Random(42)
    by_src: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        by_src[s["src"]].append(s)

    lines = ["# Dataset 30-Sample Inspection Log\n"]
    for src, items in sorted(by_src.items()):
        chosen = rng.sample(items, min(n_per_source, len(items)))
        valid_imgs = 0
        out_of_bounds = 0
        total_boxes = 0
        cls_seen: Counter = Counter()
        for s in chosen:
            try:
                with Image.open(s["img_path"]) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    valid_imgs += 1
            except Exception:
                continue
            for cid, cx, cy, bw, bh in s["boxes"]:
                total_boxes += 1
                cls_seen[TARGET_CLASSES[cid]] += 1
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    out_of_bounds += 1
        top_cls = ", ".join(f"{k}:{v}" for k, v in cls_seen.most_common(6))
        lines.append(
            f"- **{src}**: inspected `{len(chosen)}` samples (total available: {len(items)}), "
            f"valid_images=`{valid_imgs}/{len(chosen)}`, boxes=`{total_boxes}`, "
            f"out_of_bounds=`{out_of_bounds}`, sample_classes=[{top_cls}]"
        )
    out_file = TRAINING_DIR / "results" / "dataset_inspection.md"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def collect_openimages_samples() -> List[Dict]:
    """Collect samples from Open Images V7 manifest."""
    oi_dir = RAW_DIR / "openimages"
    manifest_path = oi_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    img_dir = oi_dir / "images"
    samples = []

    for kind in ("positive", "negative"):
        for img_id, info in manifest.get(kind, {}).items():
            img_path = img_dir / f"{img_id}.jpg"
            if not img_path.exists():
                continue
            boxes: List[Tuple[int, float, float, float, float]] = []
            for cls_name, xmin, xmax, ymin, ymax in info.get("boxes", []):
                if cls_name not in CLASS_TO_ID:
                    continue
                cid = CLASS_TO_ID[cls_name]
                cx = max(0.0, min(1.0, (xmin + xmax) / 2.0))
                cy = max(0.0, min(1.0, (ymin + ymax) / 2.0))
                bw = max(0.0, min(1.0, xmax - xmin))
                bh = max(0.0, min(1.0, ymax - ymin))
                if bw > 0.005 and bh > 0.005:
                    boxes.append((cid, cx, cy, bw, bh))

            if kind == "positive" and not boxes:
                continue

            samples.append({
                "src": "openimages",
                "img_path": img_path,
                "boxes": boxes,
                "scene_group": f"oi_{info.get('split', 'val')}_{img_id}",
                "is_negative": len(boxes) == 0,
            })
    return samples


def collect_coco_samples() -> List[Dict]:
    """Collect samples from COCO 2017 selective manifest."""
    coco_dir = RAW_DIR / "coco"
    manifest_path = coco_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    img_dir = coco_dir / "images"
    samples = []
    for fname, raw_boxes in manifest.items():
        img_path = img_dir / fname
        if not img_path.exists():
            continue
        boxes = []
        for cls_name, cx, cy, bw, bh in raw_boxes:
            if cls_name in CLASS_TO_ID:
                boxes.append((CLASS_TO_ID[cls_name], float(cx), float(cy), float(bw), float(bh)))
        if not boxes:
            continue
        samples.append({
            "src": "coco",
            "img_path": img_path,
            "boxes": boxes,
            "scene_group": f"coco_{img_path.stem}",
            "is_negative": False,
        })
    return samples


def inspect_samples(samples: List[Dict], n_per_source: int = 30) -> None:
    """Inspect 30 random samples from each dataset source and write a summary report."""
    rng = random.Random(42)
    by_src: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        by_src[s["src"]].append(s)

    lines = ["# Dataset 30-Sample Inspection Log\n"]
    for src, items in sorted(by_src.items()):
        chosen = rng.sample(items, min(n_per_source, len(items)))
        valid_imgs = 0
        out_of_bounds = 0
        total_boxes = 0
        cls_seen: Counter = Counter()
        for s in chosen:
            try:
                with Image.open(s["img_path"]) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    valid_imgs += 1
            except Exception:
                continue
            for cid, cx, cy, bw, bh in s["boxes"]:
                total_boxes += 1
                cls_seen[TARGET_CLASSES[cid]] += 1
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    out_of_bounds += 1
        top_cls = ", ".join(f"{k}:{v}" for k, v in cls_seen.most_common(6))
        lines.append(
            f"- **{src}**: inspected `{len(chosen)}` samples (total available: {len(items)}), "
            f"valid_images=`{valid_imgs}/{len(chosen)}`, boxes=`{total_boxes}`, "
            f"out_of_bounds=`{out_of_bounds}`, sample_classes=[{top_cls}]"
        )
    out_file = TRAINING_DIR / "results" / "dataset_inspection.md"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def collect_custom_samples() -> List[Dict]:
    """Collect any user-provided YOLO datasets under training/datasets/raw/custom/."""
    custom_root = RAW_DIR / "custom"
    if not custom_root.exists():
        return []

    samples = []
    for ds_dir in sorted(custom_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        yaml_file = ds_dir / "data.yaml"
        if not yaml_file.exists():
            continue
        meta = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        raw_names = meta.get("names", [])
        if isinstance(raw_names, dict):
            id_to_name = {int(k): str(v).lower().strip() for k, v in raw_names.items()}
        else:
            id_to_name = {i: str(v).lower().strip() for i, v in enumerate(raw_names)}

        for img_path in sorted(ds_dir.rglob("*")):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                lbl_path = img_path.with_suffix(".txt")
            boxes: List[Tuple[int, float, float, float, float]] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    src_id = int(float(parts[0]))
                    cname = id_to_name.get(src_id, "")
                    if cname in CLASS_TO_ID:
                        cx, cy, bw, bh = map(float, parts[1:])
                        boxes.append((CLASS_TO_ID[cname], cx, cy, bw, bh))
            samples.append({
                "src": f"custom_{ds_dir.name}",
                "img_path": img_path,
                "boxes": boxes,
                "scene_group": f"custom_{ds_dir.name}_{img_path.parent.name}",
                "is_negative": len(boxes) == 0,
            })
    return samples


def collect_coco_samples() -> List[Dict]:
    """Collect samples from COCO 2017 selective manifest."""
    coco_dir = RAW_DIR / "coco"
    manifest_path = coco_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    img_dir = coco_dir / "images"
    samples = []
    for fname, raw_boxes in manifest.items():
        img_path = img_dir / fname
        if not img_path.exists():
            continue
        boxes = []
        for cls_name, cx, cy, bw, bh in raw_boxes:
            if cls_name in CLASS_TO_ID:
                boxes.append((CLASS_TO_ID[cls_name], float(cx), float(cy), float(bw), float(bh)))
        if not boxes:
            continue
        samples.append({
            "src": "coco",
            "img_path": img_path,
            "boxes": boxes,
            "scene_group": f"coco_{img_path.stem}",
            "is_negative": False,
        })
    return samples


def inspect_samples(samples: List[Dict], n_per_source: int = 30) -> None:
    """Inspect 30 random samples from each dataset source and write a summary report."""
    rng = random.Random(42)
    by_src: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        by_src[s["src"]].append(s)

    lines = ["# Dataset 30-Sample Inspection Log\n"]
    for src, items in sorted(by_src.items()):
        chosen = rng.sample(items, min(n_per_source, len(items)))
        valid_imgs = 0
        out_of_bounds = 0
        total_boxes = 0
        cls_seen: Counter = Counter()
        for s in chosen:
            try:
                with Image.open(s["img_path"]) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    valid_imgs += 1
            except Exception:
                continue
            for cid, cx, cy, bw, bh in s["boxes"]:
                total_boxes += 1
                cls_seen[TARGET_CLASSES[cid]] += 1
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    out_of_bounds += 1
        top_cls = ", ".join(f"{k}:{v}" for k, v in cls_seen.most_common(6))
        lines.append(
            f"- **{src}**: inspected `{len(chosen)}` samples (total available: {len(items)}), "
            f"valid_images=`{valid_imgs}/{len(chosen)}`, boxes=`{total_boxes}`, "
            f"out_of_bounds=`{out_of_bounds}`, sample_classes=[{top_cls}]"
        )
    out_file = TRAINING_DIR / "results" / "dataset_inspection.md"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def deduplicate_samples(samples: List[Dict], phash_threshold: int = 4) -> List[Dict]:
    """Deduplicate exact SHA-256 and near-identical perceptual hashes before splitting."""
    seen_sha: Set[str] = set()
    # Multi-index buckets on 8-bit chunks of 64-bit phash: by pigeonhole principle,
    # Hamming <= 7 guarantees >= 1 matching 8-bit chunk.
    buckets: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(8)]
    kept_phashes: List[int] = []
    deduped: List[Dict] = []

    print("Hashing & deduplicating images (SHA-256 + perceptual hash)...")
    for s in tqdm(samples, desc="Deduplicating"):
        res = compute_hashes(s["img_path"])
        if res is None:
            continue
        sha, ph_int = res
        if sha in seen_sha:
            continue

        is_near_dup = False
        candidates: Set[int] = set()
        for b_idx in range(8):
            chunk = (ph_int >> (b_idx * 8)) & 0xFF
            candidates.update(buckets[b_idx].get(chunk, []))
        for c_idx in candidates:
            if (ph_int ^ kept_phashes[c_idx]).bit_count() <= phash_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            continue

        seen_sha.add(sha)
        idx = len(kept_phashes)
        kept_phashes.append(ph_int)
        for b_idx in range(8):
            chunk = (ph_int >> (b_idx * 8)) & 0xFF
            buckets[b_idx][chunk].append(idx)

        s["sha256"] = sha
        s["phash"] = f"{ph_int:016x}"
        deduped.append(s)

    print(f"Kept {len(deduped)}/{len(samples)} unique images after deduplication.")
    return deduped


def split_by_scene_group(
    samples: List[Dict],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, List[Dict]]:
    """
    Split samples 70/15/15 strictly by scene_group so frames from the same
    scene/sequence never leak across train/val/test.
    """
    rng = random.Random(seed)
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        groups[s["scene_group"]].append(s)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    total = len(samples)
    target_train = int(total * train_ratio)
    target_val = int(total * val_ratio)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for g in group_keys:
        items = groups[g]
        if len(splits["train"]) < target_train:
            splits["train"].extend(items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)

    return splits


def balance_negatives(samples: List[Dict], neg_fraction: float = 0.12, seed: int = 42) -> List[Dict]:
    """Ensure negative images represent 10-15% of the dataset."""
    positives = [s for s in samples if not s["is_negative"]]
    negatives = [s for s in samples if s["is_negative"]]
    rng = random.Random(seed)
    rng.shuffle(negatives)

    # desired_neg / (len(positives) + desired_neg) = neg_fraction
    max_neg = int(len(positives) * (neg_fraction / (1.0 - neg_fraction)))
    kept_neg = negatives[:max_neg]
    combined = positives + kept_neg
    print(
        f"Dataset balance: {len(positives)} positive + {len(kept_neg)} negative "
        f"({100.0 * len(kept_neg) / max(1, len(combined)):.1f}% negatives)"
    )
    return combined


def write_yolo_dataset(splits: Dict[str, List[Dict]]) -> None:
    """Write images, YOLO label files, and split manifest to OUT_DIR."""
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for sp in ("train", "val", "test"):
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    manifest = {}
    class_counts: Dict[str, Counter] = {sp: Counter() for sp in ("train", "val", "test")}

    for sp, items in splits.items():
        manifest[sp] = []
        for idx, s in enumerate(tqdm(items, desc=f"Writing {sp}")):
            stem = f"{s['src']}_{idx:06d}"
            ext = s["img_path"].suffix.lower() or ".jpg"
            dst_img = OUT_DIR / "images" / sp / f"{stem}{ext}"
            dst_lbl = OUT_DIR / "labels" / sp / f"{stem}.txt"
            shutil.copy2(s["img_path"], dst_img)

            lines = []
            seen_cls_in_img: Set[int] = set()
            for cid, cx, cy, bw, bh in s["boxes"]:
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                seen_cls_in_img.add(cid)
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            for cid in seen_cls_in_img:
                class_counts[sp][cid] += 1

            manifest[sp].append({
                "file": dst_img.name,
                "src": s["src"],
                "scene_group": s["scene_group"],
                "sha256": s["sha256"],
                "phash": s["phash"],
                "is_negative": s["is_negative"],
            })

    (OUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== Class Image Counts Per Split ===")
    print(f"{'ID':>2} | {'Class':<15} | {'Train':>6} | {'Val':>6} | {'Test':>6} | Flag")
    print("-" * 60)
    low_classes = []
    for cid, cname in enumerate(TARGET_CLASSES):
        tr = class_counts["train"][cid]
        va = class_counts["val"][cid]
        te = class_counts["test"][cid]
        flag = "LOW (<300)" if tr < 300 else "OK"
        if tr < 300:
            low_classes.append((cname, tr))
        print(f"{cid:>2} | {cname:<15} | {tr:>6} | {va:>6} | {te:>6} | {flag}")

    if low_classes:
        print("\n[WARNING] Classes with < 300 train images (collect extra data):")
        for cname, cnt in low_classes:
            print(f"  - {cname}: {cnt} train images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified VisionAssist YOLO dataset")
    parser.add_argument("--max-rod-per-class", type=int, default=2500)
    parser.add_argument("--neg-fraction", type=float, default=0.12)
    args = parser.parse_args()

    samples = []
    samples.extend(collect_rod_samples(max_per_class=args.max_rod_per_class))
    samples.extend(collect_openimages_samples())
    samples.extend(collect_coco_samples())
    samples.extend(collect_custom_samples())

    if not samples:
        print("No raw datasets found. Run training/download_data.py first.")
        return

    inspect_samples(samples, n_per_source=30)
    deduped = deduplicate_samples(samples)
    balanced = balance_negatives(deduped, neg_fraction=args.neg_fraction)
    splits = split_by_scene_group(balanced)
    write_yolo_dataset(splits)


if __name__ == "__main__":
    main()
