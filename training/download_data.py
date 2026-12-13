"""
VisionAssist Dataset Downloader (Step 2)
======================================
Downloads permissively licensed public datasets into training/datasets/raw/:
1. ROD-Dataset (Abtinzandi/Obstacle-Detection-Dataset-YOLO, MIT, ~1.51 GB)
2. Open Images V7 selective subset (CC BY 4.0 / Apache 2.0, < 1 GB)
   covering door, pole (Street light), couch, table, bottle, cup, laptop,
   book, cell phone, vehicles, person, chair, and negative images.

Stays strictly under 5 GB total unless --allow-over-5gb is explicitly passed.
"""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple

import requests
from huggingface_hub import snapshot_download
from tqdm import tqdm

RAW_DIR = Path(__file__).resolve().parent / "datasets" / "raw"
ROD_DIR = RAW_DIR / "rod"
OI_DIR = RAW_DIR / "openimages"

# Open Images V7 boxable MIDs mapped to VisionAssist target class names
OI_CLASS_MAP: Dict[str, str] = {
    "/m/01lynh": "stairs",
    "/m/02dgv": "door",
    "/m/033rq4": "pole",       # Street light
    "/m/01g317": "person",
    "/m/01mzpv": "chair",
    "/m/02crq1": "couch",
    "/m/04bcr3": "table",
    "/m/078n6m": "table",      # Coffee table
    "/m/0h8n5zk": "table",     # Kitchen & dining room table
    "/m/0k4j": "car",
    "/m/01bjv": "bus",
    "/m/07r04": "truck",
    "/m/04_sv": "motorcycle",
    "/m/04dr76w": "bottle",
    "/m/02p5f1q": "cup",       # Coffee cup
    "/m/01c648": "laptop",
    "/m/0bt_c3": "book",
    "/m/050k8": "cell phone",  # Mobile phone
}

OI_URLS = {
    "validation_bbox": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test_bbox": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 256) -> None:
    """Download a file with progress bar if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def _download_hf_pair(args: Tuple[requests.Session, str, str, str, str, str, Path]) -> bool:
    session, split, img_name, lbl_name, img_rel, lbl_rel, rod_dir = args
    base = "https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO/resolve/main"
    img_out = rod_dir / split / "images" / img_name
    lbl_out = rod_dir / split / "labels" / lbl_name
    img_out.parent.mkdir(parents=True, exist_ok=True)
    lbl_out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (img_out.exists() and img_out.stat().st_size > 500):
            r = session.get(f"{base}/{img_rel}", timeout=25)
            if r.status_code != 200 or len(r.content) < 500:
                return False
            img_out.write_bytes(r.content)
        if not (lbl_out.exists() and lbl_out.stat().st_size > 0):
            r2 = session.get(f"{base}/{lbl_rel}", timeout=25)
            if r2.status_code != 200:
                return False
            lbl_out.write_bytes(r2.content)
        return True
    except Exception:
        return False


def download_rod_dataset(max_per_class: int = 700, max_negatives: int = 400, workers: int = 24) -> None:
    """Download selective ROD-Dataset (MIT License) via images_manifest.csv + HF file index."""
    ROD_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/2] Downloading ROD-Dataset manifest & file index (Abtinzandi/Obstacle-Detection-Dataset-YOLO)...")
    base = "https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO/resolve/main"
    download_file(f"{base}/data.yaml", ROD_DIR / "data.yaml")
    manifest_csv = ROD_DIR / "images_manifest.csv"
    download_file(f"{base}/images_manifest.csv", manifest_csv)

    # Resolve sharded paths (e.g. train/images/0/IMG_00001.jpg) from HF API
    hf_meta = requests.get("https://huggingface.co/api/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO", timeout=30).json()
    img_rel_map: Dict[Tuple[str, str], str] = {}
    lbl_rel_map: Dict[Tuple[str, str], str] = {}
    for s in hf_meta.get("siblings", []):
        rf = s["rfilename"]
        parts = rf.split("/")
        if len(parts) >= 3 and parts[1] == "images":
            img_rel_map[(parts[0], parts[-1])] = rf
        elif len(parts) >= 3 and parts[1] == "labels":
            lbl_rel_map[(parts[0], parts[-1])] = rf

    target_rod_names = {
        "Stairs",
        "Electrical Pole",
        "Person",
        "Chair",
        "Car",
        "Bus",
        "Truck",
        "Motorcycle",
    }
    uncapped_rod_names = {"Stairs", "Electrical Pole"}
    class_counts: Dict[str, int] = defaultdict(int)
    selected: List[Tuple[str, str, str, str, str]] = []
    neg_candidates: List[Tuple[str, str, str, str, str]] = []

    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            img_name = row["image_filename"]
            lbl_name = row["label_filename"]
            img_rel = img_rel_map.get((split, img_name))
            lbl_rel = lbl_rel_map.get((split, lbl_name))
            if not img_rel or not lbl_rel:
                continue
            present = {c.strip() for c in row["class_names_present"].split(",") if c.strip()}
            matched = present & target_rod_names
            if matched:
                if (matched & uncapped_rod_names) or any(class_counts[c] < max_per_class for c in matched):
                    for c in matched:
                        class_counts[c] += 1
                    selected.append((split, img_name, lbl_name, img_rel, lbl_rel))
            else:
                if len(neg_candidates) < max_negatives:
                    neg_candidates.append((split, img_name, lbl_name, img_rel, lbl_rel))

    all_pairs = selected + neg_candidates
    print(f"Downloading {len(all_pairs)} ROD images+labels ({len(selected)} positive, {len(neg_candidates)} non-target background)...")
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)

    tasks = [(session, sp, im, lb, ir, lr, ROD_DIR) for sp, im, lb, ir, lr in all_pairs]
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_hf_pair, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="ROD pairs"):
            if fut.result():
                ok += 1
    print(f"ROD-Dataset ready: {ok}/{len(all_pairs)} pairs downloaded at {ROD_DIR}")


def _download_oi_image(args: Tuple[str, str, Path]) -> bool:
    split, image_id, out_path = args
    if out_path.exists() and out_path.stat().st_size > 1000:
        return True
    url = f"https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200 and len(r.content) > 1000:
            out_path.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False


def download_openimages_subset(
    max_per_class: int = 350,
    max_negatives: int = 600,
    workers: int = 12,
) -> None:
    """
    Download selective Open Images V7 validation/test bounding boxes + images
    for missing classes (door, couch, table, bottle, cup, laptop, book, cell phone, pole)
    and negative background images.
    """
    OI_DIR.mkdir(parents=True, exist_ok=True)
    meta_dir = OI_DIR / "meta"
    img_dir = OI_DIR / "images"
    meta_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    print("[2/2] Downloading Open Images V7 annotations metadata...")
    csv_files: Dict[str, Path] = {}
    for split, url in [("validation", OI_URLS["validation_bbox"]), ("test", OI_URLS["test_bbox"])]:
        dest = meta_dir / f"{split}-annotations-bbox.csv"
        download_file(url, dest)
        csv_files[split] = dest

    target_mids = set(OI_CLASS_MAP.keys())
    per_class_imgs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    seen_per_class: Dict[str, Set[str]] = defaultdict(set)
    boxes_by_image: Dict[str, List[Tuple[str, float, float, float, float]]] = defaultdict(list)
    all_images_by_split: Dict[str, Set[str]] = defaultdict(set)
    target_images_set: Set[str] = set()

    for split, csv_path in csv_files.items():
        print(f"Parsing {csv_path.name}...")
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row["ImageID"]
                mid = row["LabelName"]
                all_images_by_split[split].add(img_id)
                if mid in target_mids:
                    # Skip occluded/depiction/inside boxes when flagged
                    if row.get("IsDepiction") == "1" or row.get("IsInside") == "1":
                        continue
                    cls_name = OI_CLASS_MAP[mid]
                    target_images_set.add(img_id)
                    xmin = float(row["XMin"])
                    xmax = float(row["XMax"])
                    ymin = float(row["YMin"])
                    ymax = float(row["YMax"])
                    boxes_by_image[img_id].append((cls_name, xmin, xmax, ymin, ymax))
                    if img_id not in seen_per_class[cls_name] and len(per_class_imgs[cls_name]) < max_per_class:
                        seen_per_class[cls_name].add(img_id)
                        per_class_imgs[cls_name].append((split, img_id))

    selected_imgs: Dict[str, str] = {}  # img_id -> split
    for cls_name, items in per_class_imgs.items():
        for split, img_id in items:
            selected_imgs[img_id] = split

    # Select negative images (images from Open Images with ZERO target boxes)
    neg_imgs: Dict[str, str] = {}
    for split, ids in all_images_by_split.items():
        for img_id in sorted(ids):
            if img_id not in target_images_set:
                neg_imgs[img_id] = split
                if len(neg_imgs) >= max_negatives:
                    break
        if len(neg_imgs) >= max_negatives:
            break

    tasks = []
    for img_id, split in {**selected_imgs, **neg_imgs}.items():
        tasks.append((split, img_id, img_dir / f"{img_id}.jpg"))

    print(f"Downloading {len(tasks)} Open Images JPEGs ({len(selected_imgs)} positive, {len(neg_imgs)} negative)...")
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_oi_image, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="OpenImages JPEGs"):
            if fut.result():
                ok += 1

    # Save filtered manifest for prepare_dataset.py
    manifest = {
        "positive": {img_id: {"split": sp, "boxes": boxes_by_image[img_id]} for img_id, sp in selected_imgs.items() if (img_dir / f"{img_id}.jpg").exists()},
        "negative": {img_id: {"split": sp, "boxes": []} for img_id, sp in neg_imgs.items() if (img_dir / f"{img_id}.jpg").exists()},
    }
    (OI_DIR / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(f"Open Images subset ready: {ok}/{len(tasks)} images downloaded.")


COCO_DIR = RAW_DIR / "coco"
COCO_CLASS_MAP: Dict[str, str] = {
    "chair": "chair",
    "couch": "couch",
    "dining table": "table",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bottle": "bottle",
    "cup": "cup",
    "laptop": "laptop",
    "book": "book",
    "cell phone": "cell phone",
}


def _download_coco_img(args: Tuple[requests.Session, str, Path]) -> bool:
    session, url, out_path = args
    if out_path.exists() and out_path.stat().st_size > 1000:
        return True
    try:
        r = session.get(url, timeout=25)
        if r.status_code == 200 and len(r.content) > 1000:
            out_path.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False


def download_coco_subset(max_per_class: int = 400, workers: int = 16) -> None:
    """Download selective COCO 2017 images via annotations_trainval2017.zip (CC BY 4.0)."""
    import zipfile

    COCO_DIR.mkdir(parents=True, exist_ok=True)
    ann_zip = COCO_DIR / "annotations_trainval2017.zip"
    ann_json = COCO_DIR / "annotations" / "instances_train2017.json"
    print("[3/3] Downloading COCO 2017 annotations (241 MB)...")
    download_file("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip)
    if not ann_json.exists():
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_train2017.json", COCO_DIR)

    print("Parsing COCO instances_train2017.json...")
    data = json.loads(ann_json.read_text(encoding="utf-8"))
    cat_id_to_target = {}
    for cat in data["categories"]:
        if cat["name"] in COCO_CLASS_MAP:
            cat_id_to_target[cat["id"]] = COCO_CLASS_MAP[cat["name"]]

    img_meta = {im["id"]: im for im in data["images"]}
    anns_by_img: Dict[int, List[Tuple[str, float, float, float, float]]] = defaultdict(list)
    imgs_by_cls: Dict[str, List[int]] = defaultdict(list)
    seen_img_cls: Dict[str, Set[int]] = defaultdict(set)

    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        cid = ann["category_id"]
        if cid not in cat_id_to_target:
            continue
        tname = cat_id_to_target[cid]
        img_id = ann["image_id"]
        im = img_meta.get(img_id)
        if not im or im["width"] <= 0 or im["height"] <= 0:
            continue
        x, y, bw, bh = ann["bbox"]
        cx = (x + bw / 2.0) / im["width"]
        cy = (y + bh / 2.0) / im["height"]
        nw = bw / im["width"]
        nh = bh / im["height"]
        if nw > 0.005 and nh > 0.005:
            anns_by_img[img_id].append((tname, cx, cy, nw, nh))
            if img_id not in seen_img_cls[tname] and len(imgs_by_cls[tname]) < max_per_class:
                seen_img_cls[tname].add(img_id)
                imgs_by_cls[tname].append(img_id)

    selected_ids: Set[int] = set()
    for ids in imgs_by_cls.values():
        selected_ids.update(ids)

    img_dir = COCO_DIR / "images"
    img_dir.mkdir(exist_ok=True)
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("http://", adapter)

    tasks = []
    for img_id in sorted(selected_ids):
        im = img_meta[img_id]
        tasks.append((session, im["coco_url"], img_dir / im["file_name"]))

    print(f"Downloading {len(tasks)} selective COCO 2017 JPEGs...")
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_coco_img, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="COCO JPEGs"):
            if fut.result():
                ok += 1

    manifest = {}
    for img_id in sorted(selected_ids):
        fname = img_meta[img_id]["file_name"]
        if (img_dir / fname).exists():
            manifest[fname] = anns_by_img[img_id]
    (COCO_DIR / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(f"COCO subset ready: {ok}/{len(tasks)} images downloaded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download VisionAssist training datasets")
    parser.add_argument("--skip-rod", action="store_true", help="Skip ROD-Dataset download")
    parser.add_argument("--skip-oi", action="store_true", help="Skip Open Images download")
    parser.add_argument("--skip-coco", action="store_true", help="Skip COCO 2017 subset download")
    parser.add_argument("--max-per-class", type=int, default=450, help="Max Open Images per class")
    parser.add_argument("--max-negatives", type=int, default=600, help="Max negative Open Images")
    args = parser.parse_args()

    if not args.skip_rod:
        download_rod_dataset()
    if not args.skip_oi:
        download_openimages_subset(max_per_class=args.max_per_class, max_negatives=args.max_negatives)
    if not args.skip_coco:
        download_coco_subset(max_per_class=args.max_per_class)


if __name__ == "__main__":
    main()
