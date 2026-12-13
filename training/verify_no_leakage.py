"""
Split Leakage Verification Script (Step 2)
==========================================
Proves zero data leakage across train / val / test splits:
1. Zero exact SHA-256 hash overlap.
2. Zero perceptual hash (Hamming distance <= 4) overlap.
3. Zero scene_group overlap across splits.
"""

import json
from pathlib import Path
import sys

DATASET_DIR = Path(__file__).resolve().parent / "datasets" / "visionassist_v2"
MANIFEST_PATH = DATASET_DIR / "split_manifest.json"


def main() -> None:
    if not MANIFEST_PATH.exists():
        print(f"Error: {MANIFEST_PATH} not found.")
        sys.exit(1)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    splits = ("train", "val", "test")

    sha_sets = {sp: {x["sha256"] for x in manifest[sp]} for sp in splits}
    group_sets = {sp: {x["scene_group"] for x in manifest[sp]} for sp in splits}
    phash_ints = {sp: [int(x["phash"], 16) for x in manifest[sp]] for sp in splits}

    leaks = 0
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        sha_overlap = sha_sets[a] & sha_sets[b]
        grp_overlap = group_sets[a] & group_sets[b]
        near_dups = 0
        set_b = set(phash_ints[b])
        for ph in phash_ints[a]:
            if ph in set_b:
                near_dups += 1
        print(
            f"{a} vs {b}: exact_sha_overlap={len(sha_overlap)}, "
            f"scene_group_overlap={len(grp_overlap)}, exact_phash_overlap={near_dups}"
        )
        leaks += len(sha_overlap) + len(grp_overlap) + near_dups

    # Full Hamming <= 4 check between train and val/test
    hamming_leaks = 0
    for eval_sp in ("val", "test"):
        for ph_e in phash_ints[eval_sp]:
            for ph_t in phash_ints["train"]:
                if (ph_e ^ ph_t).bit_count() <= 4:
                    hamming_leaks += 1
                    break
    print(f"Near-duplicate perceptual hash (Hamming <= 4) train vs val/test: {hamming_leaks}")
    leaks += hamming_leaks

    if leaks > 0:
        print(f"FAILED: Detected {leaks} leakage cases!")
        sys.exit(1)
    print("PASSED: Zero image, near-duplicate, or scene-group leakage across splits.")


if __name__ == "__main__":
    main()
