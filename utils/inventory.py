"""Load the VisionAssist object inventory and hazard metadata."""

import csv
from pathlib import Path
from typing import Dict


_HAZARD_WEIGHTS = {
    "critical": 95,
    "high": 85,
    "medium": 50,
    "low": 20,
    "none": 0,
}


def load_inventory_danger_weights(csv_path: Path) -> Dict[str, int]:
    """Return normalized object names mapped to explainable danger weights."""
    if not csv_path.exists():
        return {}

    weights: Dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as inventory_file:
        reader = csv.DictReader(inventory_file)
        required_columns = {"object_class", "hazard_level"}
        if not required_columns.issubset(reader.fieldnames or set()):
            raise ValueError(
                f"Inventory CSV must contain columns: {', '.join(sorted(required_columns))}"
            )

        for row in reader:
            object_name = (row.get("object_class") or "").strip().lower()
            hazard_level = (row.get("hazard_level") or "").strip().lower()
            if object_name and hazard_level in _HAZARD_WEIGHTS:
                weights[object_name] = _HAZARD_WEIGHTS[hazard_level]

    return weights
