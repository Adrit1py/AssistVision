# VisionAssist Dataset Sources & Licences

All datasets used for fine-tuning VisionAssist v2 are public and permissively licensed for research and commercial/assistive-technology development.

| Source Dataset | URL / Identifier | Licence | Target Classes Mapped | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ROD-Dataset** (Real-Time Obstacle Detection for Smartphone-Based Assistive Vision) | https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO | **MIT License** | `pole` (`Electrical Pole`), `person` (`Person`), `chair` (`Chair`), `car` (`Car`), `bus` (`Bus`), `truck` (`Truck`), `motorcycle` (`Motorcycle`) | 24,326 smartphone-perspective images (~1.51 GB). Generic `Stairs` is excluded from directional `stairs_up`/`stairs_down` to avoid label ambiguity. |
| **Open Images V7** (Google) | https://storage.googleapis.com/openimages/web/index.html | **CC BY 4.0** (images) / **Apache 2.0** (annotations) | `door` (`Door`), `pole` (`Street light`), `person` (`Person`), `chair` (`Chair`), `couch` (`Couch`), `table` (`Table`, `Coffee table`, `Kitchen & dining room table`), `car` (`Car`), `bus` (`Bus`), `truck` (`Truck`), `motorcycle` (`Motorcycle`), `bottle` (`Bottle`), `cup` (`Coffee cup`), `laptop` (`Laptop`), `book` (`Book`), `cell phone` (`Mobile phone`), plus **negative images** | Selective subset downloaded from `validation` and `test` splits via official S3 bucket (`open-images-dataset`). |

## Classes Requiring Additional User-Collected or Roboflow/Kaggle Data
Open Images V7 and ROD-Dataset do not provide directional stair labels (`stairs_down` vs `stairs_up`), `open_doorway`, or `curb` bounding boxes. Any class with fewer than 300 training images is flagged by `training/prepare_dataset.py` and `training/verify_no_leakage.py` so targeted samples can be collected or added via `training/datasets/raw/custom/` or Roboflow Universe (CC BY 4.0).
