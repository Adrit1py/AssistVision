# VisionAssist Dataset Sources & Licences

All datasets used for fine-tuning VisionAssist v2 are public, real-photograph datasets with permissive licences (no AI-generated images).

| Source Dataset | URL / Identifier | Licence | Target Classes Mapped | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ROD-Dataset** (Real-Time Obstacle Detection for Smartphone-Based Assistive Vision) | https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO | **MIT License** | `stairs` (`Stairs`), `pole` (`Electrical Pole`), `person` (`Person`), `chair` (`Chair`), `car` (`Car`), `bus` (`Bus`), `truck` (`Truck`), `motorcycle` (`Motorcycle`) | Smartphone-perspective assistive vision dataset. `stairs_up` and `stairs_down` were merged into `stairs` because ROD and Open Images label `Stairs` without direction. |
| **Open Images V7** (Google) | https://storage.googleapis.com/openimages/web/index.html | **CC BY 4.0** (images) / **Apache 2.0** (annotations) | `stairs` (`Stairs`), `door` (`Door`), `pole` (`Street light`), `person`, `chair`, `couch`, `table`, `car`, `bus`, `truck`, `motorcycle`, `bottle`, `cup` (`Coffee cup`), `laptop`, `book`, `cell phone` (`Mobile phone`), plus **negative images** | Selective subset from `validation` and `test` splits via official S3 bucket (`open-images-dataset`). |
| **COCO 2017** (Common Objects in Context) | https://cocodataset.org/ | **CC BY 4.0** (annotations & selective `coco_url` images) | `chair`, `couch`, `table` (`dining table`), `bus`, `truck`, `motorcycle`, `bottle`, `cup`, `laptop`, `book`, `cell phone` | Selective `train2017`/`val2017` subset downloaded via `annotations_trainval2017.zip` to bring under-represented classes above 300 train images. |

## Schema Note: `stairs_up` + `stairs_down` → `stairs`
Per user instruction, `stairs_up` and `stairs_down` were merged into a single `stairs` class because public datasets (ROD-Dataset and Open Images V7) do not provide reliable directional up/down annotations. `open_doorway` and `curb` are kept in the 18-class schema (`training/visionassist.yaml`) without silent removal and flagged if under 300 train images.
