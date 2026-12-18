"""D-Fire preparation, YOLOv8 fine-tuning, and video-frame inference."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from .utils import CLASS_TO_ID, MODELS_DIR, RESULTS_DIR, save_json

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        index = len(parts) - 1 - parts[::-1].index("images")
        parts[index] = "labels"
        return Path(*parts).with_suffix(".txt")
    candidates = [image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
                  image_path.parent / f"{image_path.stem}.txt"]
    return next((path for path in candidates if path.exists()), candidates[0])


def _original_split(path: Path) -> str | None:
    lowered = {part.lower() for part in path.parts}
    if "train" in lowered:
        return "train"
    if "valid" in lowered or "validation" in lowered or "val" in lowered:
        return "val"
    if "test" in lowered:
        return "test"
    return None


def _read_yolo_label(label_path: Path) -> list[list[float]]:
    if not label_path.exists() or not label_path.read_text().strip():
        return []  # YOLO convention: a missing/empty annotation means no objects.
    rows = []
    for line in label_path.read_text().strip().splitlines():
        values = [float(value) for value in line.split()]
        if len(values) >= 5:
            rows.append(values)
    return rows


def _dataset_names(raw_root: Path) -> list[str]:
    for path in raw_root.rglob("*.yaml"):
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8"))
            names = content.get("names")
            if isinstance(names, dict):
                names = [names[key] for key in sorted(names)]
            if names and {str(name).lower() for name in names} >= {"fire", "smoke"}:
                return [str(name).lower() for name in names]
        except (OSError, yaml.YAMLError, AttributeError):
            continue
    # D-Fire documentation/YOLO annotation order.
    return ["fire", "smoke"]


def prepare_dfire_subset(raw_root: str | Path, output_dir: str | Path,
                         counts: dict[str, int] | None = None, seed: int = 42) -> dict:
    """Index real D-Fire images and create fixed, disjoint YOLO subset manifests.

    Official train/val/test folders are retained when present. If only train/test
    exist, validation and final test are two stratified halves of the official test.
    """
    raw_root = Path(raw_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = counts or {"train": 3000, "val": 500, "test": 500}
    names = _dataset_names(raw_root)
    images = [path for path in raw_root.rglob("*")
              if path.suffix.lower() in IMAGE_SUFFIXES and ".git" not in path.parts]
    if not images:
        raise FileNotFoundError(
            f"No D-Fire images found in {raw_root}. Download the Kaggle version linked "
            "by https://github.com/gaiasd/DFireDataset and extract it here."
        )
    # On the official three-folder repack, select paths before opening annotation
    # files. This avoids 21k slow disk reads when only a 4k subset is requested.
    path_pools = {split: sorted((path for path in images if _original_split(path) == split),
                                key=lambda path: str(path)) for split in ["train", "val", "test"]}
    if all(len(path_pools[split]) >= counts[split] for split in counts):
        selected_images = []
        for index, split in enumerate(["train", "val", "test"]):
            rng = np.random.default_rng(seed + index)
            chosen = rng.choice(len(path_pools[split]), size=counts[split], replace=False)
            selected_images.extend(path_pools[split][int(i)] for i in chosen)
        images = selected_images

    records = []
    for image in images:
        label_path = _label_path(image)
        boxes = _read_yolo_label(label_path)
        class_ids = {int(row[0]) for row in boxes}
        records.append({
            "image_path": str(image), "label_path": str(label_path),
            "original_split": _original_split(image),
            "true_label": "fire_smoke" if boxes else "normal",
            "n_boxes": len(boxes),
            "has_fire": int(names.index("fire") in class_ids) if "fire" in names else 0,
            "has_smoke": int(names.index("smoke") in class_ids) if "smoke" in names else 0,
        })
    manifest = pd.DataFrame(records).drop_duplicates("image_path")

    def take(pool: pd.DataFrame, n: int, random_state: int) -> pd.DataFrame:
        if len(pool) < n:
            raise ValueError(f"Need {n} images but pool has only {len(pool)}")
        if len(pool) == n:
            return pool.copy()
        selected, _ = train_test_split(
            pool, train_size=n, random_state=random_state,
            stratify=pool["true_label"] if pool["true_label"].nunique() > 1 else None,
        )
        return selected.copy()

    subsets = {}
    pools = {split: manifest[manifest["original_split"] == split].copy()
             for split in ["train", "val", "test"]}
    split_strategy = "official train/val/test folders"
    if all(len(pools[split]) >= counts[split] for split in counts):
        for i, split in enumerate(["train", "val", "test"]):
            subsets[split] = take(pools[split], counts[split], seed + i)
    elif len(pools["train"]) >= counts["train"] and len(pools["test"]) >= counts["val"] + counts["test"]:
        split_strategy = "official train; official test split into disjoint stratified val/test"
        subsets["train"] = take(pools["train"], counts["train"], seed)
        remaining, subsets["test"] = train_test_split(
            pools["test"], test_size=counts["test"], random_state=seed + 1,
            stratify=pools["test"]["true_label"],
        )
        subsets["val"] = take(remaining, counts["val"], seed + 2)
    else:
        split_strategy = "deterministic stratified split of all indexed D-Fire images"
        train_pool, remainder = train_test_split(
            manifest, train_size=counts["train"], random_state=seed,
            stratify=manifest["true_label"],
        )
        val, test = train_test_split(
            remainder, test_size=counts["test"], random_state=seed + 1,
            stratify=remainder["true_label"],
        )
        if len(val) != counts["val"]:
            val = take(val, counts["val"], seed + 2)
        subsets = {"train": train_pool, "val": val, "test": test}

    all_paths = []
    for split, frame in subsets.items():
        frame = frame.copy()
        frame["split"] = split
        frame["sample_id"] = [f"video_{split}_{i:05d}" for i in range(len(frame))]
        frame = frame[["sample_id", "split", "image_path", "label_path", "true_label",
                       "n_boxes", "has_fire", "has_smoke", "original_split"]]
        frame.to_csv(output_dir / f"{split}.csv", index=False)
        (output_dir / f"{split}.txt").write_text(
            "\n".join(Path(path).as_posix() for path in frame["image_path"]) + "\n", encoding="utf-8"
        )
        all_paths.extend(frame["image_path"].tolist())
    assert len(all_paths) == len(set(all_paths)), "D-Fire split leakage detected"

    data_yaml = {
        "path": output_dir.as_posix(), "train": "train.txt", "val": "val.txt",
        "test": "test.txt", "names": {i: name for i, name in enumerate(names)},
    }
    with (output_dir / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(data_yaml, file, sort_keys=False)
    metadata = {
        "source": "https://github.com/gaiasd/DFireDataset",
        "download": "https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo",
        "class_names": names, "counts": counts, "seed": seed,
        "split_strategy": split_strategy,
        "actual_class_counts": {split: frame["true_label"].value_counts().to_dict()
                                for split, frame in subsets.items()},
    }
    save_json(metadata, output_dir / "metadata.json")
    return metadata


def make_fast_dfire_view(source_dir: str | Path, output_dir: str | Path,
                         counts: dict[str, int] | None = None, seed: int = 42) -> Path:
    """Create a smaller deterministic view of the already disjoint full manifests."""
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = counts or {"train": 240, "val": 80, "test": 80}
    all_paths = []
    for index, split in enumerate(["train", "val", "test"]):
        frame = pd.read_csv(source_dir / f"{split}.csv")
        n = min(counts[split], len(frame))
        if len(frame) > n:
            frame, _ = train_test_split(frame, train_size=n, random_state=seed + index,
                                        stratify=frame["true_label"])
        frame = frame.copy().reset_index(drop=True)
        frame["sample_id"] = [f"video_fast_{split}_{i:05d}" for i in range(len(frame))]
        frame.to_csv(output_dir / f"{split}.csv", index=False)
        (output_dir / f"{split}.txt").write_text(
            "\n".join(Path(path).as_posix() for path in frame["image_path"]) + "\n", encoding="utf-8")
        all_paths.extend(frame["image_path"])
    assert len(all_paths) == len(set(all_paths))
    with (source_dir / "data.yaml").open(encoding="utf-8") as file:
        data_yaml = yaml.safe_load(file)
    data_yaml["path"] = output_dir.as_posix()
    with (output_dir / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(data_yaml, file, sort_keys=False)
    save_json({"source": str(source_dir), "counts": counts, "seed": seed,
               "note": "FAST_MODE subset of fixed full manifests; split identities preserved"},
              output_dir / "metadata.json")
    return output_dir


def train_video_model(variant: str, data_yaml: str | Path, epochs: int, imgsz: int,
                      batch: int, device: str | int, workers: int = 2) -> dict:
    """Fine-tune one YOLOv8 variant and copy its best weights to models/."""
    from ultralytics import YOLO

    started = time.perf_counter()
    model = YOLO(f"{variant}.pt")
    train_result = model.train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
        device=device, patience=min(5, epochs), seed=42, workers=workers,
        project=str(RESULTS_DIR / "yolo_runs"), name=variant, exist_ok=True,
        verbose=True,
    )
    save_dir = Path(train_result.save_dir) if hasattr(train_result, "save_dir") else Path(model.trainer.save_dir)
    source = save_dir / "weights" / "best.pt"
    destination = MODELS_DIR / f"{variant}_fire.pt"
    shutil.copy2(source, destination)
    return {"variant": variant, "weights": str(destination),
            "train_seconds": time.perf_counter() - started, "run_dir": str(save_dir)}


def evaluate_video_model(weights: str | Path, data_yaml: str | Path, split: str,
                         imgsz: int, device: str | int) -> dict:
    from ultralytics import YOLO
    metrics = YOLO(str(weights)).val(
        data=str(data_yaml), split=split, imgsz=imgsz, device=device,
        project=str(RESULTS_DIR / "yolo_validation"), name=f"{Path(weights).stem}_{split}",
        exist_ok=True, verbose=False,
    )
    return {
        "split": split, "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map), "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class_mAP50": [float(value) for value in metrics.box.ap50],
    }


class VideoPredictor:
    """Turn YOLO detections into a three-class probability-like score vector.

    Detection confidence is not perfectly calibrated; p_fire_smoke is the maximum
    smoke/fire confidence, p_normal its complement, and glass has no video signal.
    """

    def __init__(self, weights: str | Path, device: str | int = "cpu", imgsz: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = device
        self.imgsz = imgsz
        self.names = self.model.names

    def predict_frame(self, frame: np.ndarray, conf: float = 0.10) -> dict:
        result = self.model.predict(frame, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes = []
        if result.boxes is not None:
            coordinates = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for xyxy, confidence, class_id in zip(coordinates, confidences, class_ids):
                boxes.append({"xyxy": xyxy.tolist(), "confidence": float(confidence),
                              "class_id": int(class_id), "class_name": self.names[int(class_id)]})
        fire_score = max((box["confidence"] for box in boxes), default=0.0)
        return {
            "probabilities": np.array([1.0 - fire_score, fire_score, 0.0], dtype=np.float32),
            "fire_score": fire_score, "boxes": boxes,
            "annotated_frame": result.plot(),
        }

    def predict_path(self, image_path: str | Path, conf: float = 0.05) -> dict:
        import cv2
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Unreadable image: {image_path}")
        return self.predict_frame(frame, conf=conf)


def predict_video_manifest(predictor: VideoPredictor, manifests_dir: str | Path,
                           output_path: str | Path) -> pd.DataFrame:
    """Precompute frame scores once so scenario generation never retrains/infer on the fly."""
    rows = []
    for split in ["train", "val", "test"]:
        manifest = pd.read_csv(Path(manifests_dir) / f"{split}.csv")
        for record in manifest.itertuples(index=False):
            prediction = predictor.predict_path(record.image_path)
            probabilities = prediction["probabilities"]
            rows.append({
                "sample_id": record.sample_id, "split": split, "path": record.image_path,
                "true_label": record.true_label, "n_boxes": record.n_boxes,
                "p_normal": probabilities[0], "p_fire_smoke": probabilities[1],
                "p_glass_break": probabilities[2], "n_predictions": len(prediction["boxes"]),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(output_path, index=False)
    return frame
