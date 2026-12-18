"""Chronological smoke-sensor splits, tabular models, and inference."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from .utils import MODELS_DIR, load_json, save_json

TARGET = "Fire Alarm"


def prepare_sensor_data(csv_path: str | Path, output_dir: str | Path) -> dict:
    """Use global chronological 60/20/20 blocks, or class-wise blocks if single-class."""
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(csv_path)
    if TARGET not in frame or "UTC" not in frame:
        raise ValueError(f"Expected columns 'UTC' and '{TARGET}' in {csv_path}")
    frame = frame.drop(columns=[column for column in frame.columns if column.startswith("Unnamed:")])
    frame = frame.sort_values("UTC", kind="stable").reset_index(drop=True)
    frame[TARGET] = frame[TARGET].astype(int)
    if not set(frame[TARGET].unique()) <= {0, 1}:
        raise ValueError("Fire Alarm must contain only 0 and 1")
    feature_columns = [column for column in frame.columns if column not in {"UTC", TARGET}]
    frame[feature_columns] = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    n = len(frame)
    boundaries = {"train": (0, int(0.6 * n)),
                  "val": (int(0.6 * n), int(0.8 * n)),
                  "test": (int(0.8 * n), n)}
    parts = {split: frame.iloc[start:end].copy() for split, (start, end) in boundaries.items()}
    split_strategy = "sorted UTC; contiguous 60% train / 20% val / 20% test"
    if any(part[TARGET].nunique() < 2 for part in parts.values()):
        # The real global validation interval is single-class. Preserve chronology
        # within each class instead of random shuffling or dropping macro-F1 classes.
        parts = {}
        fractions = {"train": (0.0, 0.6), "val": (0.6, 0.8), "test": (0.8, 1.0)}
        for split, (fraction_start, fraction_end) in fractions.items():
            class_parts = []
            for label in [0, 1]:
                group = frame[frame[TARGET] == label]
                start, end = int(fraction_start * len(group)), int(fraction_end * len(group))
                class_parts.append(group.iloc[start:end])
            parts[split] = pd.concat(class_parts).sort_values("UTC", kind="stable")
        split_strategy = ("class-wise sorted UTC; contiguous 60/20/20 blocks per class; "
                          "fallback because global chronological validation is single-class")
    counts = {}
    for split, part in parts.items():
        part = part.copy()
        part["sample_id"] = [f"sensor_{split}_{i:05d}" for i in range(len(part))]
        part["split"] = split
        part["true_label"] = np.where(part[TARGET] == 1, "fire_smoke", "normal")
        part.to_csv(output_dir / f"{split}.csv", index=False)
        counts[split] = {str(key): int(value) for key, value in part[TARGET].value_counts().items()}
        if part[TARGET].nunique() < 2:
            raise ValueError(f"Chronological {split} block has only one class; cannot build all scenario pools")
    metadata = {
        "source": "https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset",
        "csv": str(csv_path), "rows": n, "features": feature_columns,
        "split_strategy": split_strategy,
        "class_counts": counts,
        "utc_ranges": {split: [int(part["UTC"].min()), int(part["UTC"].max())]
                       for split, part in parts.items()},
    }
    save_json(metadata, output_dir / "metadata.json")
    return metadata


def _sensor_data(data_dir: Path, split: str, features: list[str], max_rows: int | None = None):
    frame = pd.read_csv(data_dir / f"{split}.csv")
    if max_rows and len(frame) > max_rows:
        # FAST_MODE uses deterministic time-ordered thinning across the whole block;
        # a prefix would contain almost only one class in this dataset.
        indices = np.unique(np.linspace(0, len(frame) - 1, max_rows, dtype=int))
        frame = frame.iloc[indices].copy()
    return frame[features], frame[TARGET].astype(int), frame


def train_sensor_models(data_dir: str | Path, fast_mode: bool = False) -> pd.DataFrame:
    """Train RandomForest and GradientBoosting; select only by validation macro-F1."""
    data_dir = Path(data_dir)
    metadata = load_json(data_dir / "metadata.json")
    features = list(metadata["features"])
    x_train, y_train, _ = _sensor_data(data_dir, "train", features, 8000 if fast_mode else None)
    x_val, y_val, _ = _sensor_data(data_dir, "val", features, 4000 if fast_mode else None)
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=50 if fast_mode else 160, max_depth=None if fast_mode else 18,
            min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=35 if fast_mode else 100, learning_rate=0.08,
            max_depth=2, min_samples_leaf=3, random_state=42,
        ),
    }
    rows = []
    for name, estimator in models.items():
        pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        fit_kwargs = {"model__sample_weight": compute_sample_weight("balanced", y_train)}
        pipeline.fit(x_train, y_train, **fit_kwargs)
        val_prediction = pipeline.predict(x_val)
        score = float(f1_score(y_val, val_prediction, average="macro", zero_division=0))
        path = MODELS_DIR / f"sensor_{name}.joblib"
        joblib.dump(pipeline, path)
        rows.append({"model": name, "val_macro_f1": score, "path": str(path)})
        print(f"{name}: validation macro-F1={score:.4f}")
    comparison = pd.DataFrame(rows)
    best_name = comparison.sort_values("val_macro_f1", ascending=False).iloc[0]["model"]
    save_json({"model_type": best_name, "model_path": f"sensor_{best_name}.joblib",
               "features": features, "selection_metric": "validation macro-F1"},
              MODELS_DIR / "sensor_best.json")
    return comparison


class SensorPredictor:
    def __init__(self, metadata_path: str | Path = MODELS_DIR / "sensor_best.json",
                 model_type: str | None = None):
        metadata_path = Path(metadata_path)
        metadata = load_json(metadata_path)
        self.model_type = model_type or str(metadata["model_type"])
        self.features = list(metadata["features"])
        model_path = Path(f"sensor_{self.model_type}.joblib" if model_type else str(metadata["model_path"]))
        if not model_path.is_absolute():
            model_path = metadata_path.parent / model_path
        self.model = joblib.load(model_path)

    def predict_frame(self, values: pd.DataFrame | dict) -> np.ndarray:
        if isinstance(values, dict):
            values = pd.DataFrame([values])
        missing = set(self.features) - set(values.columns)
        if missing:
            raise ValueError(f"Sensor CSV is missing columns: {sorted(missing)}")
        probabilities = self.model.predict_proba(values[self.features])[0]
        classes = list(self.model.classes_)
        fire = float(probabilities[classes.index(1)])
        return np.array([1.0 - fire, fire, 0.0], dtype=np.float32)

    def predict_many(self, values: pd.DataFrame) -> np.ndarray:
        probabilities = self.model.predict_proba(values[self.features])
        fire = probabilities[:, list(self.model.classes_).index(1)]
        return np.column_stack([1.0 - fire, fire, np.zeros(len(fire))]).astype(np.float32)


def predict_sensor_splits(predictor: SensorPredictor, data_dir: str | Path,
                          output_path: str | Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        frame = pd.read_csv(Path(data_dir) / f"{split}.csv")
        probabilities = predictor.predict_many(frame)
        for i, record in enumerate(frame.itertuples(index=False)):
            rows.append({
                "sample_id": record.sample_id, "split": split,
                "path": f"sensor_row://{record.sample_id}", "UTC": record.UTC,
                "true_label": record.true_label,
                "p_normal": probabilities[i, 0], "p_fire_smoke": probabilities[i, 1],
                "p_glass_break": probabilities[i, 2],
            })
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output_path, index=False)
    return predictions
