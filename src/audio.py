"""ESC-50 preparation, MFCC+SVM and log-mel CNN training, and audio inference."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from .utils import CLASSES, MODELS_DIR, load_json, save_json, set_seed

SAMPLE_RATE = 22050
DURATION = 2.0
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
CATEGORY_MAP = {
    "crackling_fire": "fire_smoke", "siren": "fire_smoke", "clock_alarm": "fire_smoke",
    "glass_breaking": "glass_break",
    "keyboard_typing": "normal", "mouse_click": "normal", "clock_tick": "normal",
    "vacuum_cleaner": "normal", "washing_machine": "normal", "rain": "normal",
    "wind": "normal", "door_wood_knock": "normal", "footsteps": "normal",
    "water_drops": "normal",
}


def prepare_esc50(raw_root: str | Path, output_dir: str | Path) -> dict:
    raw_root = Path(raw_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = raw_root / "meta" / "esc50.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"ESC-50 metadata not found: {metadata_path}. Clone https://github.com/karolpiczak/ESC-50 "
            "or extract its audio/ and meta/ directories here."
        )
    metadata = pd.read_csv(metadata_path)
    selected = metadata[metadata["category"].isin(CATEGORY_MAP)].copy()
    if selected.empty:
        raise ValueError("None of the requested ESC-50 categories were found")
    selected["path"] = [str(raw_root / "audio" / filename) for filename in selected["filename"]]
    missing = [path for path in selected["path"] if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} ESC-50 audio files; first: {missing[0]}")
    selected["true_label"] = selected["category"].map(CATEGORY_MAP)
    selected["target"] = selected["true_label"].map({name: i for i, name in enumerate(CLASSES)})
    selected["split"] = selected["fold"].map(lambda fold: "train" if fold <= 3 else ("val" if fold == 4 else "test"))
    selected["sample_id"] = ["audio_" + Path(path).stem for path in selected["path"]]
    columns = ["sample_id", "split", "path", "filename", "fold", "category", "true_label", "target", "esc10", "take"]
    selected[columns].to_csv(output_dir / "manifest.csv", index=False)
    for split in ["train", "val", "test"]:
        selected[selected["split"] == split][columns].to_csv(output_dir / f"{split}.csv", index=False)
    counts = {split: selected[selected["split"] == split]["true_label"].value_counts().to_dict()
              for split in ["train", "val", "test"]}
    result = {"source": "https://github.com/karolpiczak/ESC-50", "license": "CC BY-NC 3.0",
              "mapping": CATEGORY_MAP, "folds": "1-3 train, 4 validation, 5 test",
              "sample_rate": SAMPLE_RATE, "duration_seconds": DURATION, "class_counts": counts}
    save_json(result, output_dir / "metadata.json")
    return result


def fixed_audio(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Resample and center-crop/pad to the same two seconds used by sliding inference."""
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    target = int(SAMPLE_RATE * DURATION)
    if len(audio) >= target:
        start = (len(audio) - target) // 2
        audio = audio[start:start + target]
    else:
        pad_left = (target - len(audio)) // 2
        audio = np.pad(audio, (pad_left, target - len(audio) - pad_left))
    return np.nan_to_num(audio).astype(np.float32)


def extract_features_from_array(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    audio = fixed_audio(audio, sample_rate)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mfcc_features = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmax=SAMPLE_RATE // 2, power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    target_frames = 1 + int(SAMPLE_RATE * DURATION) // HOP_LENGTH
    if log_mel.shape[1] < target_frames:
        log_mel = np.pad(log_mel, ((0, 0), (0, target_frames - log_mel.shape[1])))
    log_mel = log_mel[:, :target_frames]
    return mfcc_features, log_mel[None].astype(np.float32)


def extract_features(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    audio, sample_rate = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return extract_features_from_array(audio, sample_rate)


class SmallAudioCNN(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, n_classes))

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def _build_feature_cache(data_dir: Path) -> dict:
    cache_path = data_dir / "features.npz"
    manifest = pd.read_csv(data_dir / "manifest.csv")
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if len(cached["target"]) == len(manifest):
            return {key: cached[key] for key in cached.files}
    mfcc_features, mel_features = [], []
    for i, path in enumerate(manifest["path"]):
        mfcc, mel = extract_features(path)
        mfcc_features.append(mfcc)
        mel_features.append(mel)
        if (i + 1) % 100 == 0:
            print(f"Extracted audio features: {i + 1}/{len(manifest)}")
    arrays = {
        "mfcc": np.stack(mfcc_features), "mel": np.stack(mel_features),
        "target": manifest["target"].to_numpy(), "split": manifest["split"].to_numpy(),
        "sample_id": manifest["sample_id"].to_numpy(),
    }
    np.savez_compressed(cache_path, **arrays)
    return arrays


def train_audio_models(data_dir: str | Path, fast_mode: bool = False,
                       device: str = "cpu") -> pd.DataFrame:
    data_dir = Path(data_dir)
    set_seed(42)
    arrays = _build_feature_cache(data_dir)
    train_mask = arrays["split"] == "train"
    val_mask = arrays["split"] == "val"
    x_train, y_train = arrays["mfcc"][train_mask], arrays["target"][train_mask]
    x_val, y_val = arrays["mfcc"][val_mask], arrays["target"][val_mask]
    rows = []

    started = time.perf_counter()
    svm = Pipeline([
        ("scale", StandardScaler()),
        ("model", SVC(C=10, kernel="rbf", gamma="scale", probability=True,
                      class_weight="balanced", random_state=42)),
    ])
    svm.fit(x_train, y_train)
    svm_score = float(f1_score(y_val, svm.predict(x_val), average="macro", zero_division=0))
    joblib.dump(svm, MODELS_DIR / "audio_svm.joblib")
    rows.append({"model": "mfcc_svm", "val_macro_f1": svm_score,
                 "train_seconds": time.perf_counter() - started, "path": "audio_svm.joblib"})
    print(f"MFCC+SVM validation macro-F1: {svm_score:.4f}")

    started = time.perf_counter()
    cnn = SmallAudioCNN().to(device)
    train_dataset = TensorDataset(torch.from_numpy(arrays["mel"][train_mask]),
                                  torch.from_numpy(y_train).long())
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(train_dataset, batch_size=16 if fast_mode else 32,
                        shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    best_score, best_state, history = -1.0, None, []
    epochs = 8 if fast_mode else 25
    for epoch in range(epochs):
        cnn.train()
        losses = []
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_function(cnn(inputs), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        cnn.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, val_mask.sum(), 64):
                batch = torch.from_numpy(arrays["mel"][val_mask][start:start + 64]).to(device)
                predictions.extend(cnn(batch).argmax(dim=1).cpu().numpy())
        score = float(f1_score(y_val, predictions, average="macro", zero_division=0))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_macro_f1": score})
        print(f"CNN epoch {epoch + 1}/{epochs}: loss={np.mean(losses):.4f}, val macro-F1={score:.4f}")
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in cnn.state_dict().items()}
    torch.save({"state_dict": best_state, "val_macro_f1": best_score, "classes": CLASSES,
                "sample_rate": SAMPLE_RATE, "duration": DURATION, "n_mels": N_MELS},
               MODELS_DIR / "audio_cnn.pt")
    pd.DataFrame(history).to_csv(data_dir / "cnn_history.csv", index=False)
    rows.append({"model": "logmel_cnn", "val_macro_f1": best_score,
                 "train_seconds": time.perf_counter() - started, "path": "audio_cnn.pt"})
    comparison = pd.DataFrame(rows)
    best = comparison.sort_values("val_macro_f1", ascending=False).iloc[0]
    save_json({"model_type": best["model"], "model_path": best["path"],
               "selection_metric": "best validation macro-F1", "sample_rate": SAMPLE_RATE,
               "duration": DURATION, "classes": CLASSES}, MODELS_DIR / "audio_best.json")
    return comparison


class AudioPredictor:
    def __init__(self, metadata_path: str | Path = MODELS_DIR / "audio_best.json",
                 model_type: str | None = None):
        metadata_path = Path(metadata_path)
        metadata = load_json(metadata_path)
        self.model_type = model_type or metadata["model_type"]
        if model_type is None:
            model_path = Path(metadata["model_path"])
        else:
            model_path = Path("audio_svm.joblib" if model_type == "mfcc_svm" else "audio_cnn.pt")
        if not model_path.is_absolute():
            model_path = metadata_path.parent / model_path
        self.device = "cpu"  # Two-second windows are faster on CPU and avoid GPU contention with YOLO.
        if self.model_type == "mfcc_svm":
            self.model = joblib.load(model_path)
        elif self.model_type == "logmel_cnn":
            self.model = SmallAudioCNN()
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()
        else:
            raise ValueError(f"Unknown audio model: {self.model_type}")

    def predict_array(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        mfcc, mel = extract_features_from_array(audio, sample_rate)
        if self.model_type == "mfcc_svm":
            probabilities = self.model.predict_proba(mfcc[None])[0]
            output = np.zeros(3, dtype=np.float32)
            output[list(self.model.classes_)] = probabilities
            return output
        with torch.no_grad():
            logits = self.model(torch.from_numpy(mel[None]))
            return torch.softmax(logits, dim=1)[0].numpy().astype(np.float32)

    def predict_path(self, path: str | Path) -> np.ndarray:
        audio, sample_rate = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return self.predict_array(audio, sample_rate)


def predict_audio_splits(predictor: AudioPredictor, data_dir: str | Path,
                         output_path: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(Path(data_dir) / "manifest.csv")
    rows = []
    for record in manifest.itertuples(index=False):
        probabilities = predictor.predict_path(record.path)
        rows.append({"sample_id": record.sample_id, "split": record.split, "path": record.path,
                     "category": record.category, "true_label": record.true_label,
                     "p_normal": probabilities[0], "p_fire_smoke": probabilities[1],
                     "p_glass_break": probabilities[2]})
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output_path, index=False)
    return predictions
