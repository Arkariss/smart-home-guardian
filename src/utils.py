"""Shared paths, reproducibility, metrics plots, and media helpers."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"
DEMO_DIR = PROJECT_ROOT / "demo"
CLASSES = ["normal", "fire_smoke", "glass_break"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def ensure_dirs() -> None:
    """Create project output directories, including empty external-test folders."""
    for path in [DATA_DIR, MODELS_DIR, RESULTS_DIR, ASSETS_DIR, DEMO_DIR,
                 DATA_DIR / "external_test", DATA_DIR / "processed", DATA_DIR / "uploads"]:
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_ffmpeg() -> str:
    """Use PATH ffmpeg when available, otherwise the local imageio binary."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_process(command: list[str]) -> str:
    """Run a media command and show a useful error if it fails."""
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{result.stderr[-2000:]}")
    return result.stderr


def generate_alert_sounds() -> None:
    """Generate a soft warning beep and a louder two-tone siren with NumPy."""
    ensure_dirs()
    sample_rate = 44100

    def write_tone(path: Path, signal: np.ndarray) -> None:
        signal = np.clip(signal, -0.98, 0.98)
        pcm = (signal * 32767).astype("<i2")
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())

    t = np.arange(int(sample_rate * 0.8)) / sample_rate
    envelope = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (0.8 - t) / 0.05)
    warning = 0.45 * np.sin(2 * np.pi * 880 * t) * envelope
    warning *= (np.sin(2 * np.pi * 2.5 * t) > 0).astype(float)
    write_tone(ASSETS_DIR / "warning.wav", warning)

    t = np.arange(int(sample_rate * 1.8)) / sample_rate
    frequency = np.where((t % 0.6) < 0.3, 740.0, 1040.0)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    envelope = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (1.8 - t) / 0.08)
    siren = 0.82 * np.sin(phase) * envelope
    write_tone(ASSETS_DIR / "alert.wav", siren)


def save_confusion_matrix(y_true, y_pred, path: str | Path, title: str,
                          labels: list[str] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    labels = labels or CLASSES
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def classification_metrics(y_true, y_pred, labels: list[str] | None = None) -> dict:
    """Return overall and per-class metrics plus normal-condition false-alarm rate."""
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    labels = labels or CLASSES
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    normal_mask = y_true == "normal"
    false_alarm_rate = float(np.mean(y_pred[normal_mask] != "normal")) if normal_mask.any() else float("nan")
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "false_alarm_rate": false_alarm_rate,
    }
    for i, label in enumerate(labels):
        result[f"precision_{label}"] = float(precision[i])
        result[f"recall_{label}"] = float(recall[i])
        result[f"f1_{label}"] = float(f1[i])
        result[f"support_{label}"] = int(support[i])
    return result


def environment_info() -> dict:
    """Collect measured hardware/library facts for the setup notebook."""
    import platform
    import torch
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_build": torch.version.cuda,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    return info


if __name__ == "__main__":
    ensure_dirs()
    generate_alert_sounds()
    assert (ASSETS_DIR / "alert.wav").stat().st_size > 1000
    assert (ASSETS_DIR / "warning.wav").stat().st_size > 1000
    print("Alert sound self-check passed.")
