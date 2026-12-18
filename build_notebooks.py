"""Rebuild the five executable course notebooks from shared src/ functions."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent


def notebook(cells, path):
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {"kernelspec": {"display_name": "Python (Smart Home Guardian)", "language": "python", "name": "smarthomeguardian"},
                      "language_info": {"name": "python", "version": "3.12"}}
    nb["cells"] = cells
    nbf.write(nb, ROOT / path)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


common_config = r'''
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    raise RuntimeError("Run Jupyter from the project root")
sys.path.insert(0, str(ROOT))
from src.utils import CLASSES, DATA_DIR, MODELS_DIR, RESULTS_DIR, ensure_dirs, load_json, save_json, set_seed

ensure_dirs()
RUN_CONFIG = load_json(RESULTS_DIR / "run_config.json")
FAST_MODE = RUN_CONFIG["FAST_MODE"]
SEED = RUN_CONFIG["SEED"]
set_seed(SEED)
print("FAST_MODE:", FAST_MODE)
'''

notebook([
    md('''
# 00 — Окружение и данные

Проект решает задачу локального предупреждения о пожаре/дыме и разбитии стекла. Используются три независимых источника: **D-Fire (видеокадры), ESC-50 (неязыковой звук) и Smoke Detection IoT (табличные датчики)**. Внешние AI API, Whisper и LLM не нужны.

`FAST_MODE=True` — быстрый режим по умолчанию: 800/200/200 кадров D-Fire, 8 эпох YOLO при 416 px и 8 эпох аудио-CNN; обучение автоматически использует CUDA при наличии GPU, иначе CPU. Для полного обучения (3000/500/500, 20 эпох, 640 px) задайте переменную окружения `SMART_FAST_MODE=0` и выполните ноутбуки снова. Во всех ячейках фиксируется seed. Ручные инструкции выводятся, если автоматическая загрузка недоступна.
'''),
    code(r'''
# Optional installation cell: enable only in a fresh environment.
INSTALL_DEPENDENCIES = False
if INSTALL_DEPENDENCIES:
    %pip install -r requirements.txt
# Windows + NVIDIA CUDA 12.4 (run in a terminal before installing the other packages):
# python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
'''),
    code(r'''
from pathlib import Path
import json
import os
import sys

import pandas as pd

from src.utils import CLASSES, DATA_DIR, MODELS_DIR, RESULTS_DIR, ensure_dirs, save_json, set_seed

ensure_dirs()
SEED = 42
FAST_MODE = os.environ.get("SMART_FAST_MODE", "1") == "1"
CONFIG = {
    "SEED": SEED,
    "FAST_MODE": FAST_MODE,
    "DFIRE_COUNTS": {"train": 3000, "val": 500, "test": 500},
    "FAST_DFIRE_COUNTS": {"train": 800, "val": 200, "test": 200},
    "YOLO_EPOCHS": 8 if FAST_MODE else 20,
    "YOLO_IMAGE_SIZE": 416 if FAST_MODE else 640,
    "AUDIO_EPOCHS": 8 if FAST_MODE else 25,
    "modality_dropout": 0.10,
    "false_trigger_rate": 0.10,
    "N_SCENARIOS": ({"train": 500, "val": 600, "test": 900} if FAST_MODE else
                    {"train": 2000, "val": 2000, "test": 3000}),
    "ROBUSTNESS_LEVELS": [[0.0, 0.0], [0.05, 0.05], [0.10, 0.10], [0.20, 0.20], [0.30, 0.30]],
}
set_seed(SEED)
save_json(CONFIG, RESULTS_DIR / "run_config.json")
print(json.dumps(CONFIG, indent=2))
'''),
    code(r'''
from src.utils import environment_info
info = environment_info()
save_json(info, RESULTS_DIR / "environment.json")
print(info)
if not FAST_MODE and not info["cuda_available"]:
    print("WARNING: full mode will use CPU and may take many hours. Install a CUDA PyTorch build for NVIDIA GPU.")
'''),
    md('''
### Загрузка и проверка источников

Официальный D-Fire GitHub не хранит изображения, а ссылается на OneDrive и Kaggle-репак. Ниже используется именно ссылка на Kaggle из официального README: `sayedgamal99/smoke-fire-detection-yolo` (классы `0=smoke`, `1=fire`). ESC-50 загружается из официального GitHub. Датчиковый CSV скачивается публично через `kagglehub`; токен обычно не нужен.
'''),
    code(r'''
import shutil
import subprocess
import zipfile

from src.utils import save_json

RAW = DATA_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)


def has_dfire_images(path):
    return path.exists() and any(path.rglob("*.jpg"))


def download_sources():
    sources = {}
    dfire_candidates = [RAW / "dfire_kaggle", RAW / "DFireDownload"]
    dfire = next((path for path in dfire_candidates if has_dfire_images(path)), None)
    archive = RAW / "dfire_kaggle.zip"
    if dfire is None and archive.exists() and archive.stat().st_size > 1000:
        try:
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(RAW / "dfire_kaggle")
            dfire = RAW / "dfire_kaggle"
        except zipfile.BadZipFile:
            print("D-Fire ZIP is incomplete; trying kagglehub instead.")
    if dfire is None:
        try:
            import kagglehub
            dfire = Path(kagglehub.dataset_download("sayedgamal99/smoke-fire-detection-yolo"))
        except Exception as error:
            print("D-Fire automatic download failed:", error)
            print("Manual: open https://github.com/gaiasd/DFireDataset, use the official images/labels link or its Kaggle version, extract into data/raw/dfire_kaggle.")
            raise
    sources["dfire"] = str(dfire)

    esc50 = RAW / "ESC-50"
    esc_archive = RAW / "esc50.zip"
    if not (esc50 / "meta" / "esc50.csv").exists() and esc_archive.exists():
        try:
            with zipfile.ZipFile(esc_archive) as zipped:
                zipped.extractall(RAW)
            extracted = RAW / "ESC-50-master"
            if extracted.exists() and not esc50.exists():
                extracted.rename(esc50)
        except zipfile.BadZipFile:
            print("ESC-50 ZIP is incomplete; trying git clone instead.")
    if not (esc50 / "meta" / "esc50.csv").exists():
        try:
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/karolpiczak/ESC-50.git", str(esc50)], check=True)
        except Exception as error:
            print("ESC-50 automatic download failed:", error)
            print("Manual: download https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip and extract audio/ and meta/ into data/raw/ESC-50.")
            raise
    sources["esc50"] = str(esc50)

    sensor_csv = RAW / "smoke_sensors" / "smoke_detection_iot.csv"
    if not sensor_csv.exists():
        try:
            import kagglehub
            sensor_csv = Path(kagglehub.dataset_download("deepcontractor/smoke-detection-dataset", path="smoke_detection_iot.csv"))
        except Exception as error:
            print("Sensor automatic download failed:", error)
            print("Manual: download smoke_detection_iot.csv from https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset into data/raw/smoke_sensors/.")
            raise
    sources["sensor_csv"] = str(sensor_csv)
    save_json(sources, DATA_DIR / "processed" / "source_paths.json")
    return sources

SOURCES = download_sources()
print(SOURCES)
'''),
    code(r'''
from src.video import prepare_dfire_subset
from src.audio import prepare_esc50
from src.sensors import prepare_sensor_data

DFIRE_META = prepare_dfire_subset(SOURCES["dfire"], DATA_DIR / "processed" / "dfire", CONFIG["DFIRE_COUNTS"], SEED)
ESC_META = prepare_esc50(SOURCES["esc50"], DATA_DIR / "processed" / "esc50")
SENSOR_META = prepare_sensor_data(SOURCES["sensor_csv"], DATA_DIR / "processed" / "sensors")
print("D-Fire:", DFIRE_META["actual_class_counts"], DFIRE_META["split_strategy"])
print("ESC-50:", ESC_META["class_counts"])
print("Sensors:", SENSOR_META["class_counts"])
'''),
    code(r'''
# Leakage and integrity checks are deliberately executable assertions.
video_parts = {split: pd.read_csv(DATA_DIR / "processed" / "dfire" / f"{split}.csv") for split in ["train", "val", "test"]}
paths = {split: set(part["image_path"]) for split, part in video_parts.items()}
assert paths["train"].isdisjoint(paths["val"] | paths["test"])
assert paths["val"].isdisjoint(paths["test"])
audio_manifest = pd.read_csv(DATA_DIR / "processed" / "esc50" / "manifest.csv")
assert len(audio_manifest) == 560
assert set(audio_manifest[audio_manifest["split"] == "train"]["fold"]) == {1, 2, 3}
assert set(audio_manifest[audio_manifest["split"] == "val"]["fold"]) == {4}
assert set(audio_manifest[audio_manifest["split"] == "test"]["fold"]) == {5}
sensor_parts = [pd.read_csv(DATA_DIR / "processed" / "sensors" / f"{split}.csv") for split in ["train", "val", "test"]]
if SENSOR_META["split_strategy"].startswith("class-wise"):
    for label in [0, 1]:
        labeled = [part[part["Fire Alarm"] == label] for part in sensor_parts]
        assert labeled[0]["UTC"].max() <= labeled[1]["UTC"].min() <= labeled[1]["UTC"].max() <= labeled[2]["UTC"].min()
else:
    assert sensor_parts[0]["UTC"].max() <= sensor_parts[1]["UTC"].min() <= sensor_parts[1]["UTC"].max() <= sensor_parts[2]["UTC"].min()
assert all(part["Fire Alarm"].nunique() == 2 for part in sensor_parts)
print("All split/leakage checks passed. Test partitions are untouched by training and model selection.")
'''),
    code(r'''
import matplotlib.pyplot as plt
count_rows = []
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for axis, (modality, directory) in zip(axes, [("video", "dfire"), ("audio", "esc50"), ("sensor", "sensors")]):
    for split in ["train", "val", "test"]:
        part = pd.read_csv(DATA_DIR / "processed" / directory / f"{split}.csv")
        counts = part["true_label"].value_counts()
        for label, count in counts.items():
            count_rows.append({"modality": modality, "split": split, "class": label, "count": int(count)})
    plot_frame = pd.DataFrame([row for row in count_rows if row["modality"] == modality])
    pivot = plot_frame.pivot(index="split", columns="class", values="count").reindex(["train", "val", "test"])
    pivot.plot(kind="bar", ax=axis, rot=0, title=f"{modality}: real class counts")
    axis.set_ylabel("samples")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "dataset_class_counts.png", dpi=160)
plt.show()
pd.DataFrame(count_rows).to_csv(RESULTS_DIR / "dataset_class_counts.csv", index=False)
'''),
    md('''
### Лицензии и ограничения данных

- **D-Fire:** Venâncio et al., *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices*, Neural Computing and Applications (2022). Коллекция заявлена под CC0 1.0, но изображения `PublicDataset*` дополнительно подчиняются условиям первоисточников — это важно для коммерческого использования.
- **ESC-50:** Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015. Полный набор — **CC BY-NC 3.0**, поэтому коммерческая бизнес-модель требует замены/лицензирования обучающих аудиоданных. Соблюдаются официальные folds 1–3/4/5.
- **Smoke Detection IoT:** Kaggle `deepcontractor/smoke-detection-dataset`, 62 630 строк, источник Stefan Blattmann. Лицензия явно не указана; права на повторное распространение и коммерческое применение необходимо уточнить.

Три набора **не записаны совместно**. Поэтому в ноутбуке 03 будут честно симулированы aligned-сценарии из соответствующих split-пулов; это не заменяет проверку на реальных синхронных инцидентах.
'''),
    code('print("Setup complete. Next: 01_video_fire_smoke.ipynb")')
], "00_setup_and_data.ipynb")


notebook([
    md('''
# 01 — Видео: fine-tuning YOLOv8n и YOLOv8s

Обе модели обучаются с одинаковыми данными, числом эпох и размером изображения. Выбор лучшей модели выполняется **только по validation mAP50**; test используется для финального отчёта. В FAST_MODE используется уменьшенное представление уже фиксированных split-манифестов (800/200/200), 8 эпох, 416 px; устройство выбирается автоматически (CUDA при наличии, иначе CPU). Полный режим: 3000/500/500 кадров, 20 эпох, 640 px.
'''),
    code(common_config),
    code(r'''
import torch
from src.video import make_fast_dfire_view
full_dfire = DATA_DIR / "processed" / "dfire"
DFIRE_DIR = make_fast_dfire_view(full_dfire, DATA_DIR / "processed" / "dfire_fast", RUN_CONFIG["FAST_DFIRE_COUNTS"], SEED) if FAST_MODE else full_dfire
DATA_YAML = DFIRE_DIR / "data.yaml"
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("Data:", DFIRE_DIR, "device:", DEVICE)
save_json({"dfire_dir": str(DFIRE_DIR), "device": str(DEVICE)}, RESULTS_DIR / "active_video.json")
'''),
    code(r'''
from src.video import train_video_model, evaluate_video_model
training_rows = []
detailed_metrics = {}
for variant in ["yolov8n", "yolov8s"]:
    batch = 2 if DEVICE == "cpu" else (16 if variant == "yolov8n" else 8)
    trained = train_video_model(variant, DATA_YAML, RUN_CONFIG["YOLO_EPOCHS"], RUN_CONFIG["YOLO_IMAGE_SIZE"], batch, DEVICE, workers=0)
    row = {"model": variant, "train_seconds": trained["train_seconds"], "batch": batch}
    detailed_metrics[variant] = {}
    for split in ["val", "test"]:
        metrics = evaluate_video_model(trained["weights"], DATA_YAML, split, RUN_CONFIG["YOLO_IMAGE_SIZE"], DEVICE)
        detailed_metrics[variant][split] = metrics
        for key in ["mAP50", "mAP50_95", "precision", "recall"]:
            row[f"{split}_{key}"] = metrics[key]
    training_rows.append(row)
video_comparison = pd.DataFrame(training_rows)
video_comparison.to_csv(RESULTS_DIR / "video_model_comparison.csv", index=False)
save_json(detailed_metrics, RESULTS_DIR / "video_detection_metrics.json")
video_comparison
'''),
    code(r'''
# Model selection does not inspect test metrics.
best_row = video_comparison.sort_values("val_mAP50", ascending=False).iloc[0]
BEST_VARIANT = best_row["model"]
shutil.copy2(MODELS_DIR / f"{BEST_VARIANT}_fire.pt", MODELS_DIR / "video_best.pt")
save_json({"model": BEST_VARIANT, "selection_metric": "validation mAP50",
           "val_mAP50": float(best_row["val_mAP50"]),
           "imgsz": RUN_CONFIG["YOLO_IMAGE_SIZE"]}, MODELS_DIR / "video_best.json")
import matplotlib.pyplot as plt
plot = video_comparison.set_index("model")[["val_mAP50", "test_mAP50"]]
ax = plot.plot(kind="bar", ylim=(0, 1), rot=0, ylabel="mAP50", title="YOLOv8 comparison")
fig = ax.get_figure()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "video_model_comparison.png", dpi=160)
plt.show()
print("Selected on validation:", BEST_VARIANT)
'''),
    code(r'''
import cv2
import matplotlib.pyplot as plt
from src.video import VideoPredictor, predict_video_manifest
predictor = VideoPredictor(MODELS_DIR / "video_best.pt", DEVICE, imgsz=RUN_CONFIG["YOLO_IMAGE_SIZE"])
test_manifest = pd.read_csv(DFIRE_DIR / "test.csv")
examples = pd.concat([test_manifest[test_manifest["true_label"] == "normal"].head(3),
                      test_manifest[test_manifest["true_label"] == "fire_smoke"].head(3)])
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for axis, record in zip(axes.flat, examples.itertuples(index=False)):
    result = predictor.predict_path(record.image_path, conf=0.25)
    axis.imshow(cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB))
    axis.set_title(f"true={record.true_label}; fire score={result['fire_score']:.2f}")
    axis.axis("off")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "video_examples.png", dpi=160)
plt.show()
video_probabilities = predict_video_manifest(predictor, DFIRE_DIR, RESULTS_DIR / "video_probabilities.csv")
print(video_probabilities.groupby(["split", "true_label"]).size())
'''),
    code(r'''
from src.utils import classification_metrics, save_confusion_matrix
test_scores = video_probabilities[video_probabilities["split"] == "test"].copy()
test_scores["predicted_label"] = np.where(test_scores["p_fire_smoke"] >= 0.5, "fire_smoke", "normal")
frame_metrics = classification_metrics(test_scores["true_label"], test_scores["predicted_label"], ["normal", "fire_smoke"])
pd.DataFrame([{"model": BEST_VARIANT, "threshold": 0.5, **frame_metrics}]).to_csv(RESULTS_DIR / "video_frame_metrics.csv", index=False)
save_confusion_matrix(test_scores["true_label"], test_scores["predicted_label"], RESULTS_DIR / "confusion_video_frames.png", "Video frame classification (0.5)", ["normal", "fire_smoke"])
errors = test_scores[test_scores["true_label"] != test_scores["predicted_label"]]
errors.to_csv(RESULTS_DIR / "video_errors.csv", index=False)
print(frame_metrics)
print(f"False positives on normal: {(errors['true_label'] == 'normal').sum()}; false negatives on fire/smoke: {(errors['true_label'] == 'fire_smoke').sum()}")
errors.head()
'''),
    md('''
### Анализ ошибок

`video_errors.csv` содержит реальные false positives на негативных кадрах и false negatives на дыме/огне. Типичные причины для проверки вручную: пар, облака, туман, красный закат, мелкий дым и слабая освещённость. YOLO confidence используется далее как **probability-like detection score**, а не как идеально откалиброванная вероятность. Видео принципиально не имеет класса `glass_break`; соответствующая вероятность равна нулю.
''')
], "01_video_fire_smoke.ipynb")


notebook([
    md('''
# 02 — Аудио и IoT-датчики

Аудио: **MFCC + SVM** против небольшой **CNN на log-mel**. Используются двухсекундные центральные фрагменты ESC-50 — такой же размер окна применяет приложение. Датчики: **RandomForest** против **GradientBoosting**. Лучший метод каждой модальности выбирается по validation macro-F1, затем один раз оценивается на test.
'''),
    code(common_config),
    code(r'''
import torch
from src.audio import AudioPredictor, predict_audio_splits, train_audio_models
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
audio_training = train_audio_models(DATA_DIR / "processed" / "esc50", FAST_MODE, DEVICE)
audio_training.to_csv(RESULTS_DIR / "audio_training_times.csv", index=False)
audio_training
'''),
    code(r'''
from src.utils import classification_metrics, save_confusion_matrix
audio_rows = []
for model_type in ["mfcc_svm", "logmel_cnn"]:
    predictor = AudioPredictor(model_type=model_type)
    predictions = predict_audio_splits(predictor, DATA_DIR / "processed" / "esc50", RESULTS_DIR / f"audio_probabilities_{model_type}.csv")
    row = {"model": model_type}
    for split in ["val", "test"]:
        part = predictions[predictions["split"] == split]
        predicted = np.asarray(CLASSES)[part[["p_normal", "p_fire_smoke", "p_glass_break"]].to_numpy().argmax(axis=1)]
        metrics = classification_metrics(part["true_label"], predicted)
        for key, value in metrics.items():
            row[f"{split}_{key}"] = value
        if split == "test":
            save_confusion_matrix(part["true_label"], predicted, RESULTS_DIR / f"confusion_audio_{model_type}.png", f"Audio {model_type} / test")
    audio_rows.append(row)
audio_comparison = pd.DataFrame(audio_rows)
audio_comparison.to_csv(RESULTS_DIR / "audio_model_comparison.csv", index=False)
best_audio = load_json(MODELS_DIR / "audio_best.json")["model_type"]
shutil.copy2(RESULTS_DIR / f"audio_probabilities_{best_audio}.csv", RESULTS_DIR / "audio_probabilities.csv")
print("Selected on validation:", best_audio)
audio_comparison
'''),
    code(r'''
import matplotlib.pyplot as plt
history = pd.read_csv(DATA_DIR / "processed" / "esc50" / "cnn_history.csv")
fig, axis = plt.subplots(figsize=(7, 4))
axis.plot(history["epoch"], history["val_macro_f1"], marker="o", label="validation macro-F1")
axis.set(xlabel="epoch", ylabel="macro-F1", title="Small log-mel CNN")
axis.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "audio_cnn_training.png", dpi=160)
plt.show()
ax = audio_comparison.set_index("model")[["val_macro_f1", "test_macro_f1"]].plot(kind="bar", rot=0, ylim=(0, 1), title="Audio model comparison")
ax.figure.tight_layout()
ax.figure.savefig(RESULTS_DIR / "audio_model_comparison.png", dpi=160)
plt.show()
'''),
    code(r'''
from src.sensors import SensorPredictor, predict_sensor_splits, train_sensor_models
sensor_training = train_sensor_models(DATA_DIR / "processed" / "sensors", FAST_MODE)
sensor_training.to_csv(RESULTS_DIR / "sensor_training_validation.csv", index=False)
sensor_rows = []
for model_type in ["random_forest", "gradient_boosting"]:
    predictor = SensorPredictor(model_type=model_type)
    predictions = predict_sensor_splits(predictor, DATA_DIR / "processed" / "sensors", RESULTS_DIR / f"sensor_probabilities_{model_type}.csv")
    row = {"model": model_type}
    for split in ["val", "test"]:
        part = predictions[predictions["split"] == split]
        predicted = np.where(part["p_fire_smoke"] >= 0.5, "fire_smoke", "normal")
        metrics = classification_metrics(part["true_label"], predicted, ["normal", "fire_smoke"])
        for key, value in metrics.items():
            row[f"{split}_{key}"] = value
        if split == "test":
            save_confusion_matrix(part["true_label"], predicted, RESULTS_DIR / f"confusion_sensor_{model_type}.png", f"Sensors {model_type} / test", ["normal", "fire_smoke"])
    sensor_rows.append(row)
sensor_comparison = pd.DataFrame(sensor_rows)
sensor_comparison.to_csv(RESULTS_DIR / "sensor_model_comparison.csv", index=False)
best_sensor = load_json(MODELS_DIR / "sensor_best.json")["model_type"]
shutil.copy2(RESULTS_DIR / f"sensor_probabilities_{best_sensor}.csv", RESULTS_DIR / "sensor_probabilities.csv")
print("Selected on validation:", best_sensor)
sensor_comparison
'''),
    code(r'''
ax = sensor_comparison.set_index("model")[["val_macro_f1", "test_macro_f1"]].plot(kind="bar", rot=0, ylim=(0, 1), title="Sensor model comparison")
ax.figure.tight_layout()
ax.figure.savefig(RESULTS_DIR / "sensor_model_comparison.png", dpi=160)
plt.show()
# Store real test errors for qualitative analysis.
best_audio_predictions = pd.read_csv(RESULTS_DIR / "audio_probabilities.csv")
best_audio_predictions["predicted_label"] = np.asarray(CLASSES)[best_audio_predictions[["p_normal", "p_fire_smoke", "p_glass_break"]].to_numpy().argmax(axis=1)]
audio_errors = best_audio_predictions[(best_audio_predictions["split"] == "test") & (best_audio_predictions["true_label"] != best_audio_predictions["predicted_label"])]
audio_errors.to_csv(RESULTS_DIR / "audio_errors.csv", index=False)
print("Audio test errors by true category:")
print(audio_errors.groupby(["category", "predicted_label"]).size())
'''),
    md('''
### Ошибки и ограничения модальностей

В `audio_errors.csv` сохранены реальные ошибки test fold 5. Пожарные сирены могут смешиваться с будильником, треск огня — с бытовыми звуками, а стекло — с ударами. Датчики не видят `glass_break`. Глобальный validation-блок оказался одноклассовым, поэтому хронологические блоки построены внутри каждого класса. Это сохраняет порядок времени и macro-F1, но временные диапазоны split пересекаются между классами: возможен domain shift и leakage близких по времени строк, который нельзя скрывать.
''')
], "02_audio_and_sensors.ipynb")


notebook([
    md('''
# 03 — Late fusion, baselines и устойчивость

### Честная симуляция aligned-сценариев
D-Fire, ESC-50 и IoT не записаны одновременно. Для каждого сценария равновероятно выбирается истинный класс, затем из **одного и того же split** независимо извлекаются реальный кадр, аудио и строка датчика соответствующего класса. Для `glass_break` видео и датчики всегда берутся из normal-пула. Bootstrap с повторениями не создаёт новые наблюдения — он лишь собирает симулированные комбинации.

Каждая модальность независимо повреждается: `modality_dropout` заменяет её неинформативным normal-образцом, `false_trigger_rate` — образцом неправильного класса (пар, ТВ, случайная сирена и т.п.). Параметры заранее заданы в 00 и **не подбираются для улучшения результата**. LogisticRegression обучается только на val-сценариях; test применяется для финальной оценки. Train-сценарии сохранены для проверки изоляции, но мета-классификатор на них не обучается.
'''),
    code(common_config),
    code(r'''
from src.fusion import (MODALITIES, build_scenarios, evaluate_fusion, meta_probabilities,
                        robustness_evaluation, save_error_analysis)
video = pd.read_csv(RESULTS_DIR / "video_probabilities.csv")
audio = pd.read_csv(RESULTS_DIR / "audio_probabilities.csv")
sensor = pd.read_csv(RESULTS_DIR / "sensor_probabilities.csv")
for table in [video, audio, sensor]:
    assert set(table["split"]) == {"train", "val", "test"}
scenarios = {}
for i, split in enumerate(["train", "val", "test"]):
    scenarios[split] = build_scenarios(
        video, audio, sensor, split, RUN_CONFIG["N_SCENARIOS"][split], seed=SEED + i,
        modality_dropout=RUN_CONFIG["modality_dropout"], false_trigger_rate=RUN_CONFIG["false_trigger_rate"],
        output_path=RESULTS_DIR / f"scenarios_{split}.csv")
    print(split, scenarios[split]["true_label"].value_counts().to_dict())
assert not set(scenarios["val"]["scenario_id"]) & set(scenarios["test"]["scenario_id"])
'''),
    code(r'''
comparison, fused_probabilities = evaluate_fusion(scenarios["val"], scenarios["test"])
comparison
'''),
    code(r'''
from IPython.display import display, Image
for filename in ["confusion_video_average.png", "confusion_audio_average.png", "confusion_sensor_average.png",
                 "confusion_video+audio+sensor_average.png", "confusion_video+audio+sensor_logistic.png", "fire_roc_pr.png"]:
    print(filename)
    display(Image(filename=str(RESULTS_DIR / filename)))
'''),
    code(r'''
robustness = robustness_evaluation(
    video, audio, sensor, [tuple(level) for level in RUN_CONFIG["ROBUSTNESS_LEVELS"]],
    n_val=RUN_CONFIG["N_SCENARIOS"]["val"], n_test=RUN_CONFIG["N_SCENARIOS"]["test"])
display(Image(filename=str(RESULTS_DIR / "robustness.png")))
robustness
'''),
    code(r'''
full_key = "video+audio+sensor_logistic"
errors = save_error_analysis(scenarios["test"], fused_probabilities[full_key])
print("Confusion pairs:")
display(pd.read_csv(RESULTS_DIR / "fusion_error_summary.csv"))
false_alarms = errors[errors["true_label"] == "normal"]
print("Normal-condition false alarms:", len(false_alarms))
false_alarms[["scenario_id", "predicted_label", "video_path", "audio_path", "video_false_trigger", "audio_false_trigger", "sensor_false_trigger"]].head()
'''),
    code(r'''
# Qualitative false-alarm examples; no synthetic labels or images are created.
import cv2
import matplotlib.pyplot as plt
examples = false_alarms.head(6)
if len(examples):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (_, record) in zip(axes.flat, examples.iterrows()):
        image = cv2.imread(record["video_path"])
        if image is not None:
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(f"true normal -> {record['predicted_label']}\nvideo false trigger={record['video_false_trigger']}")
        axis.axis("off")
    for axis in list(axes.flat)[len(examples):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fusion_false_alarm_examples.png", dpi=160)
    plt.show()
else:
    print("No normal-condition fusion errors in this measured run.")
'''),
    code(r'''
# Optional unlabeled team data: inference is allowed, fabricated accuracy is not.
from src.audio import AudioPredictor
external_dir = DATA_DIR / "external_test"
external_files = sorted(path for path in external_dir.glob("*") if path.suffix.lower() in {".mp4", ".avi", ".mov", ".wav", ".mp3", ".ogg", ".flac"})
inventory = pd.DataFrame([{"path": str(path), "type": "video" if path.suffix.lower() in {".mp4", ".avi", ".mov"} else "audio"} for path in external_files], columns=["path", "type"])
inventory.to_csv(RESULTS_DIR / "external_test_inventory.csv", index=False)
if external_files:
    print("Team files found; they remain unlabeled and are not used for tuning.")
    external_audio = [path for path in external_files if path.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac"}]
    if external_audio:
        predictor = AudioPredictor()
        rows = []
        for path in external_audio:
            probabilities = predictor.predict_path(path)
            rows.append({"path": str(path), **{f"p_{label}": float(probabilities[i]) for i, label in enumerate(CLASSES)}})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "external_audio_predictions.csv", index=False)
else:
    print("data/external_test is empty: this is expected; held-out dataset metrics above are the formal test.")
'''),
    code(r'''
single = comparison[comparison["modality_set"].isin(["video", "audio", "sensor"])].sort_values("macro_f1", ascending=False).iloc[0]
fused = comparison[(comparison["modality_set"] == "video+audio+sensor") & (comparison["method"] == "logistic")].iloc[0]
summary = {"fusion_logistic": fused.to_dict(), "best_measured_single": single.to_dict(),
           "macro_f1_difference_descriptive_not_tuning": float(fused["macro_f1"] - single["macro_f1"]),
           "simulation": "Independent datasets aligned synthetically within identical splits; not synchronized real incidents.",
           "modality_dropout": RUN_CONFIG["modality_dropout"], "false_trigger_rate": RUN_CONFIG["false_trigger_rate"]}
save_json(summary, RESULTS_DIR / "key_results.json")
summary
'''),
    md('''
### Выводы для отчёта
Сравнение fusion и одиночных модальностей нужно читать вместе с pairwise ablations и кривой robustness: преимущество не постулируется заранее. Ошибки на normal — ложные тревоги любого опасного класса. ROC/PR строятся для `fire_smoke` против остальных классов. Результаты симуляции нельзя представлять как испытания на синхронных записях реальных пожаров.
''')
], "03_fusion_evaluation.ipynb")


notebook([
    md('''
# 04 — Streamlit и сквозной smoke test

Приложение запускается локально из этого ноутбука. Вся логика inference находится в `src/pipeline.py`, поэтому сначала выполняется проверка на `demo/demo_fire.mp4` без UI. Демо автоматически собирается только из held-out test-кадров D-Fire (0–4 с normal, затем огонь/дым), test-аудио ESC-50 и test-строк датчиков. Это **симулированное демо**, не запись реального инцидента. Если в `data/external_test/` есть своё видео, используется оно.
'''),
    code(common_config),
    code(r'''
required = ["video_best.pt", "audio_best.json", "sensor_best.json", "fusion_logreg.joblib"]
missing = [name for name in required if not (MODELS_DIR / name).exists()]
if missing:
    raise FileNotFoundError(f"Run notebooks 01–03 first. Missing: {missing}")
print("All trained models and fusion files exist.")
'''),
    code(r'''
from src.pipeline import create_demo_assets
from src.utils import generate_alert_sounds
generate_alert_sounds()
demo_metadata = create_demo_assets()
DEMO_VIDEO = ROOT / "demo" / "demo_fire.mp4"
assert DEMO_VIDEO.exists() and DEMO_VIDEO.stat().st_size > 10000
print(demo_metadata["source"])
print(DEMO_VIDEO)
'''),
    code(r'''
from src.pipeline import GuardianPipeline
pipeline = GuardianPipeline()
smoke_summary = pipeline.run_video(
    DEMO_VIDEO, output_path=RESULTS_DIR / "demo_output.mp4",
    frame_stride=5, smoothing_window=3, realtime=False)
save_json(smoke_summary, RESULTS_DIR / "smoke_test_summary.json")
assert Path(smoke_summary["output_path"]).stat().st_size > 1000
assert smoke_summary["frames_processed"] > 0
assert smoke_summary["mux_error"] is None, "The demo must be encoded as H.264/AAC successfully"
states = [event["to"] for event in smoke_summary["events"]]
assert "WARNING" in states, "Video alone must raise WARNING before multimodal confirmation"
assert "CRITICAL" in states, "Audio/sensor confirmation must escalate to CRITICAL"
sounds = {item["sound"] for item in smoke_summary["sound_events"]}
assert {"warning", "critical"} <= sounds, "Warning beep and critical siren must both be muxed in the demo"
print({key: smoke_summary[key] for key in ["frames_processed", "alert_count", "audio_available", "sensor_available", "mux_error"]})
print(pd.DataFrame(smoke_summary["events"]))
'''),
    md('''
### Управление и звук
`Start` запускает покадровый цикл; `Stop` или другое действие вызывает rerun и безопасно завершает его через session state. Зелёный — NORMAL, оранжевый — WARNING (достаточно видео), красный — CRITICAL (подтверждение аудио/датчиком или glass-break). Браузер может запретить autoplay до пользовательского действия: нажмите **Test alert sound**. После цикла сохраняется H.264 `results/demo_output.mp4` со встроенными звуковыми оповещениями.
'''),
    code(r'''
import socket
port = 8501

def port_open():
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0

if not port_open():
    log_path = RESULTS_DIR / "streamlit.log"
    log_file = open(log_path, "a", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"],
                               cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    save_json({"pid": process.pid, "port": port}, RESULTS_DIR / "streamlit_process.json")
    print("Streamlit PID:", process.pid)
else:
    print("Streamlit is already running.")
print("Open: http://localhost:8501")
from IPython.display import HTML, display
display(HTML('<a href="http://localhost:8501" target="_blank">Open Smart Home Guardian at localhost:8501</a>'))

IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
if IN_COLAB or IN_KAGGLE:
    try:
        from pyngrok import ngrok
        tunnel = ngrok.connect(port)
        print("Public tunnel:", tunnel.public_url)
    except Exception as error:
        print("Ngrok needs an auth token. Alternative: install cloudflared in the runtime and run:")
        print("cloudflared tunnel --url http://localhost:8501")
        print("Tunnel error:", error)
'''),
    code(r'''
from IPython.display import Image, display
screenshot = RESULTS_DIR / "app_screenshot.png"
if screenshot.exists():
    display(Image(filename=str(screenshot)))
else:
    print("Open http://localhost:8501, press Start, then save the captured UI as results/app_screenshot.png.")
print("If startup fails, inspect results/streamlit.log")
''')
], "04_app_launcher.ipynb")

print("Created five notebooks.")
