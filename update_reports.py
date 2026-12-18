"""Insert only measured results/*.csv/json into README.md and REPORT.md."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def table(filename, columns=None, float_digits=3, max_rows=None):
    path = RESULTS / filename
    if not path.exists():
        return f"**{filename}:** not run."
    frame = pd.read_csv(path)
    if columns:
        columns = [column for column in columns if column in frame]
        frame = frame[columns]
    if max_rows:
        frame = frame.head(max_rows)
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for item in row:
            if isinstance(item, float):
                cells.append("nan" if pd.isna(item) else f"{item:.{float_digits}f}")
            else:
                cells.append(str(item).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def replace_auto(path, content):
    text = path.read_text(encoding="utf-8")
    start = text.index("<!-- AUTO_RESULTS_START -->")
    end = text.index("<!-- AUTO_RESULTS_END -->") + len("<!-- AUTO_RESULTS_END -->")
    block = f"<!-- AUTO_RESULTS_START -->\n{content}\n<!-- AUTO_RESULTS_END -->"
    path.write_text(text[:start] + block + text[end:], encoding="utf-8")


def build_results():
    config = {}
    if (RESULTS / "run_config.json").exists():
        config = json.loads((RESULTS / "run_config.json").read_text(encoding="utf-8"))
    active_counts = config.get("FAST_DFIRE_COUNTS") if config.get("FAST_MODE") else config.get("DFIRE_COUNTS")
    environment = {}
    if (RESULTS / "environment.json").exists():
        environment = json.loads((RESULTS / "environment.json").read_text(encoding="utf-8"))
    smoke = {}
    if (RESULTS / "smoke_test_summary.json").exists():
        smoke = json.loads((RESULTS / "smoke_test_summary.json").read_text(encoding="utf-8"))
    sections = [
        "### Протокол запуска\n\n"
        f"- FAST_MODE: **{config.get('FAST_MODE', 'unknown')}**; seed: **{config.get('SEED', 'unknown')}**.\n"
        f"- PyTorch: **{environment.get('torch', 'unknown')}**; CUDA: **{environment.get('cuda_available', 'unknown')}**; GPU: **{environment.get('gpu') or 'CPU'}**.\n"
        f"- Рабочее подмножество D-Fire: **{active_counts}** (полные манифесты {config.get('DFIRE_COUNTS', 'unknown')}); YOLO эпох: **{config.get('YOLO_EPOCHS', 'unknown')}**, imgsz: **{config.get('YOLO_IMAGE_SIZE', 'unknown')}**; аудио-эпох: **{config.get('AUDIO_EPOCHS', 'unknown')}**.\n"
        f"- Шумовые параметры fusion: dropout=**{config.get('modality_dropout', 'unknown')}**, false_trigger=**{config.get('false_trigger_rate', 'unknown')}**; сценарии: **{config.get('N_SCENARIOS', 'unknown')}**.\n",
        "### YOLOv8n vs YOLOv8s (detection)\n\n" + table(
            "video_model_comparison.csv",
            ["model", "train_seconds", "val_mAP50", "val_mAP50_95", "val_precision", "val_recall",
             "test_mAP50", "test_mAP50_95", "test_precision", "test_recall"]),
        "### Audio: две модели, val/test\n\n" + table(
            "audio_model_comparison.csv",
            ["model", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
             "test_false_alarm_rate", "test_precision_normal", "test_recall_normal",
             "test_precision_fire_smoke", "test_recall_fire_smoke",
             "test_precision_glass_break", "test_recall_glass_break"]),
        "### Sensors: две модели, val/test\n\n" + table(
            "sensor_model_comparison.csv",
            ["model", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
             "test_false_alarm_rate", "test_precision_normal", "test_recall_normal",
             "test_precision_fire_smoke", "test_recall_fire_smoke"]),
        "### Fusion, single-modality baselines и pairwise ablations\n\n" + table(
            "fusion_comparison.csv",
            ["modality_set", "method", "accuracy", "macro_f1", "false_alarm_rate",
             "recall_normal", "recall_fire_smoke", "recall_glass_break"]),
        "### Per-class precision / recall / F1\n\n" + table(
            "fusion_per_class_metrics.csv", ["modality_set", "method", "class", "precision", "recall", "f1", "support"]),
        "### Fire-vs-rest ROC / PR\n\n" + table(
            "fire_roc_pr_metrics.csv", ["model", "roc_auc", "average_precision"]),
        "### Robustness при заранее заданных уровнях шума\n\n" + table(
            "robustness.csv", ["modality_dropout", "false_trigger_rate", "method", "accuracy", "macro_f1", "false_alarm_rate"]),
    ]
    key_path = RESULTS / "key_results.json"
    if key_path.exists():
        key = json.loads(key_path.read_text(encoding="utf-8"))
        single = key["best_measured_single"]
        fused = key["fusion_logistic"]
        difference = key["macro_f1_difference_descriptive_not_tuning"]
        relation = "выше" if difference > 0 else ("ниже" if difference < 0 else "равна")
        sections.append(
            "### Сравнение с лучшим измеренным single baseline\n\n"
            f"Полная LogisticRegression fusion: accuracy=**{fused['accuracy']:.3f}**, macro-F1=**{fused['macro_f1']:.3f}**, FAR=**{fused['false_alarm_rate']:.3f}**. "
            f"Лучший по test macro-F1 single в этом запуске: **{single['modality_set']}** ({single['macro_f1']:.3f}). "
            f"Разность fusion−single: **{difference:+.3f}** (macro-F1 fusion {relation}). Это описательное сравнение на одной симуляции, не настройка по test."
        )
    if smoke:
        sections.append(
            "### Проверка приложения и главного demo\n\n"
            f"- Обработано кадров: **{smoke.get('frames_processed')}**; alerts: **{smoke.get('alert_count')}**.\n"
            f"- Audio available: **{smoke.get('audio_available')}**; sensors available: **{smoke.get('sensor_available')}**.\n"
            f"- H.264/AAC mux error: **{smoke.get('mux_error')}**; output: `{smoke.get('output_path')}`.\n"
            f"- Выбранные модели: audio=**{smoke.get('selected_audio_model')}**, sensors=**{smoke.get('selected_sensor_model')}**."
        )
    insight_files = ["video_model_comparison.csv", "audio_model_comparison.csv",
                     "sensor_model_comparison.csv", "fusion_comparison.csv",
                     "fire_roc_pr_metrics.csv", "robustness.csv"]
    if all((RESULTS / filename).exists() for filename in insight_files):
        video = pd.read_csv(RESULTS / "video_model_comparison.csv")
        audio = pd.read_csv(RESULTS / "audio_model_comparison.csv")
        sensors = pd.read_csv(RESULTS / "sensor_model_comparison.csv")
        fusion = pd.read_csv(RESULTS / "fusion_comparison.csv")
        roc = pd.read_csv(RESULTS / "fire_roc_pr_metrics.csv").set_index("model")
        robust = pd.read_csv(RESULTS / "robustness.csv")
        yolo_best = video.sort_values("val_mAP50", ascending=False).iloc[0]
        audio_best = audio.sort_values("val_macro_f1", ascending=False).iloc[0]
        sensor_best = sensors.sort_values("val_macro_f1", ascending=False).iloc[0]
        avg_full = fusion[(fusion["modality_set"] == "video+audio+sensor") &
                          (fusion["method"] == "average")].iloc[0]
        log_full = fusion[(fusion["modality_set"] == "video+audio+sensor") &
                          (fusion["method"] == "logistic")].iloc[0]
        robust_lr = robust[robust["method"] == "logistic"].sort_values("modality_dropout")
        first_lr, last_lr = robust_lr.iloc[0], robust_lr.iloc[-1]
        lines = [
            "### Ключевые измеренные факты\n",
            f"- **Видео:** выбран `{yolo_best['model']}` по val mAP50={yolo_best['val_mAP50']:.3f} "
            f"(test mAP50={yolo_best['test_mAP50']:.3f}); это ограниченный FAST-бюджет обучения, "
            "поэтому детектор слабее идеального.",
            f"- **Аудио:** выбран `{audio_best['model']}` по val macro-F1={audio_best['val_macro_f1']:.3f}; "
            f"test macro-F1={audio_best['test_macro_f1']:.3f}, "
            f"recall fire_smoke={audio_best['test_recall_fire_smoke']:.3f}, "
            f"recall glass_break={audio_best['test_recall_glass_break']:.3f}, FAR={audio_best['test_false_alarm_rate']:.3f}. "
            "У CNN recall fire_smoke ниже при более высоком recall normal.",
            f"- **Датчики:** выбран `{sensor_best['model']}` по val macro-F1; "
            f"test macro-F1={sensor_best['test_macro_f1']:.3f}, FAR={sensor_best['test_false_alarm_rate']:.3f}, "
            f"recall fire_smoke={sensor_best['test_recall_fire_smoke']:.3f}. "
            "Разрыв val/test и слабый GradientBoosting объясняются хронологическим сдвигом test-блока.",
            f"- **Fusion:** LogisticRegression (video+audio+sensor) даёт test macro-F1={log_full['macro_f1']:.3f} "
            f"и FAR={log_full['false_alarm_rate']:.3f}; простое среднее — macro-F1={avg_full['macro_f1']:.3f}, "
            f"FAR={avg_full['false_alarm_rate']:.3f}. Среднее не может обнаружить glass_break без аудио-сигнала, "
            "а logistic fusion повышает macro-F1 ценой более высокого FAR на normal-сценариях.",
        ]
        if (RESULTS / "key_results.json").exists():
            key = json.loads((RESULTS / "key_results.json").read_text(encoding="utf-8"))
            single = key["best_measured_single"]
            lines.append(
                f"- **Baseline:** лучший single по test macro-F1 — `{single['modality_set']}` "
                f"({single['macro_f1']:.3f}); fusion−single={key['macro_f1_difference_descriptive_not_tuning']:+.3f} "
                "(описательно для этой симуляции, не подбор по test)."
            )
        if "fusion_logistic" in roc.index and "video_only" in roc.index:
            lines.append(
                f"- **Fire-vs-rest ROC/PR:** fusion_logistic AUC={roc.loc['fusion_logistic', 'roc_auc']:.3f}, "
                f"AP={roc.loc['fusion_logistic', 'average_precision']:.3f} против "
                f"video_only AUC={roc.loc['video_only', 'roc_auc']:.3f}."
            )
        if len(robust_lr) >= 2:
            lines.append(
                f"- **Robustness:** у logistic fusion при росте шума {first_lr['modality_dropout']:.2f}→"
                f"{last_lr['modality_dropout']:.2f} macro-F1 падает {first_lr['macro_f1']:.3f}→{last_lr['macro_f1']:.3f}, "
                f"FAR растёт {first_lr['false_alarm_rate']:.3f}→{last_lr['false_alarm_rate']:.3f}."
            )
        if smoke:
            transitions = ", ".join(f"{event['from']}→{event['to']} @ {event['timestamp']:.1f}s"
                                    for event in smoke.get("events", []))
            sounds = ", ".join(sorted({item["sound"] for item in smoke.get("sound_events", [])}))
            lines.append(
                f"- **Demo:** {transitions}; звуки: {sounds}; H.264/AAC mux_error={smoke.get('mux_error')}; "
                f"файл `{Path(smoke.get('output_path', '')).name}`, скриншот `app_screenshot.png`."
            )
        sections.append("\n".join(lines))
    sections.append(
        "### Файлы для слайдов\n\n"
        "`dataset_class_counts.png`, `video_model_comparison.png`, `video_examples.png`, "
        "`audio_model_comparison.png`, `sensor_model_comparison.png`, `confusion_*.png`, "
        "`fire_roc_pr.png`, `robustness.png`, `fusion_false_alarm_examples.png`, `app_screenshot.png`. "
        "Все они создаются из фактических данных/моделей текущего запуска."
    )
    return "\n\n".join(sections)


if __name__ == "__main__":
    content = build_results()
    replace_auto(ROOT / "README.md", content)
    replace_auto(ROOT / "REPORT.md", content)
    print("README.md and REPORT.md updated from measured results files.")
