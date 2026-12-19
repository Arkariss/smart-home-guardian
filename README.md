# Smart Home Guardian

Локальная мультимодальная система предупреждения о домашних опасностях: дым/огонь на видео, сирена/треск огня/будильник и разбитие стекла в звуке, а также показания IoT smoke-detector. Итоговые классы: `normal`, `fire_smoke`, `glass_break`.

Главное демо работает даже при отсутствии подтверждений: **превышение video threshold вызывает WARNING и warning-beep**. Подтверждение аудио или датчиками повышает состояние до **CRITICAL** с более громкой сиреной. Внешние AI API, Whisper и LLM не используются.

## Презентация и отчёт (English)

- **Pitch deck (15 slides):** [`presentation/Smart_Home_Guardian_Pitch_EN.pptx`](presentation/Smart_Home_Guardian_Pitch_EN.pptx) · [`PDF`](presentation/Smart_Home_Guardian_Pitch_EN.pdf) · [`speaker notes`](presentation/SPEAKER_NOTES_EN.md)
- **Project report (15 pages):** [`report/Smart_Home_Guardian_Report_EN.pdf`](report/Smart_Home_Guardian_Report_EN.pdf) · [`Markdown`](report/REPORT_EN.md)
- **Rebuild:** `python presentation/build_assets.py && python presentation/build_pitch_deck.py` and `python report/build_report.py`

## Проблема и ценность

Одиночный детектор дыма или камера реагируют на пар, готовку, туман, телевизор и другие помехи. Проект исследует, может ли позднее объединение независимых сигналов снизить ложные тревоги и при этом сохранить раннее предупреждение. Это учебный прототип, а не сертифицированная пожарная сигнализация.

## Целевая аудитория и бизнес-модель

- жильцы, семьи с детьми и пожилыми людьми;
- арендодатели и жилые комплексы;
- небольшие офисы и интеграторы умного дома.

Возможная модель: бесплатный локальный базовый режим; B2C-подписка на расширенную аналитику/уведомления — **предположение: 300–600 ₽/мес.**; B2B-лицензия и платная интеграция для жилых комплексов. Оборудование в эту предполагаемую цену не входит. Все цены — гипотезы, а не результаты исследования рынка. Лицензия ESC-50 не разрешает коммерческое использование полного набора, поэтому перед коммерциализацией нужны другие обучающие аудиоданные.

## Архитектура

```mermaid
flowchart LR
    V[D-Fire images/video] --> Y[YOLOv8n vs YOLOv8s<br/>fine-tuned smoke/fire detector]
    A[ESC-50 non-speech audio] --> M[MFCC + SVM<br/>vs log-mel small CNN]
    S[Smoke IoT chronological rows] --> T[RandomForest<br/>vs GradientBoosting]
    Y --> VP[3-class score vector<br/>no glass signal]
    M --> AP[3-class probabilities]
    T --> SP[3-class score vector<br/>no glass signal]
    VP --> F[Late fusion]
    AP --> F
    SP --> F
    F --> AVG[Simple average]
    F --> LR[LogisticRegression<br/>trained on val scenarios]
    AVG --> D[Decision + temporal smoothing]
    LR --> D
    D --> N[NORMAL]
    D --> W[WARNING + beep<br/>video alone is enough]
    D --> C[CRITICAL + siren<br/>audio/sensor confirmation]
    D --> UI[Streamlit + annotated H.264 MP4]
```

## Данные, источники и лицензии

| Модальность | Источник и использование | Разбиение | Лицензия/ограничение |
|---|---|---|---|
| Видео | [D-Fire](https://github.com/gaiasd/DFireDataset), официально связанный [Kaggle YOLO-репак](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo); 0=smoke, 1=fire. Подмножество 3000/500/500 | Официальные train/val/test-папки, непересекающиеся пути | CC0 1.0 для коллекции; `PublicDataset*` остаётся под условиями первоисточников. Цитирование: Venâncio et al., Neural Computing and Applications, 2022, статья об automatic fire detection |
| Аудио | [ESC-50](https://github.com/karolpiczak/ESC-50), 560 клипов из 14 заданных категорий | Официальные folds 1–3 train, 4 val, 5 test | **CC BY-NC 3.0**, полный набор некоммерческий. Piczak, ESC: Dataset for Environmental Sound Classification, ACM Multimedia 2015 |
| Датчики | [Smoke Detection Dataset](https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset), 62 630 строк, `Fire Alarm` 0/1 | UTC сортировка, непрерывные 60%/20%/20% блоки без shuffle; если глобальный блок одноклассовый — такие же блоки внутри каждого класса | Явная лицензия не указана; необходимо уточнить права. Источник проекта: Stefan Blattmann |

**Fusion-симуляция.** Наборы не записаны синхронно. Для каждого сценария истинный класс выбирается равновероятно, затем frame/audio/sensor row берутся из соответствующего классового пула **того же split**. Для `glass_break` видео и датчики normal. `modality_dropout` заменяет сигнал normal-образцом, `false_trigger_rate` — wrong-class образцом. Параметры заранее заданы в ноутбуке 00, не оптимизируются по test. Это симуляция независимых реальных образцов, а не новые записанные данные и не доказательство работы на синхронных инцидентах.

## Установка

Рекомендуются Python 3.10–3.12, Windows/Linux, 10–15 ГБ свободного места.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# Для локальной NVIDIA (RTX 3050 протестирована):
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m ipykernel install --user --name smarthomeguardian --display-name "Python (Smart Home Guardian)"
```

Для CPU достаточно `pip install -r requirements.txt`. FFmpeg берётся из `PATH`, а если его там нет — автоматически из локального `imageio-ffmpeg`; отдельная системная установка не обязательна. В `requirements.txt` закреплены основные версии.

## Запуск

Запускайте Jupyter из корня проекта и выполните ноутбуки по порядку:

1. `00_setup_and_data.ipynb` — загрузка/проверка источников, конфигурация и class counts.
2. `01_video_fire_smoke.ipynb` — реальный fine-tuning YOLOv8n/s, mAP и ошибки.
3. `02_audio_and_sensors.ipynb` — две модели на модальность и метрики.
4. `03_fusion_evaluation.ipynb` — сценарии, average/LogisticRegression, baselines, pairwise ablations, ROC/PR и robustness.
5. `04_app_launcher.ipynb` — demo assets, smoke test без UI, запуск Streamlit и скриншот.

Быстрый режим установлен по умолчанию (`FAST_MODE=True`: 800/200/200 изображений, 8 эпох YOLO при 416 px; обучение автоматически идёт на CUDA при наличии GPU, иначе на CPU). Полный режим (3000/500/500, 20 эпох при 640 px):

```bash
# Linux/macOS
SMART_FAST_MODE=0 jupyter nbconvert --execute 00_setup_and_data.ipynb --to notebook --inplace --ExecutePreprocessor.kernel_name=smarthomeguardian --ExecutePreprocessor.timeout=7200
# Затем выполнить 01–04 в том же окружении и с тем же kernel_name.
# Windows PowerShell: $env:SMART_FAST_MODE="0"
```

Веса сохраняются в `models/`, а **все** реальные таблицы/рисунки — в `results/` для последующей презентации. Ручная загрузка при сбое: поместите D-Fire в `data/raw/dfire_kaggle/`, ESC-50 `audio/` и `meta/` в `data/raw/ESC-50/`, а `smoke_detection_iot.csv` в `data/raw/smoke_sensors/`; ноутбук 00 использует эти файлы.

### Streamlit

```bash
python -m streamlit run app.py
# http://localhost:8501
```

Ноутбук 04 также запускает приложение через `subprocess`. На Colab/Kaggle выберите GPU в настройках Runtime, выполните ноутбуки и используйте `pyngrok` (нужен собственный token) либо `cloudflared tunnel --url http://localhost:8501`. Не передавайте токены в чат или репозиторий.

В UI доступны четыре режима: **Мультимодально** (видео + аудио + датчики), **Видео**, **Аудио** и **Датчики** — каждый источник можно проверить отдельно. Для аудио можно выбрать demo-клип ESC-50 или загрузить свой файл, для датчиков — CSV или demo-stream. Оригинальный звук видео/аудио играет параллельно с анализом и сохраняется в выходном файле вместе с alert sounds. Без sensor CSV создаётся demo stream исключительно из test-строк. Без аудиодорожки модальность отображается как `no data`, fusion использует оставшиеся сигналы. **Браузеры блокируют autoplay до пользовательского действия:** нажмите Test alert sound; Start тоже служит попыткой разблокировки. После цикла создаются `results/demo_output.mp4` (H.264/AAC, burned-in banner и alert sounds) и download/replay.

Демо `demo/demo_fire.mp4` (12 с) собирается из held-out test-данных: normal 0–4 с → fire 4–12 с на видео (4 кадра выбраны по confidence видео-детектора **только для иллюстрации**, метрики считаются по полному test), ESC-50 soundtrack 0–8 с normal → 8–12 с fire, датчики normal 0–8 с → fire 8–12 с. В проверенном запуске: `NORMAL→WARNING` на 5.0 с (warning beep) и `WARNING→CRITICAL` на 8.0 с (siren), `alerts=2`, H.264/AAC mux без ошибок, файл `results/demo_output.mp4`, скриншот `results/app_screenshot.png`. Для слабого видео без подтверждения аудио/датчиков состояние остаётся `WARNING` с beep, а подтверждение повышает его до `CRITICAL`.

`data/external_test/` может быть пустой — это штатно обрабатывается. Собственные mp4/avi/mov появятся в selectbox; аудио получит inference в ноутбуке 03, но без истинных меток accuracy не выдумывается.

## Реальные результаты

<!-- AUTO_RESULTS_START -->
### Протокол запуска

- FAST_MODE: **True**; seed: **42**.
- PyTorch: **2.5.1+cu124**; CUDA: **True**; GPU: **NVIDIA GeForce RTX 3050 Laptop GPU**.
- Рабочее подмножество D-Fire: **{'train': 800, 'val': 200, 'test': 200}** (полные манифесты {'train': 3000, 'val': 500, 'test': 500}); YOLO эпох: **8**, imgsz: **416**; аудио-эпох: **8**.
- Шумовые параметры fusion: dropout=**0.1**, false_trigger=**0.1**; сценарии: **{'train': 500, 'val': 600, 'test': 900}**.


### YOLOv8n vs YOLOv8s (detection)

| model | train_seconds | val_mAP50 | val_mAP50_95 | val_precision | val_recall | test_mAP50 | test_mAP50_95 | test_precision | test_recall |
|---|---|---|---|---|---|---|---|---|---|
| yolov8n | 400.606 | 0.422 | 0.197 | 0.466 | 0.420 | 0.400 | 0.180 | 0.482 | 0.418 |
| yolov8s | 592.090 | 0.386 | 0.173 | 0.528 | 0.404 | 0.396 | 0.165 | 0.420 | 0.467 |

### Audio: две модели, val/test

| model | val_accuracy | val_macro_f1 | test_accuracy | test_macro_f1 | test_false_alarm_rate | test_precision_normal | test_recall_normal | test_precision_fire_smoke | test_recall_fire_smoke | test_precision_glass_break | test_recall_glass_break |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mfcc_svm | 0.812 | 0.704 | 0.839 | 0.760 | 0.100 | 0.878 | 0.900 | 0.739 | 0.708 | 0.714 | 0.625 |
| logmel_cnn | 0.777 | 0.549 | 0.777 | 0.645 | 0.062 | 0.789 | 0.938 | 0.700 | 0.292 | 0.714 | 0.625 |

### Sensors: две модели, val/test

| model | val_accuracy | val_macro_f1 | test_accuracy | test_macro_f1 | test_false_alarm_rate | test_precision_normal | test_recall_normal | test_precision_fire_smoke | test_recall_fire_smoke |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 1.000 | 1.000 | 0.910 | 0.899 | 0.000 | 0.761 | 1.000 | 1.000 | 0.875 |
| gradient_boosting | 0.434 | 0.423 | 0.081 | 0.075 | 0.717 | 0.102 | 0.283 | 0.000 | 0.000 |

### Fusion, single-modality baselines и pairwise ablations

| modality_set | method | accuracy | macro_f1 | false_alarm_rate | recall_normal | recall_fire_smoke | recall_glass_break |
|---|---|---|---|---|---|---|---|
| audio | average | 0.670 | 0.673 | 0.122 | 0.878 | 0.599 | 0.544 |
| audio+sensor | average | 0.513 | 0.421 | 0.045 | 0.955 | 0.589 | 0.000 |
| audio+sensor | logistic | 0.753 | 0.750 | 0.195 | 0.805 | 0.837 | 0.612 |
| sensor | average | 0.540 | 0.443 | 0.070 | 0.930 | 0.687 | 0.000 |
| video | average | 0.398 | 0.298 | 0.031 | 0.969 | 0.251 | 0.000 |
| video+audio | average | 0.419 | 0.324 | 0.021 | 0.979 | 0.301 | 0.000 |
| video+audio | logistic | 0.721 | 0.723 | 0.174 | 0.826 | 0.730 | 0.609 |
| video+audio+sensor | average | 0.464 | 0.376 | 0.010 | 0.990 | 0.420 | 0.000 |
| video+audio+sensor | logistic | 0.742 | 0.742 | 0.146 | 0.854 | 0.765 | 0.609 |
| video+sensor | average | 0.414 | 0.318 | 0.021 | 0.979 | 0.288 | 0.000 |
| video+sensor | logistic | 0.559 | 0.453 | 0.143 | 0.857 | 0.806 | 0.000 |

### Per-class precision / recall / F1

| modality_set | method | class | precision | recall | f1 | support |
|---|---|---|---|---|---|---|
| video | average | normal | 0.347 | 0.969 | 0.511 | 287 |
| video | average | fire_smoke | 0.816 | 0.251 | 0.384 | 319 |
| video | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| audio | average | normal | 0.516 | 0.878 | 0.650 | 287 |
| audio | average | fire_smoke | 0.838 | 0.599 | 0.698 | 319 |
| audio | average | glass_break | 0.870 | 0.544 | 0.669 | 294 |
| sensor | average | normal | 0.419 | 0.930 | 0.578 | 287 |
| sensor | average | fire_smoke | 0.833 | 0.687 | 0.753 | 319 |
| sensor | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| video+audio | average | normal | 0.353 | 0.979 | 0.518 | 287 |
| video+audio | average | fire_smoke | 0.932 | 0.301 | 0.455 | 319 |
| video+audio | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| video+audio | logistic | normal | 0.582 | 0.826 | 0.683 | 287 |
| video+audio | logistic | fire_smoke | 0.806 | 0.730 | 0.766 | 319 |
| video+audio | logistic | glass_break | 0.877 | 0.609 | 0.719 | 294 |
| video+sensor | average | normal | 0.352 | 0.979 | 0.518 | 287 |
| video+sensor | average | fire_smoke | 0.902 | 0.288 | 0.437 | 319 |
| video+sensor | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| video+sensor | logistic | normal | 0.443 | 0.857 | 0.584 | 287 |
| video+sensor | logistic | fire_smoke | 0.745 | 0.806 | 0.774 | 319 |
| video+sensor | logistic | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| audio+sensor | average | normal | 0.403 | 0.955 | 0.567 | 287 |
| audio+sensor | average | fire_smoke | 0.855 | 0.589 | 0.698 | 319 |
| audio+sensor | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| audio+sensor | logistic | normal | 0.647 | 0.805 | 0.717 | 287 |
| audio+sensor | logistic | fire_smoke | 0.792 | 0.837 | 0.814 | 319 |
| audio+sensor | logistic | glass_break | 0.874 | 0.612 | 0.720 | 294 |
| video+audio+sensor | average | normal | 0.373 | 0.990 | 0.541 | 287 |
| video+audio+sensor | average | fire_smoke | 0.971 | 0.420 | 0.586 | 319 |
| video+audio+sensor | average | glass_break | 0.000 | 0.000 | 0.000 | 294 |
| video+audio+sensor | logistic | normal | 0.605 | 0.854 | 0.708 | 287 |
| video+audio+sensor | logistic | fire_smoke | 0.833 | 0.765 | 0.797 | 319 |
| video+audio+sensor | logistic | glass_break | 0.886 | 0.609 | 0.722 | 294 |

### Fire-vs-rest ROC / PR

| model | roc_auc | average_precision |
|---|---|---|
| video_only | 0.706 | 0.595 |
| audio_only | 0.823 | 0.782 |
| sensor_only | 0.762 | 0.697 |
| fusion_average | 0.931 | 0.898 |
| fusion_logistic | 0.932 | 0.899 |

### Robustness при заранее заданных уровнях шума

| modality_dropout | false_trigger_rate | method | accuracy | macro_f1 | false_alarm_rate |
|---|---|---|---|---|---|
| 0.000 | 0.000 | average | 0.522 | 0.439 | 0.000 |
| 0.000 | 0.000 | logistic | 0.854 | 0.858 | 0.028 |
| 0.050 | 0.050 | average | 0.503 | 0.416 | 0.003 |
| 0.050 | 0.050 | logistic | 0.803 | 0.805 | 0.114 |
| 0.100 | 0.100 | average | 0.486 | 0.398 | 0.007 |
| 0.100 | 0.100 | logistic | 0.741 | 0.740 | 0.171 |
| 0.200 | 0.200 | average | 0.376 | 0.296 | 0.052 |
| 0.200 | 0.200 | logistic | 0.589 | 0.591 | 0.335 |
| 0.300 | 0.300 | average | 0.352 | 0.236 | 0.035 |
| 0.300 | 0.300 | logistic | 0.457 | 0.431 | 0.808 |

### Сравнение с лучшим измеренным single baseline

Полная LogisticRegression fusion: accuracy=**0.742**, macro-F1=**0.742**, FAR=**0.146**. Лучший по test macro-F1 single в этом запуске: **audio** (0.673). Разность fusion−single: **+0.070** (macro-F1 fusion выше). Это описательное сравнение на одной симуляции, не настройка по test.

### Проверка приложения и главного demo

- Обработано кадров: **12**; alerts: **2**.
- Audio available: **True**; sensors available: **True**.
- H.264/AAC mux error: **None**; output: `E:\OPENCODE\smartHOMEguardian\results\demo_output.mp4`.
- Выбранные модели: audio=**mfcc_svm**, sensors=**random_forest**.

### Ключевые измеренные факты

- **Видео:** выбран `yolov8n` по val mAP50=0.422 (test mAP50=0.400); это ограниченный FAST-бюджет обучения, поэтому детектор слабее идеального.
- **Аудио:** выбран `mfcc_svm` по val macro-F1=0.704; test macro-F1=0.760, recall fire_smoke=0.708, recall glass_break=0.625, FAR=0.100. У CNN recall fire_smoke ниже при более высоком recall normal.
- **Датчики:** выбран `random_forest` по val macro-F1; test macro-F1=0.899, FAR=0.000, recall fire_smoke=0.875. Разрыв val/test и слабый GradientBoosting объясняются хронологическим сдвигом test-блока.
- **Fusion:** LogisticRegression (video+audio+sensor) даёт test macro-F1=0.742 и FAR=0.146; простое среднее — macro-F1=0.376, FAR=0.010. Среднее не может обнаружить glass_break без аудио-сигнала, а logistic fusion повышает macro-F1 ценой более высокого FAR на normal-сценариях.
- **Baseline:** лучший single по test macro-F1 — `audio` (0.673); fusion−single=+0.070 (описательно для этой симуляции, не подбор по test).
- **Fire-vs-rest ROC/PR:** fusion_logistic AUC=0.932, AP=0.899 против video_only AUC=0.706.
- **Robustness:** у logistic fusion при росте шума 0.00→0.30 macro-F1 падает 0.858→0.431, FAR растёт 0.028→0.808.
- **Demo:** NORMAL→WARNING @ 5.0s, WARNING→CRITICAL @ 8.0s; звуки: critical, warning; H.264/AAC mux_error=None; файл `demo_output.mp4`, скриншот `app_screenshot.png`.

### Файлы для слайдов

`dataset_class_counts.png`, `video_model_comparison.png`, `video_examples.png`, `audio_model_comparison.png`, `sensor_model_comparison.png`, `confusion_*.png`, `fire_roc_pr.png`, `robustness.png`, `fusion_false_alarm_examples.png`, `app_screenshot.png`. Все они создаются из фактических данных/моделей текущего запуска.
<!-- AUTO_RESULTS_END -->

## Ограничения, риски и приватность

- Пар, кипячение, туман, закат, пыль и слабое освещение могут имитировать огонь; ТВ/музыка/будильник — пожарный звук; удары — стекло.
- Датчики не распознают `glass_break`, видео тоже; эта опасность зависит от аудио и микрофона.
- Возможен domain shift на новых камерах, микрофонах, помещениях и других IoT-моделях. Detection confidence — probability-like score, не идеальная калибровка.
- Хронологические sensor splits уменьшают leakage, но выявляют временной сдвиг распределения. Синтетические fusion-сценарии не заменяют совместные инцидентные записи.
- Камеры и микрофоны чувствительны: inference локальный, внешние AI API не вызываются. При внедрении нужны согласие, шифрование, контроль доступа, минимальное хранение и политика удаления.
- Система не заменяет сертифицированную сигнализацию и экстренные службы. Низкая ложная тревожность не должна достигаться ценой пропущенного пожара.

## Соответствие требованиям курса

| Требование | Где выполнено |
|---|---|
| Реальная проблема, 3 независимых входа | `src/video.py`, `src/audio.py`, `src/sensors.py`, `src/pipeline.py` |
| Не-speech audio, локально, без Whisper/API | ESC-50 MFCC/log-mel, локальные веса |
| ≥2 AI-метода | YOLO object detection, CNN/SVM audio, RF/GB tabular |
| Собственное обучение | `01_video_fire_smoke.ipynb`, оба YOLOv8 fine-tune |
| ≥2 модели/конфигурации на модальность | Ноутбуки 01 и 02, `*_model_comparison.csv` |
| Late fusion | `src/fusion.py`: average + LogisticRegression |
| Baselines и pairwise ablations | Ноутбук 03, `fusion_comparison.csv` |
| Accuracy, macro-F1, per-class P/R, confusion, FAR | `fusion_per_class_metrics.csv`, `confusion_*.png` |
| Fire-vs-rest ROC/PR | `fire_roc_pr.png`, `fire_roc_pr_metrics.csv` |
| Robustness при разных шумах | `robustness.png`, `robustness.csv` |
| Held-out test и external_test | Ноутбуки 00/03, assertions split isolation |
| Streamlit, звук, replay | `app.py`, `src/pipeline.py`, ноутбук 04 |
| Ошибки, ограничения, риски | `video_errors.csv`, `audio_errors.csv`, `fusion_errors.csv`, REPORT |
| Аудитория и бизнес | README/REPORT, вкладка About |
| Реальные результаты для слайдов | `results/*.csv`, `*.json`, `*.png` |

## Вклад команды (заполнить)

| Участник | Вклад |
|---|---|
| Участник 1 | TODO: данные, video, обучение |
| Участник 2 | TODO: audio/sensors, fusion, метрики |
| Участник 3 | TODO: UI, демо, документация, презентация |
