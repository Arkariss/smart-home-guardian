# Smart Home Guardian — отчёт о курсовом проекте

## 1. Постановка задачи

Цель — локально обнаруживать домашние опасности `fire_smoke` и `glass_break`, сохраняя раннее предупреждение и исследуя снижение ложных тревог за счёт трёх независимых модальностей. Видео отвечает за smoke/fire object detection; неязыковой звук — за сирену, треск огня, будильник, стекло и бытовой фон; табличные IoT-показания — за состояние smoke detector. Внешние AI API и speech-to-text не применяются.

Практический сценарий: дым на видео обязан вызвать WARNING и звук без ожидания других модальностей. Подтверждение аудио/датчиком повышает тревогу до CRITICAL. Это уменьшает задержку, а pairwise ablations показывают, действительно ли дополнительные сигналы полезны.

## 2. Аудитория и бизнес-модель

Аудитория: частные жильцы, семьи с пожилыми людьми, арендодатели, небольшие офисы, жилые комплексы и интеграторы. Возможна B2C-подписка (**предположение: 300–600 ₽/мес.**) и B2B-лицензия/интеграция. Цены являются допущениями, оборудование не включено. Коммерческий запуск требует замены некоммерческого ESC-50 и проверки прав на остальные данные.

## 3. Данные и честное разбиение

- **D-Fire** — YOLO smoke/fire, включая негативные кадры. Используется фиксированное подмножество 3000 train / 500 val / 500 test из официальных папок Kaggle-репака, указанного в репозитории авторов. Пути между split проверены на отсутствие пересечений. CC0 с оговорками для сторонних исходников.
- **ESC-50** — 14 категорий: fire_smoke=`crackling_fire/siren/clock_alarm`, glass_break=`glass_breaking`, normal=10 бытовых категорий. Только folds 1–3/4/5. CC BY-NC 3.0.
- **Smoke Detection IoT** — 62 630 строк; UTC сортировка и непрерывные 60/20/20 блоки, случайного перемешивания нет. Фактический глобальный validation-блок оказался одноклассовым, поэтому используется документированный fallback: непрерывные 60/20/20 блоки внутри каждого класса. Это обеспечивает обе метки во всех split и корректную macro-F1 без настройки границ ради результата. `Fire Alarm`: 0=normal, 1=fire. Лицензия явно не указана.

Test не участвует в обучении, ранней остановке, выборе модели, meta-training или подборе noise knobs. Для D-Fire лучший вариант выбирается по val mAP50, для audio/sensors — по val macro-F1. Дополнительная папка `data/external_test/` необязательна; пустой случай обрабатывается без ошибки. Собственные данные без меток не превращаются в выдуманные accuracy.

## 4. Методы

### 4.1 Видео
Fine-tuning предобученных YOLOv8n и YOLOv8s с одинаковыми данными/эпохами/image size. Метрики детекции: mAP50, mAP50-95, precision, recall. Для fusion максимальная confidence smoke/fire превращается в probability-like score; `p_glass_break=0`, `p_normal=1-p_fire_smoke`. Такой score не считается идеально откалиброванным.

### 4.2 Аудио
Двухсекундные окна, 22 050 Hz. Первая модель — 40 MFCC со средним и стандартным отклонением + RBF SVM. Вторая — log-mel 64 и небольшая трёхблочная CNN. Лучший CNN checkpoint выбирается по val macro-F1. Sliding inference использует такое же двухсекундное окно.

### 4.3 Датчики
RandomForest и GradientBoosting с median imputation и балансировкой вклада классов. Датчики имеют бинарную цель и не могут обнаружить стекло: `p_glass_break=0`.

### 4.4 Late fusion
Каждая модальность даёт вектор `[normal, fire_smoke, glass_break]`. Методы: простое среднее и LogisticRegression по конкатенированным девяти значениям. Мета-классификатор обучается **только на validation-сценариях**. Приложение использует обученную полную fusion, а при отсутствии модальности — среднее доступных векторов.

## 5. Симуляция fusion-сценариев

D-Fire, ESC-50 и IoT не записаны одновременно. Поэтому истинный класс сценария выбирается равновероятно, после чего реальный frame/audio/sensor row извлекается из соответствующего классового пула **одного split**. Train/val/test-пулы не смешиваются. Для glass-break video/sensor обязательно normal. Выбор bootstrap с повторениями не создаёт новые измерения.

`modality_dropout` заменяет модальность normal-образцом; `false_trigger_rate` — wrong-class образцом, моделируя пар, ТВ и прочие помехи. Значения заданы заранее в ноутбуке 00 и не настраиваются по test. Robustness измеряется на нескольких заранее объявленных уровнях; для каждого LogisticRegression заново обучается на val с тем же уровнем шума.

**Это симулированная оценка на независимых наборах, а не испытание синхронных реальных инцидентов.** Выводы переносятся на практику только с этой оговоркой.

## 6. Метрики и протокол

- Accuracy — доля верных решений.
- Macro-F1 — невзвешенное среднее F1 трёх классов, поэтому ошибки glass-break не скрываются большим normal-классом.
- Per-class precision/recall/F1 — по каждому итоговому классу; confusion matrices визуализируют направления ошибок.
- False-alarm rate (FAR) — `P(predicted != normal | true normal)`, то есть любой опасный класс на normal-сценарии.
- ROC-AUC и PR Average Precision — для бинарной задачи `fire_smoke` против остальных классов по непрерывному fire score.
- Single-modality baselines: video/audio/sensor. Pairwise ablations: video+audio, video+sensor, audio+sensor. Полная fusion сравнивается двумя методами.

## 7. Измеренные результаты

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

## 8. Анализ ошибок

`video_errors.csv` отделяет normal→fire false positives и fire→normal false negatives; ожидаемые причины, которые проверяются на конкретных путях изображений: пар, облака/туман, закат, мелкий дым и слабое освещение. `audio_errors.csv` сохраняет ESC-50 category и предсказание для выявления смешения сирены/будильника, треска и ударов. `fusion_errors.csv` содержит исходные sample IDs/paths и corruption flags, а `fusion_error_summary.csv` агрегирует пары true/predicted.

При разборе важно не перепутать ошибку базовой модели с намеренным false trigger симулятора. `fusion_error_corruptions.csv` показывает эти факторы отдельно. Отсутствие ошибок на конкретном test не означает их отсутствие в реальном доме.

## 9. Ограничения и риски

1. **Симуляция fusion:** независимые образцы не воспроизводят временные и причинные зависимости реального инцидента.
2. **Domain shift:** новые камеры, микрофоны, комнаты, сезон и другие датчики меняют распределение.
3. **Ложные срабатывания:** пар/готовка/туман/закат на видео, ТВ/бытовые удары в аудио, отклонения IoT.
4. **Пропуск опасности:** мелкий дым, плохой микрофон или неисправный датчик; излишнее подавление тревог опаснее, чем раздражающий false alarm.
5. **Ограничение классов:** glass-break не имеет самостоятельного video/sensor сигнала. Класс не является полноценной системой обнаружения проникновения.
6. **Приватность:** локальный inference снижает передачу данных, но хранение видео всё равно требует согласия, контроля доступа, шифрования и удаления.
7. **Безопасность:** прототип не сертифицирован и не заменяет пожарную сигнализацию/экстренные службы.
8. **Лицензии:** ESC-50 некоммерческий, права на sensor dataset и часть D-Fire исходников требуют проверки.

## 10. Воспроизводимость и проверки

Зафиксированы seed и версии в `requirements.txt`. Ноутбуки используют общий `src/`, без копирования inference между UI и оценкой. Проверки включают disjoint D-Fire paths, официальные ESC folds, монотонность sensor UTC blocks, наличие моделей, полный pipeline на demo без UI, существование H.264 output и срабатывание alert в главном demo. `streamlit run app.py` проверяется отдельно; лог сохраняется в `results/streamlit.log`.

Полный режим включается `SMART_FAST_MODE=0`; FAST_MODE предназначен для сквозной проверки и не маскируется под полное обучение. В этом прогоне FAST_MODE=True: 800/200/200 изображений D-Fire, 8 эпох YOLO при 416 px, 8 эпох аудио-CNN; обучение шло на NVIDIA RTX 3050 Laptop GPU (CUDA доступна). Демо-кадры выбраны из held-out test по confidence видео-детектора только для иллюстрации перехода WARNING→CRITICAL и не участвуют в обучении/метриках. Все графики и таблицы для презентации находятся в `results/`, скриншот приложения — `results/app_screenshot.png`.

## 11. Вклад команды

- Участник 1 — TODO: данные и видео.
- Участник 2 — TODO: аудио, датчики и fusion.
- Участник 3 — TODO: Streamlit, демо, документация и презентация.
