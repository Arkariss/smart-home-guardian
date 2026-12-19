"""Thin Streamlit interface; all model and video logic lives in src/pipeline.py."""
from __future__ import annotations

import base64
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.pipeline import GuardianPipeline
from src.utils import ASSETS_DIR, DATA_DIR, DEMO_DIR, RESULTS_DIR, ensure_dirs

st.set_page_config(page_title="Smart Home Guardian", page_icon="🏠", layout="wide")
ensure_dirs()
st.title("Smart Home Guardian")
st.caption("Локальная мультимодальная система: видео + неязыковой звук + IoT-датчики")


@st.cache_resource(show_spinner=False)
def load_pipeline():
    return GuardianPipeline()


@st.cache_data(show_spinner=False)
def demo_audio_clips() -> list[dict]:
    path = DATA_DIR / "processed" / "esc50" / "test.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    rank = {"siren": 0, "crackling_fire": 1, "glass_breaking": 2, "clock_alarm": 3}
    frame["_rank"] = frame["category"].map(rank).fillna(4)
    frame = frame.sort_values(["_rank", "category", "sample_id"])
    return frame[["path", "category", "sample_id", "true_label"]].to_dict("records")


def save_upload(upload, suffix: str | None = None) -> str | None:
    if upload is None:
        return None
    destination = DATA_DIR / "uploads" / Path(upload.name).name
    if suffix and destination.suffix.lower() != suffix:
        destination = destination.with_suffix(suffix)
    destination.write_bytes(upload.getbuffer())
    return str(destination)


def play_sound(kind: str = "critical") -> None:
    path = ASSETS_DIR / ("alert.wav" if kind == "critical" else "warning.wav")
    if not path.exists():
        st.warning("Звуковые файлы ещё не созданы. Запустите ноутбук 04.")
        return
    encoded = base64.b64encode(path.read_bytes()).decode()
    # Unique attribute forces the iframe to reload, so the same alert plays again.
    nonce = time.time_ns()
    try:
        components.html(
            f'<audio autoplay data-nonce="{nonce}">'
            f'<source src="data:audio/wav;base64,{encoded}" type="audio/wav"></audio>',
            height=0,
        )
    except Exception:
        st.audio(path.read_bytes(), format="audio/wav", autoplay=True)


def banner(state: str, event: str = "normal") -> str:
    colors = {"NORMAL": "#188038", "WARNING": "#d97706", "CRITICAL": "#b91c1c"}
    return (f'<div style="background:{colors.get(state, "#444")};color:white;padding:22px;'
            f'border-radius:10px;text-align:center;font-size:32px;font-weight:700">'
            f'{state}<span style="font-size:18px;font-weight:400"> · {event}</span></div>')


with st.sidebar:
    st.header("Источники")
    mode = st.radio(
        "Режим анализа",
        ["Мультимодально", "Видео", "Аудио", "Датчики"],
        index=0,
        help="Видео/аудио/датчики можно проверить по отдельности или объединить все три сигнала.",
    )

    video_path = None
    audio_path = None
    sensor_path = None

    if mode in ("Мультимодально", "Видео"):
        uploaded_video = st.file_uploader("Видео (mp4/avi/mov)", type=["mp4", "avi", "mov"],
                                          key="video_upload")
        videos = sorted(list(DEMO_DIR.glob("*.mp4")) +
                        [path for path in (DATA_DIR / "external_test").glob("*")
                         if path.suffix.lower() in {".mp4", ".avi", ".mov"}])
        selected_video = st.selectbox("Или видео из demo/external_test", videos,
                                      format_func=lambda path: str(path.relative_to(Path.cwd())),
                                      key="video_demo")
        video_path = save_upload(uploaded_video) if uploaded_video else (
            str(selected_video) if selected_video else None)

    if mode in ("Мультимодально", "Аудио"):
        uploaded_audio = st.file_uploader(
            "Необязательно: отдельное аудио" if mode == "Мультимодально" else "Аудио (wav/mp3/ogg/flac)",
            type=["wav", "mp3", "ogg", "flac"], key="audio_upload")
        audio_path = save_upload(uploaded_audio)
        if mode == "Аудио" and not audio_path:
            clips = demo_audio_clips()
            if clips:
                index = st.selectbox(
                    "Или аудио из ESC-50 test", range(len(clips)),
                    format_func=lambda i: (f"{clips[i]['category']} · {clips[i]['sample_id']} "
                                           f"({clips[i]['true_label']})"),
                    key="audio_demo")
                audio_path = clips[index]["path"]
            else:
                st.info("Загрузите аудиофайл: demo-клипы ESC-50 не найдены.")

    if mode in ("Мультимодально", "Датчики"):
        uploaded_sensors = st.file_uploader(
            "Необязательно: CSV датчиков" if mode == "Мультимодально" else "CSV датчиков (13 каналов)",
            type=["csv"], key="sensor_upload")
        sensor_path = save_upload(uploaded_sensors)
        if mode == "Датчики" and not sensor_path:
            sensor_path = str(RESULTS_DIR / "demo_sensors.csv")
            st.caption("Используется demo-stream из test-датчиков.")

    if mode == "Мультимодально":
        st.caption("Без отдельных файлов используется звук видео и demo-stream датчиков.")
    elif mode == "Видео":
        st.caption("Только видео: детектор ищет огонь/дым. Без подтверждения это WARNING — раннее предупреждение.")
    elif mode == "Аудио":
        st.caption("Только неязыковой звук: огонь/сирена/стекло, без видео.")
    else:
        st.caption("Только CSV: 13 каналов датчика дыма, без видео и аудио.")

    st.header("Решение и скорость")
    video_threshold, audio_threshold, sensor_threshold = 0.45, 0.55, 0.55
    frame_stride, smoothing_window = 3, 5
    if mode in ("Мультимодально", "Видео"):
        video_threshold = st.slider("Порог видео", 0.05, 0.95, 0.45, 0.05)
        frame_stride = st.slider("Frame stride", 1, 10, 3)
    if mode in ("Мультимодально", "Аудио"):
        audio_threshold = st.slider("Порог аудио", 0.05, 0.95, 0.55, 0.05)
    if mode in ("Мультимодально", "Датчики"):
        sensor_threshold = st.slider("Порог датчиков", 0.05, 0.95, 0.55, 0.05)
        smoothing_window = st.slider("Окно сглаживания", 1, 15, 5)
    elif mode == "Видео":
        smoothing_window = st.slider("Окно сглаживания", 1, 15, 5)

    sound_on = st.toggle("Sound on", value=True)
    start = st.button("▶ Start", type="primary", use_container_width=True)
    stop = st.button("■ Stop", use_container_width=True)
    test_sound = st.button("🔊 Test alert sound", use_container_width=True)
    st.info("Браузер блокирует autoplay до действия пользователя. Нажмите Test alert sound; Start также служит разблокировкой.")

if "running" not in st.session_state:
    st.session_state.running = False
if stop:
    st.session_state.running = False
if test_sound:
    play_sound("critical")

live_tab, results_tab, about_tab = st.tabs(["Live demo", "Model results", "About"])
with live_tab:
    original_spot = st.empty()
    banner_spot = st.empty()
    banner_spot.markdown(banner("NORMAL"), unsafe_allow_html=True)
    video_spot = st.empty()
    metrics_spot = st.empty()
    chart_spot = st.empty()
    progress_spot = st.progress(0.0)
    log_spot = st.empty()
    sound_spot = st.empty()
    output_spot = st.empty()

    if start:
        if mode in ("Мультимодально", "Видео") and not video_path:
            st.error("Загрузите видео или создайте demo/demo_fire.mp4 в ноутбуке 04.")
        elif mode == "Аудио" and not audio_path:
            st.error("Загрузите аудиофайл или выберите demo-клип ESC-50.")
        elif mode == "Датчики" and not sensor_path:
            st.error("Загрузите CSV датчиков.")
        else:
            st.session_state.running = True
            history = []
            update_counter = 0

            with original_spot.container():
                if mode == "Аудио" and audio_path:
                    st.caption("Оригинальный звук файла — играет параллельно с анализом")
                    st.audio(audio_path, autoplay=True)
                elif mode in ("Мультимодально", "Видео") and video_path:
                    if mode == "Мультимодально" and audio_path:
                        st.caption("Оригинальное аудио — играет параллельно с анализом")
                        st.audio(audio_path, autoplay=True)
                    else:
                        st.caption("Оригинальное видео со звуком — играет параллельно с анализом")
                        st.video(video_path, autoplay=True)

            try:
                pipeline = load_pipeline()

                def show_result(result):
                    global update_counter
                    update_counter += 1
                    banner_spot.markdown(banner(result["state"], result["event"]),
                                         unsafe_allow_html=True)
                    if result.get("frame_rgb") is not None:
                        video_spot.image(result["frame_rgb"], channels="RGB",
                                         use_container_width=True)
                    elif mode == "Аудио":
                        video_spot.caption(f"Аудио · {result['timestamp']:.1f} с")
                    else:
                        video_spot.caption(f"CSV · {result['timestamp']:.1f} с")
                    progress_spot.progress(result["progress"])
                    with metrics_spot.container():
                        audio = result.get("audio_probabilities")
                        sensor = result.get("sensor_probabilities")
                        video = result.get("video_probabilities")
                        if mode == "Аудио":
                            columns = st.columns(4)
                            columns[0].metric("Audio fire", f"{audio[1]:.2f}")
                            columns[1].metric("Audio glass", f"{audio[2]:.2f}")
                            columns[2].metric("Fused score", f"{result['fused_probabilities'][1]:.2f}")
                            columns[3].metric("Alerts", result["alert_count"])
                        elif mode == "Датчики":
                            columns = st.columns(3)
                            columns[0].metric("Sensor fire", f"{sensor[1]:.2f}")
                            columns[1].metric("Fused score", f"{result['fused_probabilities'][1]:.2f}")
                            columns[2].metric("Alerts", result["alert_count"])
                        elif mode == "Видео":
                            columns = st.columns(3)
                            columns[0].metric("Video fire", f"{video[1]:.2f}")
                            columns[1].metric("Fused score", f"{result['fused_probabilities'][1]:.2f}")
                            columns[2].metric("Alerts", result["alert_count"])
                        else:
                            columns = st.columns(5)
                            columns[0].metric("Video fire", f"{video[1]:.2f}")
                            columns[1].metric("Audio fire", "no data" if audio is None else f"{audio[1]:.2f}")
                            columns[2].metric("Sensor fire", "no data" if sensor is None else f"{sensor[1]:.2f}")
                            columns[3].metric("Fused score", f"{result['fused_probabilities'][1]:.2f}")
                            columns[4].metric("Alerts", result["alert_count"])
                    history.append({
                        "time": round(result["timestamp"], 2),
                        "video": np.nan if video is None else float(video[1]),
                        "audio": np.nan if audio is None else float(audio[1]),
                        "sensor": np.nan if sensor is None else float(sensor[1]),
                        "fused": float(result["fused_probabilities"][1]),
                    })
                    if update_counter % 5 == 0 or result["sound"]:
                        chart = pd.DataFrame(history).set_index("time")
                        if mode == "Аудио":
                            chart = chart[["audio", "fused"]]
                        elif mode == "Датчики":
                            chart = chart[["sensor", "fused"]]
                        elif mode == "Видео":
                            chart = chart[["video", "fused"]]
                        chart_spot.line_chart(chart)
                    if result["events"]:
                        log_spot.dataframe(pd.DataFrame(result["events"]), use_container_width=True)
                    if result["sound"] and sound_on:
                        with sound_spot:
                            play_sound(result["sound"])

                if mode == "Аудио":
                    summary = pipeline.run_audio(
                        audio_path=audio_path, audio_threshold=audio_threshold,
                        realtime=True, on_result=show_result,
                        should_stop=lambda: not st.session_state.running,
                    )
                elif mode == "Датчики":
                    summary = pipeline.run_sensors(
                        sensor_csv=sensor_path, sensor_threshold=sensor_threshold,
                        smoothing_window=smoothing_window, max_points=600,
                        realtime=False, on_result=show_result,
                        should_stop=lambda: not st.session_state.running,
                    )
                else:
                    summary = pipeline.run_video(
                        video_path=video_path,
                        audio_path=audio_path if mode == "Мультимодально" else None,
                        sensor_csv=sensor_path if mode == "Мультимодально" else None,
                        video_threshold=video_threshold, audio_threshold=audio_threshold,
                        sensor_threshold=sensor_threshold, frame_stride=frame_stride,
                        smoothing_window=smoothing_window, realtime=True,
                        on_result=show_result,
                        should_stop=lambda: not st.session_state.running,
                        extract_audio=True,
                        use_demo_sensors=(mode == "Мультимодально"),
                        use_audio_for_fusion=(mode == "Мультимодально"),
                    )
                st.session_state.running = False
                with output_spot.container():
                    if summary.get("mux_error"):
                        st.warning("H.264 mux fallback: " + summary["mux_error"])
                    if mode == "Аудио":
                        st.success(f"Готово: {summary['windows_processed']} окон, "
                                   f"alerts={summary['alert_count']}")
                        st.audio(summary["output_path"])
                        st.download_button(
                            "Скачать audio с алертами",
                            Path(summary["output_path"]).read_bytes(),
                            file_name="audio_alerts.wav", mime="audio/wav")
                    elif mode == "Датчики":
                        st.success(f"Готово: {summary['rows_processed']} строк, "
                                   f"alerts={summary['alert_count']}")
                        if summary["events"]:
                            st.dataframe(pd.DataFrame(summary["events"]), use_container_width=True)
                            st.download_button(
                                "Скачать события CSV",
                                pd.DataFrame(summary["events"]).to_csv(index=False).encode("utf-8"),
                                file_name="sensor_events.csv", mime="text/csv")
                    else:
                        st.success(f"Готово: {summary['frames_processed']} кадров, "
                                   f"alerts={summary['alert_count']}")
                        st.video(summary["output_path"])
                        st.download_button(
                            "Скачать annotated mp4",
                            Path(summary["output_path"]).read_bytes(),
                            file_name="demo_output.mp4", mime="video/mp4")
                        if mode == "Мультимодально" and not summary["audio_available"]:
                            st.info("Аудио: no data — fusion использовал доступные модальности.")
            except Exception as error:
                st.session_state.running = False
                st.error(f"Inference stopped gracefully: {error}")
    elif mode == "Аудио" and audio_path:
        st.caption("Оригинальное аудио")
        st.audio(audio_path)
    elif mode == "Датчики" and sensor_path and Path(sensor_path).exists():
        st.caption(f"CSV: {Path(sensor_path).name}")
        st.dataframe(pd.read_csv(sensor_path).head(50), use_container_width=True)
    elif mode in ("Мультимодально", "Видео") and video_path:
        st.video(video_path)
    else:
        st.warning("Нет источника. Загрузите файл или запустите 04_app_launcher.ipynb.")

with results_tab:
    st.subheader("Измеренные результаты")
    tables = [
        ("Video: YOLOv8n vs YOLOv8s", "video_model_comparison.csv"),
        ("Audio: SVM vs CNN", "audio_model_comparison.csv"),
        ("Sensors: RandomForest vs GradientBoosting", "sensor_model_comparison.csv"),
        ("Fusion, baselines and pairwise ablations", "fusion_comparison.csv"),
        ("Per-class precision / recall / F1", "fusion_per_class_metrics.csv"),
        ("Fire ROC / PR", "fire_roc_pr_metrics.csv"),
        ("Robustness", "robustness.csv"),
    ]
    for title, filename in tables:
        path = RESULTS_DIR / filename
        if path.exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(path), use_container_width=True)
    figures = sorted(RESULTS_DIR.glob("*.png"))
    if figures:
        selected_figure = st.selectbox("Figure", figures, format_func=lambda path: path.name)
        st.image(str(selected_figure), use_container_width=True)
    else:
        st.info("Запустите ноутбуки 01–03: сюда будут загружены реальные таблицы и рисунки results/.")

with about_tab:
    st.markdown("""
### Проблема и аудитория
Система предупреждает о дыме/огне и разбитии стекла, снижая ложные тревоги за счёт независимых подтверждений. Аудитория: жильцы многоквартирных домов, семьи с детьми и пожилыми людьми, арендодатели, небольшие офисы и интеграторы умного дома.

### Бизнес-модель (ценовые значения — предположения)
B2C: бесплатный локальный базовый режим; подписка на расширенную аналитику и уведомления — **предположение: 300–600 ₽/мес.** B2B: лицензия для интеграторов и жилых комплексов; установка и поддержка оплачиваются отдельно. Камеры и существующие IoT-датчики не входят в предполагаемую цену.

### Честные ограничения
- D-Fire, ESC-50 и IoT-строки не записаны синхронно: fusion оценивается на **документированных симулированных сценариях**, а не на реальных совместных инцидентах.
- Дым похож на пар, туман и пыль; сирена на видео/ТВ и громкая кухонная готовка могут вызвать ложные тревоги. Стекло распознаёт только звук.
- Возможны domain shift, плохое освещение, нестандартные микрофоны и датчики. Детектор не заменяет сертифицированную сигнализацию.
- Камеры создают риски приватности: inference локальный, внешние AI API не используются; при реальном внедрении нужны согласие, контроль доступа и политика хранения.
""")
