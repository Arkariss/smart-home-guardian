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
    uploaded_video = st.file_uploader("Видео (mp4/avi/mov)", type=["mp4", "avi", "mov"])
    videos = sorted(list(DEMO_DIR.glob("*.mp4")) +
                    [path for path in (DATA_DIR / "external_test").glob("*")
                     if path.suffix.lower() in {".mp4", ".avi", ".mov"}])
    selected_video = st.selectbox("Или видео из demo/external_test", videos,
                                  format_func=lambda path: str(path.relative_to(Path.cwd())))
    uploaded_audio = st.file_uploader("Необязательно: отдельное аудио", type=["wav", "mp3", "ogg", "flac"])
    uploaded_sensors = st.file_uploader("Необязательно: CSV датчиков", type=["csv"])
    st.caption("Без этих файлов используется звуковая дорожка видео и demo-stream из test-датчиков.")

    st.header("Решение и скорость")
    video_threshold = st.slider("Порог видео", 0.05, 0.95, 0.45, 0.05)
    audio_threshold = st.slider("Порог аудио", 0.05, 0.95, 0.55, 0.05)
    sensor_threshold = st.slider("Порог датчиков", 0.05, 0.95, 0.55, 0.05)
    frame_stride = st.slider("Frame stride", 1, 10, 3)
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

video_path = save_upload(uploaded_video) if uploaded_video else (str(selected_video) if selected_video else None)
audio_path = save_upload(uploaded_audio)
sensor_path = save_upload(uploaded_sensors)

live_tab, results_tab, about_tab = st.tabs(["Live demo", "Model results", "About"])
with live_tab:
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
        if not video_path:
            st.error("Загрузите видео или создайте demo/demo_fire.mp4 в ноутбуке 04.")
        else:
            st.session_state.running = True
            history = []
            update_counter = 0
            try:
                pipeline = load_pipeline()

                def show_result(result):
                    global update_counter
                    update_counter += 1
                    banner_spot.markdown(banner(result["state"], result["event"]), unsafe_allow_html=True)
                    video_spot.image(result["frame_rgb"], channels="RGB", use_container_width=True)
                    progress_spot.progress(result["progress"])
                    with metrics_spot.container():
                        columns = st.columns(5)
                        audio = result["audio_probabilities"]
                        sensor = result["sensor_probabilities"]
                        columns[0].metric("Video fire", f"{result['video_probabilities'][1]:.2f}")
                        columns[1].metric("Audio fire", "no data" if audio is None else f"{audio[1]:.2f}")
                        columns[2].metric("Sensor fire", "no data" if sensor is None else f"{sensor[1]:.2f}")
                        columns[3].metric("Fused score", f"{result['fused_probabilities'][1]:.2f}")
                        columns[4].metric("Alerts", result["alert_count"])
                    history.append({
                        "time": round(result["timestamp"], 2),
                        "video": float(result["video_probabilities"][1]),
                        "audio": np.nan if audio is None else float(audio[1]),
                        "sensor": np.nan if sensor is None else float(sensor[1]),
                        "fused": float(result["fused_probabilities"][1]),
                    })
                    if update_counter % 5 == 0 or result["sound"]:
                        chart_spot.line_chart(pd.DataFrame(history).set_index("time"))
                    if result["events"]:
                        log_spot.dataframe(pd.DataFrame(result["events"]), use_container_width=True)
                    if result["sound"] and sound_on:
                        with sound_spot:
                            play_sound(result["sound"])

                summary = pipeline.run_video(
                    video_path=video_path, audio_path=audio_path, sensor_csv=sensor_path,
                    video_threshold=video_threshold, audio_threshold=audio_threshold,
                    sensor_threshold=sensor_threshold, frame_stride=frame_stride,
                    smoothing_window=smoothing_window, realtime=True, on_result=show_result,
                    should_stop=lambda: not st.session_state.running,
                )
                st.session_state.running = False
                with output_spot.container():
                    if summary["mux_error"]:
                        st.warning("H.264 mux fallback: " + summary["mux_error"])
                    st.success(f"Готово: {summary['frames_processed']} кадров, alerts={summary['alert_count']}")
                    st.video(summary["output_path"])
                    st.download_button("Скачать annotated mp4", Path(summary["output_path"]).read_bytes(),
                                       file_name="demo_output.mp4", mime="video/mp4")
                    if not summary["audio_available"]:
                        st.info("Аудио: no data — fusion использовал доступные модальности.")
            except Exception as error:
                st.session_state.running = False
                st.error(f"Inference stopped gracefully: {error}")
    elif not video_path:
        st.warning("Нет видео. Запустите 04_app_launcher.ipynb для автоматического demo.")
    else:
        st.video(video_path)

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
