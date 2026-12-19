"""UI-independent multimodal inference and reproducible demo generation."""
from __future__ import annotations

import shutil
import subprocess
import time
import wave
from collections import deque
from pathlib import Path

import cv2
import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from .audio import AudioPredictor, SAMPLE_RATE
from .sensors import SensorPredictor
from .utils import (ASSETS_DIR, CLASSES, DATA_DIR, DEMO_DIR, MODELS_DIR, RESULTS_DIR,
                    ensure_dirs, generate_alert_sounds, get_ffmpeg, load_json, save_json)
from .video import VideoPredictor


class SensorStream:
    """Timestamp-aligned sensor lookup with elapsed seconds or a demo time_sec column."""

    def __init__(self, csv_path: str | Path, features: list[str]):
        self.frame = pd.read_csv(csv_path)
        missing = set(features) - set(self.frame.columns)
        if missing:
            raise ValueError(f"Sensor CSV is missing columns: {sorted(missing)}")
        if "time_sec" in self.frame:
            self.times = pd.to_numeric(self.frame["time_sec"], errors="coerce").to_numpy(dtype=float)
        elif "UTC" in self.frame:
            utc = pd.to_numeric(self.frame["UTC"], errors="coerce").to_numpy(dtype=float)
            self.times = utc - np.nanmin(utc)
        else:
            self.times = np.arange(len(self.frame), dtype=float)
        order = np.argsort(self.times)
        self.times = self.times[order]
        self.frame = self.frame.iloc[order].reset_index(drop=True)
        self.features = features

    def at(self, timestamp: float) -> dict | None:
        if not len(self.frame):
            return None
        index = int(np.searchsorted(self.times, timestamp, side="right") - 1)
        index = max(0, min(index, len(self.frame) - 1))
        return self.frame.iloc[index][self.features].to_dict()


def _extract_video_audio(video_path: Path, workspace: Path) -> tuple[np.ndarray | None, str | None]:
    """Return the video's mono audio, or (None, reason) when no track is readable."""
    wav_path = workspace / "input_audio.wav"
    command = [get_ffmpeg(), "-y", "-i", str(video_path), "-vn", "-ac", "1",
               "-ar", str(SAMPLE_RATE), str(wav_path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode or not wav_path.exists() or wav_path.stat().st_size < 100:
        return None, "no readable audio track"
    try:
        audio, _ = sf.read(wav_path, dtype="float32")
    except Exception as error:
        return None, f"audio decode failed: {error}"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not len(audio):
        return None, "empty audio track"
    return audio, None


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    if rate != 44100:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=44100)
    return audio


def _alert_sound(state: str, state_changed: bool, timestamp: float,
                 last_sound_time: float, repeat_critical: bool = True) -> str | None:
    """Return the alert to play, repeating the siren while CRITICAL persists."""
    if state == "CRITICAL" and (state_changed or
                                (repeat_critical and timestamp - last_sound_time >= 2.0)):
        return "critical"
    if state == "WARNING" and state_changed and timestamp - last_sound_time >= 3.0:
        return "warning"
    return None


def _mix_soundtrack(original_audio: np.ndarray | None, original_rate: int,
                    sound_events: list[dict], duration: float,
                    sample_rate: int = 44100, original_gain: float = 0.75) -> np.ndarray:
    """Mix the source audio with generated alert tones, then normalise peaks."""
    total = max(1, int(duration * sample_rate))
    soundtrack = np.zeros(total, dtype=np.float32)
    if original_audio is not None and len(original_audio):
        original = np.asarray(original_audio, dtype=np.float32).reshape(-1)
        if original_rate != sample_rate:
            original = librosa.resample(original, orig_sr=original_rate, target_sr=sample_rate)
        length = min(total, len(original))
        soundtrack[:length] = original[:length] * original_gain
    for event in sound_events:
        source = ASSETS_DIR / ("alert.wav" if event["sound"] == "critical" else "warning.wav")
        tone = _read_wav(source)
        start = int(event["timestamp"] * sample_rate)
        if start >= total:
            continue
        end = min(total, start + len(tone))
        if end > start:
            soundtrack[start:end] += tone[:end - start]
    peak = float(np.max(np.abs(soundtrack))) if soundtrack.size else 0.0
    if peak > 0.98:
        soundtrack *= 0.98 / peak
    return np.clip(soundtrack, -0.98, 0.98)


def mux_annotated_video(raw_video: Path, output_path: Path, sound_events: list[dict],
                        duration: float, original_audio: np.ndarray | None = None,
                        original_rate: int = SAMPLE_RATE) -> None:
    """Encode H.264 and mux the source audio plus warning/siren sounds."""
    sample_rate = 44100
    soundtrack = _mix_soundtrack(original_audio, original_rate, sound_events, duration)
    audio_path = raw_video.with_suffix(".alerts.wav")
    sf.write(audio_path, soundtrack, sample_rate)
    command = [get_ffmpeg(), "-y", "-i", str(raw_video), "-i", str(audio_path),
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(output_path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"ffmpeg H.264/AAC mux failed: {result.stderr[-1500:]}")


class GuardianPipeline:
    """Loads each model once and runs the same inference with or without Streamlit."""

    def __init__(self, models_dir: str | Path = MODELS_DIR, device: str | int | None = None):
        self.models_dir = Path(models_dir)
        required = ["video_best.pt", "audio_best.json", "sensor_best.json", "fusion_logreg.joblib"]
        missing = [name for name in required if not (self.models_dir / name).exists()]
        if missing:
            raise FileNotFoundError("Missing trained model files: " + ", ".join(missing) +
                                    ". Run notebooks 01–03 first.")
        if device is None:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        video_meta = self.models_dir / "video_best.json"
        video_imgsz = int(load_json(video_meta).get("imgsz", 640)) if video_meta.exists() else 640
        self.video = VideoPredictor(self.models_dir / "video_best.pt", device=device, imgsz=video_imgsz)
        self.audio = AudioPredictor(self.models_dir / "audio_best.json")
        self.sensor = SensorPredictor(self.models_dir / "sensor_best.json")
        self.fusion = joblib.load(self.models_dir / "fusion_logreg.joblib")

    def _fuse(self, video: np.ndarray, audio: np.ndarray | None,
              sensor: np.ndarray | None) -> tuple[np.ndarray, str]:
        available = {"video": video, "audio": audio, "sensor": sensor}
        available = {key: value for key, value in available.items() if value is not None}
        names = list(available)
        matrix = np.stack([available[name] for name in names])
        if set(names) == set(self.fusion["modalities"]):
            features = np.concatenate([available[name] for name in self.fusion["modalities"]])[None]
            model = self.fusion["model"]
            raw = model.predict_proba(features)[0]
            probabilities = np.zeros(3, dtype=float)
            probabilities[np.asarray(model.classes_, dtype=int)] = raw
            return probabilities, "logistic"
        return matrix.mean(axis=0), "average_available"

    def run_video(self, video_path: str | Path, audio_path: str | Path | None = None,
                  sensor_csv: str | Path | None = None,
                  output_path: str | Path = RESULTS_DIR / "demo_output.mp4",
                  video_threshold: float = 0.45, audio_threshold: float = 0.55,
                  sensor_threshold: float = 0.55, frame_stride: int = 3,
                  smoothing_window: int = 5, realtime: bool = False,
                  on_result=None, should_stop=None, max_frames: int | None = None,
                  extract_audio: bool = True, use_demo_sensors: bool = True,
                  use_audio_for_fusion: bool = True) -> dict:
        """Process a video and optionally emit one UI-independent result per processed frame."""
        ensure_dirs()
        generate_alert_sounds()
        video_path = Path(video_path)
        output_path = Path(output_path)
        workspace = output_path.parent / "_run_tmp"
        workspace.mkdir(parents=True, exist_ok=True)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        frame_stride = max(1, int(frame_stride))
        smoothing_window = max(1, int(smoothing_window))

        source_audio, audio_error = (None, None)
        if audio_path:
            try:
                source_audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
            except Exception as error:
                audio_error = f"uploaded audio unreadable: {error}"
        elif extract_audio:
            source_audio, audio_error = _extract_video_audio(video_path, workspace)
        # Video-only mode keeps the original soundtrack in the output but ignores it for fusion.
        audio = source_audio if use_audio_for_fusion else None

        active_sensor_csv = sensor_csv
        if (active_sensor_csv is None and use_demo_sensors and
                (RESULTS_DIR / "demo_sensors.csv").exists()):
            active_sensor_csv = RESULTS_DIR / "demo_sensors.csv"
        sensor_stream, sensor_error = None, None
        if active_sensor_csv:
            try:
                sensor_stream = SensorStream(active_sensor_csv, self.sensor.features)
            except Exception as error:
                sensor_error = str(error)

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"OpenCV cannot read video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Video has invalid dimensions")
        raw_path = workspace / "annotated_raw.mp4"
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1.0, fps / frame_stride), (width, height))
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Cannot create annotated video writer")

        video_history = deque(maxlen=smoothing_window)
        audio_probabilities = None
        last_audio_update = -1e9
        previous_state = "NORMAL"
        last_sound_time = -1e9
        sound_events, events = [], []
        alert_count = 0
        frame_index = 0
        processed = 0
        stopped = False
        started_wall = time.perf_counter()
        last_timestamp = 0.0
        try:
            while True:
                if should_stop and should_stop():
                    stopped = True
                    break
                if max_frames is not None and processed >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = frame_index / fps
                frame_index += 1
                if (frame_index - 1) % frame_stride:
                    continue
                if realtime:
                    delay = timestamp - (time.perf_counter() - started_wall)
                    if delay > 0:
                        time.sleep(delay)
                last_timestamp = timestamp
                prediction = self.video.predict_frame(frame, conf=0.10)
                video_history.append(float(prediction["probabilities"][1]))
                video_fire = float(np.mean(video_history))
                video_probabilities = np.array([1 - video_fire, video_fire, 0.0], dtype=np.float32)

                if audio is not None and timestamp >= 1.0 and timestamp - last_audio_update >= 1.0:
                    end = min(len(audio), int(timestamp * SAMPLE_RATE))
                    start = max(0, end - int(2.0 * SAMPLE_RATE))
                    if end > start and end - start >= SAMPLE_RATE // 2:
                        audio_probabilities = self.audio.predict_array(audio[start:end], SAMPLE_RATE)
                        last_audio_update = timestamp
                sensor_values = sensor_stream.at(timestamp) if sensor_stream else None
                sensor_probabilities = self.sensor.predict_frame(sensor_values) if sensor_values else None
                fused, fusion_method = self._fuse(video_probabilities, audio_probabilities, sensor_probabilities)

                audio_fire = bool(audio_probabilities is not None and audio_probabilities[1] >= audio_threshold)
                audio_glass = bool(audio_probabilities is not None and audio_probabilities[2] >= audio_threshold)
                sensor_fire = bool(sensor_probabilities is not None and sensor_probabilities[1] >= sensor_threshold)
                video_fire_hit = video_fire >= video_threshold
                if video_fire_hit:
                    state = "CRITICAL" if audio_fire or sensor_fire else "WARNING"
                elif audio_glass or (audio_fire and sensor_fire):
                    state = "CRITICAL"
                else:
                    state = "NORMAL"
                event_label = "glass_break" if audio_glass and not video_fire_hit else CLASSES[int(np.argmax(fused))]

                sound = None
                state_changed = state != previous_state
                if state_changed:
                    events.append({"timestamp": round(timestamp, 3), "from": previous_state,
                                   "to": state, "event": event_label,
                                   "fused_fire": round(float(fused[1]), 4)})
                    if state in {"WARNING", "CRITICAL"}:
                        alert_count += 1
                    previous_state = state

                sound = _alert_sound(state, state_changed, timestamp, last_sound_time)
                if sound:
                    sound_events.append({"timestamp": timestamp, "sound": sound})
                    last_sound_time = timestamp

                annotated = prediction["annotated_frame"]
                color = {"NORMAL": (50, 160, 60), "WARNING": (0, 140, 240), "CRITICAL": (35, 35, 210)}[state]
                cv2.rectangle(annotated, (0, 0), (width, min(64, height)), color, -1)
                cv2.putText(annotated, f"{state} | {event_label} | fused fire {fused[1]:.2f}",
                            (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(annotated)
                processed += 1
                if on_result:
                    on_result({
                        "frame_rgb": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        "timestamp": timestamp, "state": state, "event": event_label,
                        "video_probabilities": video_probabilities.copy(),
                        "audio_probabilities": None if audio_probabilities is None else audio_probabilities.copy(),
                        "sensor_probabilities": None if sensor_probabilities is None else sensor_probabilities.copy(),
                        "fused_probabilities": fused.copy(), "fusion_method": fusion_method,
                        "sound": sound, "alert_count": alert_count, "events": list(events),
                        "progress": min(1.0, frame_index / total_frames) if total_frames else 0.0,
                    })
        finally:
            capture.release()
            writer.release()

        if processed == 0:
            raise RuntimeError("No frames were processed; the video may be corrupt")
        duration = last_timestamp + frame_stride / fps
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mux_error = None
        try:
            mux_annotated_video(raw_path, output_path, sound_events, duration,
                                original_audio=source_audio, original_rate=SAMPLE_RATE)
        except Exception as error:
            mux_error = str(error)
            shutil.copy2(raw_path, output_path)
        summary = {"mode": "video", "video": str(video_path), "frames_processed": processed,
                   "duration_seconds": duration, "stopped": stopped, "alert_count": alert_count,
                   "events": events, "sound_events": sound_events, "output_path": str(output_path),
                   "audio_available": audio is not None,
                   "source_audio_available": source_audio is not None, "audio_error": audio_error,
                   "sensor_available": sensor_stream is not None, "sensor_error": sensor_error,
                   "mux_error": mux_error, "selected_audio_model": self.audio.model_type,
                   "selected_sensor_model": self.sensor.model_type}
        save_json(summary, RESULTS_DIR / "last_run_summary.json")
        return summary

    def run_audio(self, audio_path: str | Path, audio_threshold: float = 0.55,
                  step_seconds: float = 0.5, realtime: bool = False,
                  on_result=None, should_stop=None,
                  output_path: str | Path = RESULTS_DIR / "audio_output.wav") -> dict:
        """Classify a standalone audio file in sliding two-second windows."""
        ensure_dirs()
        generate_alert_sounds()
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        if not len(audio):
            raise ValueError("Audio file is empty")
        duration = len(audio) / SAMPLE_RATE
        window = 2.0
        step = max(0.25, float(step_seconds))
        starts = list(np.arange(0.0, max(0.0, duration - window) + 1e-9, step))
        if not starts:
            starts = [0.0]
        if starts[-1] + window < duration - 1e-6:
            starts.append(max(0.0, duration - window))

        previous_state = "NORMAL"
        last_sound_time = -1e9
        sound_events, events = [], []
        alert_count = 0
        processed = 0
        stopped = False
        last_timestamp = 0.0
        started_wall = time.perf_counter()
        for start in starts:
            if should_stop and should_stop():
                stopped = True
                break
            timestamp = min(duration, float(start) + window)
            if realtime:
                delay = timestamp - (time.perf_counter() - started_wall)
                if delay > 0:
                    time.sleep(delay)
            chunk = audio[int(start * SAMPLE_RATE):int((start + window) * SAMPLE_RATE)]
            if not len(chunk):
                break
            probabilities = self.audio.predict_array(chunk, SAMPLE_RATE)
            last_timestamp = timestamp
            audio_fire = bool(probabilities[1] >= audio_threshold)
            audio_glass = bool(probabilities[2] >= audio_threshold)
            state = "CRITICAL" if (audio_fire or audio_glass) else "NORMAL"
            event_label = "glass_break" if audio_glass else ("fire_smoke" if audio_fire else "normal")
            state_changed = state != previous_state
            if state_changed:
                events.append({"timestamp": round(timestamp, 3), "from": previous_state,
                               "to": state, "event": event_label,
                               "fused_fire": round(float(probabilities[1]), 4)})
                if state == "CRITICAL":
                    alert_count += 1
                previous_state = state
            sound = _alert_sound(state, state_changed, timestamp, last_sound_time)
            if sound:
                sound_events.append({"timestamp": timestamp, "sound": sound})
                last_sound_time = timestamp
            processed += 1
            if on_result:
                on_result({
                    "frame_rgb": None, "timestamp": timestamp, "state": state,
                    "event": event_label, "video_probabilities": None,
                    "audio_probabilities": probabilities.copy(),
                    "sensor_probabilities": None,
                    "fused_probabilities": probabilities.copy(), "fusion_method": "audio_only",
                    "sound": sound, "alert_count": alert_count, "events": list(events),
                    "progress": min(1.0, timestamp / duration) if duration else 1.0,
                })

        if processed == 0:
            raise RuntimeError("No audio windows were processed")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mux_error = None
        try:
            soundtrack = _mix_soundtrack(audio, SAMPLE_RATE, sound_events, duration)
            sf.write(output_path, soundtrack, 44100)
        except Exception as error:
            mux_error = str(error)
            shutil.copy2(audio_path, output_path)
        summary = {"mode": "audio", "audio": str(audio_path),
                   "windows_processed": processed, "duration_seconds": duration,
                   "stopped": stopped, "alert_count": alert_count, "events": events,
                   "sound_events": sound_events, "output_path": str(output_path),
                   "audio_available": True, "sensor_available": False,
                   "mux_error": mux_error, "selected_audio_model": self.audio.model_type}
        save_json(summary, RESULTS_DIR / "last_run_summary.json")
        return summary

    def run_sensors(self, sensor_csv: str | Path, sensor_threshold: float = 0.55,
                    smoothing_window: int = 3, max_points: int = 600,
                    realtime: bool = False, on_result=None, should_stop=None) -> dict:
        """Scan a standalone sensor CSV; long recordings are thinned for the UI."""
        ensure_dirs()
        generate_alert_sounds()
        stream = SensorStream(sensor_csv, self.sensor.features)
        total_rows = len(stream.frame)
        if total_rows == 0:
            raise ValueError("Sensor CSV is empty")
        step = max(1, int(np.ceil(total_rows / max(1, max_points))))
        indices = list(range(0, total_rows, step))
        if indices[-1] != total_rows - 1:
            indices.append(total_rows - 1)
        probabilities = self.sensor.predict_many(stream.frame.iloc[indices])
        finite_times = stream.times[np.isfinite(stream.times)]
        base_time = float(finite_times[0]) if len(finite_times) else 0.0
        duration = float(finite_times[-1] - base_time) if len(finite_times) > 1 else 0.0
        repeat_critical = duration <= 300.0

        history = deque(maxlen=max(1, int(smoothing_window)))
        previous_state = "NORMAL"
        last_sound_time = -1e9
        sound_events, events = [], []
        alert_count = 0
        stopped = False
        started_wall = time.perf_counter()
        for position, row_index in enumerate(indices):
            if should_stop and should_stop():
                stopped = True
                break
            raw_time = float(stream.times[row_index])
            timestamp = raw_time - base_time if np.isfinite(raw_time) else float(row_index)
            if realtime:
                delay = timestamp - (time.perf_counter() - started_wall)
                if delay > 0:
                    time.sleep(delay)
            history.append(float(probabilities[position][1]))
            fire = float(np.mean(history))
            sensor_probabilities = np.array([1.0 - fire, fire, 0.0], dtype=np.float32)
            state = "CRITICAL" if fire >= sensor_threshold else "NORMAL"
            event_label = "fire_smoke" if state == "CRITICAL" else "normal"
            state_changed = state != previous_state
            if state_changed:
                events.append({"timestamp": round(timestamp, 3), "from": previous_state,
                               "to": state, "event": event_label,
                               "fused_fire": round(fire, 4)})
                if state == "CRITICAL":
                    alert_count += 1
                previous_state = state
            sound = _alert_sound(state, state_changed, timestamp, last_sound_time,
                                 repeat_critical=repeat_critical)
            if sound:
                sound_events.append({"timestamp": timestamp, "sound": sound})
                last_sound_time = timestamp
            if on_result:
                on_result({
                    "frame_rgb": None, "timestamp": timestamp, "state": state,
                    "event": event_label, "video_probabilities": None,
                    "audio_probabilities": None,
                    "sensor_probabilities": sensor_probabilities.copy(),
                    "fused_probabilities": sensor_probabilities.copy(),
                    "fusion_method": "sensor_only", "sound": sound,
                    "alert_count": alert_count, "events": list(events),
                    "progress": (position + 1) / len(indices),
                })
        summary = {"mode": "sensors", "sensor_csv": str(sensor_csv),
                   "rows_processed": len(indices), "total_rows": total_rows,
                   "duration_seconds": duration, "stopped": stopped,
                   "alert_count": alert_count, "events": events,
                   "sound_events": sound_events, "output_path": None,
                   "audio_available": False, "sensor_available": True,
                   "mux_error": None, "selected_sensor_model": self.sensor.model_type}
        save_json(summary, RESULTS_DIR / "last_run_summary.json")
        return summary


def _letterbox(image: np.ndarray, width: int = 960, height: int = 540) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def _write_demo_sensor_stream() -> None:
    """Always provide a 12-second held-out sensor stream, including for team videos."""
    sensor_test = pd.read_csv(DATA_DIR / "processed" / "sensors" / "test.csv")
    feature_columns = load_json(MODELS_DIR / "sensor_best.json")["features"]
    normal_sensors = sensor_test[sensor_test["true_label"] == "normal"]
    fire_sensors = sensor_test[sensor_test["true_label"] == "fire_smoke"]
    rows = []
    for second in range(12):
        pool = normal_sensors if second < 8 else fire_sensors
        row = pool.iloc[(second * 37) % len(pool)]
        rows.append({"time_sec": second, **{name: row[name] for name in feature_columns}})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "demo_sensors.csv", index=False)


def create_demo_assets(force_dfire: bool = False) -> dict:
    """Create a 12-second simulated demo solely from held-out test samples."""
    ensure_dirs()
    generate_alert_sounds()
    _write_demo_sensor_stream()
    external = sorted(path for path in (DATA_DIR / "external_test").glob("*")
                      if path.suffix.lower() in {".mp4", ".avi", ".mov"})
    destination = DEMO_DIR / "demo_fire.mp4"
    if external and not force_dfire:
        shutil.copy2(external[0], destination)
        return {"video": str(destination), "source": "team external_test video", "simulated": False}

    video_manifest = pd.read_csv(DATA_DIR / "processed" / "dfire" / "test.csv")
    audio_manifest = pd.read_csv(DATA_DIR / "processed" / "esc50" / "test.csv")
    normal_pool = video_manifest[video_manifest["true_label"] == "normal"].head(120)
    fire_pool = video_manifest[video_manifest["true_label"] == "fire_smoke"].head(120)
    if len(normal_pool) < 4 or len(fire_pool) < 4:
        raise ValueError("Not enough held-out D-Fire test images for the demo")
    # Demo frames are illustrative held-out test rows; selection never affects training or metrics.
    demo_note = "first held-out rows (video model unavailable for illustrative selection)"
    if (MODELS_DIR / "video_best.pt").exists():
        import torch
        from .video import VideoPredictor
        meta_path = MODELS_DIR / "video_best.json"
        imgsz = int(load_json(meta_path).get("imgsz", 640)) if meta_path.exists() else 640
        scorer = VideoPredictor(MODELS_DIR / "video_best.pt",
                                device=0 if torch.cuda.is_available() else "cpu", imgsz=imgsz)
        scored = [(record, float(scorer.predict_path(record.image_path, conf=0.10)["fire_score"]))
                  for record in pd.concat([normal_pool, fire_pool]).itertuples(index=False)]
        normal_images = [r for r, _ in sorted([(r, s) for r, s in scored if r.true_label == "normal"],
                                              key=lambda item: item[1])[:4]]
        fire_images = [r for r, _ in sorted([(r, s) for r, s in scored if r.true_label == "fire_smoke"],
                                            key=lambda item: -item[1])[:4]]
        demo_note = "held-out test rows chosen for illustration by video detector score (not used for evaluation/tuning)"
    else:
        normal_images = list(normal_pool.head(4).itertuples(index=False))
        fire_images = list(fire_pool.head(4).itertuples(index=False))
    raw_path = DEMO_DIR / "demo_silent.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (960, 540))
    selected_records = []
    for phase, records, repeats in [("normal_0_4s", normal_images, 5), ("fire_4_12s", fire_images, 10)]:
        for record in records:
            image = cv2.imread(record.image_path)
            if image is None:
                raise ValueError(f"Unreadable demo image: {record.image_path}")
            image = _letterbox(image)
            cv2.putText(image, f"SIMULATED DEMO | held-out D-Fire test | {phase}",
                        (18, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            for _ in range(repeats):
                writer.write(image)
            selected_records.append({"sample_id": record.sample_id, "path": record.image_path, "phase": phase})
    writer.release()

    def audio_part(frame: pd.DataFrame, seconds: int) -> np.ndarray:
        if frame.empty:
            raise ValueError("Not enough ESC-50 test audio for the demo")
        audio, _ = librosa.load(frame.iloc[0]["path"], sr=SAMPLE_RATE, mono=True)
        repeats = int(np.ceil(seconds * SAMPLE_RATE / len(audio)))
        return np.tile(audio, repeats)[:seconds * SAMPLE_RATE]

    normal_audio = audio_manifest[audio_manifest["category"].isin(["rain", "wind", "vacuum_cleaner"])]
    fire_audio = audio_manifest[audio_manifest["category"].isin(["crackling_fire", "siren"])]
    soundtrack = np.concatenate([audio_part(normal_audio, 8), audio_part(fire_audio, 4)])
    soundtrack = 0.6 * soundtrack / (np.max(np.abs(soundtrack)) + 1e-8)
    audio_path = DEMO_DIR / "demo_soundtrack.wav"
    sf.write(audio_path, soundtrack, SAMPLE_RATE)
    command = [get_ffmpeg(), "-y", "-i", str(raw_path), "-i", str(audio_path),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"Demo ffmpeg failed: {result.stderr[-1500:]}")

    metadata = {"video": str(destination), "source": "held-out D-Fire test + ESC-50 test + sensor test",
                "simulated": True, "demo_selection": demo_note,
                "timing": "normal 0–4 s (4 frames ×1 s); video fire 4–12 s (4 frames ×2 s); audio/sensor confirmation 8–12 s",
                "video_samples": selected_records,
                "normal_audio": normal_audio.iloc[0]["path"], "fire_audio": fire_audio.iloc[0]["path"]}
    save_json(metadata, RESULTS_DIR / "demo_metadata.json")
    return metadata
