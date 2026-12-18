"""Build chart and image assets for the pitch deck and English report.

Inputs are the measured artifacts in results/ and data/processed/. Nothing here
changes any model or evaluation number; all charts read the saved results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fusion import average_probabilities, meta_probabilities  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "presentation" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#101828"
INK2 = "#1D2939"
MUTED = "#667085"
EMBER = "#E8552D"
AMBER = "#F2A33A"
TEAL = "#0E9F8A"
BLUE = "#3B82F6"
SLATE = "#64748B"
LINE = "#D9D3C7"
PAPER = "#F7F4EE"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "Segoe UI",
    "font.size": 10,
    "axes.edgecolor": LINE,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK2,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.titlecolor": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

LABELS = {"normal": "normal", "fire_smoke": "fire / smoke", "glass_break": "glass break"}


def dark_background() -> None:
    """Soft navy mesh with an ember glow, used on dark slides."""
    h, w = 1350, 2400
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 8 + 10 * (x / w) + 3 * (y / h)
    base[..., 1] = 14 + 16 * (x / w) + 4 * (y / h)
    base[..., 2] = 26 + 22 * (x / w) + 8 * (y / h)

    def glow(cx: float, cy: float, rx: float, ry: float, color: tuple[int, int, int], strength: float) -> None:
        d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        a = np.exp(-d * 2.6)[..., None] * strength
        for c in range(3):
            base[..., c] += a[..., 0] * (color[c] - base[..., c])

    glow(w * 0.82, h * 0.62, w * 0.42, h * 0.72, (232, 85, 45), 0.27)
    glow(w * 0.10, h * 0.05, w * 0.55, h * 0.60, (35, 74, 126), 0.42)
    glow(w * 0.55, h * 0.02, w * 0.45, h * 0.45, (14, 159, 138), 0.08)
    # subtle film grain so the gradients do not band in projection
    rng = np.random.default_rng(42)
    base += rng.normal(0, 1.4, base.shape).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    img.save(OUT / "bg_dark.png", optimize=True)


def rounded_image(path: Path, out_path: Path, crop: tuple[int, int, int, int] | None = None,
                  radius: int = 28, scale: float = 1.0) -> None:
    img = Image.open(path).convert("RGB")
    if crop:
        img = img.crop(crop)
    if scale != 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    img = img.convert("RGBA")
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=radius, fill=255)
    img.putalpha(mask)
    img.save(out_path, optimize=True)


def extract_demo_frames() -> None:
    cap = cv2.VideoCapture(str(RESULTS / "demo_output.mp4"))
    if not cap.isOpened():
        raise RuntimeError("Cannot open results/demo_output.mp4")
    picks = {"demo_frame_normal.png": 2, "demo_frame_fire.png": 8}
    frames: dict[int, np.ndarray] = {}
    idx = 0
    while idx <= max(picks.values()):
        ok, frame = cap.read()
        if not ok:
            break
        frames[idx] = frame
        idx += 1
    cap.release()
    for name, frame_idx in picks.items():
        if frame_idx not in frames:
            raise RuntimeError(f"Missing frame {frame_idx} in demo_output.mp4")
        cv2.imwrite(str(OUT / name), frames[frame_idx])


def curves_and_metrics():
    sc = pd.read_csv(RESULTS / "scenarios_test.csv")
    y = (sc["true_label"] == "fire_smoke").astype(int).to_numpy()
    bundle = joblib.load(ROOT / "models" / "fusion_logreg.joblib")
    probs = {
        "video_only": sc["video_p_fire_smoke"].to_numpy(),
        "audio_only": sc["audio_p_fire_smoke"].to_numpy(),
        "sensor_only": sc["sensor_p_fire_smoke"].to_numpy(),
        "fusion_average": average_probabilities(sc)[:, 1],
        "fusion_logistic": meta_probabilities(sc, bundle)[:, 1],
    }
    saved = pd.read_csv(RESULTS / "fire_roc_pr_metrics.csv").set_index("model")
    for key, scores in probs.items():
        auc = roc_auc_score(y, scores)
        ap = average_precision_score(y, scores)
        assert abs(auc - saved.loc[key, "roc_auc"]) < 1e-6, key
        assert abs(ap - saved.loc[key, "average_precision"]) < 1e-6, key
    return y, probs


def chart_roc_pr(y, probs) -> None:
    styles = {
        "video_only": ("Video only", SLATE, "-", 2.2),
        "audio_only": ("Audio only", TEAL, "-", 2.2),
        "sensor_only": ("Sensors only", BLUE, "-", 2.2),
        "fusion_average": ("Average fusion", AMBER, "--", 2.6),
        "fusion_logistic": ("Logistic fusion", EMBER, "-", 3.4),
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=200)
    for key, (label, color, ls, lw) in styles.items():
        fpr, tpr, _ = roc_curve(y, probs[key])
        auc = roc_auc_score(y, probs[key])
        ax1.plot(fpr, tpr, label=f"{label}  AUC {auc:.3f}", color=color, ls=ls, lw=lw)
        prec, rec, _ = precision_recall_curve(y, probs[key])
        ap = average_precision_score(y, probs[key])
        ax2.plot(rec, prec, label=f"{label}  AP {ap:.3f}", color=color, ls=ls, lw=lw)
    ax1.plot([0, 1], [0, 1], color="#B8B0A3", lw=1, ls=":")
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
            title="Fire-vs-rest ROC")
    ax2.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03),
            title="Fire-vs-rest precision–recall")
    ax1.legend(loc="lower right", fontsize=8.3, handlelength=2.0, labelspacing=0.35)
    ax2.legend(loc="lower left", fontsize=8.3, handlelength=2.0, labelspacing=0.35)
    for ax in (ax1, ax2):
        ax.grid(True, color="#ECE7DE", lw=0.8)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(12)
        ax.title.set_fontweight("bold")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "chart_roc_pr.png", dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def chart_robustness() -> None:
    rob = pd.read_csv(RESULTS / "robustness.csv")
    r = rob[rob["method"] == "logistic"].sort_values("modality_dropout")
    x = r["modality_dropout"].to_numpy() * 100
    f1 = r["macro_f1"].to_numpy()
    far = r["false_alarm_rate"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 4.55), dpi=220)
    ax.axvspan(18, 32, color="#FEE4E2", alpha=0.65, lw=0)
    ax.plot(x, f1, color=EMBER, lw=3.2, marker="o", ms=7, zorder=3, label="Macro-F1")
    ax.plot(x, far, color="#1D4ED8", lw=2.6, marker="s", ms=6, zorder=3, label="False-alarm rate")
    ax.axvline(10, color="#98A2B3", lw=1.2, ls=":")
    ax.text(10, 1.035, "operating point 10%", ha="center", va="bottom", fontsize=8.6, color=MUTED)
    for xi, yi, color, va in [(0, f1[0], EMBER, "bottom"), (30, f1[-1], EMBER, "bottom"),
                              (0, far[0], "#1D4ED8", "bottom"), (30, far[-1], "#1D4ED8", "bottom")]:
        dy = 0.055 if va == "bottom" else -0.075
        ax.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, 10 if va == "bottom" else -17),
                    textcoords="offset points", ha="center", va="center", fontsize=9.2,
                    fontweight="bold", color=color)
    ax.set_xlim(-1.5, 31.5)
    ax.set_ylim(-0.04, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}%" for v in x], fontsize=9.6)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Modality dropout = false-trigger rate", fontsize=9.8)
    ax.set_ylabel("Score", fontsize=9.8)
    ax.grid(True, color="#ECE7DE", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", fontsize=9.0, ncol=2, bbox_to_anchor=(0.5, -0.20))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT / "chart_robustness.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def chart_confusion() -> None:
    order = ["normal", "fire_smoke", "glass_break"]
    sc = pd.read_csv(RESULTS / "scenarios_test.csv")
    bundle = joblib.load(ROOT / "models" / "fusion_logreg.joblib")
    pred = np.asarray(order)[meta_probabilities(sc, bundle).argmax(axis=1)]
    cm = pd.crosstab(sc["true_label"], pd.Series(pred, name="predicted")).reindex(
        index=order, columns=order, fill_value=0)
    assert int(cm.to_numpy().sum()) == 900 and int(cm.to_numpy().trace()) == 668
    cm.to_csv(OUT / "fusion_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(5.0, 4.25), dpi=220)
    cmap = LinearSegmentedColormap.from_list("ember", ["#FFF8F2", "#FBD5C5", "#F29B79", EMBER, "#7A2412"])
    ax.imshow(cm.to_numpy(), cmap=cmap)
    for i in range(3):
        for j in range(3):
            v = int(cm.iat[i, j])
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14, fontweight="bold",
                    color=WHITE if v > 150 else INK)
    ax.set_xticks(range(3), [LABELS[c] for c in order], fontsize=9.3)
    ax.set_yticks(range(3), [LABELS[c] for c in order], fontsize=9.3)
    ax.set_xlabel("Predicted", fontsize=9.8)
    ax.set_ylabel("True", fontsize=9.8)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color=WHITE, lw=2.4)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "chart_confusion.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def chart_fusion_lift() -> None:
    rows = [
        ("Video only", 0.2981, SLATE),
        ("Sensors only", 0.4435, BLUE),
        ("Audio only  (best single)", 0.6727, TEAL),
        ("Average fusion", 0.3760, "#94A3B8"),
        ("Logistic fusion  (full)", 0.7424, EMBER),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=220)
    ypos = np.arange(len(rows))[::-1]
    for yv, (name, val, color) in zip(ypos, rows):
        ax.barh(yv, val, color=color, height=0.56, zorder=3)
        ax.text(val + 0.016, yv, f"{val:.3f}", va="center", ha="left", fontsize=10.2,
                fontweight="bold", color=color if color != "#94A3B8" else MUTED)
    ax.axvline(0.6727, color=TEAL, ls=":", lw=1.4, zorder=1)
    ax.set_yticks(ypos, [r[0] for r in rows], fontsize=10)
    ax.set_xlim(0, 0.88)
    ax.set_xlabel("Test macro-F1  (900 scenarios)", fontsize=9.8)
    ax.grid(True, axis="x", color="#ECE7DE", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.annotate("+7.0 pts vs best single", xy=(0.7424, ypos[-1]), xytext=(0.7424, ypos[-1] + 0.48),
                fontsize=9.4, color=EMBER, fontweight="bold", ha="center")
    ax.set_ylim(-0.6, len(rows) - 0.05)
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT / "chart_fusion_lift.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def chart_model_comparison() -> None:
    video = pd.read_csv(RESULTS / "video_model_comparison.csv").set_index("model")
    audio = pd.read_csv(RESULTS / "audio_model_comparison.csv").set_index("model")
    sensors = pd.read_csv(RESULTS / "sensor_model_comparison.csv").set_index("model")

    panels = [
        ("Video · D-Fire  (mAP50)", ["yolov8n", "yolov8s"], video, "val_mAP50", "test_mAP50"),
        ("Audio · ESC-50  (macro-F1)", ["mfcc_svm", "logmel_cnn"], audio, "val_macro_f1", "test_macro_f1"),
        ("Sensors · IoT  (macro-F1)", ["random_forest", "gradient_boosting"], sensors, "val_macro_f1", "test_macro_f1"),
    ]
    display = {"yolov8n": "YOLOv8n", "yolov8s": "YOLOv8s", "mfcc_svm": "MFCC + SVM",
               "logmel_cnn": "Log-mel CNN", "random_forest": "Random Forest",
               "gradient_boosting": "Grad. Boosting"}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), dpi=200)
    for ax, (title, models, df, val_col, test_col) in zip(axes, panels):
        x = np.arange(len(models))
        vals = df.loc[models, val_col].to_numpy()
        tests = df.loc[models, test_col].to_numpy()
        bars = ax.bar(x, vals, width=0.58, color="#F6C57D", label="Validation", zorder=3)
        ax.plot(x, tests, linestyle="none", marker="D", ms=8.5, color=INK, zorder=4, label="Test")
        for xi, (v, t) in enumerate(zip(vals, tests)):
            ax.text(xi, v / 2, f"{v:.3f}", ha="center", va="center", fontsize=9.5, color=INK, fontweight="bold")
            ax.text(xi, t + 0.055, f"{t:.3f}", ha="center", va="bottom", fontsize=9.2, color=INK)
        ax.set_xticks(x, [display[m] for m in models], fontsize=9.6)
        ax.set_ylim(0, 1.16)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=10)
        ax.grid(True, axis="y", color="#ECE7DE", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score", fontsize=9.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#F6C57D"), plt.Line2D([0], [0], marker="D", color="none",
               markerfacecolor=INK, ms=8, linestyle="none")]
    fig.legend(handles, ["Validation (model selection)", "Test (reported once)"], loc="upper right",
               bbox_to_anchor=(0.995, 1.035), ncol=2, fontsize=9.4)
    fig.tight_layout(w_pad=1.7, rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "chart_model_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main() -> None:
    dark_background()
    rounded_image(RESULTS / "app_screenshot.png", OUT / "app_crop.png", crop=(430, 160, 1000, 902), radius=30)
    rounded_image(RESULTS / "app_screenshot.png", OUT / "app_closeup.png", crop=(434, 430, 1000, 884), radius=30)
    rounded_image(RESULTS / "app_screenshot.png", OUT / "app_full.png", radius=26)
    extract_demo_frames()
    y, probs = curves_and_metrics()
    chart_roc_pr(y, probs)
    chart_robustness()
    chart_confusion()
    chart_fusion_lift()
    chart_model_comparison()
    sz = {p.name: p.stat().st_size for p in sorted(OUT.iterdir()) if p.is_file()}
    print(json.dumps(sz, indent=2))


if __name__ == "__main__":
    main()
