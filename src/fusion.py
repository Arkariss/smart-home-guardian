"""Aligned synthetic scenarios, late fusion, ablations, and robustness evaluation."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .utils import CLASSES, MODELS_DIR, RESULTS_DIR, classification_metrics, save_confusion_matrix

MODALITIES = ["video", "audio", "sensor"]


def probability_columns(modality: str) -> list[str]:
    return [f"{modality}_p_{label}" for label in CLASSES]


def feature_columns(modalities=MODALITIES) -> list[str]:
    return [column for modality in modalities for column in probability_columns(modality)]


def build_scenarios(video: pd.DataFrame, audio: pd.DataFrame, sensor: pd.DataFrame,
                    split: str, n_scenarios: int, seed: int = 42,
                    modality_dropout: float = 0.0, false_trigger_rate: float = 0.0,
                    output_path: str | Path | None = None) -> pd.DataFrame:
    """Bootstrap aligned scenarios exclusively from one split's real sample pools.

    Each modality independently keeps the aligned sample, or is corrupted by either
    an uninformative normal sample (dropout) or a wrong-class sample (false trigger).
    Video and sensors have no glass-break signal, so glass scenarios use normal pools.
    """
    if not 0 <= modality_dropout <= 1 or not 0 <= false_trigger_rate <= 1:
        raise ValueError("Noise rates must be in [0, 1]")
    if modality_dropout + false_trigger_rate > 1:
        raise ValueError("dropout + false_trigger_rate must not exceed 1")
    tables = {"video": video, "audio": audio, "sensor": sensor}
    pools = {}
    for modality, table in tables.items():
        part = table[table["split"] == split].copy()
        if part.empty:
            raise ValueError(f"Empty {modality} pool for split {split}")
        assert set(part["split"]) == {split}
        pools[modality] = {label: part[part["true_label"] == label].reset_index(drop=True)
                           for label in part["true_label"].unique()}
    for modality in ["video", "sensor"]:
        for label in ["normal", "fire_smoke"]:
            if pools[modality].get(label, pd.DataFrame()).empty:
                raise ValueError(f"{modality} {split} pool lacks {label} samples")

    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_scenarios):
        true_label = CLASSES[int(rng.integers(0, len(CLASSES)))]
        row = {"scenario_id": f"scenario_{split}_{seed}_{index:05d}",
               "split": split, "true_label": true_label}
        for modality in MODALITIES:
            aligned_label = "normal" if (true_label == "glass_break" and modality != "audio") else true_label
            draw = rng.random()
            dropped = draw < modality_dropout
            false_trigger = modality_dropout <= draw < modality_dropout + false_trigger_rate
            desired = aligned_label
            if dropped:
                desired = "normal"
            elif false_trigger:
                alternatives = sorted(label for label in pools[modality] if label != aligned_label)
                if not alternatives:
                    raise ValueError(f"No wrong-class pool for {modality} and {aligned_label}")
                desired = alternatives[int(rng.integers(0, len(alternatives)))]
            pool = pools[modality].get(desired)
            if pool is None or pool.empty:
                raise ValueError(f"No {modality} samples for {desired} in {split}")
            sample = pool.iloc[int(rng.integers(0, len(pool)))]
            row[f"{modality}_sample_id"] = sample["sample_id"]
            row[f"{modality}_path"] = sample["path"]
            row[f"{modality}_source_label"] = sample["true_label"]
            row[f"{modality}_dropped"] = int(dropped)
            row[f"{modality}_false_trigger"] = int(false_trigger)
            for label in CLASSES:
                row[f"{modality}_p_{label}"] = float(sample[f"p_{label}"])
        rows.append(row)
    scenarios = pd.DataFrame(rows)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        scenarios.to_csv(output_path, index=False)
    return scenarios


def average_probabilities(scenarios: pd.DataFrame, modalities=MODALITIES) -> np.ndarray:
    return np.stack([scenarios[probability_columns(modality)].to_numpy(dtype=float)
                     for modality in modalities]).mean(axis=0)


def train_meta_classifier(val_scenarios: pd.DataFrame, modalities=MODALITIES):
    """Train late-fusion LogisticRegression on validation scenarios only."""
    from sklearn.linear_model import LogisticRegression
    target = val_scenarios["true_label"].map({label: i for i, label in enumerate(CLASSES)})
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    model.fit(val_scenarios[feature_columns(modalities)], target)
    return {"model": model, "modalities": list(modalities)}


def meta_probabilities(scenarios: pd.DataFrame, bundle: dict) -> np.ndarray:
    model = bundle["model"]
    raw = model.predict_proba(scenarios[feature_columns(bundle["modalities"])])
    output = np.zeros((len(scenarios), len(CLASSES)), dtype=float)
    output[:, np.asarray(model.classes_, dtype=int)] = raw
    return output


def _predicted_labels(probabilities: np.ndarray) -> np.ndarray:
    return np.asarray(CLASSES, dtype=object)[probabilities.argmax(axis=1)]


def evaluate_fusion(val_scenarios: pd.DataFrame, test_scenarios: pd.DataFrame,
                    output_dir: str | Path = RESULTS_DIR) -> tuple[pd.DataFrame, dict]:
    """Evaluate single modalities, pairwise ablations, and three-modality fusion."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    modality_sets = [("video",), ("audio",), ("sensor",),
                     ("video", "audio"), ("video", "sensor"), ("audio", "sensor"),
                     tuple(MODALITIES)]
    rows, bundles, probabilities = [], {}, {}
    for modalities in modality_sets:
        name = "+".join(modalities)
        for method in (["average", "logistic"] if len(modalities) > 1 else ["average"]):
            key = f"{name}_{method}"
            if method == "average":
                test_prob = average_probabilities(test_scenarios, modalities)
            else:
                bundle = train_meta_classifier(val_scenarios, modalities)
                bundles[key] = bundle
                test_prob = meta_probabilities(test_scenarios, bundle)
            prediction = _predicted_labels(test_prob)
            metrics = classification_metrics(test_scenarios["true_label"], prediction)
            rows.append({"modality_set": name, "method": method, **metrics})
            probabilities[key] = test_prob
            save_confusion_matrix(test_scenarios["true_label"], prediction,
                                  output_dir / f"confusion_{key}.png", f"{name} / {method}")
    comparison = pd.DataFrame(rows).sort_values(["modality_set", "method"]).reset_index(drop=True)
    comparison.to_csv(output_dir / "fusion_comparison.csv", index=False)
    per_class = []
    for row in rows:
        for label in CLASSES:
            per_class.append({"modality_set": row["modality_set"], "method": row["method"],
                              "class": label, "precision": row[f"precision_{label}"],
                              "recall": row[f"recall_{label}"], "f1": row[f"f1_{label}"],
                              "support": row[f"support_{label}"]})
    pd.DataFrame(per_class).to_csv(output_dir / "fusion_per_class_metrics.csv", index=False)
    full_bundle = bundles["video+audio+sensor_logistic"]
    joblib.dump(full_bundle, MODELS_DIR / "fusion_logreg.joblib")
    joblib.dump({"modalities": MODALITIES, "classes": CLASSES}, MODELS_DIR / "fusion_average.joblib")
    save_fire_curves(test_scenarios, probabilities, output_dir)
    return comparison, probabilities


def save_fire_curves(test_scenarios: pd.DataFrame, probabilities: dict,
                     output_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                                 roc_curve)

    output_dir = Path(output_dir)
    y_true = (test_scenarios["true_label"] == "fire_smoke").astype(int)
    selected = {"video_only": "video_average", "audio_only": "audio_average",
                "sensor_only": "sensor_average", "fusion_average": "video+audio+sensor_average",
                "fusion_logistic": "video+audio+sensor_logistic"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rows = []
    for display_name, key in selected.items():
        scores = probabilities[key][:, CLASSES.index("fire_smoke")]
        false_positive, true_positive, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        roc_auc = auc(false_positive, true_positive)
        average_precision = average_precision_score(y_true, scores)
        axes[0].plot(false_positive, true_positive, label=f"{display_name} (AUC={roc_auc:.3f})")
        axes[1].plot(recall, precision, label=f"{display_name} (AP={average_precision:.3f})")
        rows.append({"model": display_name, "roc_auc": roc_auc, "average_precision": average_precision})
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Fire vs rest: ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Fire vs rest: Precision–Recall")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "fire_roc_pr.png", dpi=160)
    plt.close(fig)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "fire_roc_pr_metrics.csv", index=False)
    return metrics


def robustness_evaluation(video: pd.DataFrame, audio: pd.DataFrame, sensor: pd.DataFrame,
                          levels: list[tuple[float, float]], n_val: int = 1500,
                          n_test: int = 2500, output_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    """Repeat the full val-trained fusion evaluation at predeclared noise levels."""
    rows = []
    for index, (dropout, false_trigger) in enumerate(levels):
        val = build_scenarios(video, audio, sensor, "val", n_val, seed=1000 + index,
                              modality_dropout=dropout, false_trigger_rate=false_trigger)
        test = build_scenarios(video, audio, sensor, "test", n_test, seed=2000 + index,
                               modality_dropout=dropout, false_trigger_rate=false_trigger)
        bundle = train_meta_classifier(val)
        for method, probabilities in [("average", average_probabilities(test)),
                                      ("logistic", meta_probabilities(test, bundle))]:
            prediction = _predicted_labels(probabilities)
            metrics = classification_metrics(test["true_label"], prediction)
            rows.append({"modality_dropout": dropout, "false_trigger_rate": false_trigger,
                         "method": method, **metrics})
        print(f"Robustness dropout={dropout:.2f}, false_trigger={false_trigger:.2f} done")
    results = pd.DataFrame(rows)
    output_dir = Path(output_dir)
    results.to_csv(output_dir / "robustness.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method, part in results.groupby("method"):
        axes[0].plot(part["modality_dropout"], part["macro_f1"], "o-", label=method)
        axes[1].plot(part["modality_dropout"], part["false_alarm_rate"], "o-", label=method)
    axes[0].set(xlabel="Dropout rate (= false-trigger rate)", ylabel="Macro-F1", title="Fusion robustness")
    axes[1].set(xlabel="Dropout rate (= false-trigger rate)", ylabel="False-alarm rate", title="Normal-condition false alarms")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "robustness.png", dpi=160)
    plt.close(fig)
    return results


def save_error_analysis(test_scenarios: pd.DataFrame, fused_probabilities: np.ndarray,
                        output_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    output_dir = Path(output_dir)
    analyzed = test_scenarios.copy()
    analyzed["predicted_label"] = _predicted_labels(fused_probabilities)
    analyzed["correct"] = analyzed["true_label"] == analyzed["predicted_label"]
    analyzed["fused_fire_score"] = fused_probabilities[:, CLASSES.index("fire_smoke")]
    errors = analyzed[~analyzed["correct"]].copy()
    errors.to_csv(output_dir / "fusion_errors.csv", index=False)
    summary = (errors.groupby(["true_label", "predicted_label"]).size()
               .reset_index(name="count").sort_values("count", ascending=False))
    summary.to_csv(output_dir / "fusion_error_summary.csv", index=False)
    corruption_columns = [column for column in analyzed if column.endswith("_dropped") or column.endswith("_false_trigger")]
    corruption = errors[corruption_columns].sum().sort_values(ascending=False).rename("error_count")
    corruption.to_csv(output_dir / "fusion_error_corruptions.csv")
    return errors
