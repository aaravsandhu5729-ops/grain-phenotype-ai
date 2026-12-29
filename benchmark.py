"""Reproducible cultivar-classification and selective-review benchmark."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("area", "perimeter", "compactness", "kernel_length", "kernel_width",
            "asymmetry_coefficient", "groove_length")
LABELS = (1, 2, 3)
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "seeds_dataset.txt"
SOURCE_SHA256 = "1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f"
SEED = 2026
CONF_THRESHOLDS = (0.0, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98)
TARGET_ACCURACY, MIN_COVERAGE = 0.90, 0.60


def validate_features(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Expected finite numeric rows with seven features")
    if (x[:, [0, 1, 3, 4, 6]] <= 0).any():
        raise ValueError("Area, perimeter and length measurements must be positive")
    if ((x[:, 2] <= 0) | (x[:, 2] > 1.01) | (x[:, 5] < 0)).any():
        raise ValueError("Compactness or asymmetry outside valid range")
    # Compactness is a redundant, rounded geometric feature; check consistency.
    recomputed = 4 * np.pi * x[:, 0] / np.square(x[:, 1])
    if np.any(np.abs(recomputed - x[:, 2]) > 0.015):
        raise ValueError("Area/perimeter inconsistent with compactness")
    return x


def load_dataset(path=DATA):
    path = Path(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"Dataset checksum mismatch: {actual}")
    table = np.loadtxt(path)
    if table.shape != (210, 8):
        raise ValueError("Expected original UCI 210-by-8 table")
    x = validate_features(table[:, :-1])
    y = table[:, -1]
    if not set(y) == set(LABELS) or any(np.sum(y == c) != 70 for c in LABELS):
        raise ValueError("Unexpected classes/counts")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Exact duplicate feature vectors require group handling")
    return x, y.astype(int)


def split_indices(y, seed=SEED):
    rows = np.arange(len(y))
    fit, test = train_test_split(rows, test_size=0.20, stratify=y, random_state=seed)
    train, calibration = train_test_split(fit, test_size=0.25, stratify=y[fit],
                                          random_state=seed + 1)
    return np.sort(train), np.sort(calibration), np.sort(test)


def models(seed=SEED):
    return {
        "centroid": make_pipeline(StandardScaler(), NearestCentroid()),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,
                                                                        random_state=seed)),
        "forest": RandomForestClassifier(n_estimators=250, max_depth=5, min_samples_leaf=2,
                                        random_state=seed, n_jobs=1),
    }


def distribution_reference(x_train, y_train):
    scaler = StandardScaler().fit(x_train)
    z = scaler.transform(x_train)
    centers = np.stack([z[y_train == label].mean(axis=0) for label in LABELS])
    return scaler, centers


def distance_to_reference(x, ref):
    scaler, centers = ref
    z = scaler.transform(x)
    return np.sqrt(((z[:, None, :] - centers[None, :, :])**2).sum(axis=2)).min(axis=1)


def select_model(fitted, x_cal, y_cal):
    # Model selection never observes the test partition; tie favors the simpler model.
    candidates = ("logistic", "forest")
    scores = {name: float(accuracy_score(y_cal, fitted[name].predict(x_cal)))
              for name in candidates}
    return max(candidates, key=scores.get), scores


def calibrate_gate(model, ref, x_cal, y_cal):
    probability = model.predict_proba(x_cal)
    predicted = model.classes_[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    distances = distance_to_reference(x_cal, ref)
    d_cap = float(np.quantile(distances, 0.95, method="higher"))
    trials = []
    for threshold in CONF_THRESHOLDS:
        accepted = (confidence >= threshold) & (distances <= d_cap)
        n = int(accepted.sum())
        acc = float(np.mean(predicted[accepted] == y_cal[accepted])) if n else None
        trials.append({"confidence_min": threshold, "coverage": n / len(y_cal),
                       "accuracy": acc, "accepted": n})
    qualifying = [t for t in trials if t["coverage"] >= MIN_COVERAGE
                  and t["accuracy"] is not None and t["accuracy"] >= TARGET_ACCURACY]
    # Fail closed if the calibration target cannot be met.
    chosen = max(qualifying, key=lambda t: (t["coverage"], -t["confidence_min"])) if qualifying else None
    return {"confidence_min": chosen["confidence_min"] if chosen else 1.01,
            "distance_max": d_cap, "validation_target_met": chosen is not None,
            "trials": trials}


def evaluate_gate(model, ref, gate, x):
    probabilities = model.predict_proba(validate_features(x))
    pred = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    dist = distance_to_reference(x, ref)
    accepted = (confidence >= gate["confidence_min"]) & (dist <= gate["distance_max"])
    return pred, confidence, dist, accepted


def wilson(correct, n):
    if not n:
        return None
    z = 1.959963984540054
    p = correct / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [float(max(0, c-h)), float(min(1, c+h))]


def ordinary_metrics(y, pred):
    correct = int(np.sum(y == pred))
    return {"correct": correct, "n": len(y), "accuracy": correct / len(y),
            "wilson_95_iid_assumption": wilson(correct, len(y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist()}


def gate_metrics(y, pred, accepted):
    correct = int(np.sum((y == pred) & accepted))
    n = int(accepted.sum())
    return {"n": len(y), "accepted": n, "review": len(y)-n, "coverage": n/len(y),
            "correct_accepted": correct, "wrong_accepted": n-correct,
            "accepted_accuracy": correct/n if n else None,
            "accepted_accuracy_wilson_95_iid_assumption": wilson(correct, n),
            "accuracy_without_gate": float(np.mean(y == pred))}


def scale_perturbation(x, factor):
    """Synthetic isotropic geometry scaling, not observed instrument drift."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Scale factor must be finite and positive")
    shifted = x.copy()
    shifted[:, 0] *= factor * factor
    shifted[:, [1, 3, 4, 6]] *= factor
    return shifted


def chart_svg(result, out):
    # Dependency-free report figure; all widths correspond to measured fractions.
    models_ = result["test_models"]
    scenarios = result["stress"]
    colors = ("#3dd9bd", "#79a8ff", "#bcb3ff")
    html = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="530" viewBox="0 0 960 530">',
            '<rect width="960" height="530" rx="20" fill="#0b1425"/>',
            '<g font-family="Arial,sans-serif" fill="#e6edf7">',
            '<text x="48" y="48" font-size="28" font-weight="bold">Grain phenotype | classifier audit</text>',
            '<text x="48" y="77" font-size="15" fill="#9aa9bf">UCI Seeds · 42 held-out kernels · feature-derived benchmark, not a deployed sorter</text>',
            '<text x="48" y="122" font-size="17" font-weight="bold">Frozen test accuracy (no review gate)</text>']
    def bars(x,y,label,val,color,maxwidth=520):
        return [f'<text x="{x}" y="{y+17}" font-size="15">{label}</text>',
                f'<rect x="{x+205}" y="{y}" width="{maxwidth}" height="22" rx="5" fill="#26364c"/>',
                f'<rect x="{x+205}" y="{y}" width="{maxwidth*val:.2f}" height="22" rx="5" fill="{color}"/>',
                f'<text x="{x+205+maxwidth+13}" y="{y+17}" font-size="15">{val:.1%}</text>']
    for i,(name,metrics) in enumerate(models_.items()):
        html += bars(48,142+i*37,name,metrics["accuracy"],colors[i])
    html += ['<text x="48" y="288" font-size="17" font-weight="bold">Review gate coverage under synthetic scale perturbation</text>']
    for i,(name,s) in enumerate(scenarios.items()):
        html += bars(48,308+i*42,name,s["coverage"],"#ffbf78")
        html.append(f'<text x="255" y="{345+i*42}" font-size="11" fill="#a9b6c6">{s["wrong_accepted"]} wrong accepted; {s["review"]} routed to review</text>')
    html += ['<text x="48" y="503" font-size="12" fill="#9aa9bf">Calibration-only threshold · independent site/lot robustness NOT evaluated · no clinical or operational claim</text>',"</g></svg>"]
    Path(out).write_text("\n".join(html), encoding="utf-8")


def run(seed=SEED, outdir=ROOT/"results"):
    x, y = load_dataset()
    train, cal, test = split_indices(y, seed)
    fitted = models(seed)
    for estimator in fitted.values():
        estimator.fit(x[train], y[train])
    selected, cal_scores = select_model(fitted, x[cal], y[cal])
    classifier = fitted[selected]
    ref = distribution_reference(x[train], y[train])
    gate = calibrate_gate(classifier, ref, x[cal], y[cal])
    result = {"dataset_sha256": SOURCE_SHA256, "seed": seed,
              "numpy": np.__version__, "scikit_learn": sklearn_version,
              "split_counts": {"train": len(train), "calibration": len(cal), "test": len(test)},
              "id_partition": {"train": (train+1).tolist(), "calibration": (cal+1).tolist(),
                               "test": (test+1).tolist()},
              "model_selection_calibration_accuracy": cal_scores, "selected_model": selected,
              "gate": gate, "test_models": {k: ordinary_metrics(y[test], m.predict(x[test]))
                                           for k,m in fitted.items()}, "stress": {}}
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    with (outdir/"test_predictions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "source_row_id", "true_label", "predicted_label",
                         "confidence", "distance_to_training_centroid", "decision"])
        for name, factor in (("original",1.0), ("scale+10%",1.10), ("scale+25%",1.25)):
            altered = scale_perturbation(x[test],factor)
            pred, conf, dist, accepted = evaluate_gate(classifier,ref,gate,altered)
            result["stress"][name] = gate_metrics(y[test],pred,accepted)
            for rid, actual, p, c, d, a in zip(test+1,y[test],pred,conf,dist,accepted):
                writer.writerow([name,rid,actual,p,f"{c:.8f}",f"{d:.8f}","accept" if a else "review"])
    (outdir/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    chart_svg(result,outdir/"benchmark.svg")
    print(json.dumps({k:result[k] for k in ("split_counts","selected_model",
                        "model_selection_calibration_accuracy","test_models","stress")},indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--outdir",type=Path,default=ROOT/"results")
    args = parser.parse_args()
    run(args.seed,args.outdir)
