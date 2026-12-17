"""JM1 yazılım hata tahmini: veri yükleme, eğitim, test ve çıktı üretimi.

Kullanım (depo ana dizininden):
    python train_models.py --data data/jm1.arff --target label
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from sdp.data import load_data
from sdp.evaluate import compute_metrics, plot_confusion_matrices, plot_metrics
from sdp.models import build_pipeline, get_models


def parse_args() -> argparse.Namespace:
    """Komut satırı seçeneklerini okur."""
    parser = argparse.ArgumentParser(description="JM1 yazılım hata tahmini")
    parser.add_argument("--data", default="data/jm1.arff", help=".arff veya .csv dosyası")
    parser.add_argument("--target", default=None, help="Hedef sütun (boşsa otomatik)")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", default="outputs")
    return parser.parse_args()


def train_and_evaluate(X_train, X_test, y_train, y_test, seed: int):
    """Tüm modelleri aynı ayrımda eğitir; sonuç tablosu ve tahminleri döndürür."""
    rows, predictions = [], {}
    for name, (estimator, scale) in get_models(seed).items():
        pipeline = build_pipeline(X_train, estimator, scale)
        pipeline.fit(X_train, y_train)
        predictions[name] = pipeline.predict(X_test)
        scores = pipeline.predict_proba(X_test)[:, 1]
        rows.append({"Model": name, **compute_metrics(y_test, predictions[name], scores)})
    results = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    return results, predictions


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    X, y, target = load_data(Path(args.data), args.target)
    # stratify: hatalı/hatasız oranı iki kümede de korunur.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)

    results, predictions = train_and_evaluate(
        X_train, X_test, y_train, y_test, args.random_state)

    results.to_csv(output / "model_results.csv", index=False, encoding="utf-8-sig")
    plot_confusion_matrices(y_test, predictions, output / "confusion_matrices.png")
    plot_metrics(results, output / "metric_comparison.png")

    info = {
        "dataset": args.data,
        "target_column": target,
        "rows": len(X),
        "features": X.shape[1],
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "test_size": args.test_size,
        "random_state": args.random_state,
    }
    (output / "experiment_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
