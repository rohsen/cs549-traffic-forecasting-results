"""Plot masked validation MAE by forecast horizon from evaluate_models.py."""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("validation_metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("validation_mae.png"))
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    horizons = metrics["horizon_minutes"]
    styles = [
        ("#0072B2", "o", "-"),
        ("#8C510A", "s", "--"),
        ("#CC3311", "^", "-."),
        ("#009E73", "D", "--"),
        ("#61269E", "P", "-"),
    ]

    figure, axes = plt.subplots(figsize=(8, 5), layout="constrained")
    for (name, results), (color, marker, line) in zip(metrics["models"].items(), styles, strict=True):
        axes.plot(horizons, results["mae_by_horizon"], label=name, color=color,
                  marker=marker, markersize=4, linestyle=line, linewidth=1.7)
    axes.set(
        title="Traffic forecast error by horizon",
        xlabel="Forecast horizon (minutes)",
        ylabel="Validation MAE (mph)",
        xticks=horizons,
    )
    axes.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="lower right", ncol=2, frameon=False, fontsize=8.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
