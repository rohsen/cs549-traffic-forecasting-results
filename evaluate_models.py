"""Compare two course baselines, both GRUs, and the final blend on validation."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from create_gru_submission import GRU_WEIGHT, blend_forecasts, load_gru, predict_gru


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--starter-repo", type=Path, default=here)
    parser.add_argument("--plain-checkpoint", type=Path, default=here / "cs549-gru-best.pt")
    parser.add_argument("--neighbor-checkpoint", type=Path, default=here / "cs549-neighbor-gru-best.pt")
    parser.add_argument("--output", type=Path, default=Path("validation_metrics.json"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.starter_repo.resolve()))
    from baselines.baseline_1_linear_regression import fit_per_sensor_models, predict_per_sensor
    from baselines.baseline_2_historical_average import build_lookup_table, predict_from_table
    from evaluation.metrics import compute_all_metrics, mae
    from starter_code.create_submission import PLAUSIBLE_SPEED_RANGE
    from starter_code.load_data import load_split

    train = load_split("train")
    validation = load_split("validation")
    actual, mask = validation["Y"], validation["valid_mask"]
    expanded_mask = np.broadcast_to(mask[:, None, :], actual.shape)
    linear = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    lookup, fallback = build_lookup_table(train)
    del train
    historical = predict_from_table(validation["timestamps"], lookup, fallback)

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plain_model, plain_checkpoint = load_gru(args.plain_checkpoint, device)
    neighbor_model, neighbor_checkpoint = load_gru(args.neighbor_checkpoint, device)
    if "neighbor_indices" in plain_checkpoint or "neighbor_indices" not in neighbor_checkpoint:
        raise ValueError("Provide a plain checkpoint and a nearby-sensor checkpoint in their respective slots.")
    plain = predict_gru(validation, plain_model, plain_checkpoint, device)
    nearby = predict_gru(validation, neighbor_model, neighbor_checkpoint, device)
    blended, _ = blend_forecasts(nearby, historical, PLAUSIBLE_SPEED_RANGE)
    forecasts = {
        "Linear regression": predict_per_sensor(linear, validation["X"]),
        "Historical average": historical,
        "Plain GRU": plain,
        "Nearby-sensor GRU": nearby,
        "Final blend": blended,
    }

    result = {
        "split": "validation",
        "valid_forecast_values": int(expanded_mask.sum()),
        "horizon_minutes": [5 * step for step in range(1, actual.shape[1] + 1)],
        "blend_gru_weight": GRU_WEIGHT,
        "models": {},
    }
    for name, predictions in forecasts.items():
        if predictions.shape != actual.shape or not np.isfinite(predictions[expanded_mask]).all():
            raise ValueError(f"Invalid validation forecasts from {name}.")
        metrics = compute_all_metrics(actual[expanded_mask], predictions[expanded_mask])
        metrics["mae_by_horizon"] = [
            mae(actual[:, step][mask], predictions[:, step][mask])
            for step in range(actual.shape[1])
        ]
        result["models"][name] = metrics
        print(f"{name:22s} MAE {metrics['MAE']:.4f} mph  RMSE {metrics['RMSE']:.4f} mph")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
