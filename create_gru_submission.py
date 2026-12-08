"""Build a Kaggle submission from the nearby-sensor GRU and historical average."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from train_gru import TrafficGRU, prepare_history


@torch.inference_mode()
def predict_gru(split, model, checkpoint, device):
    if split["sensor_ids"].tolist() != checkpoint["sensor_ids"]:
        raise ValueError("Checkpoint sensor order differs from the input data.")
    mean = checkpoint["normalization_mean"]
    scale = checkpoint["normalization_std"]
    neighbors = checkpoint["neighbor_indices"].numpy()
    history = prepare_history(split["X"], mean.numpy(), scale.numpy(), neighbors)
    mean, scale = mean.to(device), scale.to(device)
    batches = torch.from_numpy(history).split(256)
    return torch.cat([model(batch.to(device)) * scale + mean for batch in batches]).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter-repo", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).with_name("cs549-neighbor-gru-best.pt"),
    )
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.starter_repo.resolve()))
    from baselines.baseline_2_historical_average import build_lookup_table, predict_from_table
    from starter_code.create_submission import PLAUSIBLE_SPEED_RANGE, build_submission
    from starter_code.evaluate_validation import evaluate_predictions
    from starter_code.load_data import load_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TrafficGRU(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    lookup, fallback = build_lookup_table(load_split("train"))
    gru_weight = 0.85
    low, high = PLAUSIBLE_SPEED_RANGE

    def blend(split):
        gru = predict_gru(split, model, checkpoint, device)
        historical = predict_from_table(split["timestamps"], lookup, fallback)
        if gru.shape != historical.shape:
            raise ValueError("The two models returned different forecast shapes.")
        values = gru_weight * gru + (1 - gru_weight) * historical
        if not np.isfinite(values).all():
            raise ValueError("The blended forecasts contain nonfinite speeds.")
        clipped_count = np.count_nonzero((values < low) | (values > high))
        return np.clip(values, low, high), clipped_count

    print("Validation with 85% nearby-sensor GRU and 15% historical average:")
    validation_predictions, _ = blend(load_split("validation"))
    evaluate_predictions(validation_predictions)
    predictions, clipped_count = blend(load_split("test_features"))
    print(f"Clipped {clipped_count:,} test tensor values to [{low:g}, {high:g}] mph.")

    # Reopen the serialized file before replacing any prior submission.
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        staged = Path(scratch) / args.output.name
        submission = build_submission(predictions, out_path=staged)
        saved = pd.read_csv(staged, dtype={"Id": str, "Prediction": np.float32})
        if list(saved.columns) != ["Id", "Prediction"] or not saved["Id"].equals(submission["Id"]):
            raise ValueError("The saved CSV changed the submission columns or ID sequence.")
        if not np.array_equal(saved["Prediction"].to_numpy(), submission["Prediction"].to_numpy()):
            raise ValueError("The saved CSV changed the prediction values.")
        if not saved["Prediction"].between(low, high).all():
            raise ValueError("The saved forecasts contain out-of-range speeds.")
        staged.replace(args.output)

    print(f"Forecast shape: {predictions.shape}")
    print(f"Verified {len(saved):,} predictions from {saved.Prediction.min():.2f} to {saved.Prediction.max():.2f} mph.")
    print(f"Saved {args.output.name}.")


if __name__ == "__main__":
    main()
