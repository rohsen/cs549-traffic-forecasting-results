"""Train and validate a GRU using the released CS549 dataset."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn


class TrafficGRU(nn.Module):
    def __init__(self, num_sensors, horizon, hidden_size, dropout, use_neighbors=False):
        super().__init__()
        self.num_sensors = num_sensors
        self.horizon = horizon
        input_size = num_sensors * (2 if use_neighbors else 1)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_sensors * horizon),
        )

    def forward(self, history):
        states, _ = self.gru(history)
        adjustment = self.head(states[:, -1]).reshape(
            history.size(0), self.horizon, self.num_sensors
        )
        return history[:, -1:, :self.num_sensors] + adjustment


def read_split(data_dir, name):
    with np.load(data_dir / f"{name}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("X", "Y", "valid_mask", "sensor_ids")}


def training_normalization(train, saved_path):
    if saved_path is not None:
        with np.load(saved_path, allow_pickle=False) as stats:
            return stats["sensor_ids"], stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    sensor_ids = train["sensor_ids"]
    mean = np.empty(len(sensor_ids), dtype=np.float32)
    scale = np.empty_like(mean)
    for sensor in range(len(sensor_ids)):
        history = train["X"][train["valid_mask"][:, sensor], :, sensor]
        mean[sensor] = history.mean(dtype=np.float64)
        scale[sensor] = history.std(dtype=np.float64)
    return sensor_ids, mean, scale


def nearest_sensors(metadata_path, sensor_ids, count):
    with metadata_path.open(newline="", encoding="utf-8-sig") as source:
        coordinates = {
            row["sensor_id"]: (float(row["latitude"]), float(row["longitude"]))
            for row in csv.DictReader(source)
        }
    latitude, longitude = np.radians([coordinates[sensor] for sensor in sensor_ids]).T
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("Neighbor selection requires finite sensor coordinates.")
    delta_lat = latitude[:, None] - latitude
    delta_lon = longitude[:, None] - longitude
    haversine_key = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(latitude[:, None]) * np.cos(latitude) * np.sin(delta_lon / 2) ** 2
    )
    np.fill_diagonal(haversine_key, np.inf)
    return np.argsort(haversine_key, axis=1, kind="stable")[:, :count]


def prepare_history(raw_history, mean, scale, neighbors=None):
    history = (raw_history - mean) / scale
    history[~np.isfinite(history)] = 0
    if neighbors is None:
        return history

    # Average measured speeds at each input time, ignoring missing neighbors.
    neighbor_sum = np.zeros_like(raw_history)
    neighbor_count = np.zeros(raw_history.shape, dtype=np.uint16)
    for indices in neighbors.T:
        speeds = raw_history[:, :, indices]
        available = np.isfinite(speeds)
        np.add(neighbor_sum, speeds, out=neighbor_sum, where=available)
        neighbor_count += available
    available = neighbor_count != 0
    neighbor_mean = np.broadcast_to(mean, raw_history.shape).copy()
    np.divide(neighbor_sum, neighbor_count, out=neighbor_mean, where=available)
    neighbor_mean -= mean
    neighbor_mean /= scale
    return np.concatenate((history, neighbor_mean), axis=-1)


def prepare_tensors(split, mean, scale, device, neighbors=None):
    history = prepare_history(split["X"], mean, scale, neighbors)
    targets = np.where(split["valid_mask"][:, None, :], split["Y"], 0)
    return tuple(
        torch.from_numpy(array).to(device)
        for array in (history, targets, split["valid_mask"])
    )


@torch.inference_mode()
def score(model, validation, mean, scale, batch_size):
    model.eval()
    history, target, valid = validation
    errors = []
    for start in range(0, len(history), batch_size):
        end = start + batch_size
        predicted_mph = model(history[start:end]) * scale + mean
        errors.append((predicted_mph - target[start:end]).abs().cpu())
    error = torch.cat(errors).numpy().transpose(0, 2, 1)
    valid_errors = error[valid.cpu().numpy()]
    if not np.isfinite(valid_errors).all():
        raise RuntimeError("Validation predictions contain nonfinite speeds.")
    return float(valid_errors.mean(dtype=np.float64)), valid_errors.mean(axis=0, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, help="Optional saved training statistics.")
    parser.add_argument("--checkpoint", type=Path, default=Path("gru_checkpoint.pt"))
    parser.add_argument("--report", type=Path, default=Path("gru_validation.txt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=549)
    parser.add_argument("--neighbors", type=int, default=0, help="Nearby sensors to average. Zero trains the plain GRU.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    train = read_split(args.data_dir, "train")
    validation = read_split(args.data_dir, "validation")
    sensor_ids, mean, scale = training_normalization(train, args.normalization)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Normalization requires finite means and positive standard deviations.")
    for split in (train, validation):
        if not np.array_equal(split["sensor_ids"], sensor_ids):
            raise ValueError("Normalization sensor order differs from the released data.")
    if not 0 <= args.neighbors < len(sensor_ids):
        parser.error("--neighbors must be nonnegative and smaller than the number of sensors")
    neighbors = None
    if args.neighbors:
        neighbors = nearest_sensors(args.data_dir / "sensor_metadata.csv", sensor_ids, args.neighbors)

    train_batch = prepare_tensors(train, mean, scale, device, neighbors)
    validation_batch = prepare_tensors(validation, mean, scale, device, neighbors)
    train_history, train_target, train_valid = train_batch
    count_valid = int(validation["valid_mask"].sum())
    horizon = train_target.size(1)
    del train, validation
    mean_tensor = torch.from_numpy(mean).to(device)
    scale_tensor = torch.from_numpy(scale).to(device)

    model_config = {
        "num_sensors": len(sensor_ids),
        "horizon": horizon,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
    }
    extra_checkpoint = {}
    title = "CS549 Step 3 - Plain GRU validation"
    input_description = "A single GRU processes the speed history across all sensors."
    if neighbors is not None:
        model_config["use_neighbors"] = True
        extra_checkpoint["neighbor_indices"] = torch.from_numpy(neighbors.copy())
        title = "CS549 Step 4 - Nearby-sensor GRU validation"
        input_description = (
            f"The GRU processes speed histories and averages of the {args.neighbors} "
            "nearest sensors by geographic distance. Missing neighbors are skipped. "
            "An entirely missing neighborhood uses the focal sensor's training mean."
        )
    model = TrafficGRU(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    rows = [
        title,
        "",
        f"Hardware: {hardware}. PyTorch {torch.__version__}.",
        input_description,
        "The output head predicts corrections to the final observed speeds.",
        "Training-only per-sensor normalization. Nonfinite inputs are filled with the training mean.",
        "The training loss and validation scores exclude pairs marked invalid.",
        f"Seed {args.seed}, batch size {args.batch_size}, hidden size {args.hidden_size}, "
        f"dropout {args.dropout}, AdamW learning rate {args.learning_rate:g}.",
        f"Maximum {args.epochs} epochs with early stopping after {args.patience} epochs without improvement.",
        f"Validation uses {count_valid:,} sample-sensor pairs, or {count_valid * horizon:,} forecast values.",
        "",
        "Epoch   Validation MAE (mph)",
    ]
    print("\n".join(rows), flush=True)
    best_mae = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_history), device=device)
        for batch in order.split(args.batch_size):
            predicted = model(train_history[batch]) * scale_tensor + mean_tensor
            mask = train_valid[batch, None, :]
            error = (predicted - train_target[batch]).abs()
            loss = error.masked_fill(~mask, 0).sum() / (mask.sum() * horizon).clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        mae, _ = score(model, validation_batch, mean_tensor, scale_tensor, args.batch_size)
        row = f"{epoch:>5}   {mae:>20.4f}"
        rows.append(row)
        print(row, flush=True)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "normalization_mean": mean_tensor.cpu(),
                    "normalization_std": scale_tensor.cpu(),
                    "sensor_ids": sensor_ids.tolist(),
                    "epoch": epoch,
                    "validation_mae": mae,
                    **extra_checkpoint,
                },
                args.checkpoint,
            )
        if epoch - best_epoch >= args.patience:
            break

    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    mae, by_horizon = score(model, validation_batch, mean_tensor, scale_tensor, args.batch_size)
    np.testing.assert_allclose(mae, best_mae, atol=1e-6, rtol=0)
    rows.extend([
        "",
        f"Reloaded best checkpoint from epoch {best_epoch}. Validation MAE {mae:.4f} mph.",
        "",
        "Minutes    Validation MAE (mph)",
    ])
    rows.extend(f"{index * 5:>7}    {value:>20.4f}" for index, value in enumerate(by_horizon, 1))
    args.report.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows[-(horizon + 4):]), flush=True)


if __name__ == "__main__":
    main()

