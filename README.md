# CS549 traffic speed forecasting

This package predicts the next 12 five-minute speeds for each of 207 METR-LA sensors. The final model combines 85% nearby-sensor GRU predictions with 15% historical-average predictions. The nearby-sensor GRU uses the mean observed speed of each sensor's five closest geographic neighbors at each input step.

## Submission components

| Requirement | File |
| --- | --- |
| Training | [train_gru.py](train_gru.py) |
| Testing and prediction CSV | [create_gru_submission.py](create_gru_submission.py) |
| Validation and model comparison | [evaluate_models.py](evaluate_models.py) |
| Visualization | [plot_validation.py](plot_validation.py) |
| Trained weights | [Nearby-sensor GRU](cs549-neighbor-gru-best.pt) and [plain GRU](cs549-gru-best.pt) |
| Reproduced validation output | [Metrics](validation_metrics.json) and [horizon plot](validation_mae.png) |

## Setup

Use Python 3.12 and run the commands from this package's root. In PowerShell:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$pythonExe = ".\.venv\Scripts\python.exe"
```

The reported run used PyTorch 2.11.0 with CUDA 12.8 on an NVIDIA RTX 3060 Laptop GPU. To reproduce that GPU setup on a compatible Windows machine, install the matching wheel into the same environment:

```powershell
& $pythonExe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Copy the five released files from the [course starter repository](https://github.com/STAI-SDSU/cs549-traffic-forecasting) into a local `data/` folder:

```text
data/
  train.npz
  validation.npz
  test_features.npz
  sample_submission.csv
  sensor_metadata.csv
```

## Reproduce the results with the included checkpoints

```powershell
& $pythonExe evaluate_models.py --output validation_metrics.json
& $pythonExe plot_validation.py --metrics validation_metrics.json --output validation_mae.png
& $pythonExe create_gru_submission.py --output run/submission.csv
```

The evaluation script fits both course baselines on the training split and scores all five models on the same validation mask. It writes overall MAE, RMSE, MAPE, and MAE for the 12 horizons. The testing script runs the final blend on the released test inputs. It checks that the generated CSV contains 1,517,292 required IDs in the exact sample order and finite predictions in the 0 to 100 mph range. Validation scores use the released validation labels.

## Retrain the GRUs

```powershell
New-Item -ItemType Directory -Force run | Out-Null
& $pythonExe train_gru.py --data-dir data --device auto --checkpoint run/plain.pt --report run/plain.txt
& $pythonExe train_gru.py --data-dir data --device auto --neighbors 5 --checkpoint run/nearby.pt --report run/nearby.txt
& $pythonExe evaluate_models.py --plain-checkpoint run/plain.pt --neighbor-checkpoint run/nearby.pt --output run/validation_metrics.json
& $pythonExe plot_validation.py --metrics run/validation_metrics.json --output run/validation_mae.png
& $pythonExe create_gru_submission.py --checkpoint run/nearby.pt --output run/submission.csv
```

Training uses seed 549, per-sensor normalization fitted on valid training histories, and masked MAE in mph. The best validation checkpoint is selected over at most 30 epochs. Auto mode uses CUDA when available. CPU and GPU calculations can differ slightly, and scores from retraining may vary with hardware and library versions. The included checkpoints are the ones used for the reported result.

## Expected validation results

| Model | MAE (mph) |
| --- | ---: |
| Linear regression | 3.8408 |
| Historical average | 4.5523 |
| Plain GRU | 3.5304 |
| Nearby-sensor GRU | 3.5074 |
| Final 85/15 blend | 3.4506 |

The course supplied the two baseline scripts, data loader, metrics, and submission formatter. Those files are copied from the linked course repository. Development and verification of the GRU, blend, and project scripts used AI assistance.
