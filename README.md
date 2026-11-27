# ResiFormer

A lightweight PyTorch anomaly detection framework and plug-and-play SCADA/CPS Model Registry for multivariate industrial time-series monitoring.

## Components

- **Drift-Stabilized Input Gating:** Fits per-channel stationarity weights directly on nominal commissioning blocks prior to optimization.
- **Causal Pre-LN Multi-Head Self-Attention Encoder:** Fused-QKV causal attention module feeding both a compact Latent-Query Temporal Bottleneck and a zero-diagonal cross-channel spatial precision layer via per-channel sigmoid gating.
- **Causal One-Step Transition Head:** Forecasts next-step gated telemetry from causal hidden states.
- **Log-Damped Subsystem Scoring:** Normalizes per-channel temporal and transition errors against normal-regime scales and aggregates channel residuals using parameter-free log-damped weights against a calibration quantile threshold.

## Repository Structure

```text
.
├── ResiFormer/                     # Core PyTorch models, data loaders, runner, verifier, & CLI scorer
│   ├── models.py                   # ResiFormer, ablations, & comparator baselines
│   ├── data.py                     # Chronological data splitters for SKAB, SWaT, and HAI exports
│   ├── swat_merged.py              # SWaT merged CSV chronological loader
│   ├── run.py                      # End-to-end fitting, calibration, scoring, & CPU profiling CLI
│   ├── evaluate.py                 # Window/event metrics, delay curves, & sensitivity computation
│   ├── verify.py                   # Post-run integrity checks on saved predictions and metrics
│   ├── predict.py                  # Standalone inference script using saved scalers & weights
│   ├── check_source.py             # Dataset integrity check utility
│   └── data/                       # Packaged SKAB sample datasets & notices
├── gerd_resilience_framework/      # Modular Model Registry & Flask alerting service
│   ├── app.py                      # Flask prediction web API
│   ├── src/
│   │   ├── models/                 # BaseModel, ModelRegistry, & ResiFormer detector wrapper
│   │   ├── components/             # DataIngestion, DataTransformation, ModelTrainer, ModelEvaluation
│   │   └── pipeline/               # Training & prediction pipelines
│   └── templates/                  # HTML frontend templates
└── requirements.txt                # Python package dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## CLI Usage (`ResiFormer/`)

Run training, calibration, and scoring on local telemetry:

```bash
cd ResiFormer

# Run on included 8-run SKAB directory
python run.py --dataset skab --data data/skab --out out_skab8 --seed 42

# Run on included 20-run SKAB directory
python run.py --dataset skab --data data/skab_full --out out_skab20 --seed 42

# Verify generated output artifacts
python verify.py --run out_skab8 --data data/skab

# Score an external CSV using saved scaler and model weights
python predict.py --run out_skab8 --input data/skab/valve1/10.csv --output predictions.csv
```

Run on external HAI (`--dataset hai`) or SWaT (`--dataset swat`) exports:

```bash
# HAI directory containing train*.csv.gz and test*.csv.gz
python run.py --dataset hai --data data/hai --out out_hai --seed 42

# Merged SWaT CSV
python run.py --dataset swat --merged /path/to/swat_merged.csv --out out_swat --seed 42
```

## Model Registry & Flask API (`gerd_resilience_framework/`)

```bash
cd gerd_resilience_framework
python src/pipeline/training_pipeline.py
python app.py
```
