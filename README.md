# ResiFormer: Low-Latency AI-Driven Anomaly Detection Framework for Critical Cyber-Physical Infrastructure

This repository contains the working codebase, benchmark harness, Model Registry integration, and verified experimental summaries for **ResiFormer**, a single-pass Transformer architecture with zero-diagonal cross-channel precision coupling, alarm-horizon temporal attention distillation, unsupervised stationarity/tail calibration, and attention-weighted subsystem residual scoring for real-time Cyber-Physical System (CPS) anomaly detection.

## Repository Structure

```text
.
├── ResiFormer/                     # Core benchmark suite, PyTorch models, & verification harness
│   ├── models.py                   # ResiFormer, TranAD (two_pass), USAD, Autoencoder, GDN (sensor_graph), IForest, OCSVM, Ablations
│   ├── data.py                     # Chronological 85/15 fit/calibration splitters for SKAB, SWaT, and HAI 21.03
│   ├── swat_merged.py              # SWaT merged CSV chronological loader & constant-channel filter
│   ├── run.py                      # End-to-end training, 99th-percentile calibration, scoring, & runtime profiling
│   ├── evaluate.py                 # Pointwise classification, PR/ROC-AUC, event delay, & lambda-sensitivity metrics
│   ├── verify.py                   # Cryptographic SHA-256 & arithmetic verification of counts, events, and F1*
│   ├── predict.py                  # Standalone online inference check on serialized scalers & checkpoints
│   ├── check_source.py             # Static dataset/source integrity verification
│   ├── data/
│   │   ├── skab/                   # SKAB Valve-1 8-run chronological benchmark (included)
│   │   └── skab_full/              # SKAB Full 20-run dual-valve chronological benchmark (included)
│   └── evidence/
│       ├── swat_seed42/            # Verified SWaT results (metrics, events, splits, sensitivity, .pt checkpoints)
│       ├── hai_seed42/             # Verified HAI 21.03 hydro/turbine results
│       ├── seed42/, seed7/, seed19/# Verified 3-seed SKAB-8 results
│       ├── skab_full_seed42/       # Verified SKAB-20 dual-valve results
│       └── paper_figs/             # 300 DPI publication figures generated from verified CSV outputs
└── gerd_resilience_framework/      # Modular plug-and-play Model Registry & Flask alerting service
    ├── app.py                      # Flask inference API
    └── src/
        ├── models/                 # BaseModel, ModelRegistry (@register_model), & ResiFormer plugin
        ├── components/             # DataIngestion, DataTransformation, ModelTrainer, ModelEvaluation
        └── pipeline/               # Training & Prediction pipelines
```

---

## Key Verified Results (ResiFormer vs. Baselines)

All models were trained strictly on normal fit windows, calibrated at the **99th percentile** on held-out normal calibration windows ($q = 0.99$, window length $T = 16$, stride $1$, 8 epochs, Adam $\text{lr} = 0.001$), and profiled single-threaded on CPU.

| Benchmark Suite | Test Windows ($N$) | Events | ResiFormer $F_1$ | PR-AUC | ROC-AUC | Detected Events | Mean Delay $\Delta t_D$ | Best Comparator $F_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SWaT** (44 ch, 1 Hz) | 449,889 | 35 | **0.7927** | **0.8206** | **0.9038** | **28 / 35** | **75.71 s** | 0.7276 (`Autoencoder`), 0.7236 (`TranAD`) |
| **HAI 21.03** (79 ch, 1 Hz) | 118,786 | 20 | **0.6057** | **0.5437** | **0.8713** | **19 / 20** | **27.42 s** | 0.5789 (`TranAD`, 17/20, 36.00 s) |
| **SKAB-8** (8 ch, 3 seeds) | 2,355 | 3 | **0.8052** (`0.8048 ± 0.0029`) | **0.9052** | **0.9124** | **3 / 3 fresh** | **2.67 s** ($F_1^* = \mathbf{0.4134}$) | 0.6556 (`Isolation Forest`, 3.00 s) |
| **SKAB-20** (8 ch, dual-valve) | 7,636 | 7 | **0.8316** | **0.9114** | **0.9090** | **7 / 7 fresh** | **28.71 s** | 0.8293 (`Autoencoder`), 0.6434 (`TranAD`) |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run on Included SKAB Benchmarks
```bash
cd ResiFormer

# Run 8-run Valve-1 suite (seed 42)
python run.py --dataset skab --data data/skab --out evidence/repro_skab8 --seed 42

# Run full 20-run dual-valve suite
python run.py --dataset skab --data data/skab_full --out evidence/repro_skab20 --seed 42

# Test standalone inference on stored SKAB-8 checkpoints
python predict.py --run evidence/seed42 --input data/skab/valve1/2.csv --output sample_predictions.csv
```

### 3. Run on HAI 21.03 and SWaT
- **HAI 21.03:** Download `train1.csv.gz` and `test2.csv.gz` from [icsdataset/hai](https://github.com/icsdataset/hai) into `ResiFormer/data/hai/`, then run:
  ```bash
  python run.py --dataset hai --out evidence/repro_hai --seed 42
  ```
- **SWaT:** Request access from [iTrust (SUTD)](https://www.sutd.edu.sg/itrust/) and supply `--merged` (or `--normal` and `--attack`):
  ```bash
  python run.py --dataset swat --merged /path/to/swat_merged.csv --out evidence/repro_swat --seed 42
  ```
