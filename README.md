# ResiFormer: Drift-Stabilized Dual-Head Spatio-Temporal Transformer for Real-Time Anomaly Detection in Industrial Cyber-Physical Systems

This repository contains the branch-free PyTorch codebase, multi-seed benchmark harness, Model Registry integration, verified experimental audit trails, and compiled IEEE Transactions manuscript (`paper_ieee/main.tex`, `paper_ieee/main.pdf`) for **ResiFormer**.

Across all datasets ($8$ to $79$ channels), **ResiFormer** executes the exact same branch-free architecture and scoring equations:
1. **Unsupervised Drift-Stabilized Input Gating ($g_j = \exp(-2.5\,\delta_j^2)$):** Fitted strictly on normal training blocks ($\mathcal{D}_{\text{fit}}$) prior to training to suppress chronic non-stationary ambient drift before cross-channel mixing.
2. **Fused-QKV Causal Pre-LN Multi-Head Self-Attention Encoder ($d_m=16, h=2$):** Single-pass causal sequence modeling outputting hidden states $H$ and head-averaged attention weights $\bar{A}$.
3. **State-Manifold Reconstruction Head ($\hat{X}_{\text{state}}$):** Fuses a $12$-scalar Latent-Query Temporal Bottleneck ($K=2, d_{\text{bot}}=6$) with a learned zero-diagonal cross-channel spatial precision layer ($W_{\text{sp}} \odot (1 - I_C)$) via a per-channel sigmoid gate $\sigma(\alpha)$.
4. **Causal One-Step Transition-Dynamics Head ($\hat{X}_{\text{dyn}}$):** Predicts $1$-step evolution directly from causal encoder states $H_{1:T-1}$.
5. **Attention-Weighted Log-Damped Subsystem Scoring:** Calibrates normal-regime scales ($s_{\text{st}} = Q_{0.95} + 0.05$, $s_{\text{dy}} = Q_{0.995} + 0.05$) strictly on $\mathcal{D}_{\text{fit}}$ and aggregates channel residuals using parameter-free log-damped weights $w_j \propto 1 + \log(1 + r_j)$ against a $99$th-percentile chronological calibration threshold $\tau_{0.99}$.

## Repository Structure

```text
.
├── ResiFormer/                     # Core benchmark suite, PyTorch models, & verification harness
│   ├── models.py                   # Branch-free ResiFormer, 4 controlled ablations, & 7 baselines (incl. Anomaly Transformer, TranAD, GDN, USAD)
│   ├── data.py                     # Zero-leakage chronological splitters for SKAB, SWaT, and complete HAI 21.03 (train1-3, test1-4)
│   ├── swat_merged.py              # SWaT merged CSV chronological loader & constant-channel filter
│   ├── run.py                      # End-to-end training (20 epochs, fit_cap=16384), calibration, scoring, & CPU profiling
│   ├── evaluate.py                 # Strict non-point-adjusted window metrics, PR/ROC-AUC, event delay, & lambda-sensitivity
│   ├── verify.py                   # Cryptographic SHA-256 & arithmetic verification of counts, events, and F1*
│   ├── predict.py                  # Standalone online inference check on serialized scalers & checkpoints
│   ├── check_source.py             # Static dataset/source integrity verification
│   ├── data/
│   │   ├── skab/                   # SKAB Valve-1 8-run chronological benchmark (included)
│   │   └── skab_full/              # SKAB Full 20-run dual-valve chronological benchmark (included)
│   └── evidence/                   # Audited 3-seed (42, 7, 19) outputs across SKAB-8, SKAB-20, HAI 21.03, and SWaT
│       ├── summary_3seed.csv       # 3-seed mean +/- SD metrics across all 12 variants & 4 suites
│       ├── sensitivity_3seed.csv   # 3-seed lambda-penalized F1* sensitivity table
│       ├── skab/, skab_full/, hai/, swat/           # Verified seed=42 checkpoints & CSVs
│       └── {skab8,skab20,hai,swat}_seed{7,19}/      # Verified tabular audit trails for seeds 7 & 19
├── paper_ieee/                     # Publication-grade single-author IEEE Transactions manuscript
│   ├── main.tex                    # IEEEtran LaTeX manuscript matching codebase line-for-line
│   ├── main.pdf                    # Compiled 9-page PDF
│   ├── references.bib              # Verified BibTeX bibliography
│   ├── IEEEtran.cls, IEEEtran.bst  # Official IEEEtran class and bibliography style
│   ├── make_figures.py             # Script to regenerate all 5 publication figures from verified CSVs
│   └── figs/                       # Vector PDF & 300-DPI PNG figures
└── gerd_resilience_framework/      # Modular plug-and-play Model Registry & Flask alerting service
    ├── app.py                      # Flask inference API
    └── src/
        ├── models/                 # BaseModel, ModelRegistry (@register_model), & ResiFormer plugin
        ├── components/             # DataIngestion, DataTransformation, ModelTrainer, ModelEvaluation
        └── pipeline/               # Training & Prediction pipelines
```

---

## Verified 3-Seed Results (`seed = 42, 7, 19`, Strict Non-Point-Adjusted Evaluation)

All models share an identical causal window ($T=16$, stride $1$), AdamW optimization ($20$ epochs, $\text{lr}=2\times 10^{-3}$, $\text{fit\_cap}=16{,}384$), unsupervised calibration quantile ($q = 0.99$ on $\mathcal{D}_{\text{cal}}$), and single-core CPU latency profiling (`torch.set_num_threads(1)`).

### 1. Benchmark Comparison Across Four CPS Suites

| Suite | Channels | Test Windows | Events | ResiFormer $F_1$ | PR-AUC | ROC-AUC | Detected Events | Mean FP | CPU $p_{50}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SKAB-8** | 8 | 2,355 | 3 | **0.6046 ± 0.0181** | **0.7419 ± 0.0166** | 0.8121 ± 0.0123 | 3.0 / 3 | **474** | 2.11 ms |
| **SKAB-20** | 8 | 7,636 | 7 | **0.7486 ± 0.0152** | 0.8643 ± 0.0035 | 0.8676 ± 0.0034 | 6.0 / 7 | 22 | 1.73 ms |
| **Complete HAI 21.03** (`train1–3`, `test1–4`) | 79 | 309,544 | 38 | **0.6773 ± 0.0043** | 0.6101 ± 0.0045 | 0.8788 ± 0.0009 | **36.0 / 38** | 2,882 | 1.44 ms |
| **SWaT** (Dec'15) | 44 | 449,889 | 35 | **0.7511 ± 0.0040** | **0.8033 ± 0.0019** | **0.9094 ± 0.0008** | 15.3 / 35 | 4,688 | 1.43 ms |

### 2. Four-Suite Macro-Average Summary (12 Audited Runs)

| Detector / Ablation | Macro-Mean $F_1$ | Macro-Mean PR-AUC | Macro-Mean ROC-AUC | Mean FP | CPU $p_{50}$ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest | 0.3688 | 0.6086 | 0.8218 | 3,811 | 3.86 |
| OC-SVM | 0.6184 | 0.7144 | 0.8303 | 10,873 | **0.44** |
| WindowAE | 0.5778 | 0.7023 | 0.8295 | 13,460 | 0.63 |
| USAD | 0.2710 | 0.3623 | 0.5175 | 3,917 | 0.79 |
| TranAD (`two_pass`) | 0.5090 | 0.6975 | 0.8214 | 65,716 | 1.79 |
| Anomaly Transformer | 0.5343 | 0.7080 | 0.8242 | 65,330 | 1.35 |
| GDN (`sensor_graph`) | 0.2648 | 0.4027 | 0.7199 | 2,218 | 0.90 |
| `w/o Drift Gate` | 0.5938 | 0.6393 | 0.7686 | 4,145 | 1.55 |
| `w/o Spatial W_sp` | 0.6825 | 0.7408 | 0.8611 | 2,177 | 1.51 |
| `w/o Attention` | 0.6870 | 0.7457 | 0.8604 | 2,140 | 1.76 |
| ResiFormer (`Plain`) | 0.6911 | **0.7572** | 0.8666 | 2,325 | 1.45 |
| **ResiFormer (Full)** | **0.6954** | 0.7549 | **0.8670** | **2,017** | 1.68 |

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

# Audit any completed directory
python verify.py --run evidence/repro_skab8 --data data/skab

# Standalone inference using saved scaler & checkpoint
python predict.py --run evidence/skab --input data/skab/valve1/10.csv --output sample_predictions.csv
```

### 3. Run on Complete HAI 21.03 and SWaT
- **HAI 21.03:** Download all official `train1.csv.gz`–`train3.csv.gz` and `test1.csv.gz`–`test4.csv.gz` from [icsdataset/hai](https://github.com/icsdataset/hai) into `ResiFormer/data/hai/`, then run:
  ```bash
  python run.py --dataset hai --out evidence/repro_hai --seed 42
  ```
- **SWaT:** Request access from [iTrust (SUTD)](https://www.sutd.edu.sg/itrust/) and supply `--merged` (or `--normal` and `--attack`):
  ```bash
  python run.py --dataset swat --merged /path/to/swat_merged.csv --out evidence/repro_swat --seed 42
  ```

### 4. Regenerate Figures & Compile IEEE Manuscript
```bash
cd paper_ieee
python make_figures.py
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
