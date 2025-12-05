# A Holistic Fusion Framework for Cross-Domain Sparse Event Detection

This is an implementation of "A Holistic Fusion Framework for Cross-Domain Sparse Event Detection in Multi-Source Sensor Networks"

## Overview

This repository contains the implementation of a holistic fusion framework that addresses Cross-Domain Sparse Event Detection (CD-SED) by simultaneously tackling three challenges:
- **Heterogeneous multi-sensor fusion**: Integrating high-frequency local sensors with low-frequency contextual data
- **Extreme event sparsity**: Handling class imbalance (Background: 95.9%, Events: 4.1%)
- **Domain shift**: Generalizing across different agricultural environments (rice, wheat, corn)

## Key Features

- **Hybrid Multi-Scale Encoder**: CNN-LSTM-Transformer architecture for multi-rate sensor fusion
- **Joint Learning Objective**: Prototypical Networks + DANN for sparsity and domain alignment
- **Anti-Leakage Temporal Protocol**: Rigorous Event Package (EP) based validation protocol
- **Zero-Target-Label UDA**: Strict unsupervised domain adaptation with no target supervision

## Architecture

```
Input: 4h windows (1h stride)
├── High-frequency stream (20min): EC, soil_T, soil_m
└── Low-frequency stream (daily): T_min, T_mean, T_max, precipitation, sunshine

Encoder: CNN → LSTM → Transformer (128-dim embedding)
├── CNN: 3 layers (kernels: 8/5/3, channels: 64/128/128)
├── LSTM: 1 layer (hidden: 128)
└── Transformer: 2 layers, 4 heads

Joint Objective:
├── Prototypical Head (N=3 ways, K=5 shots, Q=15 queries)
└── DANN Head (GRL λ=0.1)
```

## Results

| Metric | Value |
|--------|-------|
| Macro-F1 | 0.878 ± 0.015 |
| Best Run F1 | 0.903 |
| AUC | 0.969 ± 0.007 |
| ECE | 0.030 |
| Event-F1 | 0.86 |
| Onset MAE | 38 min |

## Installation

```bash
# Create conda environment
conda create -n cd-sed python=3.8
conda activate cd-sed

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Data Preparation

**Note on Data**: The original dataset used in our paper was collected from agricultural IoT deployments in collaboration with industry partners and contains proprietary information that cannot be publicly released. To enable reproducibility and testing of our framework, we provide a data generation script that creates synthetic sensor data following the same statistical characteristics and temporal patterns as described in the paper.

**Option A: Generate Synthetic Data (Recommended)**

```bash
# Generate synthetic sensor data in CSV format
python scripts/generate_raw_sensor_data.py \
    --output_dir ./data/raw \
    --duration_source 70 \
    --duration_target 42 \
    --seed 42
```

This creates:
- Raw time-series sensor data (CSV format)
- High-frequency sensors: EC, soil_temp, soil_moisture (20-min intervals)
- Low-frequency weather: temperature, precipitation, sunshine (daily)
- Event annotations: Fertilization and Irrigation events

**Option B: Use Your Own Data**

Place your raw CSV files in the following structure:
```
data/raw/
├── hainan_rice/
│   ├── sensor_data.csv
│   ├── weather_data.csv
│   └── event_annotations.csv
├── wheat/
│   └── ...
└── corn/
    └── ...
```

### 2. Verify Data Pipeline (Optional)

```bash
# Test complete preprocessing pipeline
python scripts/test_data_pipeline.py --duration 7
```

This verifies:
- ✓ Sliding window creation (4h windows, 1h stride)
- ✓ Event Package (EP) protocol with anti-leakage constraints
- ✓ Train/val split with guard bands
- ✓ Feature extraction and normalization

### 3. Preprocess Data

```bash
# Process raw sensor data into training-ready format
python scripts/preprocess_data.py \
    --raw_data_dir ./data/raw \
    --output_dir ./data/processed \
    --config configs/proto_dann.yaml
```

This performs the **complete preprocessing pipeline** described in Paper Section 3.2:
- Sliding window creation (4h windows, 1h stride)
- Event Package (EP) anti-leakage protocol
- Train/validation split with guard bands
- Feature extraction and normalization

**Note:** The training script (`train.py`) can also load data directly from raw CSV files if preprocessed data is not available. The preprocessing will be performed automatically and cached for future use.

### 4. Training

```bash
python train.py \
    --config configs/proto_dann.yaml \
    --data_dir ./data/processed \
    --save_dir ./checkpoints \
    --num_runs 5
```

Training parameters:
- `--config`: Configuration file path (default: configs/proto_dann.yaml)
- `--data_dir`: Path to data directory - can be either processed (.npy files) or raw (CSV files) (**required**)
- `--save_dir`: Directory to save checkpoints (default: checkpoints)
- `--num_runs`: Number of independent runs (default: 5)
- `--seeds`: Random seeds for runs (default: [42, 43, 44, 45, 46])

### 5. Evaluation

```bash
python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --test_domains wheat,corn \
    --output_dir results/
```

## Data Processing Pipeline

The framework implements the complete preprocessing pipeline from the paper:

```
Raw CSV → Sliding Windows → EP Protocol → Train/Val Split → Training
    ↓            ↓               ↓              ↓
  20-min      4h windows    ±4h packages   Anti-leakage
  intervals   1h stride     Event packages  Guard bands
```

Key features:
- **Raw Data Input**: CSV time-series (not pre-windowed)
- **EP Protocol**: Event Package with ±4h neighborhoods
- **Anti-Leakage**: Guard bands, weekly blocking, priority constraints
- **Automatic**: All preprocessing integrated in `load_domain_data()`

## Project Structure

```
cd-sed-framework/
├── configs/                         # Configuration files
│   └── proto_dann.yaml             # Main config
├── models/                          # Model implementations
│   ├── encoder.py                  # Hybrid encoder
│   ├── proto_head.py               # Prototypical head
│   ├── dann_head.py                # DANN head
│   └── framework.py                # Full framework
├── utils/                           # Utilities
│   ├── data_loader.py              # Data loading
│   ├── ep_protocol.py              # Event Package protocol
│   └── metrics.py                  # Evaluation metrics
├── scripts/                         # Data generation & testing
│   ├── generate_raw_sensor_data.py # Generate synthetic sensor data
│   ├── generate_sample_data.py     # Alternative data generator
│   ├── preprocess_data.py          # Preprocess raw data
│   ├── test_data_pipeline.py       # Test preprocessing pipeline
│   ├── verify_data.py              # Data verification
│   ├── verify_data_simple.py       # Simple data verification
│   └── select_best_model.py        # Model selection script
├── train.py                         # Training script
├── evaluate.py                      # Evaluation script
├── example_usage.py                 # Usage examples
├── setup.py                         # Package setup
└── requirements.txt                 # Dependencies
```

## Data Format

Expected input format:
- High-frequency sensors (20-min intervals): `ec`, `soil_temp`, `soil_moisture`
- Low-frequency weather (daily): `t_min`, `t_mean`, `t_max`, `precipitation`, `sunshine_hours`
- Event labels: `Background (0)`, `Fertilization (1)`, `Irrigation (2)`
