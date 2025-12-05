"""
Generate Sample Data for CD-SED Framework

This script generates synthetic sensor data for three agricultural domains:
- hainan_rice (source domain)
- wheat (target domain)
- corn (target domain)

Data includes:
- High-frequency sensors: EC, soil temperature, soil moisture (20-min intervals)
- Low-frequency weather: T_min, T_mean, T_max, precipitation, sunshine (daily)
- Event labels: Background (0), Fertilization (1), Irrigation (2)
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import argparse


def generate_sensor_data(n_samples, domain_name, seed=42):
    """
    Generate synthetic sensor data for a specific domain.

    Args:
        n_samples: Number of 4-hour windows to generate
        domain_name: Name of domain (e.g., 'hainan_rice', 'wheat', 'corn')
        seed: Random seed for reproducibility

    Returns:
        dict with keys: 'high_freq', 'low_freq', 'labels', 'timestamps'
    """
    np.random.seed(seed)

    # Configuration
    seq_len = 12  # 4 hours / 20 minutes = 12 time steps per window
    high_freq_dim = 3  # EC, soil_temp, soil_moisture
    low_freq_dim = 5  # t_min, t_mean, t_max, precipitation, sunshine_hours

    # Domain-specific parameters (simulate different domains)
    domain_params = {
        'hainan_rice': {
            'ec_mean': 1.5, 'ec_std': 0.3,
            'soil_temp_mean': 28.0, 'soil_temp_std': 3.0,
            'soil_moisture_mean': 0.65, 'soil_moisture_std': 0.12,
            't_min_mean': 22.0, 't_min_std': 3.0,
            't_mean_mean': 27.0, 't_mean_std': 2.5,
            't_max_mean': 32.0, 't_max_std': 3.5,
            'precip_mean': 8.0, 'precip_std': 12.0,
            'sunshine_mean': 6.5, 'sunshine_std': 2.5,
            'event_prob': 0.041  # 4.1% event rate
        },
        'wheat': {
            'ec_mean': 1.2, 'ec_std': 0.25,
            'soil_temp_mean': 18.0, 'soil_temp_std': 4.0,
            'soil_moisture_mean': 0.45, 'soil_moisture_std': 0.15,
            't_min_mean': 8.0, 't_min_std': 4.0,
            't_mean_mean': 15.0, 't_mean_std': 3.5,
            't_max_mean': 22.0, 't_max_std': 4.5,
            'precip_mean': 5.0, 'precip_std': 8.0,
            'sunshine_mean': 7.5, 'sunshine_std': 2.0,
            'event_prob': 0.041
        },
        'corn': {
            'ec_mean': 1.3, 'ec_std': 0.28,
            'soil_temp_mean': 22.0, 'soil_temp_std': 3.5,
            'soil_moisture_mean': 0.55, 'soil_moisture_std': 0.13,
            't_min_mean': 15.0, 't_min_std': 3.5,
            't_mean_mean': 22.0, 't_mean_std': 3.0,
            't_max_mean': 28.0, 't_max_std': 4.0,
            'precip_mean': 6.0, 'precip_std': 10.0,
            'sunshine_mean': 8.0, 'sunshine_std': 2.2,
            'event_prob': 0.041
        }
    }

    params = domain_params[domain_name]

    # Initialize arrays
    high_freq = np.zeros((n_samples, seq_len, high_freq_dim))
    low_freq = np.zeros((n_samples, low_freq_dim))
    labels = np.zeros(n_samples, dtype=np.int64)
    timestamps = []

    # Generate timestamps (starting from Jan 1, 2024)
    start_date = datetime(2024, 1, 1, 0, 0, 0)

    # Generate data for each sample
    for i in range(n_samples):
        # Timestamp for this window
        window_time = start_date + timedelta(hours=i)
        timestamps.append(window_time)

        # Generate label (sparse events: 95.9% background, 4.1% events)
        if np.random.random() > params['event_prob']:
            label = 0  # Background
        else:
            # Randomly choose between Fertilization (1) or Irrigation (2)
            label = np.random.choice([1, 2])
        labels[i] = label

        # Generate high-frequency sensor data (12 time steps)
        for t in range(seq_len):
            # EC (Electrical Conductivity) - affected by fertilization events
            ec_base = np.random.normal(params['ec_mean'], params['ec_std'])
            if label == 1:  # Fertilization increases EC
                ec_base += np.random.uniform(0.3, 0.8)
            high_freq[i, t, 0] = max(0.1, ec_base)

            # Soil Temperature (°C) - daily cycle
            hour_in_day = (window_time.hour + t * 0.33) % 24
            temp_cycle = 2.0 * np.sin((hour_in_day - 6) * np.pi / 12)
            soil_temp = np.random.normal(params['soil_temp_mean'], params['soil_temp_std']) + temp_cycle
            high_freq[i, t, 1] = soil_temp

            # Soil Moisture (%) - affected by irrigation events
            moisture_base = np.random.normal(params['soil_moisture_mean'], params['soil_moisture_std'])
            if label == 2:  # Irrigation increases moisture
                moisture_base += np.random.uniform(0.1, 0.3)
            high_freq[i, t, 2] = np.clip(moisture_base, 0.0, 1.0)

        # Generate low-frequency weather data (daily)
        # Temperature min
        low_freq[i, 0] = np.random.normal(params['t_min_mean'], params['t_min_std'])
        # Temperature mean
        low_freq[i, 1] = np.random.normal(params['t_mean_mean'], params['t_mean_std'])
        # Temperature max
        low_freq[i, 2] = np.random.normal(params['t_max_mean'], params['t_max_std'])
        # Ensure t_min < t_mean < t_max
        low_freq[i, 0] = min(low_freq[i, 0], low_freq[i, 1] - 2)
        low_freq[i, 2] = max(low_freq[i, 2], low_freq[i, 1] + 2)

        # Precipitation (mm/day) - non-negative
        low_freq[i, 3] = max(0, np.random.normal(params['precip_mean'], params['precip_std']))

        # Sunshine hours - between 0 and 12
        low_freq[i, 4] = np.clip(np.random.normal(params['sunshine_mean'], params['sunshine_std']), 0, 12)

    # Convert timestamps to numpy array
    timestamps = np.array(timestamps, dtype='datetime64[s]')

    # Print statistics
    print(f"\n{domain_name} - Generated {n_samples} samples:")
    print(f"  Label distribution:")
    print(f"    Background (0): {(labels == 0).sum()} ({(labels == 0).sum()/n_samples*100:.1f}%)")
    print(f"    Fertilization (1): {(labels == 1).sum()} ({(labels == 1).sum()/n_samples*100:.1f}%)")
    print(f"    Irrigation (2): {(labels == 2).sum()} ({(labels == 2).sum()/n_samples*100:.1f}%)")
    print(f"  High-freq data shape: {high_freq.shape}")
    print(f"  Low-freq data shape: {low_freq.shape}")
    print(f"  Time range: {timestamps[0]} to {timestamps[-1]}")

    return {
        'high_freq': high_freq,
        'low_freq': low_freq,
        'labels': labels,
        'timestamps': timestamps
    }


def save_domain_data(data_dict, output_dir, domain_name):
    """
    Save domain data to disk in the expected format.

    Args:
        data_dict: Dictionary with 'high_freq', 'low_freq', 'labels', 'timestamps'
        output_dir: Root output directory
        domain_name: Name of the domain
    """
    # Create domain directory
    domain_dir = os.path.join(output_dir, domain_name)
    os.makedirs(domain_dir, exist_ok=True)

    # Save arrays
    np.save(os.path.join(domain_dir, 'high_freq.npy'), data_dict['high_freq'])
    np.save(os.path.join(domain_dir, 'low_freq.npy'), data_dict['low_freq'])
    np.save(os.path.join(domain_dir, 'labels.npy'), data_dict['labels'])
    np.save(os.path.join(domain_dir, 'timestamps.npy'), data_dict['timestamps'])

    print(f"✓ Saved {domain_name} data to {domain_dir}")


def generate_all_domains(output_dir, n_samples_source=5000, n_samples_target=3000, seed=42):
    """
    Generate sample data for all three domains.

    Args:
        output_dir: Root directory for saving data
        n_samples_source: Number of samples for source domain (hainan_rice)
        n_samples_target: Number of samples for each target domain
        seed: Random seed
    """
    print("=" * 70)
    print("Generating Sample Data for CD-SED Framework")
    print("=" * 70)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate source domain (hainan_rice) - more samples
    print("\n[1/3] Generating source domain: hainan_rice")
    rice_data = generate_sensor_data(n_samples_source, 'hainan_rice', seed=seed)
    save_domain_data(rice_data, output_dir, 'hainan_rice')

    # Generate target domain 1 (wheat)
    print("\n[2/3] Generating target domain: wheat")
    wheat_data = generate_sensor_data(n_samples_target, 'wheat', seed=seed+1)
    save_domain_data(wheat_data, output_dir, 'wheat')

    # Generate target domain 2 (corn)
    print("\n[3/3] Generating target domain: corn")
    corn_data = generate_sensor_data(n_samples_target, 'corn', seed=seed+2)
    save_domain_data(corn_data, output_dir, 'corn')

    # Create a README file
    readme_path = os.path.join(output_dir, 'README.txt')
    with open(readme_path, 'w') as f:
        f.write("Sample Data for CD-SED Framework\n")
        f.write("=" * 50 + "\n\n")
        f.write("This directory contains synthetic sensor data for three agricultural domains:\n\n")
        f.write(f"1. hainan_rice/ - Source domain ({n_samples_source} samples)\n")
        f.write(f"2. wheat/ - Target domain ({n_samples_target} samples)\n")
        f.write(f"3. corn/ - Target domain ({n_samples_target} samples)\n\n")
        f.write("Each domain contains:\n")
        f.write("  - high_freq.npy: (n_samples, 12, 3) - High-frequency sensor data\n")
        f.write("      Features: EC, soil_temp, soil_moisture (20-min intervals)\n")
        f.write("  - low_freq.npy: (n_samples, 5) - Low-frequency weather data\n")
        f.write("      Features: t_min, t_mean, t_max, precipitation, sunshine_hours (daily)\n")
        f.write("  - labels.npy: (n_samples,) - Event labels\n")
        f.write("      0: Background, 1: Fertilization, 2: Irrigation\n")
        f.write("  - timestamps.npy: (n_samples,) - Timestamps for each window\n\n")
        f.write("Data characteristics:\n")
        f.write("  - Window size: 4 hours\n")
        f.write("  - High-freq interval: 20 minutes (12 time steps per window)\n")
        f.write("  - Event sparsity: ~4.1% (Background: ~95.9%)\n")
        f.write("  - Domain shift: Different temperature/moisture ranges per crop\n")

    print(f"\n✓ Created README: {readme_path}")

    print("\n" + "=" * 70)
    print("Sample Data Generation Complete!")
    print("=" * 70)
    print(f"\nData saved to: {output_dir}")
    print("\nTo use this data:")
    print("  1. Update configs/proto_dann.yaml to point to this data directory")
    print("  2. Run training: python train.py --config configs/proto_dann.yaml")
    print("  3. Run evaluation: python evaluate.py --checkpoint checkpoints/best_model.pth")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate sample data for CD-SED Framework')
    parser.add_argument('--output_dir', type=str, default='./data/sample',
                        help='Output directory for generated data')
    parser.add_argument('--n_samples_source', type=int, default=5000,
                        help='Number of samples for source domain (hainan_rice)')
    parser.add_argument('--n_samples_target', type=int, default=3000,
                        help='Number of samples for each target domain')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    generate_all_domains(
        output_dir=args.output_dir,
        n_samples_source=args.n_samples_source,
        n_samples_target=args.n_samples_target,
        seed=args.seed
    )
