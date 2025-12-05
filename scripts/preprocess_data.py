"""
Data Preprocessing Script for CD-SED Framework
Paper Section 3.2: Data Preprocessing

This script preprocesses raw sensor data into training-ready format.

Pipeline:
1. Load raw CSV files (sensor_data.csv, weather_data.csv, event_annotations.csv)
2. Create sliding windows (4h size, 1h stride)
3. Apply Event Package (EP) anti-leakage protocol
4. Split into train/validation sets with guard bands
5. Extract and normalize features
6. Save preprocessed data as .npy files

Usage:
    python scripts/preprocess_data.py \
        --raw_data_dir ./data/raw \
        --output_dir ./data/processed \
        --config configs/proto_dann.yaml
"""

import os
import argparse
import yaml
import numpy as np
from pathlib import Path

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_domain_data


def preprocess_domain(raw_data_dir, output_dir, domain_name, config):
    """
    Preprocess a single domain.

    Args:
        raw_data_dir: Directory containing raw CSV files
        output_dir: Directory to save preprocessed data
        domain_name: Name of the domain (e.g., 'hainan_rice')
        config: Configuration dictionary
    """
    print(f"\n{'='*70}")
    print(f"Preprocessing domain: {domain_name}")
    print(f"{'='*70}")

    # Check if raw data exists
    raw_domain_path = os.path.join(raw_data_dir, domain_name)
    if not os.path.exists(raw_domain_path):
        print(f"Error: Raw data directory not found: {raw_domain_path}")
        return False

    # Required files
    required_files = ['sensor_data.csv', 'weather_data.csv', 'event_annotations.csv']
    for file in required_files:
        file_path = os.path.join(raw_domain_path, file)
        if not os.path.exists(file_path):
            print(f"Error: Required file not found: {file_path}")
            return False

    print(f"Raw data directory: {raw_domain_path}")
    print(f"Output directory: {output_dir}")

    try:
        # Load and preprocess data
        domain_data = load_domain_data(raw_data_dir, domain_name, config, split='both')

        train_data = domain_data['train']
        val_data = domain_data['val']
        statistics = domain_data['statistics']
        split_info = domain_data['split_info']

        # Create output directory
        output_domain_path = os.path.join(output_dir, domain_name)
        os.makedirs(output_domain_path, exist_ok=True)

        # Save training data
        print("\nSaving preprocessed data...")
        np.save(os.path.join(output_domain_path, 'train_high_freq.npy'), train_data['high_freq'])
        np.save(os.path.join(output_domain_path, 'train_low_freq.npy'), train_data['low_freq'])
        np.save(os.path.join(output_domain_path, 'train_labels.npy'), train_data['labels'])
        np.save(os.path.join(output_domain_path, 'train_timestamps.npy'), train_data['timestamps'])

        # Save validation data
        np.save(os.path.join(output_domain_path, 'val_high_freq.npy'), val_data['high_freq'])
        np.save(os.path.join(output_domain_path, 'val_low_freq.npy'), val_data['low_freq'])
        np.save(os.path.join(output_domain_path, 'val_labels.npy'), val_data['labels'])
        np.save(os.path.join(output_domain_path, 'val_timestamps.npy'), val_data['timestamps'])

        # Save normalization statistics
        np.savez(os.path.join(output_domain_path, 'normalization_stats.npz'), **statistics)

        # Save split info
        import json
        with open(os.path.join(output_domain_path, 'split_info.json'), 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        print(f"Preprocessed data saved to: {output_domain_path}")

        # Print summary
        print("\n" + "="*70)
        print("Preprocessing Summary")
        print("="*70)
        print(f"Domain: {domain_name}")
        print(f"\nData shapes:")
        print(f"  Train: {train_data['high_freq'].shape[0]} samples")
        print(f"    High-freq: {train_data['high_freq'].shape}")
        print(f"    Low-freq: {train_data['low_freq'].shape}")
        print(f"  Val: {val_data['high_freq'].shape[0]} samples")
        print(f"    High-freq: {val_data['high_freq'].shape}")
        print(f"    Low-freq: {val_data['low_freq'].shape}")

        print(f"\nClass distribution (Training):")
        for class_id in range(3):
            class_name = ['Background', 'Fertilization', 'Irrigation'][class_id]
            count = (train_data['labels'] == class_id).sum()
            percentage = count / len(train_data['labels']) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")

        print(f"\nClass distribution (Validation):")
        for class_id in range(3):
            class_name = ['Background', 'Fertilization', 'Irrigation'][class_id]
            count = (val_data['labels'] == class_id).sum()
            percentage = count / len(val_data['labels']) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")

        print(f"\nEvent Package split info:")
        print(f"  Train EPs: {split_info['train_eps']}")
        print(f"  Train BPs: {split_info['train_bps']}")
        print(f"  Val EPs: {split_info['val_eps']}")
        print(f"  Val BPs: {split_info['val_bps']}")
        print(f"  Rejected EPs: {split_info['rejected_eps']} (anti-leakage)")

        print(f"\nNormalization statistics:")
        print(f"  High-freq features: {len(statistics['high_freq_mean'])} features")
        print(f"    Mean range: [{statistics['high_freq_mean'].min():.3f}, {statistics['high_freq_mean'].max():.3f}]")
        print(f"    Std range: [{statistics['high_freq_std'].min():.3f}, {statistics['high_freq_std'].max():.3f}]")
        print(f"  Low-freq features: {len(statistics['low_freq_mean'])} features")
        print(f"    Mean range: [{statistics['low_freq_mean'].min():.3f}, {statistics['low_freq_mean'].max():.3f}]")
        print(f"    Std range: [{statistics['low_freq_std'].min():.3f}, {statistics['low_freq_std'].max():.3f}]")

        print("\n" + "="*70)
        print(f"✓ Domain '{domain_name}' preprocessed successfully!")
        print("="*70)

        return True

    except Exception as e:
        print(f"\nError during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess raw sensor data for CD-SED Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preprocess all domains
  python scripts/preprocess_data.py --raw_data_dir ./data/raw --output_dir ./data/processed

  # Preprocess specific domains
  python scripts/preprocess_data.py --raw_data_dir ./data/raw --output_dir ./data/processed --domains hainan_rice wheat

  # Use custom config
  python scripts/preprocess_data.py --raw_data_dir ./data/raw --output_dir ./data/processed --config configs/custom.yaml
        """
    )

    parser.add_argument('--raw_data_dir', type=str, required=True,
                       help='Directory containing raw CSV files for each domain')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Directory to save preprocessed .npy files')
    parser.add_argument('--config', type=str, default='configs/proto_dann.yaml',
                       help='Path to configuration file')
    parser.add_argument('--domains', type=str, nargs='+', default=None,
                       help='Specific domains to preprocess (default: all domains in raw_data_dir)')

    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from: {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Determine which domains to process
    if args.domains is not None:
        domains = args.domains
    else:
        # Find all subdirectories in raw_data_dir
        domains = [d for d in os.listdir(args.raw_data_dir)
                  if os.path.isdir(os.path.join(args.raw_data_dir, d))]

    if not domains:
        print(f"Error: No domains found in {args.raw_data_dir}")
        print("\nExpected directory structure:")
        print("  data/raw/")
        print("  ├── hainan_rice/")
        print("  │   ├── sensor_data.csv")
        print("  │   ├── weather_data.csv")
        print("  │   └── event_annotations.csv")
        print("  ├── wheat/")
        print("  │   └── ...")
        print("  └── corn/")
        print("      └── ...")
        return

    print("\n" + "="*70)
    print("CD-SED Framework Data Preprocessing")
    print("="*70)
    print(f"Raw data directory: {args.raw_data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Configuration: {args.config}")
    print(f"Domains to process: {', '.join(domains)}")
    print("="*70)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each domain
    results = {}
    for domain in domains:
        success = preprocess_domain(args.raw_data_dir, args.output_dir, domain, config)
        results[domain] = success

    # Print final summary
    print("\n\n" + "="*70)
    print("PREPROCESSING COMPLETE")
    print("="*70)

    successful = [d for d, success in results.items() if success]
    failed = [d for d, success in results.items() if not success]

    print(f"\nSuccessfully preprocessed: {len(successful)}/{len(domains)} domains")
    if successful:
        print("  ✓ " + "\n  ✓ ".join(successful))

    if failed:
        print(f"\nFailed: {len(failed)} domains")
        print("  ✗ " + "\n  ✗ ".join(failed))

    print("\n" + "="*70)
    print("Next steps:")
    print(f"  1. Verify data: python scripts/verify_data.py --data_dir {args.output_dir}")
    print(f"  2. Train model: python train.py --data_dir {args.output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()
