"""
Verify Sample Data Format

This script verifies that the generated sample data has the correct format
and can be loaded by the data loader utilities.
"""

import os
import sys
import numpy as np
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.data_loader import load_processed_data, create_data_loaders


def verify_domain_data(data_dir, domain_name, config):
    """
    Verify data for a single domain.

    Args:
        data_dir: Root data directory
        domain_name: Name of domain to verify
        config: Configuration dictionary
    """
    print(f"\n{'='*60}")
    print(f"Verifying domain: {domain_name}")
    print(f"{'='*60}")

    try:
        # Load data
        data_dict = load_processed_data(data_dir, domain_name, config)

        # Check shapes
        high_freq = data_dict['high_freq']
        low_freq = data_dict['low_freq']
        labels = data_dict['labels']
        timestamps = data_dict['timestamps']

        n_samples = high_freq.shape[0]
        seq_len = high_freq.shape[1]
        high_freq_dim = high_freq.shape[2]
        low_freq_dim = low_freq.shape[1]

        print(f"\n✓ Data loaded successfully")
        print(f"  Number of samples: {n_samples}")
        print(f"  High-freq shape: {high_freq.shape} (expected: (n, 12, 3))")
        print(f"  Low-freq shape: {low_freq.shape} (expected: (n, 5))")
        print(f"  Labels shape: {labels.shape}")

        # Verify dimensions
        assert seq_len == 12, f"Expected seq_len=12, got {seq_len}"
        assert high_freq_dim == 3, f"Expected high_freq_dim=3, got {high_freq_dim}"
        assert low_freq_dim == 5, f"Expected low_freq_dim=5, got {low_freq_dim}"
        print(f"\n✓ Dimensions are correct")

        # Verify labels
        unique_labels = np.unique(labels)
        print(f"\n✓ Label statistics:")
        for label in range(3):
            count = (labels == label).sum()
            percentage = count / n_samples * 100
            class_name = config['data']['class_names'][label]
            print(f"    {class_name} ({label}): {count} ({percentage:.1f}%)")

        assert set(unique_labels).issubset({0, 1, 2}), f"Invalid labels found: {unique_labels}"
        print(f"\n✓ Labels are valid")

        # Check for NaN or Inf
        assert not np.isnan(high_freq).any(), "NaN values found in high_freq data"
        assert not np.isnan(low_freq).any(), "NaN values found in low_freq data"
        assert not np.isinf(high_freq).any(), "Inf values found in high_freq data"
        assert not np.isinf(low_freq).any(), "Inf values found in low_freq data"
        print(f"\n✓ No NaN or Inf values")

        # Check data ranges
        print(f"\n✓ Data value ranges:")
        print(f"    EC: [{high_freq[:,:,0].min():.2f}, {high_freq[:,:,0].max():.2f}]")
        print(f"    Soil temp: [{high_freq[:,:,1].min():.2f}, {high_freq[:,:,1].max():.2f}] °C")
        print(f"    Soil moisture: [{high_freq[:,:,2].min():.2f}, {high_freq[:,:,2].max():.2f}]")
        print(f"    T_min: [{low_freq[:,0].min():.2f}, {low_freq[:,0].max():.2f}] °C")
        print(f"    T_mean: [{low_freq[:,1].min():.2f}, {low_freq[:,1].max():.2f}] °C")
        print(f"    T_max: [{low_freq[:,2].min():.2f}, {low_freq[:,2].max():.2f}] °C")
        print(f"    Precipitation: [{low_freq[:,3].min():.2f}, {low_freq[:,3].max():.2f}] mm")
        print(f"    Sunshine: [{low_freq[:,4].min():.2f}, {low_freq[:,4].max():.2f}] hours")

        # Test creating data loaders
        print(f"\n✓ Testing data loader creation...")
        loader = create_data_loaders(data_dict, config, mode='standard', batch_size=32)
        print(f"    Standard loader created with {len(loader)} batches")

        # Get one batch
        batch = next(iter(loader))
        print(f"    Batch high_freq shape: {batch['high_freq'].shape}")
        print(f"    Batch low_freq shape: {batch['low_freq'].shape}")
        print(f"    Batch label shape: {batch['label'].shape}")

        print(f"\n{'='*60}")
        print(f"✓ {domain_name} verification PASSED")
        print(f"{'='*60}")

        return True

    except Exception as e:
        print(f"\n✗ Verification FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    Main verification function
    """
    print("\n" + "="*70)
    print("Sample Data Verification for CD-SED Framework")
    print("="*70)

    # Load config
    config_path = 'configs/proto_dann.yaml'
    if not os.path.exists(config_path):
        print(f"✗ Config file not found: {config_path}")
        return False

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Data directory
    data_dir = 'data/sample'
    if not os.path.exists(data_dir):
        print(f"✗ Data directory not found: {data_dir}")
        print("Please run: python scripts/generate_sample_data.py")
        return False

    # Verify all domains
    domains = ['hainan_rice', 'wheat', 'corn']
    results = {}

    for domain in domains:
        results[domain] = verify_domain_data(data_dir, domain, config)

    # Summary
    print("\n" + "="*70)
    print("Verification Summary")
    print("="*70)
    for domain, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {domain:20s}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print("\n" + "="*70)
        print("✓ All data verification checks PASSED!")
        print("="*70)
        print("\nYou can now run training with:")
        print("  python train.py --config configs/proto_dann.yaml \\")
        print("      --source_domains hainan_rice \\")
        print("      --target_domains wheat,corn \\")
        print("      --data_dir data/sample")
        print()
    else:
        print("\n✗ Some verification checks FAILED. Please check the errors above.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
