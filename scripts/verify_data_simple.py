"""
Simple Data Verification Script (without PyTorch dependency)

This script verifies that the generated sample data has the correct format.
"""

import os
import numpy as np
import yaml


def verify_domain_data(data_dir, domain_name, expected_config):
    """
    Verify data for a single domain.

    Args:
        data_dir: Root data directory
        domain_name: Name of domain to verify
        expected_config: Expected configuration
    """
    print(f"\n{'='*60}")
    print(f"Verifying domain: {domain_name}")
    print(f"{'='*60}")

    try:
        domain_path = os.path.join(data_dir, domain_name)

        # Load arrays
        high_freq = np.load(os.path.join(domain_path, 'high_freq.npy'))
        low_freq = np.load(os.path.join(domain_path, 'low_freq.npy'))
        labels = np.load(os.path.join(domain_path, 'labels.npy'))
        timestamps = np.load(os.path.join(domain_path, 'timestamps.npy'), allow_pickle=True)

        n_samples = high_freq.shape[0]
        seq_len = high_freq.shape[1]
        high_freq_dim = high_freq.shape[2]
        low_freq_dim = low_freq.shape[1]

        print(f"\n✓ Data loaded successfully")
        print(f"  Number of samples: {n_samples}")
        print(f"  High-freq shape: {high_freq.shape} (expected: (n, 12, 3))")
        print(f"  Low-freq shape: {low_freq.shape} (expected: (n, 5))")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Timestamps shape: {timestamps.shape}")

        # Verify dimensions
        assert high_freq.shape[0] == low_freq.shape[0] == labels.shape[0], \
            "Data arrays must have same number of samples"
        assert seq_len == 12, f"Expected seq_len=12, got {seq_len}"
        assert high_freq_dim == 3, f"Expected high_freq_dim=3, got {high_freq_dim}"
        assert low_freq_dim == 5, f"Expected low_freq_dim=5, got {low_freq_dim}"
        print(f"\n✓ Dimensions are correct")

        # Verify labels
        unique_labels = np.unique(labels)
        print(f"\n✓ Label statistics:")
        class_names = ['Background', 'Fertilization', 'Irrigation']
        for label in range(3):
            count = (labels == label).sum()
            percentage = count / n_samples * 100
            class_name = class_names[label]
            print(f"    {class_name} ({label}): {count} ({percentage:.1f}%)")

        assert set(unique_labels).issubset({0, 1, 2}), f"Invalid labels found: {unique_labels}"
        print(f"\n✓ Labels are valid (3 classes)")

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

        # Verify timestamps
        print(f"\n✓ Timestamp range:")
        print(f"    Start: {timestamps[0]}")
        print(f"    End: {timestamps[-1]}")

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
        results[domain] = verify_domain_data(data_dir, domain, {})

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
        print("\nThe sample data is ready to use. You can now:")
        print("  1. Install PyTorch: pip install torch")
        print("  2. Run training: python train.py --config configs/proto_dann.yaml \\")
        print("      --source_domains hainan_rice \\")
        print("      --target_domains wheat,corn \\")
        print("      --data_dir data/sample")
        print()
    else:
        print("\n✗ Some verification checks FAILED. Please check the errors above.")

    return all_passed


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
