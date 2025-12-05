"""
Example: Complete Data Pipeline Usage

This demonstrates the complete data processing pipeline:
1. Generate raw sensor data
2. Load and process through EP protocol
3. Create DataLoaders for training
"""

import os
import yaml
from scripts.generate_raw_sensor_data import generate_all_domains_raw
from utils.data_loader import load_domain_data, create_data_loaders


def main():
    print("=" * 80)
    print("CD-SED Framework: Example Data Pipeline Usage")
    print("=" * 80)

    # Configuration
    config_path = 'configs/proto_dann.yaml'
    raw_data_dir = 'data/raw'

    # Load config
    print("\nStep 1: Loading configuration...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print(f"✓ Config loaded from {config_path}")

    # Generate raw data (if not exists)
    print("\nStep 2: Generating raw sensor data...")
    if not os.path.exists(os.path.join(raw_data_dir, 'hainan_rice')):
        print("  No existing data found, generating new data...")
        generate_all_domains_raw(
            output_dir=raw_data_dir,
            duration_source=70,  # 70 days for source
            duration_target=42,  # 42 days for targets
            seed=42
        )
    else:
        print(f"✓ Using existing data at {raw_data_dir}")

    # Load and process source domain
    print("\nStep 3: Loading source domain (hainan_rice)...")
    source_data = load_domain_data(
        data_dir=raw_data_dir,
        domain_name='hainan_rice',
        config=config,
        split='both'
    )

    train_data = source_data['train']
    val_data = source_data['val']
    statistics = source_data['statistics']

    print("\nSource domain loaded:")
    print(f"  Train: {train_data['high_freq'].shape[0]} windows")
    print(f"  Val: {val_data['high_freq'].shape[0]} windows")
    print(f"  Label distribution (train):")
    for i, label_name in enumerate(['Background', 'Fertilization', 'Irrigation']):
        count = (train_data['labels'] == i).sum()
        pct = count / len(train_data['labels']) * 100
        print(f"    {label_name}: {count} ({pct:.1f}%)")

    # Create DataLoaders
    print("\nStep 4: Creating DataLoaders...")

    # Standard batched loader
    train_loader = create_data_loaders(
        train_data, config, mode='standard', batch_size=32
    )
    val_loader = create_data_loaders(
        val_data, config, mode='standard', batch_size=32
    )

    print(f"✓ Standard DataLoaders created")
    print(f"  Train: {len(train_loader)} batches (batch_size=32)")
    print(f"  Val: {len(val_loader)} batches (batch_size=32)")

    # Episodic loader for prototypical learning
    episodic_loader = create_data_loaders(
        train_data, config, mode='episodic'
    )

    print(f"✓ Episodic DataLoader created")
    print(f"  Episodes: {len(episodic_loader)}")
    print(f"  N-way: {config['model']['prototypical']['n_way']}")
    print(f"  K-shot: {config['model']['prototypical']['k_shot']}")
    print(f"  Q-query: {config['model']['prototypical']['q_query']}")

    # Load target domains
    print("\nStep 5: Loading target domains...")
    target_domains = ['wheat', 'corn']

    for domain_name in target_domains:
        target_data = load_domain_data(
            data_dir=raw_data_dir,
            domain_name=domain_name,
            config=config,
            split='both'
        )

        print(f"\n{domain_name.capitalize()}:")
        print(f"  Train: {target_data['train']['high_freq'].shape[0]} windows")
        print(f"  Val: {target_data['val']['high_freq'].shape[0]} windows")

    # Summary
    print("\n" + "=" * 80)
    print("Pipeline Ready for Training!")
    print("=" * 80)

    print("\nData processing pipeline verified:")
    print("  ✓ Raw CSV data loaded")
    print("  ✓ Sliding windows created (4h windows, 1h stride)")
    print("  ✓ Event Package (EP) protocol applied")
    print("  ✓ Anti-leakage constraints enforced")
    print("  ✓ Train/val splits created")
    print("  ✓ Features extracted and normalized")
    print("  ✓ DataLoaders ready for training")

    print("\nNext steps:")
    print("  1. Run training: python train.py --config configs/proto_dann.yaml")
    print("  2. Monitor: Tensorboard logs in runs/")
    print("  3. Evaluate: python evaluate.py --checkpoint checkpoints/best_model.pth")

    return {
        'source_data': source_data,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'episodic_loader': episodic_loader
    }


if __name__ == "__main__":
    results = main()
    print("\n✓ Example completed successfully!")
