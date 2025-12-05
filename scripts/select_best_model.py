"""
Select Best Model from Multiple Training Runs

This script helps you identify and create a symlink/copy to the best model
from multiple training runs when you have files like:
- best_model_seed42.pth
- best_model_seed43.pth
- etc.

Usage:
    python scripts/select_best_model.py --checkpoint_dir checkpoints
"""

import os
import argparse
import torch
import shutil


def load_checkpoint_metrics(checkpoint_path, device='cpu'):
    """
    Load metrics from a checkpoint file.

    Args:
        checkpoint_path: path to checkpoint file
        device: torch device

    Returns:
        metrics: validation metrics dictionary
        epoch: best epoch number
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        metrics = checkpoint.get('val_metrics', {})
        epoch = checkpoint.get('epoch', -1)
        return metrics, epoch
    except Exception as e:
        print(f"Error loading {checkpoint_path}: {e}")
        return None, None


def main():
    parser = argparse.ArgumentParser(
        description='Select best model from multiple training runs'
    )
    parser.add_argument(
        '--checkpoint_dir', type=str, default='checkpoints',
        help='Directory containing checkpoint files'
    )
    parser.add_argument(
        '--metric', type=str, default='macro_f1',
        choices=['macro_f1', 'auc', 'accuracy'],
        help='Metric to use for selecting best model'
    )

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint_dir):
        print(f"Error: Checkpoint directory not found: {args.checkpoint_dir}")
        return

    print("="*70)
    print("Best Model Selection Tool")
    print("="*70)
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Selection metric: {args.metric}")
    print()

    # Find all checkpoint files
    checkpoint_files = [
        f for f in os.listdir(args.checkpoint_dir)
        if f.startswith('best_model_seed') and f.endswith('.pth')
    ]

    if not checkpoint_files:
        print("No checkpoint files found matching pattern: best_model_seed*.pth")
        print("\nLooking for any .pth files...")
        checkpoint_files = [
            f for f in os.listdir(args.checkpoint_dir)
            if f.endswith('.pth')
        ]
        if not checkpoint_files:
            print("No .pth files found in the checkpoint directory.")
            return
        print(f"Found {len(checkpoint_files)} .pth files:")
        for f in checkpoint_files:
            print(f"  - {f}")
        print("\nPlease ensure checkpoint files follow the naming pattern:")
        print("  best_model_seed<N>.pth")
        return

    print(f"Found {len(checkpoint_files)} checkpoint files:\n")

    # Load metrics from each checkpoint
    checkpoint_info = []

    for filename in sorted(checkpoint_files):
        filepath = os.path.join(args.checkpoint_dir, filename)
        metrics, epoch = load_checkpoint_metrics(filepath)

        if metrics is None:
            continue

        # Extract seed from filename
        try:
            seed = int(filename.replace('best_model_seed', '').replace('.pth', ''))
        except ValueError:
            seed = -1

        metric_value = metrics.get(args.metric, 0.0)

        checkpoint_info.append({
            'filename': filename,
            'filepath': filepath,
            'seed': seed,
            'epoch': epoch,
            'metric_value': metric_value,
            'metrics': metrics
        })

        print(f"  {filename}")
        print(f"    Seed: {seed}, Epoch: {epoch}")
        print(f"    {args.metric}: {metric_value:.4f}")
        if 'macro_precision' in metrics and 'macro_recall' in metrics:
            print(f"    Precision: {metrics['macro_precision']:.4f}, "
                  f"Recall: {metrics['macro_recall']:.4f}")
        if 'ece' in metrics:
            print(f"    ECE: {metrics['ece']:.4f}")
        print()

    if not checkpoint_info:
        print("Error: Could not load metrics from any checkpoint files.")
        return

    # Find best model
    best_checkpoint = max(checkpoint_info, key=lambda x: x['metric_value'])

    print("="*70)
    print("Best Model")
    print("="*70)
    print(f"File: {best_checkpoint['filename']}")
    print(f"Seed: {best_checkpoint['seed']}")
    print(f"Epoch: {best_checkpoint['epoch']}")
    print(f"{args.metric}: {best_checkpoint['metric_value']:.4f}")
    print()

    # Print all metrics for best model
    print("Full metrics:")
    for key, value in sorted(best_checkpoint['metrics'].items()):
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
    print()

    # Create symlink or copy
    best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')

    # Check if best_model.pth already exists
    if os.path.exists(best_model_path):
        # Check if it's already pointing to the best model
        if os.path.islink(best_model_path):
            current_target = os.readlink(best_model_path)
            if current_target == best_checkpoint['filename']:
                print(f"✓ best_model.pth already points to the best model")
                return

        response = input("best_model.pth already exists. Overwrite? [y/N]: ")
        if response.lower() != 'y':
            print("Cancelled.")
            return

        os.remove(best_model_path)

    # Try to create symlink, fall back to copy
    try:
        os.symlink(best_checkpoint['filename'], best_model_path)
        print(f"✓ Created symlink: best_model.pth -> {best_checkpoint['filename']}")
    except (OSError, NotImplementedError):
        shutil.copy2(best_checkpoint['filepath'], best_model_path)
        print(f"✓ Copied best model to: best_model.pth")

    print()
    print("="*70)
    print("Next Steps")
    print("="*70)
    print("To evaluate this model, run:")
    print()
    print(f"  python evaluate.py \\")
    print(f"    --checkpoint {args.checkpoint_dir}/best_model.pth \\")
    print(f"    --test_domains wheat,corn \\")
    print(f"    --data_dir data/raw")
    print()
    print("="*70)


if __name__ == "__main__":
    main()
