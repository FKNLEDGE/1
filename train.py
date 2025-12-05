"""
Training Script for CD-SED Framework
Paper Section 3.4.1: Training Protocol

Key features:
- Episodic prototypical training (N=3 ways, K=5 shots, Q=15 queries)
- Class-balanced sampling with replacement for extreme imbalance
- Adam optimizer with cosine decay
- Early stopping on source-validation macro-F1
- Five independent runs for stability assessment
"""

import os
import argparse
import yaml
import torch
import numpy as np
import random
from datetime import datetime
from tqdm import tqdm

from models.framework import PrototypicalDANNFramework
from utils.metrics import WindowLevelMetrics, CalibrationMetrics
from utils.data_loader import load_domain_data, load_processed_data, normalize_data


def load_source_data(data_dir, config):
    """
    Load source domain data for training and validation.
    Paper Section 3.4.1: Source training data with anti-leakage EP protocol

    Args:
        data_dir: Path to data directory (either processed or raw)
        config: Configuration dictionary

    Returns:
        source_data: Dictionary with 'train' and 'val' keys, each containing
                     (high_freq, low_freq, labels) tuples as tensors
    """
    source_domain = config['data']['source_domain']  # e.g., 'hainan_rice'

    print(f"Loading source domain: {source_domain}")

    # Check if preprocessed data exists
    processed_path = os.path.join(data_dir, source_domain)
    train_high_freq_path = os.path.join(processed_path, 'train_high_freq.npy')

    if os.path.exists(train_high_freq_path):
        # Load preprocessed data
        print("  Loading preprocessed data from .npy files...")

        # Load training data
        train_high_freq = np.load(os.path.join(processed_path, 'train_high_freq.npy'))
        train_low_freq = np.load(os.path.join(processed_path, 'train_low_freq.npy'))
        train_labels = np.load(os.path.join(processed_path, 'train_labels.npy'))

        # Load validation data
        val_high_freq = np.load(os.path.join(processed_path, 'val_high_freq.npy'))
        val_low_freq = np.load(os.path.join(processed_path, 'val_low_freq.npy'))
        val_labels = np.load(os.path.join(processed_path, 'val_labels.npy'))

        print(f"  Train: {len(train_labels)} samples")
        print(f"  Val: {len(val_labels)} samples")

        # Convert to tensors
        source_data = {
            'train': (
                torch.FloatTensor(train_high_freq),
                torch.FloatTensor(train_low_freq),
                torch.LongTensor(train_labels)
            ),
            'val': (
                torch.FloatTensor(val_high_freq),
                torch.FloatTensor(val_low_freq),
                torch.LongTensor(val_labels)
            )
        }

    else:
        # Load from raw CSV data with full preprocessing
        print("  Preprocessed data not found. Loading from raw CSV files...")
        print("  This will perform the complete preprocessing pipeline:")
        print("    - Sliding window creation (4h windows, 1h stride)")
        print("    - Event Package (EP) anti-leakage protocol")
        print("    - Train/validation split with guard bands")
        print("    - Feature extraction and normalization")

        # Check if raw data exists
        raw_data_dir = data_dir.replace('processed', 'raw') if 'processed' in data_dir else os.path.join(data_dir, '..', 'raw')
        raw_domain_path = os.path.join(raw_data_dir, source_domain)

        if not os.path.exists(raw_domain_path):
            raise FileNotFoundError(
                f"Neither preprocessed nor raw data found for domain '{source_domain}'.\n"
                f"Preprocessed path: {processed_path}\n"
                f"Raw path: {raw_domain_path}\n\n"
                f"Please either:\n"
                f"1. Run preprocessing: python scripts/preprocess_data.py --raw_data_dir {raw_data_dir} --output_dir {data_dir}\n"
                f"2. Generate data: python scripts/generate_raw_sensor_data.py --output_dir {raw_data_dir}"
            )

        # Load and preprocess from raw CSV
        domain_data = load_domain_data(raw_data_dir, source_domain, config, split='both')

        train_data = domain_data['train']
        val_data = domain_data['val']

        print(f"  Train: {len(train_data['labels'])} samples")
        print(f"  Val: {len(val_data['labels'])} samples")

        # Convert to tensors
        source_data = {
            'train': (
                torch.FloatTensor(train_data['high_freq']),
                torch.FloatTensor(train_data['low_freq']),
                torch.LongTensor(train_data['labels'])
            ),
            'val': (
                torch.FloatTensor(val_data['high_freq']),
                torch.FloatTensor(val_data['low_freq']),
                torch.LongTensor(val_data['labels'])
            )
        }

        # Save preprocessed data for future use
        print("  Saving preprocessed data for future use...")
        os.makedirs(processed_path, exist_ok=True)
        np.save(os.path.join(processed_path, 'train_high_freq.npy'), train_data['high_freq'])
        np.save(os.path.join(processed_path, 'train_low_freq.npy'), train_data['low_freq'])
        np.save(os.path.join(processed_path, 'train_labels.npy'), train_data['labels'])
        np.save(os.path.join(processed_path, 'val_high_freq.npy'), val_data['high_freq'])
        np.save(os.path.join(processed_path, 'val_low_freq.npy'), val_data['low_freq'])
        np.save(os.path.join(processed_path, 'val_labels.npy'), val_data['labels'])

        # Save normalization statistics
        if 'statistics' in domain_data:
            np.savez(os.path.join(processed_path, 'normalization_stats.npz'),
                     **domain_data['statistics'])

        print(f"  Preprocessed data saved to: {processed_path}")

    # Print class distribution
    train_labels_np = source_data['train'][2].numpy()
    val_labels_np = source_data['val'][2].numpy()

    print("\n  Source domain class distribution:")
    print("  Training set:")
    for class_id in range(3):
        class_name = ['Background', 'Fertilization', 'Irrigation'][class_id]
        count = (train_labels_np == class_id).sum()
        percentage = count / len(train_labels_np) * 100
        print(f"    {class_name}: {count} ({percentage:.1f}%)")

    print("  Validation set:")
    for class_id in range(3):
        class_name = ['Background', 'Fertilization', 'Irrigation'][class_id]
        count = (val_labels_np == class_id).sum()
        percentage = count / len(val_labels_np) * 100
        print(f"    {class_name}: {count} ({percentage:.1f}%)")

    return source_data


def load_target_data(data_dir, config):
    """
    Load target domain data (unlabeled).
    Paper Section 3.4.2: Target domain for unsupervised domain adaptation

    Args:
        data_dir: Path to data directory (either processed or raw)
        config: Configuration dictionary

    Returns:
        target_data: Tuple of (high_freq, low_freq) tensors (unlabeled)
                     Returns None if no target domain is specified
    """
    target_domains = config['data'].get('target_domains', [])

    if not target_domains:
        print("\nNo target domain specified. Training without domain adaptation.")
        return None

    # For simplicity, use the first target domain
    # In full experiments, you might want to combine multiple target domains
    target_domain = target_domains[0] if isinstance(target_domains, list) else target_domains

    print(f"\nLoading target domain: {target_domain}")

    # Check if preprocessed data exists
    processed_path = os.path.join(data_dir, target_domain)
    target_high_freq_path = os.path.join(processed_path, 'target_high_freq.npy')

    if os.path.exists(target_high_freq_path):
        # Load preprocessed data
        print("  Loading preprocessed data from .npy files...")

        target_high_freq = np.load(target_high_freq_path)
        target_low_freq = np.load(os.path.join(processed_path, 'target_low_freq.npy'))

        print(f"  Target: {len(target_high_freq)} samples (unlabeled)")

        # Convert to tensors
        target_data = (
            torch.FloatTensor(target_high_freq),
            torch.FloatTensor(target_low_freq)
        )

    else:
        # Load from raw CSV data
        print("  Preprocessed data not found. Loading from raw CSV files...")

        raw_data_dir = data_dir.replace('processed', 'raw') if 'processed' in data_dir else os.path.join(data_dir, '..', 'raw')
        raw_domain_path = os.path.join(raw_data_dir, target_domain)

        if not os.path.exists(raw_domain_path):
            print(f"  Warning: Target domain '{target_domain}' not found at {raw_domain_path}")
            print("  Training without domain adaptation.")
            return None

        # For target domain, we typically use all data (train+val) since we have no labels
        # But we still need to go through the preprocessing pipeline
        domain_data = load_domain_data(raw_data_dir, target_domain, config, split='both')

        # Combine train and val data (we ignore labels for target domain)
        train_data = domain_data['train']
        val_data = domain_data['val']

        # Concatenate train and val
        target_high_freq = np.concatenate([train_data['high_freq'], val_data['high_freq']], axis=0)
        target_low_freq = np.concatenate([train_data['low_freq'], val_data['low_freq']], axis=0)

        print(f"  Target: {len(target_high_freq)} samples (unlabeled)")

        # Convert to tensors
        target_data = (
            torch.FloatTensor(target_high_freq),
            torch.FloatTensor(target_low_freq)
        )

        # Save preprocessed data
        print("  Saving preprocessed data for future use...")
        os.makedirs(processed_path, exist_ok=True)
        np.save(os.path.join(processed_path, 'target_high_freq.npy'), target_high_freq)
        np.save(os.path.join(processed_path, 'target_low_freq.npy'), target_low_freq)
        print(f"  Preprocessed data saved to: {processed_path}")

    return target_data


def set_seed(seed):
    """
    Set random seeds for reproducibility.
    Paper Section 3.4.1: "Five independent runs, each initialized with different random seeds"
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_episode_sampler(high_freq_data, low_freq_data, labels, config):
    """
    Create episodic sampler for training.
    Paper Section 3.4.1: "N=3 classes, K=5 shots, Q=15 queries per class"
    """
    from models.proto_head import EpisodicSampler
    
    n_way = config['model']['prototypical']['n_way']
    k_shot = config['model']['prototypical']['k_shot']
    q_query = config['model']['prototypical']['q_query']
    
    sampler = EpisodicSampler(
        labels=labels,
        n_way=n_way,
        k_shot=k_shot,
        q_query=q_query
    )
    
    return sampler


def train_one_epoch(model, source_data, target_data, episode_sampler, 
                   optimizer, device, config):
    """
    Train for one epoch using episodic sampling.
    
    Args:
        model: PrototypicalDANNFramework
        source_data: tuple of (high_freq, low_freq, labels) for source domain
        target_data: tuple of (high_freq, low_freq) for target domain (unlabeled)
        episode_sampler: EpisodicSampler instance
        optimizer: PyTorch optimizer
        device: torch device
        config: configuration dictionary
        
    Returns:
        avg_loss: average loss for epoch
        avg_metrics: average metrics for epoch
    """
    model.train()
    
    source_high_freq, source_low_freq, source_labels = source_data
    target_high_freq, target_low_freq = target_data if target_data else (None, None)
    
    # Number of episodes per epoch
    n_episodes = config['training'].get('episodes_per_epoch', 100)
    
    total_loss = 0.0
    total_proto_loss = 0.0
    total_dann_loss = 0.0
    total_accuracy = 0.0
    
    for episode in range(n_episodes):
        # Get episode data
        support_idx, query_idx, support_labels, query_labels = episode_sampler.sample_episode()

        support_high_freq = source_high_freq[support_idx].to(device)
        support_low_freq = source_low_freq[support_idx].to(device)
        support_labels = support_labels.to(device)

        query_high_freq = source_high_freq[query_idx].to(device)
        query_low_freq = source_low_freq[query_idx].to(device)
        query_labels = query_labels.to(device)

        # Sample target batch for DANN
        if target_high_freq is not None:
            n_target_samples = query_high_freq.size(0)  # Same as query batch
            target_idx = torch.randint(0, len(target_high_freq), (n_target_samples,))
            
            target_high_freq_batch = target_high_freq[target_idx].to(device)
            target_low_freq_batch = target_low_freq[target_idx].to(device)
        else:
            target_high_freq_batch = None
            target_low_freq_batch = None
        
        loss, losses_dict, metrics_dict = model.forward_episode(
            support_high_freq, support_low_freq, support_labels,
            query_high_freq, query_low_freq, query_labels,
            target_high_freq_batch, target_low_freq_batch
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += losses_dict['total_loss']
        total_proto_loss += losses_dict['proto_loss']
        total_dann_loss += losses_dict['dann_loss']
        total_accuracy += metrics_dict['accuracy']
    
    # Average metrics
    avg_metrics = {
        'loss': total_loss / n_episodes,
        'proto_loss': total_proto_loss / n_episodes,
        'dann_loss': total_dann_loss / n_episodes,
        'accuracy': total_accuracy / n_episodes
    }
    
    return avg_metrics['loss'], avg_metrics


def validate(model, val_data, global_prototypes, device, config):
    """
    Validate on validation set using global prototypes.
    Paper Section 3.4.1: "Evaluation using global prototypes computed from source training"
    
    Args:
        model: PrototypicalDANNFramework
        val_data: tuple of (high_freq, low_freq, labels) for validation
        global_prototypes: precomputed global prototypes from source training
        device: torch device
        config: configuration dictionary
        
    Returns:
        metrics: validation metrics dictionary
    """
    model.eval()
    
    val_high_freq, val_low_freq, val_labels = val_data
    
    all_predictions = []
    all_probabilities = []
    
    # Batch validation
    batch_size = config['training']['batch_size']
    n_samples = len(val_labels)
    
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch_high_freq = val_high_freq[i:i+batch_size].to(device)
            batch_low_freq = val_low_freq[i:i+batch_size].to(device)
            
            # Predict using global prototypes
            predictions, probabilities = model.predict(
                batch_high_freq, batch_low_freq, global_prototypes
            )
            
            all_predictions.append(predictions.cpu())
            all_probabilities.append(probabilities.cpu())
    
    # Concatenate all batches
    all_predictions = torch.cat(all_predictions).numpy()
    all_probabilities = torch.cat(all_probabilities).numpy()
    val_labels_np = val_labels.numpy()
    
    # Compute metrics
    metrics = WindowLevelMetrics.compute_metrics(
        val_labels_np, all_predictions, all_probabilities
    )
    
    # Compute calibration metrics
    ece = CalibrationMetrics.expected_calibration_error(
        val_labels_np, all_probabilities, n_bins=10
    )
    brier = CalibrationMetrics.brier_score(val_labels_np, all_probabilities)
    
    metrics['ece'] = ece
    metrics['brier'] = brier
    
    return metrics


def train(config, source_data, target_data, save_dir, seed=42):
    """
    Complete training procedure for one run.
    
    Args:
        config: configuration dictionary
        source_data: dictionary with 'train' and 'val' keys
        target_data: tuple of (high_freq, low_freq) for target domain
        save_dir: directory to save checkpoints and logs
        seed: random seed
        
    Returns:
        best_metrics: best validation metrics
        training_history: list of metrics per epoch
    """
    # Set seed
    set_seed(seed)
    
    # Device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = PrototypicalDANNFramework(config).to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['max_epochs'],
        eta_min=config['training']['lr_min']
    )
    
    train_high_freq, train_low_freq, train_labels = source_data['train']
    episode_sampler = create_episode_sampler(
        train_high_freq, train_low_freq, train_labels, config
    )

    # Compute global prototypes from training data
    print("Computing global prototypes from training data...")
    model.eval()
    with torch.no_grad():
        train_embeddings = model.encoder(
            train_high_freq.to(device),
            train_low_freq.to(device)
        )
        global_prototypes = model.proto_head.compute_prototypes(
            train_embeddings,
            train_labels.to(device)
        )
    print(f"Global prototypes shape: {global_prototypes.shape}")
    
    # Training loop
    best_macro_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    training_history = []
    
    max_epochs = config['training']['max_epochs']
    patience = config['training']['early_stopping']['patience']
    
    print(f"\nStarting training for {max_epochs} epochs...")
    print("=" * 70)
    
    for epoch in range(max_epochs):
        # Train one epoch
        train_loss, train_metrics = train_one_epoch(
            model, source_data['train'], target_data, 
            episode_sampler, optimizer, device, config
        )
        
        # Validate on source-validation
        val_metrics = validate(
            model, source_data['val'], global_prototypes, device, config
        )
        
        # Update learning rate
        scheduler.step()
        
        # Log metrics
        epoch_metrics = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_accuracy': train_metrics['accuracy'],
            'val_macro_f1': val_metrics['macro_f1'],
            'val_precision': val_metrics['macro_precision'],
            'val_recall': val_metrics['macro_recall'],
            'val_accuracy': val_metrics['accuracy'],
            'val_ece': val_metrics['ece'],
            'val_brier': val_metrics['brier'],
            'lr': optimizer.param_groups[0]['lr']
        }
        training_history.append(epoch_metrics)
        
        # Print progress
        if (epoch + 1) % config['logging']['print_frequency'] == 0:
            print(f"Epoch [{epoch+1}/{max_epochs}] "
                  f"Train Loss: {train_loss:.4f} "
                  f"Val F1: {val_metrics['macro_f1']:.4f} "
                  f"Val ECE: {val_metrics['ece']:.4f} "
                  f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_metrics['macro_f1'] > best_macro_f1:
            best_macro_f1 = val_metrics['macro_f1']
            best_epoch = epoch + 1
            patience_counter = 0

            checkpoint_path = os.path.join(save_dir, f'best_model_seed{seed}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'global_prototypes': global_prototypes,
                'val_metrics': val_metrics,
                'config': config
            }, checkpoint_path)

            print(f"  New best model saved! F1: {best_macro_f1:.4f}")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"Best F1: {best_macro_f1:.4f} at epoch {best_epoch}")
            break
    
    print("=" * 70)
    print(f"Training completed!")
    print(f"Best validation F1: {best_macro_f1:.4f} at epoch {best_epoch}")
    
    # Load best model
    checkpoint_path = os.path.join(save_dir, f'best_model_seed{seed}.pth')
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_metrics = checkpoint['val_metrics']
    
    return best_metrics, training_history


def main():
    """
    Main training function for multiple runs.
    Paper Section 3.4.1 and Table 2: "Five independent runs"
    """
    parser = argparse.ArgumentParser(description='Train CD-SED Framework')
    parser.add_argument('--config', type=str, default='configs/proto_dann.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to processed data directory')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of independent runs (default: 5)')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                       help='Random seeds for runs (default: [42, 43, 44, 45, 46])')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Seeds for runs
    if args.seeds is None:
        seeds = [42 + i for i in range(args.num_runs)]
    else:
        seeds = args.seeds
    
    print("=" * 70)
    print("CD-SED Framework Training")
    print("Paper: A Holistic Fusion Framework for Cross-Domain Sparse Event Detection")
    print("=" * 70)
    print(f"Configuration: {args.config}")
    print(f"Data directory: {args.data_dir}")
    print(f"Save directory: {args.save_dir}")
    print(f"Number of runs: {args.num_runs}")
    print(f"Random seeds: {seeds}")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    source_data = load_source_data(args.data_dir, config)
    target_data = load_target_data(args.data_dir, config)
    
    # Train multiple runs
    all_results = []
    
    for run_idx, seed in enumerate(seeds):
        print(f"\n{'='*70}")
        print(f"Run {run_idx + 1}/{args.num_runs} (seed={seed})")
        print(f"{'='*70}")
        
        # Train
        best_metrics, training_history = train(
            config, source_data, target_data, args.save_dir, seed=seed
        )
        
        all_results.append({
            'run': run_idx + 1,
            'seed': seed,
            'best_metrics': best_metrics,
            'training_history': training_history
        })
        
        print(f"\nRun {run_idx + 1} Results:")
        print(f"  Macro-F1: {best_metrics['macro_f1']:.4f}")
        print(f"  Precision: {best_metrics['macro_precision']:.4f}")
        print(f"  Recall: {best_metrics['macro_recall']:.4f}")
        print(f"  AUC: {best_metrics.get('auc', 0.0):.4f}")
        print(f"  ECE: {best_metrics['ece']:.4f}")
        print(f"  Brier: {best_metrics['brier']:.4f}")
    
    # Aggregate results across runs
    print(f"\n{'='*70}")
    print("Aggregate Results Across All Runs (Table 2 style)")
    print(f"{'='*70}")
    
    macro_f1_scores = [r['best_metrics']['macro_f1'] for r in all_results]
    auc_scores = [r['best_metrics'].get('auc', 0.0) for r in all_results]
    ece_scores = [r['best_metrics']['ece'] for r in all_results]
    
    print(f"Macro-F1: {np.mean(macro_f1_scores):.4f} ± {np.std(macro_f1_scores):.4f}")
    print(f"  Range: [{np.min(macro_f1_scores):.4f}, {np.max(macro_f1_scores):.4f}]")
    print(f"AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
    print(f"ECE: {np.mean(ece_scores):.4f} ± {np.std(ece_scores):.4f}")
    
    print("\nPer-run F1 scores:")
    for i, f1 in enumerate(macro_f1_scores):
        print(f"  Run {i+1}: {f1:.4f}")
    
    # Save aggregate results
    import json
    results_path = os.path.join(args.save_dir, 'aggregate_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'config': args.config,
            'num_runs': args.num_runs,
            'seeds': seeds,
            'results': all_results,
            'aggregate': {
                'macro_f1_mean': float(np.mean(macro_f1_scores)),
                'macro_f1_std': float(np.std(macro_f1_scores)),
                'macro_f1_min': float(np.min(macro_f1_scores)),
                'macro_f1_max': float(np.max(macro_f1_scores)),
                'auc_mean': float(np.mean(auc_scores)),
                'auc_std': float(np.std(auc_scores)),
                'ece_mean': float(np.mean(ece_scores)),
                'ece_std': float(np.std(ece_scores))
            }
        }, f, indent=2, default=str)
    
    print(f"\nAggregate results saved to: {results_path}")

    # Find and link the best model across all runs
    best_run_idx = np.argmax(macro_f1_scores)
    best_seed = seeds[best_run_idx]
    best_f1 = macro_f1_scores[best_run_idx]

    print(f"\n{'='*70}")
    print("Best Model Selection")
    print(f"{'='*70}")
    print(f"Best run: Run {best_run_idx + 1} (seed={best_seed})")
    print(f"Best Macro-F1: {best_f1:.4f}")

    # Create a copy/symlink to best_model.pth for easy evaluation
    best_checkpoint_path = os.path.join(args.save_dir, f'best_model_seed{best_seed}.pth')
    best_model_link = os.path.join(args.save_dir, 'best_model.pth')

    # Remove existing link/file if exists
    if os.path.exists(best_model_link):
        os.remove(best_model_link)

    # Try to create symlink, fall back to copy if symlink fails
    try:
        os.symlink(os.path.basename(best_checkpoint_path), best_model_link)
        print(f"Created symlink: best_model.pth -> best_model_seed{best_seed}.pth")
    except (OSError, NotImplementedError):
        # Symlink might not be supported on some systems, copy instead
        import shutil
        shutil.copy2(best_checkpoint_path, best_model_link)
        print(f"Copied best model to: best_model.pth")

    print(f"\n{'='*70}")
    print("Training completed successfully!")
    print(f"{'='*70}")
    print(f"\nTo evaluate the best model, run:")
    print(f"  python evaluate.py \\")
    print(f"    --checkpoint {args.save_dir}/best_model.pth \\")
    print(f"    --test_domains wheat,corn \\")
    print(f"    --data_dir {args.data_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
