"""
Evaluation Script for CD-SED Framework
Paper Section 3.4.3: Evaluation Metrics and Table 4

Computes:
- Window-level metrics (macro-F1, precision, recall, AUC)
- Event-level metrics (Event-F1, Event-IoU, onset MAE, duration MAE)
- Calibration metrics (ECE, Brier)
- Cross-crop stratified metrics
"""

import os
import argparse
import yaml
import torch
import numpy as np
import json
from datetime import datetime

from models.framework import PrototypicalDANNFramework
from utils.metrics import WindowLevelMetrics, EventLevelMetrics, CalibrationMetrics
from utils.data_loader import load_domain_data


def load_checkpoint(checkpoint_path, device):
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: path to checkpoint file
        device: torch device
        
    Returns:
        model: loaded model
        global_prototypes: global prototypes
        config: configuration dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = checkpoint['config']
    
    # Create model
    model = PrototypicalDANNFramework(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load global prototypes
    global_prototypes = checkpoint['global_prototypes']
    
    return model, global_prototypes, config


def evaluate_window_level(model, test_data, global_prototypes, device, config):
    """
    Evaluate window-level metrics.
    
    Args:
        model: PrototypicalDANNFramework
        test_data: tuple of (high_freq, low_freq, labels, timestamps)
        global_prototypes: precomputed global prototypes
        device: torch device
        config: configuration dictionary
        
    Returns:
        metrics: window-level metrics dictionary
        predictions: predicted labels
        probabilities: predicted probabilities
    """
    test_high_freq, test_low_freq, test_labels, test_timestamps = test_data
    
    all_predictions = []
    all_probabilities = []
    
    batch_size = config['training']['batch_size']
    n_samples = len(test_labels)

    # Batch prediction
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch_high_freq = test_high_freq[i:i+batch_size].to(device)
            batch_low_freq = test_low_freq[i:i+batch_size].to(device)

            predictions, probabilities = model.predict(
                batch_high_freq, batch_low_freq, global_prototypes
            )

            all_predictions.append(predictions.cpu())
            all_probabilities.append(probabilities.cpu())

    all_predictions = torch.cat(all_predictions).numpy()
    all_probabilities = torch.cat(all_probabilities).numpy()
    test_labels_np = test_labels.numpy()

    # Compute window and calibration metrics
    metrics = WindowLevelMetrics.compute_metrics(
        test_labels_np, all_predictions, all_probabilities
    )

    ece = CalibrationMetrics.expected_calibration_error(
        test_labels_np, all_probabilities, n_bins=10
    )
    brier = CalibrationMetrics.brier_score(test_labels_np, all_probabilities)
    
    metrics['ece'] = ece
    metrics['brier'] = brier
    
    return metrics, all_predictions, all_probabilities


def evaluate_event_level(predictions, labels, timestamps, config):
    """
    Evaluate event-level metrics.
    
    Args:
        predictions: predicted labels
        labels: ground truth labels
        timestamps: window center timestamps
        config: configuration dictionary
        
    Returns:
        metrics: event-level metrics dictionary
    """
    # Extract events
    pred_events = EventLevelMetrics.extract_events_from_predictions(
        predictions, timestamps, 
        window_stride_hours=config['data']['stride']
    )
    
    true_events = EventLevelMetrics.extract_events_from_predictions(
        labels, timestamps,
        window_stride_hours=config['data']['stride']
    )
    
    # Compute event metrics
    event_metrics = EventLevelMetrics.compute_event_metrics(
        pred_events, true_events, iou_threshold=0.5
    )
    
    return event_metrics


def evaluate_crop_stratified(model, test_data_by_crop, global_prototypes, device, config):
    """
    Evaluate cross-crop generalization.
    Paper Table 4: Cross-crop stratified metrics
    
    Args:
        model: PrototypicalDANNFramework
        test_data_by_crop: dictionary of crop_type -> test_data
        global_prototypes: precomputed global prototypes
        device: torch device
        config: configuration dictionary
        
    Returns:
        crop_metrics: dictionary of crop_type -> metrics
    """
    crop_metrics = {}
    
    for crop_type, test_data in test_data_by_crop.items():
        metrics, predictions, probabilities = evaluate_window_level(
            model, test_data, global_prototypes, device, config
        )
        
        crop_metrics[crop_type] = {
            'macro_f1': metrics['macro_f1'],
            'precision': metrics['macro_precision'],
            'recall': metrics['macro_recall'],
            'auc': metrics.get('auc', 0.0),
            'ece': metrics['ece'],
            'brier': metrics['brier']
        }
    
    return crop_metrics


def main():
    """
    Main evaluation function.
    """
    parser = argparse.ArgumentParser(description='Evaluate CD-SED Framework')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--test_domains', type=str, required=True,
                       help='Comma-separated list of test domains (e.g., wheat,corn)')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Directory containing raw domain data')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--crop_stratified', action='store_true',
                       help='Evaluate cross-crop generalization')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"\nLoading checkpoint from: {args.checkpoint}")
    model, global_prototypes, config = load_checkpoint(args.checkpoint, device)
    print("Checkpoint loaded successfully!")

    # Parse test domains
    test_domains = [d.strip() for d in args.test_domains.split(',')]
    print(f"\nTest domains: {', '.join(test_domains)}")

    # Load test data from domains
    print(f"\nLoading test data from: {args.data_dir}")
    all_test_data = {}
    test_data_by_crop = {}

    for domain in test_domains:
        print(f"  Loading {domain}...")
        domain_data = load_domain_data(
            data_dir=args.data_dir,
            domain_name=domain,
            config=config,
            split='both'
        )

        # Use validation split as test data
        val_data = domain_data['val']
        # Convert to tensors and ensure float32 dtype for model compatibility
        test_data = (
            torch.from_numpy(val_data['high_freq']).float() if isinstance(val_data['high_freq'], np.ndarray) else val_data['high_freq'].float(),
            torch.from_numpy(val_data['low_freq']).float() if isinstance(val_data['low_freq'], np.ndarray) else val_data['low_freq'].float(),
            torch.from_numpy(val_data['labels']) if isinstance(val_data['labels'], np.ndarray) else val_data['labels'],
            val_data['timestamps']
        )

        all_test_data[domain] = test_data
        test_data_by_crop[domain] = test_data

        print(f"    Loaded {len(val_data['labels'])} test windows")

    # Use first domain for main evaluation (or combine all domains)
    if len(test_domains) == 1:
        test_data = all_test_data[test_domains[0]]
    else:
        # Combine all domains
        print("\nCombining all domains for overall evaluation...")
        combined_high_freq = torch.cat([data[0] for data in all_test_data.values()])
        combined_low_freq = torch.cat([data[1] for data in all_test_data.values()])
        combined_labels = torch.cat([data[2] for data in all_test_data.values()])
        combined_timestamps = []
        for data in all_test_data.values():
            combined_timestamps.extend(data[3])
        test_data = (combined_high_freq, combined_low_freq, combined_labels, combined_timestamps)
    
    # Evaluate window-level metrics
    print("\n" + "="*70)
    print("Window-Level Evaluation")
    print("="*70)
    
    window_metrics, predictions, probabilities = evaluate_window_level(
        model, test_data, global_prototypes, device, config
    )
    
    print(f"Macro-F1: {window_metrics['macro_f1']:.4f}")
    print(f"Precision: {window_metrics['macro_precision']:.4f}")
    print(f"Recall: {window_metrics['macro_recall']:.4f}")
    print(f"AUC: {window_metrics.get('auc', 0.0):.4f}")
    print(f"Accuracy: {window_metrics['accuracy']:.4f}")
    print(f"\nPer-class F1 scores:")
    for i in range(config['model']['prototypical']['n_way']):
        f1 = window_metrics[f'f1_class_{i}']
        class_name = config['data']['class_names'][i]
        print(f"  {class_name}: {f1:.4f}")
    
    # Evaluate event-level metrics
    print("\n" + "="*70)
    print("Event-Level Evaluation")
    print("="*70)
    
    test_high_freq, test_low_freq, test_labels, test_timestamps = test_data
    event_metrics = evaluate_event_level(
        predictions, test_labels.numpy(), test_timestamps, config
    )
    
    print(f"Event-F1: {event_metrics['event_f1']:.4f}")
    print(f"Event-IoU: {event_metrics['event_iou']:.4f}")
    print(f"Onset MAE: {event_metrics['onset_mae']:.2f} minutes")
    print(f"Duration MAE: {event_metrics['duration_mae']:.2f} minutes")
    print(f"Matched events: {event_metrics['n_matched']}/{event_metrics['n_true']}")
    
    # Calibration metrics
    print("\n" + "="*70)
    print("Calibration Metrics")
    print("="*70)
    
    print(f"ECE: {window_metrics['ece']:.4f}")
    print(f"Brier score: {window_metrics['brier']:.4f}")
    
    # Crop-stratified evaluation (if requested)
    if args.crop_stratified:
        print("\n" + "="*70)
        print("Cross-Crop Evaluation")
        print("="*70)

        crop_metrics = evaluate_crop_stratified(
            model, test_data_by_crop, global_prototypes, device, config
        )

        for crop_type, metrics in crop_metrics.items():
            print(f"\n{crop_type.capitalize()}:")
            print(f"  Macro-F1: {metrics['macro_f1']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  AUC: {metrics['auc']:.4f}")
            print(f"  ECE: {metrics['ece']:.4f}")
            print(f"  Brier: {metrics['brier']:.4f}")
    
    # Save results
    results = {
        'checkpoint': args.checkpoint,
        'test_domains': test_domains,
        'data_dir': args.data_dir,
        'evaluation_time': datetime.now().isoformat(),
        'window_metrics': {k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                          for k, v in window_metrics.items() if k != 'confusion_matrix'},
        'event_metrics': {k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                         for k, v in event_metrics.items()},
    }
    
    if args.crop_stratified:
        results['crop_metrics'] = crop_metrics
    
    results_path = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    import pandas as pd
    main()
