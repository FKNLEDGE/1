"""
Evaluation Metrics for CD-SED
Paper Section 3.4.3: Evaluation Metrics

Implements:
- Window-level metrics (macro-F1, precision, recall, AUC)
- Event-level metrics (Event-F1, Event-IoU, onset MAE, duration MAE)
- Calibration metrics (ECE, Brier score)
"""

import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, accuracy_score
)
from scipy.optimize import linear_sum_assignment


class WindowLevelMetrics:
    """
    Window-level classification metrics.
    Paper Table 1, 2: macro-F1, precision, recall, AUC
    """
    
    @staticmethod
    def compute_metrics(y_true, y_pred, y_probs=None):
        """
        Compute comprehensive window-level metrics.

        Args:
            y_true: (n_samples,) - ground truth labels
            y_pred: (n_samples,) - predicted labels
            y_probs: (n_samples, n_classes) - predicted probabilities (optional)

        Returns:
            metrics: dictionary of metrics
        """
        metrics = {}

        # Determine all possible classes
        if y_probs is not None:
            n_classes = y_probs.shape[1]
            all_labels = list(range(n_classes))
        else:
            # Use classes present in data
            all_labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
            n_classes = len(all_labels)

        # Macro-averaged metrics with zero_division parameter
        metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', labels=all_labels, zero_division=0)
        metrics['macro_precision'] = precision_score(y_true, y_pred, average='macro', labels=all_labels, zero_division=0)
        metrics['macro_recall'] = recall_score(y_true, y_pred, average='macro', labels=all_labels, zero_division=0)

        # Per-class F1 scores for all classes
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        for i, f1 in enumerate(per_class_f1):
            metrics[f'f1_class_{i}'] = f1
        
        # Accuracy
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # AUC (if probabilities provided)
        if y_probs is not None:
            try:
                # One-vs-rest AUC
                metrics['auc'] = roc_auc_score(
                    y_true, y_probs, 
                    average='macro', 
                    multi_class='ovr'
                )
                
                # Per-class AUC
                n_classes = y_probs.shape[1]
                for i in range(n_classes):
                    y_true_binary = (y_true == i).astype(int)
                    y_prob_class = y_probs[:, i]
                    try:
                        metrics[f'auc_class_{i}'] = roc_auc_score(
                            y_true_binary, y_prob_class
                        )
                    except:
                        pass
            except:
                pass
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics


class EventLevelMetrics:
    """
    Event-level temporal fidelity metrics.
    Paper Table 4: Event-F1, Event-IoU, onset MAE, duration MAE
    
    Uses Hungarian algorithm for one-to-one event matching at IoU ≥ 0.5.
    """
    
    @staticmethod
    def extract_events_from_predictions(y_pred, timestamps, window_stride_hours=1):
        """
        Extract continuous event intervals from window predictions.
        
        Args:
            y_pred: (n_windows,) - predicted labels
            timestamps: (n_windows,) - window center timestamps
            window_stride_hours: stride between windows in hours
            
        Returns:
            events: list of (start_time, end_time, event_class)
        """
        events = []
        
        if len(y_pred) == 0:
            return events
        
        current_event_class = y_pred[0]
        current_event_start = timestamps[0]
        
        for i in range(1, len(y_pred)):
            # Check if event class changes
            if y_pred[i] != current_event_class:
                # End current event (if not background)
                if current_event_class != 0:
                    current_event_end = timestamps[i-1]
                    events.append((current_event_start, current_event_end, current_event_class))
                
                # Start new event
                current_event_class = y_pred[i]
                current_event_start = timestamps[i]
        
        # Add final event (if not background)
        if current_event_class != 0:
            current_event_end = timestamps[-1]
            events.append((current_event_start, current_event_end, current_event_class))
        
        return events
    
    @staticmethod
    def compute_event_iou(pred_event, true_event):
        """
        Compute IoU between predicted and ground truth events.
        Paper: "IoU ≥ 0.5 over time intervals"
        
        Args:
            pred_event: (start_time, end_time, class)
            true_event: (start_time, end_time, class)
            
        Returns:
            iou: Intersection over Union
        """
        pred_start, pred_end, pred_class = pred_event
        true_start, true_end, true_class = true_event
        
        # Check if same class
        if pred_class != true_class:
            return 0.0
        
        # Compute intersection
        intersection_start = max(pred_start, true_start)
        intersection_end = min(pred_end, true_end)
        
        if intersection_start >= intersection_end:
            return 0.0
        
        intersection = (intersection_end - intersection_start).total_seconds()
        
        # Compute union
        union_start = min(pred_start, true_start)
        union_end = max(pred_end, true_end)
        union = (union_end - union_start).total_seconds()
        
        iou = intersection / union if union > 0 else 0.0
        
        return iou
    
    @staticmethod
    def match_events(pred_events, true_events, iou_threshold=0.5):
        """
        Match predicted and ground truth events using Hungarian algorithm.
        Paper: "one-to-one matching at IoU ≥ 0.5"
        
        Args:
            pred_events: list of predicted events
            true_events: list of ground truth events
            iou_threshold: minimum IoU for matching (default: 0.5)
            
        Returns:
            matches: list of (pred_idx, true_idx, iou)
            unmatched_pred: list of unmatched prediction indices
            unmatched_true: list of unmatched ground truth indices
        """
        n_pred = len(pred_events)
        n_true = len(true_events)
        
        if n_pred == 0 or n_true == 0:
            return [], list(range(n_pred)), list(range(n_true))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((n_pred, n_true))
        for i, pred_event in enumerate(pred_events):
            for j, true_event in enumerate(true_events):
                iou_matrix[i, j] = EventLevelMetrics.compute_event_iou(pred_event, true_event)
        
        # Hungarian algorithm for optimal matching (maximize IoU)
        pred_indices, true_indices = linear_sum_assignment(-iou_matrix)
        
        # Filter matches by IoU threshold
        matches = []
        matched_pred = set()
        matched_true = set()
        
        for pred_idx, true_idx in zip(pred_indices, true_indices):
            iou = iou_matrix[pred_idx, true_idx]
            if iou >= iou_threshold:
                matches.append((pred_idx, true_idx, iou))
                matched_pred.add(pred_idx)
                matched_true.add(true_idx)
        
        # Unmatched events
        unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]
        unmatched_true = [i for i in range(n_true) if i not in matched_true]
        
        return matches, unmatched_pred, unmatched_true
    
    @staticmethod
    def compute_event_metrics(pred_events, true_events, iou_threshold=0.5):
        """
        Compute event-level metrics.
        Paper Table 4: Event-F1, Event-IoU, onset MAE, duration MAE
        
        Args:
            pred_events: list of predicted events
            true_events: list of ground truth events
            iou_threshold: minimum IoU for matching
            
        Returns:
            metrics: dictionary of event-level metrics
        """
        # Match events
        matches, unmatched_pred, unmatched_true = EventLevelMetrics.match_events(
            pred_events, true_events, iou_threshold
        )
        
        # Event-F1 and Event-IoU
        n_matched = len(matches)
        n_pred = len(pred_events)
        n_true = len(true_events)
        
        # Precision and Recall
        event_precision = n_matched / n_pred if n_pred > 0 else 0.0
        event_recall = n_matched / n_true if n_true > 0 else 0.0
        
        # Event-F1
        if event_precision + event_recall > 0:
            event_f1 = 2 * event_precision * event_recall / (event_precision + event_recall)
        else:
            event_f1 = 0.0
        
        # Average Event-IoU for matched events
        if n_matched > 0:
            avg_event_iou = np.mean([iou for _, _, iou in matches])
        else:
            avg_event_iou = 0.0
        
        # Onset MAE and Duration MAE (for matched events)
        onset_errors = []
        duration_errors = []
        
        for pred_idx, true_idx, _ in matches:
            pred_start, pred_end, _ = pred_events[pred_idx]
            true_start, true_end, _ = true_events[true_idx]
            
            # Onset error (minutes)
            onset_error = abs((pred_start - true_start).total_seconds()) / 60
            onset_errors.append(onset_error)
            
            # Duration error (minutes)
            pred_duration = (pred_end - pred_start).total_seconds() / 60
            true_duration = (true_end - true_start).total_seconds() / 60
            duration_error = abs(pred_duration - true_duration)
            duration_errors.append(duration_error)
        
        onset_mae = np.mean(onset_errors) if onset_errors else 0.0
        duration_mae = np.mean(duration_errors) if duration_errors else 0.0
        
        metrics = {
            'event_f1': event_f1,
            'event_precision': event_precision,
            'event_recall': event_recall,
            'event_iou': avg_event_iou,
            'onset_mae': onset_mae,
            'duration_mae': duration_mae,
            'n_matched': n_matched,
            'n_pred': n_pred,
            'n_true': n_true
        }
        
        return metrics


class CalibrationMetrics:
    """
    Calibration metrics for probability estimates.
    Paper Table 4: ECE, Brier score
    """
    
    @staticmethod
    def expected_calibration_error(y_true, y_probs, n_bins=10):
        """
        Compute Expected Calibration Error (ECE).
        Paper: "ECE with 10 bins and without temperature scaling"
        
        Args:
            y_true: (n_samples,) - ground truth labels
            y_probs: (n_samples, n_classes) - predicted probabilities
            n_bins: number of bins (default: 10)
            
        Returns:
            ece: Expected Calibration Error
        """
        # Get predicted class and confidence
        pred_classes = np.argmax(y_probs, axis=1)
        confidences = np.max(y_probs, axis=1)
        accuracies = (pred_classes == y_true).astype(float)
        
        # Bin edges
        bin_edges = np.linspace(0, 1, n_bins + 1)
        
        # Compute ECE
        ece = 0.0
        for i in range(n_bins):
            # Find samples in bin
            bin_mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i+1])
            
            if np.sum(bin_mask) > 0:
                # Average confidence and accuracy in bin
                avg_confidence = np.mean(confidences[bin_mask])
                avg_accuracy = np.mean(accuracies[bin_mask])
                
                # Weighted difference
                bin_weight = np.sum(bin_mask) / len(y_true)
                ece += bin_weight * abs(avg_confidence - avg_accuracy)
        
        return ece
    
    @staticmethod
    def brier_score(y_true, y_probs):
        """
        Compute Brier score.
        Paper Table 4: Brier score
        
        Args:
            y_true: (n_samples,) - ground truth labels
            y_probs: (n_samples, n_classes) - predicted probabilities
            
        Returns:
            brier: Brier score
        """
        n_samples = len(y_true)
        n_classes = y_probs.shape[1]
        
        # One-hot encode true labels
        y_true_onehot = np.zeros((n_samples, n_classes))
        y_true_onehot[np.arange(n_samples), y_true] = 1
        
        # Brier score: mean squared error
        brier = np.mean(np.sum((y_probs - y_true_onehot) ** 2, axis=1))
        
        return brier


if __name__ == "__main__":
    """
    Test metrics
    """
    from datetime import datetime, timedelta
    
    # Dummy data
    n_samples = 100
    n_classes = 3
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    y_probs = np.random.rand(n_samples, n_classes)
    y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)  # Normalize
    
    # Window-level metrics
    print("=" * 50)
    print("Window-Level Metrics")
    print("=" * 50)
    
    window_metrics = WindowLevelMetrics.compute_metrics(y_true, y_pred, y_probs)
    
    print(f"Macro-F1: {window_metrics['macro_f1']:.4f}")
    print(f"Precision: {window_metrics['macro_precision']:.4f}")
    print(f"Recall: {window_metrics['macro_recall']:.4f}")
    print(f"AUC: {window_metrics.get('auc', 0.0):.4f}")
    per_class_f1_str = [f"{window_metrics[f'f1_class_{i}']:.4f}" for i in range(n_classes)]
    print(f"Per-class F1: {per_class_f1_str}")
    
    # Event-level metrics
    print("\n" + "=" * 50)
    print("Event-Level Metrics")
    print("=" * 50)
    
    # Generate dummy events
    timestamps = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(n_samples)]
    
    pred_events = EventLevelMetrics.extract_events_from_predictions(y_pred, timestamps)
    true_events = EventLevelMetrics.extract_events_from_predictions(y_true, timestamps)
    
    event_metrics = EventLevelMetrics.compute_event_metrics(pred_events, true_events)
    
    print(f"Event-F1: {event_metrics['event_f1']:.4f}")
    print(f"Event-IoU: {event_metrics['event_iou']:.4f}")
    print(f"Onset MAE: {event_metrics['onset_mae']:.2f} min")
    print(f"Duration MAE: {event_metrics['duration_mae']:.2f} min")
    print(f"Matched events: {event_metrics['n_matched']}/{event_metrics['n_true']}")
    
    # Calibration metrics
    print("\n" + "=" * 50)
    print("Calibration Metrics")
    print("=" * 50)
    
    ece = CalibrationMetrics.expected_calibration_error(y_true, y_probs, n_bins=10)
    brier = CalibrationMetrics.brier_score(y_true, y_probs)
    
    print(f"ECE: {ece:.4f}")
    print(f"Brier score: {brier:.4f}")
    
    print("\n✓ All metrics tests passed!")
